"""Step 6: a small evaluation of the agent, sized for the free Gemini quota.

For each test case: run the agent, measure cost, and check the report against
what the tools really returned (anti-hallucination checks).
Results are appended to eval/results.jsonl after each case, so the script can be
stopped and restarted later: cases already done are skipped.

Usage:
    uv run python evaluate.py           # run the missing cases, then print the summary
    uv run python evaluate.py --summary # only print the summary
"""

import argparse
import json
import time
from pathlib import Path

from pydantic import HttpUrl
from pydantic_ai.exceptions import ModelAPIError, OutputRetriesExceeded

from agent import research

# Each case tests one difficulty. expected_ticker=None means "no company should be found".
CASES = [
    {"query": "AAPL", "expected_ticker": "AAPL", "tests": "reference case, plenty of news"},
    {"query": "DBS", "expected_ticker": "D05.SI", "tests": "name instead of ticker, Asian exchange"},
    {"query": "LVMH", "expected_ticker": "MC.PA", "tests": "ambiguous name, several listings"},
    {"query": "Delfi", "expected_ticker": "P34.SI", "tests": "small company, few and old news"},
    {"query": "XYZ123", "expected_ticker": None, "tests": "company that does not exist"},
]

EVAL_DIR = Path("eval")
RESULTS_FILE = EVAL_DIR / "results.jsonl"
PAUSE_BETWEEN_CASES = 30  # seconds, to stay under the per-minute request limit


def tool_returns(result) -> dict:
    """Collect what each tool really returned during the run: {tool_name: [content, ...]}."""
    returns = {}
    for message in result.all_messages():
        for part in message.parts:
            if part.part_kind == "tool-return" and part.tool_name != "final_result":
                returns.setdefault(part.tool_name, []).append(part.content)
    return returns


def close_enough(a, b, rel_tol=0.01) -> bool:
    """True if two numbers match within 1% (or are both missing)."""
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel_tol * max(abs(a), abs(b), 1e-9)


def check_report(case: dict, result) -> dict:
    """Compare the report with the tool outputs. Each check is True, False, or None (not applicable)."""
    report = result.output
    returns = tool_returns(result)
    messages = result.all_messages()

    # Order of tool calls, and how many times the output was rejected and fixed.
    calls = [p.tool_name for m in messages for p in m.parts if p.part_kind == "tool-call"]
    retries = sum(p.part_kind == "retry-prompt" for m in messages for p in m.parts)
    models = sorted({m.model_name for m in messages if getattr(m, "model_name", None)})

    # 1. Right company?
    if case["expected_ticker"] is None:
        ticker_ok = report.identity.name is None  # nothing should have been "found"
    else:
        ticker_ok = report.identity.ticker == case["expected_ticker"]

    # 2. Numbers copied correctly from the tools?
    prices = [r for r in returns.get("get_price_history", []) if "error" not in r]
    infos = [r for r in returns.get("get_company_info", []) if "error" not in r]
    numbers_ok = None
    if prices:
        p = prices[-1]
        numbers_ok = all([
            close_enough(report.price.last_close, p["last_close"]),
            close_enough(report.price.return_1m_pct, p["return_1m_pct"]),
            close_enough(report.price.return_6m_pct, p["return_6m_pct"]),
        ])
    if infos and infos[-1].get("market_cap") is not None:
        cap_ok = close_enough(report.identity.market_cap, infos[-1]["market_cap"])
        numbers_ok = cap_ok if numbers_ok is None else (numbers_ok and cap_ok)

    # 3. Does every fact cite an article that the news tool really returned?
    # Normalise the tool's URLs the same way Pydantic normalised the report's (e.g. adds a final '/'),
    # otherwise an honest fact could be counted as citing an invented URL.
    news_urls = {str(HttpUrl(a["url"])) for r in returns.get("get_recent_news", []) for a in r.get("articles", [])}
    fact_urls = [str(f.source_url) for f in report.key_facts]
    urls_found = sum(u in news_urls for u in fact_urls)

    return {
        "ticker_found": report.identity.ticker,
        "ticker_ok": ticker_ok,
        "numbers_ok": numbers_ok,
        "facts": len(fact_urls),
        "facts_with_real_url": urls_found,
        "articles_available": len(news_urls),
        "first_tool": calls[0] if calls else None,
        "tool_sequence": calls,
        "output_retries": retries,
        "sentiment": report.sentiment.score,
        "confidence": report.confidence,
        "models": models,
    }


def run_case(case: dict) -> dict:
    """Run the agent on one case and return a flat dict of measurements."""
    row = {"query": case["query"], "tests": case["tests"]}
    start = time.perf_counter()
    try:
        result = research(case["query"])
    except OutputRetriesExceeded as error:
        row.update(status="validation_failed", error=str(error))
    except ModelAPIError as error:  # 503/429 that outlasted our retries: not the agent's fault
        row.update(status="api_error", error=type(error).__name__)
    else:
        usage = result.usage
        row.update(status="ok", requests=usage.requests, tool_calls=usage.tool_calls,
                   input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        row.update(check_report(case, result))
        # Keep the full report for the manual check of facts against their sources.
        (EVAL_DIR / "reports").mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / "reports" / f"{case['query']}.json").write_text(result.output.model_dump_json(indent=2))
    row["seconds"] = round(time.perf_counter() - start, 1)
    return row


def load_results() -> dict:
    """Read eval/results.jsonl: {query: latest row}."""
    if not RESULTS_FILE.exists():
        return {}
    rows = [json.loads(line) for line in RESULTS_FILE.read_text().splitlines() if line.strip()]
    return {row["query"]: row for row in rows}  # a later line for the same query wins


def print_summary(results: dict) -> None:
    print(f"\n{'query':8} {'status':18} {'time':>6} {'req':>4} {'tools':>5} {'tokens':>7} "
          f"{'ticker':>6} {'numbers':>7} {'real urls':>9} {'retries':>7} {'conf':>6}")
    for case in CASES:
        r = results.get(case["query"])
        if r is None:
            print(f"{case['query']:8} not run yet")
            continue
        if r["status"] != "ok":
            print(f"{r['query']:8} {r['status']:18} {r['seconds']:>5}s")
            continue
        tokens = r["input_tokens"] + r["output_tokens"]
        print(f"{r['query']:8} {r['status']:18} {r['seconds']:>5}s {r['requests']:>4} {r['tool_calls']:>5} "
              f"{tokens:>7} {str(r['ticker_ok']):>6} {str(r['numbers_ok']):>7} "
              f"{r['facts_with_real_url']:>4}/{r['facts']:<4} {r['output_retries']:>7} {r['confidence']:>6}")

    done = [r for r in results.values() if r["status"] != "api_error"]
    if done:
        valid = sum(r["status"] == "ok" for r in done)
        print(f"\nValidation success rate: {valid}/{len(done)} (API errors excluded)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent on a few test cases.")
    parser.add_argument("--summary", action="store_true", help="only print the summary of saved results")
    args = parser.parse_args()

    results = load_results()
    if not args.summary:
        EVAL_DIR.mkdir(exist_ok=True)
        ran_one = False
        for case in CASES:
            previous = results.get(case["query"])
            if previous and previous["status"] != "api_error":
                print(f"[eval] {case['query']}: already done, skipped")
                continue
            if ran_one:
                time.sleep(PAUSE_BETWEEN_CASES)
            print(f"\n[eval] {case['query']} ({case['tests']})")
            row = run_case(case)
            ran_one = True
            print(f"[eval] -> {row['status']} in {row['seconds']} s")
            with RESULTS_FILE.open("a") as f:  # append now, so nothing is lost if we stop
                f.write(json.dumps(row) + "\n")
            results[case["query"]] = row

    print_summary(results)


if __name__ == "__main__":
    main()
