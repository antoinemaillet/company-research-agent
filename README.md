# Company Research Agent

A small LLM agent that researches a listed company. Give it a name or a ticker (`Apple`, `AAPL`, `DBS`…):
it fetches real market data and news with tools, then returns a **structured, validated report**
(identity, price moves, sourced key facts, news sentiment, risks, confidence).

Built with [Pydantic AI](https://ai.pydantic.dev/), Google Gemini (free tier) and
[yfinance](https://github.com/ranaroussi/yfinance).

**Status:** the agent, its tools and the evaluation script are complete. End-to-end runs and the
evaluation results are in progress (the free Gemini tier is often overloaded) and will be added here.

## How it works

1. The agent sends Gemini the request, a system prompt, the report schema and the three tools.
2. Gemini **decides** which tool it needs, e.g. `get_company_info("DBS")`. It never touches the
   internet itself: our Python code runs the tool (Yahoo Finance, cached on disk) and sends the result back.
3. This loop repeats until Gemini hands in the report.
4. Pydantic validates the report. If it is invalid, the error is sent back to Gemini to fix it.

| File | Role |
|---|---|
| `schemas.py` | The `CompanyReport` Pydantic model: the contract the LLM must fill in |
| `tools.py` | The three tools: `get_company_info`, `get_price_history`, `get_recent_news` |
| `agent.py` | The agent (system prompt, tools, output type), defined once |
| `main.py` | Command-line interface |
| `evaluate.py` | Small evaluation with anti-hallucination checks |
| `cache.py`, `retry.py` | Disk cache for tool results; wait-and-retry on rate limits (429) and overloads (503) |
| `config.py` | Loads the API key from `.env`; the model is chosen on a single line |

## Install

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv` on macOS).

```bash
git clone <this repo> && cd company-research-agent
uv sync                      # creates .venv with the exact versions from uv.lock
cp .env.example .env         # then paste your free key from https://aistudio.google.com/apikey
```

## Usage

```bash
uv run python main.py AAPL                # print the report
uv run python main.py "DBS" --save        # also save it to reports/<ticker>.json
uv run python main.py LVMH --verbose      # also show every step of the agent loop
uv run python evaluate.py                 # run the evaluation (see below)
```

## Design choices

- **Numbers come from code, not from the LLM.** Returns are computed in Python inside the tools;
  the model only copies them. LLMs are unreliable at arithmetic and may "remember" stale prices.
- **`null` means "unknown", `0` means "neutral".** Fields the data may not provide are optional, so
  the model is allowed to say "I don't know" instead of inventing a value.
- **Hard constraints only for what is always true.** A sentiment score must be in [-1, 1] and a URL
  must be well-formed (enforced by Pydantic). "3 to 5 key facts" is only an instruction: enforcing it
  would push the model to invent facts when news is scarce. The evaluation design revealed the same
  issue for unknown companies (a required name or risk would have to be made up), so those were relaxed too.
- **Docstrings are prompts.** Pydantic AI sends each tool's name, typed parameters and docstring to
  the model; that is how it knows which tool to use and when.
- **Provider-independent error handling.** `retry.py` catches Pydantic AI's generic exceptions
  (`ModelRateLimitError`, `ModelUnavailableError`) with exponential backoff, and stops immediately on
  an exhausted daily quota (`ModelQuotaExceededError`). Switching model is a one-line change in `config.py`.

## Evaluation

Five cases, each testing one difficulty: `AAPL` (reference), `DBS` (name instead of ticker, Singapore
exchange), `LVMH` (ambiguous name), `Delfi` (small company, few and old news) and `XYZ123` (does not exist).

Automatic checks compare each report with what the tools really returned:
right ticker, numbers copied correctly, and **every key fact citing a URL the news tool actually
returned** (an invented source cannot pass). Validation failures (the model never produced a valid
report) are counted separately from API errors (provider outages), which are retried later.

A valid report is not necessarily a true one: a real article can be cited for a claim it does not
make. The facts of a few reports will therefore also be checked by hand against their articles.

## Limitations and possible improvements

- **Free-tier reliability.** Gemini Flash models were frequently overloaded (HTTP 503) during development.
  A `FallbackModel` (Pydantic AI) could switch to another model automatically.
- **Headlines and summaries only.** Key facts and sentiment are based on Yahoo's titles and short
  summaries, not full articles; some returned articles only mention the company in passing.
- **Non-determinism.** The same query can lead to different tool calls and reports; the free quota only
  allows one run per case.
- **Coarse retry.** On a 503, `retry.py` restarts the whole agent run, repeating model requests that had
  succeeded (tool results come from the cache). Retrying each request individually would be more efficient.
- **Validation checks form, not truth.** A report can be valid and still wrong: hence the evaluation.
- **yfinance is unofficial** and may break if Yahoo changes its site. During market hours, the
  "last close" is the live price of the day.
- Next steps: compare with a LangGraph version; expose the tools through an MCP server.

## Author

Antoine Maillet
