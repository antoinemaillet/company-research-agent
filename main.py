"""Command-line interface.

Usage:
    uv run python main.py AAPL
    uv run python main.py "DBS" --save
    uv run python main.py LVMH --verbose
"""

import argparse
from pathlib import Path

from agent import research


def print_messages(result) -> None:
    """Show each step of the agent loop: who asked for what."""
    print("\n=== Agent steps ===")
    for message in result.all_messages():
        for part in message.parts:
            line = f"{type(message).__name__:14} {part.part_kind}"
            if part.part_kind == "tool-call":
                line += f"  {part.tool_name}({part.args})"[:150]
            elif part.part_kind == "tool-return":
                line += f"  {part.tool_name} -> {str(part.content)[:80]}"
            elif part.part_kind == "retry-prompt":
                line += f"  {str(part.content)[:150]}"  # validation error sent back to the model
            print(line)


def main() -> None:
    # 1. Read the command-line arguments.
    parser = argparse.ArgumentParser(description="Research a listed company with an LLM agent.")
    parser.add_argument("company", help="company name or ticker, e.g. AAPL, 'Apple' or DBS")
    parser.add_argument("--save", action="store_true", help="save the report to reports/<ticker>.json")
    parser.add_argument("--verbose", action="store_true", help="show every step of the agent loop")
    args = parser.parse_args()

    # 2. Run the agent.
    result = research(args.company)
    report = result.output

    # 3. Show the results.
    if args.verbose:
        print_messages(result)
    print("\n=== Report ===")
    print(report.model_dump_json(indent=2))
    print("\n=== Usage ===")
    print(f"requests: {result.usage.requests}, tool calls: {result.usage.tool_calls}, "
          f"input tokens: {result.usage.input_tokens}, output tokens: {result.usage.output_tokens}")

    # 4. Optionally save the report as JSON.
    if args.save:
        out_dir = Path("reports")
        out_dir.mkdir(exist_ok=True)
        out_file = out_dir / f"{report.identity.ticker}.json"
        out_file.write_text(report.model_dump_json(indent=2))
        print(f"\nSaved to {out_file}")


# Run main() only when this file is executed directly, not when it is imported.
if __name__ == "__main__":
    main()
