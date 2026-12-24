"""Command-line interface.

Examples:
    python -m eval_tool.cli data/sample.jsonl
    python -m eval_tool.cli data/sample.jsonl --out reports --judge auto
"""

from __future__ import annotations

import argparse
import sys

from .report import evaluate, load_jsonl, to_markdown, write_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-eval-tool",
        description="Score LLM responses: accuracy, instruction-following, "
                    "hallucination risk. Demo mode needs no API key.")
    parser.add_argument("dataset", help="JSONL file: one {prompt, response, "
                                        "expected?, constraints?} per line")
    parser.add_argument("--out", default="reports",
                        help="output folder for report.json / report.md / report.csv "
                             "(default: reports)")
    parser.add_argument("--judge", choices=["none", "auto", "gemini", "openai"],
                        default="none",
                        help="optional LLM-as-judge (needs GEMINI_API_KEY or "
                             "OPENAI_API_KEY in the environment)")
    parser.add_argument("--print", action="store_true",
                        help="also print the markdown report to the terminal")
    args = parser.parse_args(argv)

    try:
        rows = load_jsonl(args.dataset)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    report = evaluate(rows, judge=args.judge)
    json_path, md_path, csv_path = write_reports(report, args.out)
    s = report["summary"]
    print(f"Evaluated {s['total']} responses")
    print(f"  mean accuracy:              {s['mean_accuracy']}")
    print(f"  mean instruction-following: {s['mean_instruction_following']}")
    print(f"  hallucination risk:         {s['hallucination_risk_counts']}")
    print(f"  flagged for review:         {s['flagged_for_review'] or 'none'}")
    print(f"Reports written: {json_path} , {md_path} , {csv_path}")
    if args.print:
        print("\n" + to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
