"""Run the evaluation over a dataset and build JSON, Markdown and CSV reports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from .judge import run_judge
from .scorers import flag_hallucinations, score_accuracy, score_instructions


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}")
            for field in ("prompt", "response"):
                if field not in row:
                    raise ValueError(f"{path}:{line_no} is missing '{field}'")
            row.setdefault("id", f"row-{line_no}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows


def evaluate(rows: list[dict], judge: str = "none") -> dict:
    results = []
    for row in rows:
        prompt, response = row["prompt"], row["response"]
        expected = row.get("expected")
        item = {
            "id": row["id"],
            "prompt": prompt,
            "response": response,
            "expected": expected,
            "accuracy": score_accuracy(response, expected),
            "instruction_following": score_instructions(
                prompt, response, row.get("constraints")),
            "hallucination": flag_hallucinations(prompt, response, expected),
        }
        if judge != "none":
            item["judge"] = run_judge(judge, prompt, response, expected)
        results.append(item)

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    acc = [r["accuracy"]["score"] for r in results
           if r["accuracy"]["score"] is not None]
    ins = [r["instruction_following"]["score"] for r in results
           if r["instruction_following"]["score"] is not None]
    risks = [r["hallucination"]["risk"] for r in results]
    summary = {
        "total": len(results),
        "mean_accuracy": mean(acc),
        "exact_matches": sum(1 for r in results if r["accuracy"]["exact_match"]),
        "mean_instruction_following": mean(ins),
        "instruction_perfect": sum(
            1 for r in results if r["instruction_following"]["score"] == 1.0),
        "hallucination_risk_counts": {
            level: risks.count(level) for level in ("low", "medium", "high")},
        "flagged_for_review": [r["id"] for r in results
                               if r["hallucination"]["risk"] != "low"],
    }
    return {"summary": summary, "results": results}


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        "# LLM Evaluation Report",
        "",
        f"- **Total responses:** {s['total']}",
        f"- **Mean accuracy (token F1):** {s['mean_accuracy']}",
        f"- **Exact matches:** {s['exact_matches']}/{s['total']}",
        f"- **Mean instruction-following:** {s['mean_instruction_following']}",
        f"- **Perfect instruction scores:** {s['instruction_perfect']}/{s['total']}",
        f"- **Hallucination risk:** low={s['hallucination_risk_counts']['low']}, "
        f"medium={s['hallucination_risk_counts']['medium']}, "
        f"high={s['hallucination_risk_counts']['high']}",
        f"- **Flagged for human review:** "
        f"{', '.join(s['flagged_for_review']) or 'none'}",
        "",
        "| ID | Accuracy | Instructions | Hallucination risk | Flags |",
        "|---|---|---|---|---|",
    ]
    for r in report["results"]:
        flags = "; ".join(r["hallucination"]["flags"]) or "—"
        lines.append(
            f"| {r['id']} | {r['accuracy']['score']} | "
            f"{r['instruction_following']['passed']}/"
            f"{r['instruction_following']['total']} | "
            f"{r['hallucination']['risk']} | {flags} |")
    lines += ["", "> Heuristic scores are a triage signal, not ground truth. "
              "Review flagged rows manually or re-run with `--judge auto`."]
    return "\n".join(lines) + "\n"


def to_csv(report: dict) -> str:
    """One row per response, for spreadsheet review or filtering.

    Flags are joined with "; " so the csv module can quote the field
    safely when a flag itself contains a comma.
    """
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["id", "accuracy", "exact_match", "instruction_score",
                     "instructions_passed", "instructions_total",
                     "hallucination_risk", "flags"])
    for r in report["results"]:
        writer.writerow([
            r["id"],
            r["accuracy"]["score"],
            r["accuracy"]["exact_match"],
            r["instruction_following"]["score"],
            r["instruction_following"]["passed"],
            r["instruction_following"]["total"],
            r["hallucination"]["risk"],
            "; ".join(r["hallucination"]["flags"]),
        ])
    return out.getvalue()


def write_reports(report: dict, out_dir: str | Path) -> tuple[Path, Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    csv_path = out / "report.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    csv_path.write_text(to_csv(report), encoding="utf-8", newline="")
    return json_path, md_path, csv_path
