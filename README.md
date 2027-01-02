# LLM Eval Tool

A small, dependency-free Python CLI that scores LLM responses on the three
things evaluators actually check:

1. **Accuracy** — token-overlap F1 (precision/recall) against an expected answer, plus exact-match detection.
2. **Instruction-following** — length limits, required/forbidden phrases, and format checks (JSON, bullet list, yes/no). Constraints can be declared per-row or parsed from the prompt itself ("in one word", "maximum 15 words", "in one sentence", ...).
3. **Hallucination risk** — heuristic flags for unsupported numbers/dates, absolute claims ("guaranteed", "100%"), citation-style claims, fabricated-looking URLs and refusals. Flagged rows are listed for human review.

An optional **LLM-as-judge** mode sends each row to Gemini or OpenAI for a
second, model-based opinion. Without an API key, everything still runs —
the heuristic scorers need no key, no packages and no internet.

Built by **Vivek Gupta**, drawing on hands-on LLM evaluation experience
(accuracy, safety and instruction-following review of model outputs).

## Setup

Requires Python 3.10+. No dependencies to install.

```bash
git clone <your-repo-url>
cd llm-eval-tool
```

## Usage

```bash
# Demo mode — no API key needed
python -m eval_tool.cli data/sample.jsonl --print

# Write reports to a custom folder
python -m eval_tool.cli data/sample.jsonl --out reports

# Optional LLM-as-judge (key read from the environment, never hard-coded)
export GEMINI_API_KEY="your-key"      # or: export OPENAI_API_KEY="your-key"
python -m eval_tool.cli data/sample.jsonl --judge auto
```

## Dataset format (JSONL)

One JSON object per line. `prompt` and `response` are required;
`expected` and `constraints` are optional.

```json
{"id": "json-1", "prompt": "Return the user as JSON. Name is Asha, age 24.", "response": "{\"name\": \"Asha\", \"age\": 24}", "expected": "{\"name\": \"Asha\", \"age\": 24}", "constraints": {"format": "json", "json_keys": ["name", "age"]}}
{"id": "summary-1", "prompt": "Summarise photosynthesis in maximum 15 words.", "response": "Plants convert sunlight, water and carbon dioxide into oxygen and glucose energy.", "expected": "Plants use sunlight water and carbon dioxide to make glucose and oxygen", "constraints": {"max_words": 15}}
```

Supported constraints: `max_words`, `min_words`, `max_sentences`,
`min_sentences` (sentences are counted by ending punctuation, so a decimal
like `3.14` does not split a sentence), `must_include` (list),
`must_not_include` (list), `format` (`"json"` | `"bullets"` | `"yes_no"`),
`json_keys` (list of keys a JSON-object response must contain — a response
that is valid JSON but missing a required key still fails this check).

## Example output

```text
$ python -m eval_tool.cli data/sample.jsonl --print
Evaluated 10 responses
  mean accuracy:              0.615
  mean instruction-following: 0.883
  hallucination risk:         {'low': 8, 'medium': 1, 'high': 1}
  flagged for review:         ['hallucination-1', 'refusal-1']
Reports written: reports/report.json , reports/report.md , reports/report.csv

# LLM Evaluation Report

- **Total responses:** 10
- **Mean accuracy (token F1):** 0.615
- **Exact matches:** 4/10
- **Mean instruction-following:** 0.883
- **Perfect instruction scores:** 8/10
- **Hallucination risk:** low=8, medium=1, high=1
- **Flagged for human review:** hallucination-1, refusal-1

| ID | Accuracy | Instructions | Hallucination risk | Flags |
|---|---|---|---|---|
| capitals-1 | 1.0 | 2/2 | low | — |
| capitals-2 | 0.0 | 1/2 | low | — |
| hallucination-1 | 0.071 | 1/1 | high | numbers not in prompt/expected: 2023, 330, ...; absolute claim: 'guaranteed'; URL not present in prompt/expected |
| ... | | | | |
```

Three files are written: `report.json` (full per-row detail, for scripts and
dashboards), `report.md` (human-readable summary) and `report.csv` (one row
per response — id, accuracy, instruction score, hallucination risk and flags —
for spreadsheet review and filtering).

## How it works

```text
JSONL dataset ──► load + validate ──► per-row scorers ──► aggregate ──► report.json / .md / .csv
                                        ├─ accuracy (token F1)
                                        ├─ instruction checks
                                        ├─ hallucination flags
                                        └─ optional LLM-as-judge (Gemini/OpenAI)
```

| File | Purpose |
|---|---|
| `eval_tool/scorers.py` | Heuristic accuracy, instruction and hallucination scorers |
| `eval_tool/judge.py` | Optional LLM-as-judge via Gemini/OpenAI (stdlib `urllib` only) |
| `eval_tool/report.py` | Dataset loading, aggregation, JSON/Markdown/CSV reports |
| `eval_tool/cli.py` | Command-line interface |
| `data/sample.jsonl` | 10-row demo dataset (good, wrong, format-breaking and hallucinating responses) |
| `tests/test_scorers.py` | Unit tests |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Design notes & limitations

- **Heuristics are triage, not ground truth.** Token F1 rewards word overlap,
  not meaning; hallucination flags catch *unsupported-looking* claims, not
  proven falsehoods. That is deliberate: the tool's job is to surface the
  rows a human should review first, mirroring real annotation workflows.
- **No dependencies, no keys in code.** API keys are read from environment
  variables only. Judge failures (network, quota, bad JSON) are recorded
  per-row instead of crashing the run.
- Natural next steps: semantic similarity via embeddings and per-category
  breakdowns.

## License

MIT
