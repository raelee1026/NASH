from __future__ import annotations

import argparse
import csv
import json
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

from nash import score_pair, score_pairs


DEFAULT_MODELS = [
    "bert-base-uncased",
    "ProsusAI/finbert",
    "sentence-transformers/all-MiniLM-L6-v2",
]
PUBLIC_DEMO_URL = "https://nash-eval.github.io/demo"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score sentence pairs with NASH.")
    parser.add_argument("--input-file", help="CSV or JSON dataset file.")
    parser.add_argument(
        "--task",
        default="pair",
        choices=["pair", "triplet", "crosspair", "listwise"],
        help="Input dataset format.",
    )
    parser.add_argument("--sentence-a", "--s1", dest="sentence_a", help="First sentence.")
    parser.add_argument("--sentence-b", "--s2", dest="sentence_b", help="Second sentence.")
    parser.add_argument("--metric", default="nash", choices=["baseline", "nash"], help="Score column to treat as primary.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="One or more model names.")
    parser.add_argument("--threshold", default=None, type=float, help="Numeric alignment threshold.")
    parser.add_argument("--device", default=None, help="Model device, such as cpu or cuda.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--open-demo", action="store_true", help="Open Batch Upload with completed batch results from --input-file.")
    parser.add_argument("--demo-url", default="http://localhost:5173", help="Base URL for the local Vite demo.")
    return parser


def open_public_demo() -> None:
    webbrowser.open(PUBLIC_DEMO_URL)
    print(PUBLIC_DEMO_URL)


def main() -> None:
    args = build_parser().parse_args()

    if args.open_demo:
        open_demo(args)
        return

    if args.input_file:
        pairs = load_pairs(args.input_file, args.task)
        rows = score_pairs(
            pairs,
            metric=args.metric,
            models=args.models,
            threshold=args.threshold,
            device=args.device,
        )
        print(json.dumps(rows, indent=2, ensure_ascii=False) if args.json else _format_rows(rows))
        return

    if not args.sentence_a or not args.sentence_b:
        raise SystemExit("Provide --input-file or both --sentence-a and --sentence-b.")

    rows = [
        score_pair(
            args.sentence_a,
            args.sentence_b,
            metric=args.metric,
            model=model,
            threshold=args.threshold,
            device=args.device,
        )
        for model in args.models
    ]
    print(json.dumps(rows, indent=2, ensure_ascii=False) if args.json else _format_rows(rows))


def open_demo(args: argparse.Namespace) -> None:
    if args.input_file:
        pairs = load_pairs(args.input_file, args.task)
        rows = score_pairs(
            pairs,
            metric=args.metric,
            models=args.models,
            threshold=args.threshold,
            device=args.device,
        )
        payload_path = write_demo_payload(
            {
                "kind": "nash_cli_results",
                "task": args.task,
                "input_file": args.input_file,
                "metric": args.metric,
                "models": args.models,
                "pairs": pairs,
                "rows": rows,
            }
        )
        query = urlencode({"tab": "batch", "payload": f"/{payload_path.name}"})
    else:
        raise SystemExit("--open-demo is only supported with --input-file. It opens Batch Upload with completed batch results.")

    url = f"{args.demo_url}?{query}"
    webbrowser.open(url)
    print(url)


def write_demo_payload(payload: object) -> Path:
    root = Path(__file__).resolve().parents[3]
    public_dir = root / "app" / "public"
    public_dir.mkdir(parents=True, exist_ok=True)
    payload_path = public_dir / "nash_cli_payload.json"
    with payload_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    return payload_path


def load_pairs(path: str, task: str = "pair") -> list[dict[str, str]]:
    input_path = Path(path)
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8", newline="") as file:
            return [
                pair
                for index, row in enumerate(csv.DictReader(file))
                if (pair := normalize_pair(row, index))
            ]

    with input_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    records = payload if isinstance(payload, list) else payload.get("records") or payload.get("data") or payload.get("pairs") or []
    if task == "triplet":
        return expand_triplet_records(records)
    if task == "crosspair":
        return expand_crosspair_records(records)
    if task == "listwise":
        return expand_listwise_records(records)
    return [
        pair
        for index, record in enumerate(records)
        if isinstance(record, dict) and (pair := normalize_pair(record, index))
    ]


def normalize_pair(record: dict[str, object], index: int) -> dict[str, str]:
    sentence_a = _first_text(record, ["sentence1", "sentence_a", "sentenceA", "s1", "text1", "premise"])
    sentence_b = _first_text(record, ["sentence2", "sentence_b", "sentenceB", "s2", "text2", "hypothesis"])
    if not sentence_a or not sentence_b:
        return {}
    return {
        "id": str(record.get("id", f"pair_{index + 1}")),
        "title": str(record.get("title", record.get("label", f"Pair {index + 1}"))),
        "sentence1": sentence_a,
        "sentence2": sentence_b,
    }


def expand_triplet_records(records: object) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if not isinstance(records, list):
        return pairs
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        anchor = _sentence_text(record.get("sentence_a"))
        s1 = _sentence_text(record.get("sentence_b"))
        s2 = _sentence_text(record.get("sentence_c"))
        base_id = str(record.get("id", f"triplet_{index + 1}"))
        category = str(record.get("category", "Triplet"))
        if anchor and s1:
            pairs.append(
                {
                    "id": f"{base_id}_s1",
                    "title": f"{category} triplet {base_id}: anchor-s1",
                    "sentence1": anchor,
                    "sentence2": s1,
                    "task": "triplet",
                    "role": "s1",
                }
            )
        if anchor and s2:
            pairs.append(
                {
                    "id": f"{base_id}_s2",
                    "title": f"{category} triplet {base_id}: anchor-s2",
                    "sentence1": anchor,
                    "sentence2": s2,
                    "task": "triplet",
                    "role": "s2",
                }
            )
    return pairs


def expand_crosspair_records(records: object) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if not isinstance(records, list):
        return pairs
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        base_id = str(record.get("pair_id", record.get("id", f"crosspair_{index + 1}")))
        category = str(record.get("category", "Crosspair"))
        sentence_a = _sentence_text(record.get("sentence_a"))
        sentence_b = _sentence_text(record.get("sentence_b"))
        sentence_c = _sentence_text(record.get("sentence_c"))
        sentence_d = _sentence_text(record.get("sentence_d"))
        if sentence_a and sentence_b:
            pairs.append(
                {
                    "id": f"{base_id}_ab",
                    "title": f"{category} crosspair {base_id}: pair A",
                    "sentence1": sentence_a,
                    "sentence2": sentence_b,
                    "task": "crosspair",
                    "role": "pair_a",
                }
            )
        if sentence_c and sentence_d:
            pairs.append(
                {
                    "id": f"{base_id}_cd",
                    "title": f"{category} crosspair {base_id}: pair B",
                    "sentence1": sentence_c,
                    "sentence2": sentence_d,
                    "task": "crosspair",
                    "role": "pair_b",
                }
            )
    return pairs


def expand_listwise_records(records: object) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if not isinstance(records, list):
        return pairs
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        anchor = _sentence_text(record.get("sentence_a"))
        candidates = record.get("candidates")
        if not anchor or not isinstance(candidates, list):
            continue
        base_id = str(record.get("id", f"listwise_{index + 1}"))
        category = str(record.get("category", "Listwise"))
        for candidate_index, candidate in enumerate(candidates):
            candidate_text = _sentence_text(candidate)
            if not candidate_text:
                continue
            pairs.append(
                {
                    "id": f"{base_id}_candidate_{candidate_index + 1}",
                    "title": f"{category} listwise {base_id}: candidate {candidate_index + 1}",
                    "sentence1": anchor,
                    "sentence2": candidate_text,
                    "task": "listwise",
                    "role": f"candidate_{candidate_index + 1}",
                }
            )
    return pairs


def _sentence_text(value: object) -> str:
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text.strip()
    if isinstance(value, str):
        return value.strip()
    return ""


def _first_text(record: dict[str, object], keys: list[str]) -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _format_rows(rows: list[dict[str, object]]) -> str:
    lines = []
    for row in rows:
        if not row:
            continue
        lines.append(
            " | ".join(
                [
                    str(row.get("model")),
                    f"baseline={float(row.get('baseline_score', 0.0)):.6f}",
                    f"NASH={float(row.get('nash_score', 0.0)):.6f}",
                    f"numeric={float(row.get('numeric_score', 0.0)):.6f}",
                ]
            )
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
