from __future__ import annotations

import argparse

from .api import DEFAULT_MODEL, DEFAULT_THRESHOLD, evaluate, export_web_json, load_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate NumFinE data with NASH and export web-demo JSON.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    example = subparsers.add_parser("example", help="Score one local NumFinE example and export upload-ready JSON.")
    _add_common_args(example)
    example.add_argument("--limit", type=int, default=1)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a local NumFinE dataset and export upload-ready JSON.")
    _add_common_args(evaluate_parser)
    evaluate_parser.add_argument("--limit", type=int, default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_name = _dataset_name(args.dataset or args.task)
    dataset = load_dataset(dataset_name, split=args.split, data_dir=args.data_dir)
    result = evaluate(
        dataset,
        protocol=args.task,
        model=args.model,
        threshold=args.threshold,
        limit=args.limit,
        backend=args.backend,
        device=args.device,
    )
    export_web_json(result, args.out)
    print(args.out)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=["triplet", "crosspair", "listwise"], default="triplet")
    parser.add_argument("--dataset", default=None, help="Dataset name, e.g. numfine_triplet. Defaults to --task.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", required=True)


def _dataset_name(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {"triplet", "crosspair", "listwise"}:
        return f"numfine_{normalized}"
    return normalized


if __name__ == "__main__":
    main()
