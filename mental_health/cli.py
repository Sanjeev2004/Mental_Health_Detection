"""Command line classifier.

Examples, from the repository root::

    python -m mental_health.cli --text "I have been sleeping badly all week"
    python -m mental_health.cli --file notes.txt --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mental_health.inference import ModelNotAvailableError, predict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mental_health.cli",
        description=(
            "Classify text with the 3-class DistilBERT mental health model. "
            "This is an educational demo, not a diagnosis."
        ),
    )
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Text to classify. Repeat the flag for more than one string.",
    )
    parser.add_argument(
        "--file",
        help="UTF-8 text file with one example per line.",
    )
    parser.add_argument(
        "--model",
        help="Local weight directory or a Hugging Face model id.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of a short text summary.",
    )
    return parser


def collect_texts(args: argparse.Namespace) -> list[str]:
    texts: list[str] = []
    if args.text:
        texts.extend(args.text)
    if args.file:
        file_path = Path(args.file)
        if not file_path.is_file():
            raise FileNotFoundError(f"No text file at {file_path}")
        lines = file_path.read_text(encoding="utf-8").splitlines()
        texts.extend(line for line in lines if line.strip())
    if texts:
        return texts
    stdin = sys.stdin
    isatty = getattr(stdin, "isatty", None)
    if stdin is not None and isatty is not None and not isatty():
        piped = [line for line in stdin.read().splitlines() if line.strip()]
        if piped:
            return piped
    return []


def format_text(result: dict) -> str:
    lines = [f"{result['label']}  ({result['confidence'] * 100:.2f}%)"]
    for name, probability in result["probabilities"].items():
        lines.append(f"  {name}: {probability * 100:.2f}%")
    lines.append(f"  model: {result.get('model', '')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        texts = collect_texts(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not texts:
        parser.print_help()
        print("\nPass --text, --file, or pipe lines on stdin.", file=sys.stderr)
        return 2

    results = []
    for text in texts:
        try:
            results.append(predict(text, model_source=args.model))
        except (ValueError, ModelNotAvailableError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except Exception as exc:  # network and checkpoint errors
            print(f"Inference failed: {exc}", file=sys.stderr)
            return 1

    payload = results[0] if len(results) == 1 else results
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        rendered = [format_text(item) for item in results]
        print("\n\n".join(rendered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
