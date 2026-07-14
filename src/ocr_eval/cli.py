from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends import LocalOlmOCRBackend, MockBackend, OpenAICompatibleBackend
from .hardware import collect_hardware, write_hardware_report
from .render import mock_pdf_pages, render_pdf
from .runner import run_evaluation


def validate_model_dir(model: str) -> None:
    path = Path(model)
    if not path.is_dir():
        return
    required = [path / "config.json"]
    missing = [str(item) for item in required if not item.exists()]
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        missing.append(f"{path}/*.safetensors")
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            weight_map = json.loads(index.read_text()).get("weight_map", {})
            expected = sorted(set(weight_map.values()))
            missing.extend(str(path / filename) for filename in expected if not (path / filename).exists())
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Cannot read model shard index {index}: {exc}") from exc
    if missing:
        raise SystemExit(
            "Local model directory is incomplete; missing: " + ", ".join(missing)
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate OCR models on PDF/image inputs")
    parser.add_argument("--model", default="allenai/olmOCR-2-7B-1025-FP8")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=("local", "server", "mock"), default="local")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--force-local", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        raise SystemExit(f"Input does not exist: {args.input}")
    validate_model_dir(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    hardware = collect_hardware()
    write_hardware_report(args.output / "hardware.json", hardware)
    if args.runtime == "mock":
        backend = MockBackend()
    elif args.runtime == "server":
        backend = OpenAICompatibleBackend(args.model, args.base_url, args.api_key)
    else:
        backend = LocalOlmOCRBackend(args.model, force_local=args.force_local)
    render_dir = args.output / ".rendered"
    if args.input.suffix.lower() == ".pdf":
        pages = mock_pdf_pages(args.input, render_dir) if args.runtime == "mock" else render_pdf(args.input, render_dir)
    else:
        pages = [args.input]
    results = run_evaluation(args.input, args.output, args.model, backend, hardware, pages)
    return 0 if all(item.status == "ok" for item in results) else 2
