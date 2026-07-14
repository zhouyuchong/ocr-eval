from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .hardware import HardwareReport, write_hardware_report


class OCRBackend(Protocol):
    def transcribe(self, image_path: Path, page_number: int) -> str: ...


@dataclass
class PageResult:
    page: int
    status: str
    output_file: str
    elapsed_seconds: float
    text_chars: int
    rss_bytes: int | None = None
    error: str | None = None


def run_evaluation(
    input_path: Path,
    output_dir: Path,
    model: str,
    backend: OCRBackend,
    hardware: HardwareReport,
    pages: list[Path],
) -> list[PageResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_hardware_report(output_dir / "hardware.json", hardware)
    manifest = {
        "model": model, "input": str(input_path), "platform": platform.platform(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "page_count": len(pages), "render_longest_dimension": 1288,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    results: list[PageResult] = []
    started = time.perf_counter()
    with (output_dir / "pages.jsonl").open("w") as journal:
        for page_number, image_path in enumerate(pages, start=1):
            page_started = time.perf_counter()
            output_file = f"page-{page_number:03d}.md"
            try:
                text = backend.transcribe(image_path, page_number)
                (output_dir / output_file).write_text(text)
                result = PageResult(page_number, "ok", output_file, time.perf_counter() - page_started, len(text), _rss_bytes())
            except Exception as exc:
                result = PageResult(page_number, "error", output_file, time.perf_counter() - page_started, 0, _rss_bytes(), str(exc))
            results.append(result)
            journal.write(json.dumps(result.__dict__, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - started
    ok = sum(item.status == "ok" for item in results)
    summary = [
        f"# OCR evaluation: {model}", "", f"- Input: `{input_path}`",
        f"- Pages: {len(results)} ({ok} succeeded, {len(results) - ok} failed)",
        f"- Total time: {elapsed:.3f}s",
        f"- Throughput: {len(results) / elapsed:.3f} pages/s" if elapsed else "- Throughput: n/a",
        "", "No CER/WER score was computed because no ground truth was supplied.", "",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary))
    return results


def _rss_bytes() -> int | None:
    try:
        import os
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None
