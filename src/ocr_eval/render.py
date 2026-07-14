from __future__ import annotations

from pathlib import Path
import re
import subprocess


def render_pdf(input_path: Path, work_dir: Path) -> list[Path]:
    from olmocr.data.renderpdf import render_pdf_to_base64png
    import base64

    work_dir.mkdir(parents=True, exist_ok=True)
    pages: list[Path] = []
    import pypdf

    reader = pypdf.PdfReader(str(input_path))
    for number in range(1, len(reader.pages) + 1):
        encoded = render_pdf_to_base64png(str(input_path), number, target_longest_image_dim=1288)
        path = work_dir / f"page-{number:03d}.png"
        path.write_bytes(base64.b64decode(encoded))
        pages.append(path)
    return pages


def mock_pdf_pages(input_path: Path, work_dir: Path) -> list[Path]:
    """Return page placeholders without importing OCR/rendering dependencies."""
    try:
        import pypdf

        count = len(pypdf.PdfReader(str(input_path)).pages)
    except ImportError:
        completed = subprocess.run(["pdfinfo", str(input_path)], capture_output=True, text=True, check=True)
        match = re.search(r"^Pages:\s+(\d+)", completed.stdout, re.MULTILINE)
        if not match:
            raise RuntimeError("Could not determine PDF page count; install pypdf or pdfinfo")
        count = int(match.group(1))
    return [work_dir / f"page-{number:03d}.png" for number in range(1, count + 1)]
