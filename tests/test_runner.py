from pathlib import Path

from ocr_eval.backends import MockBackend
from ocr_eval.hardware import HardwareReport
from ocr_eval.runner import run_evaluation


def report() -> HardwareReport:
    return HardwareReport("test", "test", "test", "3", 2, 16, "test", False, False, False, None, "cpu", False, "test")


def test_mock_evaluation_writes_expected_artifacts(tmp_path: Path):
    pages = [tmp_path / "one.png", tmp_path / "two.png"]
    for page in pages:
        page.write_bytes(b"not an image; mock does not inspect it")
    output = tmp_path / "results"
    results = run_evaluation(tmp_path / "doc.pdf", output, "test-model", MockBackend(), report(), pages)
    assert [item.status for item in results] == ["ok", "ok"]
    assert (output / "manifest.json").exists()
    assert (output / "hardware.json").exists()
    assert (output / "pages.jsonl").read_text().count("\n") == 2
    assert (output / "page-001.md").exists()
    assert (output / "summary.md").exists()
