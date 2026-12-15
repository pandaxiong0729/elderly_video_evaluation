import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from data_loader import FolderDataLoader


class FolderLoaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def load(self):
        with redirect_stdout(io.StringIO()):
            return FolderDataLoader(self.root, self.root)

    def test_scan_once_with_case_insensitive_extensions_and_skip_directories(self):
        for name in ["a.mp4", "b.Mp4", "c.MKV"]:
            (self.root / name).touch()
            (self.root / name).with_suffix(".TxT").write_text(name, encoding="utf-8")
        (self.root / "d.mp4").mkdir()
        (self.root / "d.txt").touch()
        self.assertEqual(self.load().get_references(), ["a.mp4", "b.Mp4", "c.MKV"])

    def test_srt_keeps_numeric_speech_and_removes_bom_and_indices(self):
        (self.root / "a.mp4").touch()
        (self.root / "a.srt").write_text(
            "1\n00:00:00,010 --> 00:00:02,000\n今天是\n2026\n\n"
            "2\n00:00:02,000 --> 00:00:04,001\n12\n月\n",
            encoding="utf-8-sig",
        )
        self.assertEqual(self.load().get_references(), ["今天是 2026 12 月"])

    def test_txt_keeps_numeric_speech_without_bom(self):
        (self.root / "a.mp4").touch()
        (self.root / "a.txt").write_text("0012\n", encoding="utf-8-sig")
        self.assertEqual(self.load().get_references(), ["0012"])
