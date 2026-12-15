import csv
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from data_loader import JsonDataLoader
from metrics import BLEU1, CER
from simple_evaluator import SimpleEvaluator


class ReEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))

    def evaluate(self, evaluator):
        source = self.root / "samples.json"
        source.write_text(
            '[{"video_path":"a.mp4","reference_text":"天气晴朗"},'
            '{"video_path":"b.mp4","reference_text":"天气阴沉"}]',
            encoding="utf-8",
        )
        return evaluator.evaluate(JsonDataLoader(source), save_dir=self.root)

    def test_reusing_evaluator_does_not_mix_runs_or_mutate_old_reports(self):
        model = Mock(model_name="dummy")
        model.infer.side_effect = [
            SimpleNamespace(predicted_text=text)
            for text in ("天气晴朗", "天气阴沉", "", "")
        ]
        evaluator = SimpleEvaluator(model, [BLEU1()])
        first = self.evaluate(evaluator)
        second = self.evaluate(evaluator)
        self.assertEqual(len(first.detailed_results), 2)
        self.assertEqual(len(second.detailed_results), 2)
        self.assertEqual(first.metrics_summary["BLEU-1"], 1.0)
        self.assertEqual(second.metrics_summary["BLEU-1"], 0.0)

    def test_native_csv_round_trip_includes_failed_prediction(self):
        from re_evaluate import re_evaluate_with_profile

        model = Mock(model_name="dummy")
        model.infer.side_effect = [
            SimpleNamespace(predicted_text="天气晴朗"),
            RuntimeError("failed"),
        ]
        report = self.evaluate(SimpleEvaluator(model, [BLEU1(), CER()]))
        source = next(self.root.glob("dummy_*.csv"))
        result = re_evaluate_with_profile(source, "comprehensive", self.root)
        self.assertEqual(result["num_samples"], 2)
        self.assertEqual(list(result["metrics"]), ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CER"])
        for name, average in report.metrics_summary.items():
            self.assertEqual(result["metrics"][name]["average"], average)
            self.assertEqual(average, 0.5)
        self.assertEqual(result["metrics"]["BLEU-4"]["scores"], [1.0, 0.0])
        self.assertEqual(result["metrics"]["CER"]["scores"], [0.0, 1.0])

    def test_invalid_model_output_does_not_shift_the_next_prediction(self):
        model = Mock(model_name="dummy")
        model.infer.side_effect = [SimpleNamespace(predicted_text=None),
                                   SimpleNamespace(predicted_text="天气阴沉")]
        report = self.evaluate(SimpleEvaluator(model, [CER()]))
        self.assertEqual([row.predicted_text for row in report.detailed_results], ["", "天气阴沉"])
        self.assertEqual(report.metrics_summary["CER"], 0.5)

    def test_english_headers_and_verbatim_csv_text(self):
        from re_evaluate import re_evaluate_with_profile

        source = self.root / "in.csv"
        source.write_text("id,Reference_Text,Predicted_Text,pred_score\n"
                          "001,001,001,0.6\n002,NA,,0.3\n003,0,0,1\n", encoding="utf-8")
        result = re_evaluate_with_profile(source, "bleu_cer", self.root)
        self.assertEqual(result["metrics"]["CER"]["scores"], [0.0, 1.0, 0.0])
        with (self.root / "re_evaluated_bleu_cer.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["id"] for r in rows], ["001", "002", "003"])
        self.assertEqual([r["Reference_Text"] for r in rows], ["001", "NA", "0"])
        self.assertEqual(rows[1]["Predicted_Text"], "")

    def run_cli(self, *args):
        script = Path(__file__).resolve().parents[1] / "re_evaluate.py"
        return subprocess.run(
            [sys.executable, str(script), *args], cwd=self.root, capture_output=True,
            encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )

    def test_cli_default_paths(self):
        results = self.root / "results"
        results.mkdir()
        (results / "results.csv").write_text("pred,ref\n好,好\n", encoding="utf-8")
        run = self.run_cli()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue((results / "re_evaluated_bleu1_only.csv").is_file())

    def test_cli_fails_for_missing_reference_column(self):
        (self.root / "in.csv").write_text("video,预测文本\n1,你好\n", encoding="utf-8")
        run = self.run_cli("--csv", "in.csv")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("参考文本", run.stdout + run.stderr)
        self.assertFalse((self.root / "results").exists())
