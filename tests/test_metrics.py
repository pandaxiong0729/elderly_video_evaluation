import math
import unittest

from metrics import BLEU1, BLEUN, CER


class MetricTests(unittest.TestCase):
    def test_equivalent_text_uses_the_same_tokens_after_cleanup(self):
        pairs = [
            ("2026。", "二零二六。"),
            ("12:30", "一二:三零"),
            ("90%", "九零%"),
            ("翻译结果：hello world", "hello world"),
            ("at 12:30 pm", "at 一二:三零 pm"),
        ]
        for predicted, reference in pairs:
            with self.subTest(predicted=predicted):
                self.assertEqual(CER().compute(predicted, reference), 0.0)
                self.assertEqual(BLEU1().compute(predicted, reference), 1.0)
                self.assertEqual(BLEUN(2).compute(predicted, reference), 1.0)

    def test_english_word_boundaries_survive_cleanup(self):
        self.assertEqual(BLEU1().compute("nice dog", "nice cat"), 0.5)
        self.assertEqual(BLEU1().compute("at 2 pm", "at 3 pm"), 2 / 3)
        for n in range(1, 5):
            with self.subTest(n=n):
                score = BLEUN(n).compute("ONE\ttwo\nthree   four", "one two three four")
                self.assertEqual(score, 1.0)

    def test_explicit_tokenization_modes(self):
        self.assertEqual(BLEU1("char").compute("AB", "AC"), 0.5)
        self.assertEqual(BLEU1("word").compute("中国 足球", "中国 篮球"), 0.5)
        with self.assertRaises(ValueError):
            BLEU1("unknown")

    def test_chinese_normalization_and_ngram_clipping(self):
        self.assertEqual(BLEUN(4).compute("20 26", "二 零 二 六"), 1.0)
        self.assertEqual(BLEU1().compute("哈哈哈", "哈哈啊"), 2 / 3)
        self.assertEqual(BLEUN(2).compute("哈哈哈", "哈哈啊"), 0.5)
        self.assertEqual(BLEUN(4).compute("你好", "你好"), 0.0)
        self.assertAlmostEqual(BLEU1().compute("好", "好啊"), math.exp(-1))

    def test_cer_preserves_existing_normalization_and_counts_insertions(self):
        self.assertEqual(CER().compute("1\n 2\t3", "一二三"), 0.0)
        self.assertEqual(CER().compute("你好啊", "你"), 2.0)
        self.assertEqual(CER().compute("", ""), 0.0)
        self.assertEqual(CER().compute("", "文字"), 1.0)

    def test_unequal_batch_sizes_are_not_silently_truncated(self):
        for predictions, references in [(["甲"], []), ([], ["甲"])]:
            with self.subTest(predictions=predictions):
                with self.assertRaises(ValueError):
                    BLEU1().compute_batch(predictions, references)
        self.assertEqual(CER().compute_batch([], []), [])
