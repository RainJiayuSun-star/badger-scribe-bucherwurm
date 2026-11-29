"""finetune.screen_base: markup stripping, and the screen run with the model faked."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HAS_STACK = all(importlib.util.find_spec(name) for name in ("torch", "numpy", "yaml", "PIL", "transformers", "huggingface_hub"))
MODEL = "lightonai/LightOnOCR-3-4B"


@unittest.skipUnless(HAS_STACK, "needs the fine-tuning dependencies")
class StripMarkupTests(unittest.TestCase):
    def strip(self, text):
        from finetune.screen_base import strip_markup

        return " ".join(strip_markup(text).split())    # the metric collapses whitespace the same way

    def test_olmocr_front_matter_and_html_table(self):
        text = ("---\nprimary_language: en\nis_rotation_valid: True\nrotation_correction: 0\nis_table: True\nis_diagram: False\n---\n"
                "<table><tr><th>Jan 3</th><td>To Cash &amp; Sundries</td><td>$4.50</td></tr></table>")
        self.assertEqual(self.strip(text), "Jan 3 To Cash & Sundries $4.50")

    def test_markdown(self):
        text = "# Day Book\n\n| Date | Item |\n|---|:--:|\n| 1801 | **Rum** |\n\n![a stain](page_1_2_3_4.png)\n---\n[see](http://x)"
        self.assertEqual(self.strip(text), "Day Book Date Item 1801 Rum see")

    def test_yale_tags_and_expansions(self):
        text = "[[3 columned table]]\nI [[strikethrough]]hate[[/strikethrough]] y[ou]r [[Smyth?]] [[?]] [[ditto for ??]]\n[[left margin]]paid[[/margin]] [[seal]]"
        self.assertEqual(self.strip(text), "I hate yr Smyth paid")

    def test_plain_transcription_is_untouched(self):
        text = "Recd of J. Dominy # 3/6 & 2d - for $1.25\n- 1 Bushel Corn __ 3_d"
        self.assertEqual(self.strip(text), " ".join(text.split()))


@unittest.skipUnless(HAS_STACK, "needs the fine-tuning dependencies")
class ScreenRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = root = Path(self.tmp.name)
        data = root / "data"
        (data / "images").mkdir(parents=True)
        (data / "metric.py").write_text("")
        self.pages = [("dominy_001_p001", "dominy_001"), ("dominy_001_p002", "dominy_001"), ("dominy_002_p001", "dominy_002")]
        with (data / "train.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, ["page_id", "doc_id", "text", "category", "label_source"])
            writer.writeheader()
            for page_id, doc_id in self.pages:
                writer.writerow({"page_id": page_id, "doc_id": doc_id, "text": f"text of {page_id}", "category": "dominy_accounts", "label_source": "silver_claude"})
                (data / "images" / f"{page_id}.jpg").touch()
        self.folds = []
        for doc in ("dominy_001", "dominy_002"):
            fold = root / f"fold_{doc}.json"
            fold.write_text(json.dumps({"name": f"fold_{doc}", "eval_ids": [p for p, d in self.pages if d == doc], "train_ids": [p for p, d in self.pages if d != doc]}))
            self.folds.append(fold)
        self.snapshot = root / "hub" / "snapshots" / "abc123"
        self.snapshot.mkdir(parents=True)
        (self.snapshot / "generation_config.json").write_text('{"repetition_penalty": 1.1}')
        (self.snapshot / "chat_template.jinja").write_text("{% if enable_thinking %}{% endif %}")
        self.env = {"BADGER_SCRIBE_DATA": str(data)}
        self.run_dir = root / "runs" / "finetune" / "screen"
        self.loads = 0
        self.download = mock.MagicMock(return_value=str(self.snapshot))
        self.decoded = []
        self.crash_on_decode = None
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            self.addCleanup(signal.signal, number, signal.getsignal(number))

    def _load(self, snapshot, device):
        self.loads += 1
        self.assertEqual((snapshot, device), (self.snapshot, "cpu"))
        return SimpleNamespace(), SimpleNamespace()

    def _decode(self, model, processor, image_file, prompt, preset, device, max_new_tokens):
        if len(self.decoded) == self.crash_on_decode:
            raise RuntimeError("CUDA out of memory")
        page_id = Path(image_file).stem
        self.decoded.append(page_id)
        self.assertEqual((prompt, preset["longest_edge"], max_new_tokens), ("", 2048, 4096))
        return f"# **text** of {page_id}", {"loop_cut": int(page_id.endswith("2")), "image_size": [8, 8], "input_tokens": 10}

    def _screen(self, *extra):
        argv = ["screen_base", "--model", MODEL, "--run-id", "screen", "--revision", "abc123", *[arg for fold in self.folds for arg in ("--fold", str(fold))], *extra]
        metric = SimpleNamespace(page_cer=lambda pred, ref: 0.0 if " ".join(pred.split()) == ref else 0.5, page_wer=lambda pred, ref: 0.0)
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, self.env), \
                mock.patch("torch.cuda.is_available", return_value=False), \
                mock.patch("finetune.screen_base.ROOT", self.root), \
                mock.patch("huggingface_hub.snapshot_download", self.download), \
                mock.patch("finetune.screen_base.load_model", self._load), \
                mock.patch("finetune.screen_base.decode_page", self._decode), \
                mock.patch("finetune.screen_base.load_metric", return_value=metric):
            from finetune.screen_base import main

            return main()

    def test_a_killed_run_resumes_then_scores_stripped_text_like_the_churro_screen(self):
        self.crash_on_decode = 1
        with self.assertRaises(RuntimeError):
            self._screen()
        self.crash_on_decode = None
        self.assertEqual(self._screen(), 0)
        self.assertEqual(self.decoded, ["dominy_001_p001", "dominy_001_p002", "dominy_002_p001"])
        self.assertEqual(self.loads, 2)
        out = self.run_dir / "zero_shot"
        with (out / "fold_dominy_001-preds-scores.csv").open(newline="") as handle:
            scores = list(csv.DictReader(handle))
        self.assertEqual(list(scores[0]), ["page_id", "doc_id", "category", "label_source", "cer", "length_ratio", "loop_cut", "retry_used"])
        self.assertEqual([(row["cer"], row["loop_cut"]) for row in scores], [("0.0", "0"), ("0.0", "1")])
        with (out / "fold_dominy_001-preds.csv").open(newline="") as handle:
            self.assertEqual([" ".join(row["text"].split()) for row in csv.DictReader(handle)], ["text of dominy_001_p001", "text of dominy_001_p002"])
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual((summary["pages"], summary["loop_cuts"], summary["cer_by_category"]), (3, 1, {"dominy_accounts": 0.0}))
        self.assertEqual(json.loads((out / "summary.json").read_text())["fold_dominy_002"]["pages"], 1)
        config = json.loads((self.run_dir / "config.json").read_text())
        self.assertEqual((config["repetition_penalty"], config["chat_template_takes_enable_thinking"], config["revision"]), (1.1, True, "abc123"))
        self.assertEqual(self.download.call_args.kwargs, {"revision": "abc123", "cache_dir": None, "local_files_only": True})
        # A finished run only rescores, without loading the model again.
        self.assertEqual(self._screen(), 0)
        self.assertEqual(self.loads, 2)

    def test_continuing_with_other_settings_or_unknown_pages_is_refused(self):
        self._screen("--page", "dominy_001_p001")
        with self.assertRaisesRegex(SystemExit, "different settings"):
            self._screen("--page", "dominy_001_p001", "--max-new-tokens", "64")
        with self.assertRaisesRegex(SystemExit, "not found"):
            self._screen("--page", "kade_001_p001")
        self.assertEqual(self.decoded, ["dominy_001_p001"])


if __name__ == "__main__":
    unittest.main()
