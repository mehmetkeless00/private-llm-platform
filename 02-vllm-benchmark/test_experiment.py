"""Offline tests. No GPU, model or network."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import experiment as exp


class ExperimentTests(unittest.TestCase):
    def test_invalid_numeric_metrics_are_rejected(self):
        base = exp.read(Path(__file__).parent / "results", allow_legacy=True)
        key = next(iter(base))
        for field, value in (
            ("gsm8k_accuracy", True),
            ("errors", False),
            ("gsm8k_errors", 0.5),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                exp.compare(base, {**base, key: {**base[key], field: value}})

    def test_history_and_regressions(self):
        base = exp.read(Path(__file__).parent / "results", allow_legacy=True)
        self.assertEqual(len(base), 12)
        self.assertFalse(exp.compare(base, base))
        key = next(iter(base))
        for change in (
            dict(output_tok_s=1),
            dict(ttft_p95_ms=90000),
            dict(errors=1),
            dict(gsm8k_accuracy=0),
            dict(gsm8k_errors=1),
        ):
            with self.subTest(change=change):
                self.assertTrue(
                    exp.compare(base, {**base, key: {**base[key], **change}})
                )
        for change in (
            dict(requests=1),
            dict(output_tok_s=float("nan")),
            dict(model="other"),
        ):
            with self.assertRaises(ValueError):
                exp.compare(base, {**base, key: {**base[key], **change}})
        with self.assertRaises(ValueError):
            exp.compare(base, {})
        with self.assertRaises(ValueError):
            exp.read(Path(__file__).parent / "results")

    def test_run_digest_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "awq"
            d.mkdir()
            (d / "env.txt").write_text("model: test\nvllm: 1\nserver_flags: --seed 0\n")
            exp.begin(d, "a" * 40, "b" * 40, "--concurrency 1", "--limit 2")
            with self.assertRaises(FileExistsError):
                exp.begin(d, "a" * 40, "b" * 40, "--concurrency 1", "--limit 2")
            with self.assertRaises(ValueError):
                exp.finish(d)
            bench = dict(
                model="test",
                label="awq",
                concurrency=1,
                requests=2,
                input_len=12,
                output_len=32,
                errors=0,
                ttft_p95_ms=33,
                output_tok_s=55,
            )
            raw = d / "bench_c1.json"
            raw.write_text(json.dumps(dict(summary=bench)))
            (d / "gsm8k.json").write_text(
                json.dumps(
                    dict(
                        summary=dict(
                            model="test", label="awq", n=2, accuracy=0.5, errors=0
                        )
                    )
                )
            )
            exp.finish(d)
            self.assertEqual(len(exp.read(root)), 1)
            raw.write_text("{}")
            with self.assertRaises(ValueError):
                exp.read(root)


class DriverTests(unittest.TestCase):
    def test_unknown_variant_is_rejected_before_backend(self):

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Seed a synthetic old run. An empty selection must never collect it.
            d = out / "old"
            d.mkdir()
            (d / "bench_c1.json").write_text('{"summary":{"label":"old"}}')
            res = subprocess.run(
                ["bash", "run_all.sh", "absent"],
                cwd=Path(__file__).parent,
                env={
                    **os.environ,
                    "OUT": tmp,
                    "PYTHON": sys.executable,
                    "DRY_RUN": "1",
                },
                capture_output=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(b"unknown variant", res.stderr)
            self.assertFalse((out / "summary.csv").exists())

    def test_existing_output_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "existing"
            sentinel.write_text("preserved")
            res = subprocess.run(
                ["bash", "run_all.sh", "dry-a"],
                env={**os.environ, "OUT": tmp, "PYTHON": "false", "DRY_RUN": "1"},
                capture_output=True,
                cwd=Path(__file__).parent,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(list(Path(tmp).iterdir()), [sentinel])

    def test_missing_revision_before_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                ["bash", "run_all.sh", "awq"],
                env={
                    "PATH": os.environ["PATH"],
                    "OUT": tmp + "/trial",
                    "PYTHON": "false",
                    "STRICT_REPRO": "1",
                },
                capture_output=True,
                cwd=Path(__file__).parent,
            )
            self.assertIn(b"missing model revision", res.stderr)
