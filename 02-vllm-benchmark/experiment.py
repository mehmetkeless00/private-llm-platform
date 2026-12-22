"""Record a benchmark without secrets and compare matched workloads offline."""

import argparse
import hashlib
import json
import math
import platform
import re
import shlex
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from collect import read_env

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/gsm8k_test_200.jsonl"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def begin(directory, revision, tokenizer_revision, bench, quality):
    env = read_env(directory / "env.txt")
    pinned = all(
        re.fullmatch("[0-9a-f]{40}", s) for s in (revision, tokenizer_revision)
    )
    if not pinned and (revision or tokenizer_revision):
        raise ValueError("set both immutable model and tokenizer revisions")
    if pinned and "backend" in env:
        raise ValueError("Ollama dry runs cannot claim pinned Hugging Face weights")
    args = shlex.split(bench)
    levels = [int(n) for n in args[args.index("--concurrency") + 1].split(",")]
    gsm = shlex.split(quality)
    config = dict(
        model=env["model"],
        revision=revision or None,
        tokenizer="Qwen/Qwen2.5-7B-Instruct",
        tokenizer_revision=tokenizer_revision or None,
        seed=0,
        backend=env.get("vllm", env.get("backend")),
        server_flags=env["server_flags"],
        gpu=env.get("gpu"),
        levels=levels,
        bench=args,
        gsm8k=gsm,
        n=int(gsm[gsm.index("--limit") + 1]),
        dataset_sha256=sha(DATA),
    )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    meta = dict(
        format=1,
        started=datetime.now(UTC).isoformat(),
        git=commit,
        python=platform.python_version(),
        machine=platform.machine(),
        packages={p: package(p) for p in ("httpx", "tokenizers", "vllm", "torch")},
        scripts={
            p: sha(ROOT / p)
            for p in ("bench.py", "gsm8k_eval.py", "run_all.sh", "experiment.py")
        },
        config=config,
    )
    with (directory / "manifest.json").open("x") as file:
        json.dump(meta, file, indent=2)


def hashes(d):
    return {
        p.name: sha(p)
        for p in [
            d / "manifest.json",
            d / "gsm8k.json",
            *sorted(d.glob("bench_c*.json")),
        ]
    }


def finish(d):
    config = json.loads((d / "manifest.json").read_text())["config"]
    if (
        not (d / "gsm8k.json").exists()
        or sha(DATA) != config["dataset_sha256"]
        or {p.name for p in d.glob("bench_c*.json")}
        != {f"bench_c{c}.json" for c in config["levels"]}
    ):
        raise ValueError("missing results or changed dataset")
    with (d / "complete.json").open("x") as file:
        json.dump(hashes(d), file, indent=2)


def read(root, allow_legacy=False):
    result = {}
    for d in sorted(root.iterdir()):
        paths = list(d.glob("bench_c*.json"))
        if not paths and not (d / "manifest.json").exists():
            continue
        config = None
        if (d / "manifest.json").exists():
            if not (d / "complete.json").exists() or hashes(d) != json.loads(
                (d / "complete.json").read_text()
            ):
                raise ValueError("incomplete or modified run")
            config = json.loads((d / "manifest.json").read_text())["config"]
            if not config["revision"] or not config["tokenizer_revision"]:
                raise ValueError("unpinned run cannot serve as a baseline")
        elif not allow_legacy:
            raise ValueError("legacy files lack version metadata")
        quality = json.loads((d / "gsm8k.json").read_text())["summary"]
        for path in paths:
            row = json.loads(path.read_text())["summary"]
            key = (row["label"], row["concurrency"])
            if (
                key in result
                or key[0] != d.name
                or quality["label"] != key[0]
                or quality["model"] != row["model"]
                or path.name != f"bench_c{key[1]}.json"
                or (
                    config
                    and (config["model"] != row["model"] or quality["n"] != config["n"])
                )
            ):
                raise ValueError("inconsistent experiment identity")
            result[key] = dict(
                **row,
                gsm8k_accuracy=quality["accuracy"],
                gsm8k_n=quality["n"],
                gsm8k_errors=quality["errors"],
                config=config,
            )
    if not result:
        raise ValueError("no results")
    return result


def compare(baseline, candidate):
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("mismatched variant or concurrency")
    failures = []
    for key, a in baseline.items():
        b = candidate[key]
        for field in (
            "model",
            "input_len",
            "output_len",
            "requests",
            "gsm8k_n",
            "config",
        ):
            if a[field] != b[field]:
                raise ValueError("not comparable: " + field)
        for r in (a, b):
            for field in (
                "output_tok_s",
                "ttft_p95_ms",
                "gsm8k_accuracy",
                "errors",
                "gsm8k_errors",
            ):
                value = r[field]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (float, int))
                    or (
                        field in ("errors", "gsm8k_errors")
                        and not isinstance(value, int)
                    )
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("invalid metric: " + field)
            if r["gsm8k_accuracy"] > 1 or not r["output_tok_s"] or not r["ttft_p95_ms"]:
                raise ValueError("invalid measurement")
        checks = {
            "request errors": b["errors"] or b["gsm8k_errors"],
            "throughput": b["output_tok_s"] < a["output_tok_s"] * 0.90,
            "TTFT p95": b["ttft_p95_ms"] > a["ttft_p95_ms"] * 1.15,
            "accuracy": b["gsm8k_accuracy"] < a["gsm8k_accuracy"] - 0.02,
        }
        failures.extend(
            f"{key[0]} c={key[1]} {name}" for name, bad in checks.items() if bad
        )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("begin")
    start.add_argument("directory", type=Path)
    for field in ("revision", "tokenizer_revision", "bench", "quality"):
        start.add_argument("--" + field, required=True)
    sub.add_parser("finish").add_argument("directory", type=Path)
    diff = sub.add_parser("compare")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--allow-legacy", action="store_true")
    args = parser.parse_args()
    if args.action == "begin":
        begin(
            args.directory,
            args.revision,
            args.tokenizer_revision,
            args.bench,
            args.quality,
        )
    elif args.action == "finish":
        finish(args.directory)
    else:
        base = read(args.baseline, args.allow_legacy)
        failures = compare(base, read(args.candidate, args.allow_legacy))
        print(json.dumps({"levels": len(base), "failed": failures}, indent=2))
        raise SystemExit(int(bool(failures)))


if __name__ == "__main__":
    main()
