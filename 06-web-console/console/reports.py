"""Read only reviewed experiment summaries. Dates refer to the Git snapshots."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = {
    "benchmark": (
        "02-vllm-benchmark/results/summary.csv",
        "2026-12-04",
        "90b05d00e3e7a1594f7c3c510f44f8a914fec2d995c7318e51955267f5a6fa00",
    ),
    "answers": (
        "03-rag-service/results/answers.csv",
        "2026-12-04",
        "ef4f6c2ec4f83bd959efc6df9108e0cdebd057bb88c7fdf69be44edd42ae28f3",
    ),
    "retrieval": (
        "03-rag-service/results/retrieval.csv",
        "2026-12-04",
        "d17fbad67bcf3b2c1c5e838874ad07a2992646d6334d2c462c8ab09003d927f3",
    ),
    "grounding": (
        "03-rag-service/results/grounding_phase2_2.json",
        "2026-12-22",
        "dcd1b02af89552bde40fe6e7c177e478cf4a87681813e8e414a1ba442c52eaff",
    ),
    "tuning": (
        "04-fine-tuning/results/summary.csv",
        "2026-12-06",
        "42a7c4d1016690bcd4121c04baf01c3c4c09ab0f8a8ed7a69a2cc5498cca379d",
    ),
}


def reports():
    result = {"snapshots": {}}
    for name, (path, date, expected) in BUNDLE.items():
        file = ROOT / path
        if file.resolve() != file or not file.is_file() or file.stat().st_size > 131072:
            raise ValueError("Unavailable artifact")
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unreviewed artifact")
        result["snapshots"][name] = {"file": path, "date": date, "sha256": expected}
        if name == "grounding":
            report = json.loads(raw)["reports"]["all"]
            result[name] = {
                **report["current"],
                **report["links"],
                "cases": report["cases"],
            }
        else:
            rows = list(csv.DictReader(raw.decode().splitlines()))
            if name == "answers":
                rows = [
                    {
                        k: v
                        for k, v in row.items()
                        if k
                        in (
                            "label",
                            "model",
                            "correct",
                            "answerable",
                            "cited_gold",
                            "k",
                        )
                    }
                    for row in rows
                ]
            if name == "retrieval":
                rows = [r for r in rows if r["label"] == "main"]
            result[name] = rows
    return result
