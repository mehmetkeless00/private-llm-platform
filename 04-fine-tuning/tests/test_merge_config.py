import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_adapter import add_legacy_rope_keys  # noqa: E402


def write(tmp_path: Path, cfg: dict) -> Path:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    return p


def test_llama3_rope_scaling_restored(tmp_path):
    # what transformers 5 writes for Llama-3.2-3B
    rope = {"rope_theta": 500000.0, "rope_type": "llama3", "factor": 32.0,
            "high_freq_factor": 4.0, "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192}  # fmt: skip
    p = write(tmp_path, {"rope_parameters": rope, "dtype": "float16"})
    add_legacy_rope_keys(p)
    cfg = json.loads(p.read_text())
    assert cfg["rope_theta"] == 500000.0
    assert cfg["rope_scaling"]["rope_type"] == "llama3"
    assert cfg["rope_scaling"]["factor"] == 32.0
    assert "rope_theta" not in cfg["rope_scaling"]
    assert cfg["rope_parameters"] == rope  # new form kept for transformers
    assert cfg["torch_dtype"] == "float16"


def test_default_rope_gets_theta_only(tmp_path):
    p = write(tmp_path, {"rope_parameters": {"rope_theta": 100000, "rope_type": "default"}})
    add_legacy_rope_keys(p)
    cfg = json.loads(p.read_text())
    assert cfg["rope_theta"] == 100000
    assert "rope_scaling" not in cfg
