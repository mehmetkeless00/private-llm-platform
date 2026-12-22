"""Local static contracts for the rendered platform. Requires PyYAML, Helm and Compose."""

import json
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "05-platform/charts/llm-platform"


def main():
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        assert yaml.safe_load(path.read_text())["jobs"], path
    for path in (ROOT / "05-platform/argocd").rglob("*.yaml"):
        list(yaml.safe_load_all(path.read_text()))
    for module in ("01-ollama-api", "02-vllm-benchmark", "03-rag-service"):
        lines = (ROOT / module / "requirements.lock").read_text().splitlines()
        pins = [s.strip() for s in lines if s.strip() and not s.strip().startswith("#")]
        assert pins and all(re.fullmatch(r"[\w.-]+==[\w.+-]+", line) for line in pins), module
    helm = ["helm", "template", "platform", str(CHART), "--namespace", "llm", "--skip-tests"]
    objects = [d for d in yaml.safe_load_all(subprocess.check_output(helm)) if d]
    deploy = {d["metadata"]["name"]: d["spec"] for d in objects if d["kind"] == "Deployment"}
    for name, dirname, port in [
        ("rag-service", "03-rag-service", 8001),
        ("ollama-api", "01-ollama-api", 8000),
    ]:
        spec = deploy[name]
        app = spec["template"]["spec"]["containers"][0]
        assert app["securityContext"]["readOnlyRootFilesystem"]
        assert app["securityContext"]["allowPrivilegeEscalation"] is False
        assert re.fullmatch(name + r":[0-9a-f]{7,40}", app["image"])
        recipe = (ROOT / dirname / "Dockerfile").read_text()
        assert "USER 10001" in recipe and f"EXPOSE {port}" in recipe
        assert "COPY requirements.lock" in recipe and "COPY . " not in recipe
        assert "app.main:app" in json.loads(recipe.split("CMD ")[-1])
        if name == "rag-service":
            assert spec["replicas"] == 1 and spec["strategy"]["type"] == "Recreate"
            secrets = {
                e["name"]: e["valueFrom"]["secretKeyRef"] for e in app["env"] if "valueFrom" in e
            }
            assert secrets["RAG_API_KEYS"]["name"] != secrets["LLM_API_KEY"]["name"]
    denied = subprocess.run(helm + ["--set", "apps.rag-service.replicas=2"], capture_output=True)
    assert denied.returncode != 0 and b"one writer replica" in denied.stderr
    dashboards = [
        json.loads(value)
        for d in objects
        if d["kind"] == "ConfigMap"
        for key, value in d.get("data", {}).items()
        if key.endswith(".json")
    ]
    assert dashboards and all(d["panels"] for d in dashboards)
    compose = subprocess.check_output(
        ["docker", "compose", "--env-file", "/dev/null", "config", "--format", "json"],
        cwd=ROOT / "03-rag-service",
        env={**os.environ, "RAG_API_KEYS": "demo:operator:validation-only"},
    )
    qdrant = json.loads(compose)["services"]["qdrant"]
    assert not qdrant.get("ports")
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    assert qdrant["image"] == "qdrant/qdrant:" + values["qdrant"]["image"]["tag"]
    print("Helm, image recipes, dependency pins, dashboards and Compose contracts OK")


if __name__ == "__main__":
    main()
