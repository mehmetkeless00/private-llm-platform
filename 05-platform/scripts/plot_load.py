"""Snapshot of the main dashboard panels from Prometheus, as a PNG for the README.

    kubectl -n monitoring port-forward svc/kps-prometheus 19090:9090 &
    python 05-platform/scripts/plot_load.py --minutes 15 --out 05-platform/results/load-c4.png

Same PromQL as the Grafana dashboard (charts/llm-platform/files/dashboards). Needs only the
standard library + matplotlib (e.g. the 04-fine-tuning venv).
"""

import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NS = 'namespace="llm"'
NOPROBE = 'route!~"/health|/live|/metrics"'


def hq(p: float, metric: str, by: str = "le") -> str:
    return f"histogram_quantile({p}, sum by ({by}) (rate({metric}_bucket{{{NS}}}[1m])))"


PANELS = [
    ("Requests / s", "req/s", [(f"sum(rate(http_requests_total{{{NS},{NOPROBE}}}[1m]))", "all")]),
    ("Time to first token", "seconds", [
        (hq(0.5, "llm_time_to_first_token_seconds"), "p50"),
        (hq(0.95, "llm_time_to_first_token_seconds"), "p95"),
    ]),
    ("Tokens per second", "tokens/s", [
        (hq(0.5, "llm_output_tokens_per_second"), "decode speed per request (p50)"),
        (f"sum(rate(llm_completion_tokens_total{{{NS}}}[1m]))", "generated, all requests"),
    ]),
    ("Generations in flight", "requests", [(f"sum(llm_requests_in_flight{{{NS}}})", "in flight")]),
]


def query_range(base: str, expr: str, start: float, end: float, step: int) -> list:
    qs = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{base}/api/v1/query_range?{qs}", timeout=30) as r:
        res = json.load(r)["data"]["result"]
    if not res:
        return []
    return [(dt.datetime.fromtimestamp(t), float(v)) for t, v in res[0]["values"] if v != "NaN"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prometheus", default="http://localhost:19090")
    ap.add_argument("--minutes", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=5, help="TTFT alert threshold (s)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    end = time.time()
    start = end - args.minutes * 60
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, (title, unit, series) in zip(axes.flat, PANELS, strict=True):
        for expr, label in series:
            pts = query_range(args.prometheus, expr, start, end, 15)
            if pts:
                ax.plot(*zip(*pts, strict=True), label=label, lw=1.8)
        if title == "Time to first token":
            ax.axhline(args.threshold, ls="--", color="red", lw=1, label="alert threshold")
        ax.set(title=title, ylabel=unit)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    fig.suptitle("llm-platform on k3d under load (4 concurrent users, Ollama llama3.2:3b)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(args.out)


if __name__ == "__main__":
    main()
