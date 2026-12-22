import {
  el,
  svg,
  note,
  badge,
  row,
  stack,
  panel,
  table,
  pct,
  title,
  tiles,
  select,
  link,
} from "./ui.js";

const fields = [
  ["output_tok_s", "Throughput", "tokens / s"],
  ["ttft_p95_ms", "TTFT p95", "ms"],
  ["e2e_p95_s", "Latency p95", "s"],
  ["tpot_p50_ms", "TPOT p50", "ms"],
];
const series = ["fp16", "awq", "gptq"];
const colors = ["#aa92ff", "#54e1bf", "#ffae63"];
const heading = "Historical · legacy runs";

export function chart(data) {
  const picker = select("Benchmark metric", fields);
  const chart = el("div", "plot");
  const legend = row(
    ...series.map((label, i) => el("b", "series s" + i, label.toUpperCase())),
  );
  const details = el("output", "mono");
  const card = panel(
    title("Inference performance", picker),
    note("Qwen2.5 3B   /   " + heading),
    chart,
    legend,
    details,
  );
  function draw() {
    const [key, , unit] = fields[picker.selectedIndex];
    const levels = [...new Set(data.map((d) => d.concurrency))];
    const width = Math.max(260, Math.floor(chart.clientWidth));
    const height = 224,
      left = 46,
      right = width - 19;
    const x = (i) => left + (i * (right - left)) / (levels.length - 1);
    const max = Math.max(...data.map((d) => Number(d[key])));
    const step = Math.pow(10, Math.floor(Math.log10(max)) - 1) * 5;
    const limit = Math.ceil(max / step) * step;
    const y = (v) => 184 - (v * 151) / limit;
    const graph = svg("svg", {
      width: "100%",
      height,
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": picker.value + " by concurrency. Exact values below.",
    });
    function label(x, y, text, anchor = "middle") {
      const n = svg("text", { x, y, "text-anchor": anchor });
      n.textContent = text;
      graph.append(n);
    }
    label(0, 13, unit, "start");
    label(right, 13, "Concurrent requests", "end");
    for (let i = 0; i <= 4; i++) {
      const v = (limit * i) / 4;
      graph.append(
        svg("path", {
          d: "M" + left + " " + y(v) + "H" + right,
          stroke: "#323946",
          "stroke-dasharray": "3 4",
        }),
      );
      label(left - 10, y(v) + 4, +v.toFixed(1), "end");
    }
    for (const [j, name] of series.entries()) {
      const points = levels.map((l, i) => [
        x(i),
        y(data.find((d) => d.label === name && d.concurrency === l)[key]),
      ]);
      const line = "M" + points.map((p) => p.join(" ")).join(" L");
      graph.append(
        svg("path", {
          d: line,
          fill: "none",
          stroke: colors[j],
          "stroke-width": 2.6,
          "stroke-dasharray": j === 2 ? "6 5" : "none",
        }),
      );
      for (const [cx, cy] of points)
        graph.append(
          svg("circle", { cx, cy, r: j === 2 ? 2 : 4, fill: colors[j] }),
        );
    }
    const marker = svg("line", {
      y1: 26,
      y2: 184,
      stroke: "#8897b1",
      "stroke-dasharray": "3 4",
    });
    graph.append(marker);
    function show(i) {
      marker.setAttribute("x1", x(i));
      marker.setAttribute("x2", x(i));
      details.textContent =
        "C" +
        levels[i] +
        "   ·   " +
        series
          .map(
            (s) =>
              s.toUpperCase() +
              " " +
              data.find((d) => d.label === s && d.concurrency === levels[i])[
                key
              ],
          )
          .join("   /   ");
    }
    levels.forEach((l, i) => {
      label(x(i), 209, l);
      const hit = svg("rect", {
        x: x(i) - (right - left) / 6,
        width: (right - left) / 3,
        y: 20,
        height: 200,
        fill: "transparent",
        tabindex: 0,
        "aria-label": "Concurrency " + l,
      });
      hit.onpointerenter = hit.onfocus = hit.onclick = () => show(i);
      graph.append(hit);
    });
    show(levels.length - 1);
    chart.replaceChildren(graph);
  }
  picker.onchange = draw;
  const observer = new ResizeObserver(draw);
  observer.observe(chart);
  window.addEventListener("viewchange", () => observer.disconnect(), {
    once: true,
  });
  return card;
}
export function experiments(r) {
  const runs = [
    [
      "grounding",
      "Claim grounding",
      "Synthetic development",
      pct(r.grounding.f1) + " F1",
    ],
    [
      "tuning",
      "QLoRA · rank 16",
      "Extraction test",
      pct(r.tuning.at(-1).micro_f1) + " micro F1",
    ],
    [
      "benchmark",
      "Qwen2.5 3B",
      "vLLM · 3 formats",
      Math.max(...r.benchmark.map((d) => +d.output_tok_s)) + " tok/s peak",
    ],
    [
      "retrieval",
      "Hybrid + region",
      "Retrieval",
      pct(r.retrieval.find((d) => d.retrieval === "hybrid+region")["hit@5"]) +
        " Hit@5",
    ],
  ];
  return panel(
    title("Recent experiments", badge("Historical")),
    table(
      ["Experiment", "Workload", "Result", "Git snapshot"],
      runs.map(([k, name, workload, result]) => [
        link(name, k === "benchmark" ? "benchmarks" : "evaluation"),
        workload,
        result,
        r.snapshots[k].date,
      ]),
    ),
  );
}
export function benchmarks(r) {
  const data = r.benchmark;
  const filter = select(
    "Concurrency",
    [["", "All workloads"], ...new Set(data.map((d) => d.concurrency))].map(
      (v) => (Array.isArray(v) ? v : [v, "Concurrency " + v]),
    ),
  );
  const grid = el("div");
  filter.onchange = () =>
    grid.replaceChildren(
      table(
        [
          "Format",
          "Concurrent",
          "TTFT p95",
          "Output / s",
          "E2E p95",
          "TPOT p50",
          "Errors",
          "GSM8K",
          "GPU after",
        ],
        data
          .filter((d) => !filter.value || d.concurrency === filter.value)
          .map((d) => [
            d.label.toUpperCase(),
            d.concurrency,
            d.ttft_p95_ms + " ms",
            d.output_tok_s,
            d.e2e_p95_s + " s",
            d.tpot_p50_ms + " ms",
            d.errors,
            pct(d.gsm8k_accuracy) + " / " + d.gsm8k_n,
            d.gpu_mem_mib_after_bench + " MiB",
          ]),
      ),
    );
  filter.onchange();
  return stack(
    chart(data),
    panel(
      title("Quantization comparison", filter),
      note(
        "512 input / 256 output tokens · Historical vLLM snapshots with unpinned revisions. GSM8K is shared across concurrency levels.",
      ),
      grid,
      note(r.snapshots.benchmark.file + " · " + r.snapshots.benchmark.date),
    ),
  );
}

export function evaluation(r) {
  const g = r.grounding;
  return stack(
    tiles([
      ["Grounding F1", pct(g.f1), g.cases + " synthetic cases", "check"],
      [
        "Link precision",
        pct(g.citation_precision),
        "Supported links / tags",
        "quote",
      ],
      [
        "Claim recall",
        pct(g.citation_recall),
        "Supported / all claims",
        "activity",
      ],
      ["Coverage", pct(g.citation_coverage), "Cited / all claims", "file"],
    ]),
    panel(
      title("Grounding · development", badge("AI synthetic", "amber")),
      note(
        "Positive class is needs_review (flag for review). " +
          g.tp +
          " true positives, " +
          g.tn +
          " true negatives, " +
          g.fp +
          " false positives and " +
          g.fn +
          " false negatives. No human-reviewed results published.",
      ),
    ),
    panel(
      title("Retrieval"),
      table(
        ["Method", "Questions", "Hit@1", "Hit@5", "MRR", "Query"],
        r.retrieval.map((d) => [
          d.retrieval,
          d.questions,
          pct(d["hit@1"]),
          pct(d["hit@5"]),
          d.mrr,
          d.ms_per_query + " ms",
        ]),
      ),
    ),
    panel(
      title("Answer quality", badge("AI judge", "amber")),
      table(
        ["Run", "Model", "Answerable", "Correct", "Gold cited"],
        r.answers.map((d) => [
          d.label,
          d.model,
          d.answerable,
          pct(d.correct),
          pct(d.cited_gold),
        ]),
      ),
    ),
    panel(
      title("Fine-tuning · extraction"),
      table(
        [
          "Run",
          "Model",
          "Split",
          "Examples",
          "Micro F1",
          "Hallucination",
          "Valid JSON",
        ],
        r.tuning.map((d) => [
          d.label,
          d.model,
          d.split,
          d.examples,
          pct(d.micro_f1),
          pct(d.hallucination_rate),
          pct(d.json_valid),
        ]),
      ),
    ),
    panel(
      title("Artifact provenance"),
      ...Object.values(r.snapshots)
        .slice(1)
        .map((d) =>
          note(d.date + " · " + d.file + " · SHA-256 " + d.sha256.slice(0, 12)),
        ),
    ),
  );
}
