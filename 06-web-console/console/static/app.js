import {
  $,
  api,
  icon,
  el,
  note,
  badge,
  link,
  row,
  panel,
  stack,
  tiles,
  title,
  fail,
} from "./ui.js";
import { benchmarks, evaluation, chart, experiments } from "./reports.js";
import { documents } from "./documents.js";
import { citations, playground } from "./playground.js";

const main = $("#main");
const operator = !!$('a[href="#benchmarks"]');
const routes = {
  overview: [
    "Overview",
    "Service readiness, workspace activity and experiment results.",
  ],
  documents: [
    "Documents",
    "Manage the searchable documents in your private library.",
  ],
  playground: [
    "RAG Playground",
    "Ask a question and trace the evidence behind the answer.",
  ],
  citations: [
    "Citation viewer",
    "Review the last answer in this tab. Scores indicate retrieval rank, not confidence.",
  ],
  benchmarks: [
    "Benchmarks",
    "Historical inference measurements across concurrency levels.",
  ],
  evaluation: [
    "Evaluation",
    "Historical retrieval, answer quality and extraction metrics.",
  ],
};

function health(data) {
  const card = panel(title("Service health"));
  for (const [label, service, detail, glyph] of [
    ["RAG service", data.rag, "Qdrant readiness", "layers"],
    ["Ollama API", data.chat, "Model backend", "server"],
  ]) {
    const state = service.ready
      ? "Ready"
      : service.live
        ? "Degraded"
        : "Unavailable";
    card.append(
      row(
        icon(glyph),
        el(
          "div",
          "grow",
          el("b", "", label),
          note(detail + " · " + (service.live ? "Live" : "No liveness")),
        ),
        badge(state, service.ready ? "green" : "amber"),
      ),
    );
  }
  card.append(el("h3", "", "Available models"));
  if (data.models?.length)
    data.models.forEach((id) =>
      card.append(row(icon("cube"), el("b", "grow", id), badge("Configured"))),
    );
  else
    card.append(
      note(
        !data.bound
          ? "No Ollama key linked."
          : data.models
            ? "No models configured."
            : "Model catalog unavailable.",
      ),
    );
  card.append(note("Checked at " + new Date().toLocaleTimeString()));
  return card;
}
async function overview(get) {
  const [state, library, reports] = await Promise.all([
    get("overview").catch((e) => e),
    get("documents").catch((e) => e),
    operator ? get("reports").catch((e) => e) : null,
  ]);
  const result = stack();
  const docs = library.documents;
  const metrics = state.metrics;
  const chunks = docs?.reduce((n, d) => n + d.chunks, 0);
  const cards = [
    [
      "Services ready",
      state.rag
        ? Number(state.rag.ready) + Number(state.chat.ready) + " / 2"
        : "—",
      "API readiness probes",
      "pulse",
    ],
    [
      "Documents",
      docs?.length ?? "—",
      docs
        ? chunks + (chunks === 1 ? " indexed chunk" : " indexed chunks")
        : "Library unavailable",
      "file",
    ],
    ["Available models", state.models?.length ?? "—", "Ollama catalog", "cube"],
    operator
      ? [
          "Avg. retrieval",
          metrics?.retrieval_ms != null
            ? metrics.retrieval_ms.toFixed(1) + " ms"
            : "—",
          "RAG process lifetime",
          "time",
        ]
      : [
          "Retrieval",
          library.retrieval ?? "—",
          "Server configuration",
          "layers",
        ],
  ];
  result.append(tiles(cards));
  if (library instanceof Error) result.append(fail(library, render));
  const service = state instanceof Error ? fail(state, render) : health(state);
  const plot =
    reports instanceof Error
      ? fail(reports, render)
      : reports
        ? chart(reports.benchmark)
        : null;
  result.append(plot ? el("div", "columns", plot, service) : service);
  if (reports?.benchmark) result.append(experiments(reports));
  if (operator)
    result.append(
      panel(
        title("RAG process metrics", badge("Operator")),
        metrics
          ? note(
              "Resident memory " +
                (metrics.rss == null
                  ? "—"
                  : (metrics.rss / 1048576).toFixed(1) + " MiB") +
                "   ·   Invalid citations " +
                (metrics.invalid ?? "—") +
                "   ·   Unsupported claims " +
                (metrics.unsupported ?? "—"),
            )
          : note("Metrics unavailable."),
      ),
    );
  return result;
}
let active,
  answer = null,
  selected = 1;
function setAnswer(value) {
  answer = value;
  selected = 1;
}
function openSource(n) {
  selected = n;
  location.hash = "citations";
}
function menu(open) {
  document.body.classList.toggle("menu", open);
  if (open) $("nav a[aria-current]").focus();
  else if ($("#menu").getAttribute("aria-expanded") === "true")
    $("#menu").focus();
  $("#menu").setAttribute("aria-expanded", String(open));
}
async function render(notice = "") {
  active?.abort();
  window.dispatchEvent(new Event("viewchange"));
  const { signal } = (active = new AbortController());
  const get = (path) => api(path, { signal });
  const route = location.hash.slice(1);
  const page =
    Object.hasOwn(routes, route) &&
    (operator || !["benchmarks", "evaluation"].includes(route))
      ? route
      : "overview";
  const [name, description] = routes[page];
  menu(false);
  document.title = name + " · Private LLM";
  $("#crumb").textContent = name;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const top = row(el("div", "", el("h1", "", name), note(description)));
  if (page === "overview")
    top.append(link("Open playground", "playground", "primary"));
  const loading = el("div", "loading", "Loading " + name.toLowerCase() + "…");
  loading.setAttribute("role", "status");
  main.replaceChildren(top, loading);
  if (typeof notice === "string" && notice) top.after(badge(notice, "green"));
  main.focus({ preventScroll: true });
  window.scrollTo(0, 0);
  try {
    let content;
    if (page === "overview") content = await overview(get);
    else if (page === "benchmarks") content = benchmarks(await get("reports"));
    else if (page === "evaluation") content = evaluation(await get("reports"));
    else {
      const library = await get("documents");
      if (
        answer?.sources.some(
          (s) =>
            !library.documents.some(
              (d) => d.doc_id === s.doc_id && d.version === s.version,
            ),
        )
      ) {
        setAnswer(null);
        top.after(
          badge("Source changed. Ask again for current evidence.", "amber"),
        );
      }
      if (page === "documents")
        content = documents(
          library.documents,
          (msg) => {
            if (!signal.aborted) render(msg);
          },
          () => setAnswer(null),
        );
      if (page === "playground")
        content = playground(library, answer, setAnswer, openSource, signal);
      if (page === "citations") content = citations(answer, selected, signal);
    }
    if (!signal.aborted) loading.replaceWith(content);
  } catch (error) {
    if (!signal.aborted) loading.replaceWith(fail(error, render));
  }
}
for (const node of document.querySelectorAll("[data-icon]")) {
  node.prepend(icon(node.dataset.icon));
  if (node.target === "_blank") node.append(icon("arrow"));
}
$("#menu").onclick = () => menu(!document.body.classList.contains("menu"));
$("nav").onclick = () => menu(false);
$("#refresh").onclick = () => render();
$("#logout").onclick = async () => {
  try {
    await api("logout", { method: "POST" });
    document.body.replaceChildren();
    location.replace("/login");
  } catch (error) {
    main.prepend(fail(error));
  }
};
$(".skip").onclick = (e) => {
  e.preventDefault();
  main.focus();
};
window.onkeydown = (e) => {
  if (e.key === "Escape") menu(false);
};
window.onhashchange = () => render();
window.onpageshow = (e) => {
  if (e.persisted) location.reload();
};
render();
