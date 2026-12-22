import {
  el,
  button,
  badge,
  link,
  title,
  panel,
  row,
  stack,
  note,
  api,
  fail,
  message,
  icon,
  pct,
  select,
} from "./ui.js";

function answerCard(answer, openSource, viewer = false) {
  const { grounding: g, sources } = answer;
  const status = {
    supported: "Supported",
    abstained: "Abstained",
    needs_review: "Needs review",
  };
  const body = el("div", "prose");
  for (const part of answer.answer.split(/(\[\d+\])/)) {
    const n = Number(part.slice(1, -1));
    body.append(
      /^\[\d+\]$/.test(part) && sources.some((s) => s.n === n)
        ? button(part, () => openSource(n), "ref")
        : part,
    );
  }
  const node = panel(
    title(
      "Answer",
      badge(
        status[g.status] || "Unknown",
        g.status === "supported" ? "green" : "amber",
      ),
    ),
    body,
  );
  if (g.status === "needs_review")
    node.append(
      el(
        "p",
        "warn",
        "Check the claims against the original evidence before relying on this answer.",
      ),
    );
  if (answer.unverified_numbers.length)
    node.append(
      el(
        "p",
        "warn",
        "Unverified numbers · " + answer.unverified_numbers.join(", "),
      ),
    );
  node.append(
    note("Heuristic validation · " + answer.seconds + " s round trip"),
  );
  if (!viewer)
    node.append(link("Review citations (" + sources.length + ")", "citations"));
  return node;
}
export function playground(library, answer, setAnswer, openSource, signal) {
  if (!library.documents.length)
    return message(
      "Your library is empty",
      "Index a PDF before asking your first question.",
      link("Manage documents", "documents"),
    );
  const question = el("textarea");
  Object.assign(question, {
    name: "question",
    required: true,
    minLength: 3,
    maxLength: 1000,
    placeholder: "What would you like to know about your documents?",
    rows: 5,
  });
  const doc = select("Search scope", [
    ["", "All documents"],
    ...library.documents.map((d) => [d.doc_id, d.doc_id]),
  ]);
  const k = select(
    "Top K",
    Array.from({ length: 10 }, (_, i) => [i + 1, String(i + 1)]),
  );
  k.value = "4";
  const submit = el("button", "primary", "Ask question", icon("send"));
  const cancel = button("Cancel", () => controller.abort());
  const pending = el("div");
  pending.setAttribute("role", "status");
  const form = el(
    "form",
    "stack",
    title("Question"),
    el("label", "", "Search scope", doc),
    el("label", "", "Top K · maximum retrieved chunks", k),
    el("label", "", "Your question", question),
    row(submit, pending),
  );
  const output = stack();
  function render(data) {
    output.replaceChildren(
      data
        ? answerCard(data, openSource)
        : message(
            "Ready for a question",
            "Answers and numbered references will appear here.",
          ),
    );
    if (data) output.prepend(note(data.question));
  }
  render(answer);
  let controller;
  form.onsubmit = async (e) => {
    e.preventDefault();
    if (submit.disabled) return;
    const payload = { question: question.value.trim(), k: Number(k.value) };
    if (doc.value) payload.doc_id = doc.value;
    controller = new AbortController();
    const stop = () => controller.abort();
    signal.addEventListener("abort", stop, { once: true });
    const start = performance.now();
    submit.disabled = true;
    output.replaceChildren(
      message("Retrieving evidence…", "Waiting for the complete RAG response."),
    );
    pending.replaceChildren(cancel);
    setAnswer(null);
    try {
      const result = await api("ask", {
        method: "POST",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (signal.aborted) return;
      result.seconds = ((performance.now() - start) / 1000).toFixed(1);
      result.question = payload.question;
      render(result);
      setAnswer(result);
    } catch (error) {
      output.replaceChildren(
        error.name === "AbortError"
          ? note("Stopped waiting. Inference may still finish on the server.")
          : fail(error),
      );
    } finally {
      signal.removeEventListener("abort", stop);
      pending.replaceChildren();
      submit.disabled = false;
    }
  };
  return el(
    "div",
    "columns equal",
    panel(
      row(badge(library.retrieval, "green"), note("Server retrieval")),
      form,
      note("Single turn · Previous answers are never sent."),
    ),
    output,
  );
}

export function citations(data, selected, signal) {
  if (!data)
    return message(
      "No answer in this tab",
      "Run a query to inspect its sources.",
      link("Open playground", "playground"),
    );
  const { claims, metrics } = data.grounding;
  const sources = stack(
    title("Retrieved passages", badge(String(data.sources.length))),
  );
  const cards = new Map();
  async function open(n) {
    const source = data.sources.find((s) => s.n === n);
    const { card, body } = cards.get(n);
    for (const entry of cards.values()) entry.card.classList.remove("active");
    card.classList.add("active");
    card.scrollIntoView({ block: "nearest" });
    body.replaceChildren(note("Checking ownership and active version…"));
    try {
      const record = await api("evidence/" + source.evidence_id, { signal });
      if (
        record.version !== source.version ||
        record.doc_id !== source.doc_id ||
        record.page !== source.page
      )
        throw Error("Document version changed.");
      body.replaceChildren(
        note(
          "Region " +
            (record.region || "unspecified") +
            " · Version " +
            record.version.slice(0, 8),
        ),
        el("div", "passage", record.text),
      );
    } catch (error) {
      body.replaceChildren(fail(error));
    }
  }
  for (const s of data.sources) {
    const body = stack(note(s.snippet));
    const card = panel(
      title(
        "[" + s.n + "] " + s.doc_id,
        badge(s.cited ? "Cited" : "Retrieved", s.cited ? "green" : ""),
      ),
      note("Page " + s.page + " · Retrieval score " + s.score),
      body,
      button("Check full passage", () => open(s.n)),
    );
    cards.set(s.n, { card, body });
    sources.append(card);
  }
  const checks = panel(
    title("Claim validation"),
    note(
      "Precision " +
        pct(metrics.citation_precision) +
        " · Recall " +
        pct(metrics.citation_recall) +
        " · Coverage " +
        pct(metrics.citation_coverage),
    ),
  );
  for (const c of claims) {
    const item = stack(el("b", "", c.text));
    if (c.missing_citation) item.append(badge("Missing citation", "amber"));
    if (c.invalid_citations.length)
      item.append(
        note("Invalid references · " + c.invalid_citations.join(", ")),
      );
    if (!c.supported_by.length) item.append(badge("Unsupported", "amber"));
    if (c.unverified_numbers.length)
      item.append(note("Unverified · " + c.unverified_numbers.join(", ")));
    for (const [label, refs] of [
      ["Supports", c.supported_by],
      ["Conflicts", c.conflicting_sources],
      ["Cited", c.citations.filter((n) => !c.supported_by.includes(n))],
    ]) {
      if (refs.length)
        item.append(
          row(
            label,
            ...refs.map((n) => button("[" + n + "]", () => open(n), "ref")),
          ),
        );
    }
    checks.append(item);
  }
  if (cards.has(selected))
    requestAnimationFrame(() => {
      if (!signal.aborted) open(selected);
    });
  return el(
    "div",
    "columns equal",
    stack(
      panel(title("Question"), note(data.question)),
      answerCard(data, open, true),
      checks,
    ),
    sources,
  );
}
