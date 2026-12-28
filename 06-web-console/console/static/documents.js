import {
  $,
  el,
  button,
  badge,
  link,
  title,
  panel,
  row,
  stack,
  note,
  table,
  api,
  fail,
  message,
  icon,
} from "./ui.js";

function dialog(heading, ...children) {
  const modal = $("dialog");
  const label = el("h2", "", heading);
  label.id = "dialog-title";
  modal.replaceChildren(label, ...children);
  modal.showModal();
  return modal;
}
function confirmChange(label, action, details) {
  return new Promise((resolve) => {
    const modal = dialog(
      label,
      note(details),
      row(
        button("Cancel", () => modal.close("cancel")),
        button(action, () => modal.close("ok"), "danger"),
      ),
    );
    modal.returnValue = "";
    modal.onclose = () => resolve(modal.returnValue === "ok");
  });
}
function field(name, pattern, placeholder) {
  const input = el("input");
  Object.assign(input, { name, pattern, placeholder, maxLength: 80 });
  return input;
}

export function documents(docs, refresh, clearAnswer) {
  const file = el("input");
  Object.assign(file, {
    type: "file",
    name: "file",
    accept: ".pdf,application/pdf",
    required: true,
  });
  const id = field(
    "doc_id",
    "[a-z0-9][a-z0-9_\\-]{0,79}",
    "Generated from filename",
  );
  id.required = true;
  const region = field(
    "region",
    "[a-z]{2,5}(-[a-z]{2,5})?",
    "e.g. uk or au-nsw",
  );
  const drop = el(
    "label",
    "drop",
    icon("upload"),
    el("b", "", "Choose a PDF or drop it here"),
    note("Up to 20 MiB · Extractable text required"),
    file,
  );
  file.onchange = () => {
    const name = file.files[0]?.name || "";
    id.value =
      name
        .toLowerCase()
        .replace(/\.pdf$/, "")
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_|_$/g, "")
        .slice(0, 80) || "document";
    file.setCustomValidity(
      file.files[0]?.size > 20 * 1024 ** 2
        ? "Maximum file size is 20 MiB."
        : "",
    );
  };
  drop.ondragover = (e) => e.preventDefault();
  drop.ondrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length === 1) {
      file.files = e.dataTransfer.files;
      file.onchange();
    }
  };
  const submit = el("button", "primary", icon("upload"), "Upload PDF");
  const status = el("div");
  status.setAttribute("role", "status");
  const form = el(
    "form",
    "stack",
    drop,
    el("label", "", "Document ID", id),
    el("label", "", "Region (optional)", region),
    submit,
    status,
  );
  const results = el("div");
  const search = field("search", "", "Filter by ID");
  search.setAttribute("aria-label", "Filter documents");
  let busy = false;
  async function change(doc, remove = false) {
    if (busy) return;
    if (
      doc &&
      !(await confirmChange(
        (remove ? "Delete " : "Replace ") + doc.doc_id + "?",
        remove ? "Delete document" : "Replace document",
        "Version " +
          doc.version.slice(0, 8) +
          " will no longer be available to queries or citations.",
      ))
    )
      return;
    busy = true;
    submit.disabled = true;
    status.replaceChildren(
      note(remove ? "Deleting…" : "Uploading and indexing…"),
    );
    const headers = doc ? { "If-Match": '"' + doc.version + '"' } : {};
    try {
      await api(remove ? "documents/" + doc.doc_id : "documents", {
        method: remove ? "DELETE" : "POST",
        headers,
        body: remove ? null : new FormData(form),
      });
      clearAnswer();
      refresh(remove ? "Document deleted." : "Document indexed.");
    } catch (error) {
      status.replaceChildren(
        fail(error),
        note("Refresh the library to verify the outcome before retrying."),
      );
    } finally {
      busy = false;
      submit.disabled = false;
    }
  }
  form.onsubmit = (e) => {
    e.preventDefault();
    change(docs.find((d) => d.doc_id === id.value));
  };
  search.oninput = () => {
    const filtered = docs.filter((d) =>
      d.doc_id.includes(search.value.toLowerCase()),
    );
    results.replaceChildren(
      !filtered.length
        ? message(
            docs.length ? "No matches" : "No documents yet",
            docs.length
              ? "Try a different ID."
              : "Upload your first PDF to start searching.",
          )
        : table(
            ["Document ID", "Chunks", "Status", "Action"],
            filtered.map((doc) => {
              const remove = button(
                "",
                () => change(doc, true),
                "icon remove",
                "trash",
              );
              remove.setAttribute("aria-label", "Delete " + doc.doc_id);
              return [
                stack(
                  el("b", "doc", doc.doc_id),
                  note("v " + doc.version.slice(0, 8)),
                ),
                doc.chunks,
                badge("Indexed", "green"),
                remove,
              ];
            }),
          ),
    );
  };
  search.oninput();
  return el(
    "div",
    "columns",
    panel(
      title("Library", badge(String(docs.length))),
      search,
      results,
      link("Ask a question", "playground"),
    ),
    panel(title("Upload PDF"), form),
  );
}
