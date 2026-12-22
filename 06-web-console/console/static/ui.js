// Application data is always a text node. Only this fixed icon set uses SVG paths.
const icons = {
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  file: "M5 3h9l5 5v13H5z M14 3v6h5 M9 13h6m-6 4h4",
  chat: "M4 3h16a1 1 0 0 1 1 1v13H9l-6 4V4a1 1 0 0 1 1-1 M8 8h8m-8 4h5",
  quote: "M4 6h6v7l-4 5H4l3-6H4z M14 6h6v7l-4 5h-2l3-6h-3z",
  chart: "M3 3v18h18M8 16V9m5 7V4m5 12v-5",
  check: "M9 3H4v18h16V3h-5 M9 2h6v4H9z M8 13l3 3 5-6",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  activity: "M3 17l6-7 4 4 8-10 M14 4h7v7",
  branch:
    "M5 7a2 2 0 1 0 0-4 2 2 0 1 0 0 4v10m0 4a2 2 0 1 0 0-4 2 2 0 1 0 0 4 M17 9a3 3 0 1 0 0-6 3 3 0 1 0 0 6c0 7-10 3-10 9",
  logout: "M10 4H4v16h6 M10 12h11m-5-5 5 5-5 5",
  menu: "M3 6h18M3 12h18M3 18h18",
  layers: "M12 2 2 7l10 5 10-5z M2 12l10 5 10-5 M2 17l10 5 10-5",
  lock: "M5 10h14v11H5z M8 10V7a4 4 0 1 1 8 0v3 M12 14v3",
  refresh:
    "M21 4v6h-6 M3 20v-6h6 M4 9a8 8 0 0 1 16-1l1 2M3 14l1 2a8 8 0 0 0 16-1",
  arrow: "M5 19 19 5 M6 5h13v13",
  send: "M4 12h16m-7-7 7 7-7 7",
  upload: "M12 16V3M6 9l6-6 6 6M4 15v6h16v-6",
  trash: "M3 6h18 M9 3h6M6 6l1 15h10l1-15 M10 10v7m4-7v7",
  server: "M3 4h18v6H3z M3 14h18v6H3z M7 7h1m-1 10h1",
  time: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v6l4 2",
  cube: "M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10",
};

export const $ = (selector) => document.querySelector(selector);
export function el(tag, cls = "", ...children) {
  const node = document.createElement(tag);
  node.className = cls;
  node.append(...children);
  return node;
}
export function svg(tag, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}
export function icon(id) {
  const node = svg("svg", {
    viewBox: "0 0 24 24",
    "aria-hidden": true,
    class: "glyph",
  });
  node.append(svg("path", { d: icons[id] }));
  return node;
}
export function button(label, fn, cls = "", glyph = "") {
  const node = el("button", cls, label);
  node.type = "button";
  if (glyph) node.prepend(icon(glyph));
  node.onclick = fn;
  return node;
}
export function link(label, target, cls = "link") {
  const node = el("a", cls, label, icon("send"));
  node.href = "#" + target;
  return node;
}
export const row = (...nodes) => el("div", "row", ...nodes);
export const stack = (...nodes) => el("div", "stack", ...nodes);
export const note = (text) => el("p", "", text);
export const badge = (text, color = "") => el("span", "badge " + color, text);
export const panel = (...nodes) => el("section", "panel stack", ...nodes);
export const title = (text, ...actions) => row(el("h2", "", text), ...actions);
export const pct = (n) => (n == null ? "—" : (100 * n).toFixed(1) + "%");
export const message = (heading, desc, action = "") =>
  el("div", "empty", el("h2", "", heading), note(desc), action);
export function table(headers, rows) {
  const grid = el(
    "table",
    "",
    el("thead", "", el("tr", "", ...headers.map((h) => el("th", "", h)))),
    el(
      "tbody",
      "",
      ...rows.map((r) => el("tr", "", ...r.map((c) => el("td", "", c)))),
    ),
  );
  const wrapper = el("div", "scroll", grid);
  wrapper.tabIndex = 0;
  return wrapper;
}
export function tiles(items) {
  return el(
    "div",
    "tiles",
    ...items.map(([label, value, caption, glyph], i) =>
      el(
        "div",
        "panel tile color" + i,
        row(el("span", "", label), icon(glyph)),
        el("strong", "", value),
        note(caption),
      ),
    ),
  );
}
export function select(label, options) {
  const node = el("select");
  node.setAttribute("aria-label", label);
  options.forEach(([value, text]) => node.add(new Option(text, value)));
  return node;
}
const errors = {
  400: "Invalid request. Refresh and try again.",
  403: "Access denied or session changed. Reload the page.",
  404: "Unavailable in this workspace or version.",
  409: "Upload a document before asking a question.",
  412: "Document changed. Refresh and confirm its latest version.",
  413: "File exceeds a size, page or text limit.",
  415: "Choose a PDF file.",
  422: "Check the input and make sure the PDF contains readable text.",
  429: "Service busy. Try again shortly.",
  502: "Unexpected upstream response.",
  503: "Service or verified data unavailable.",
  504: "Request timed out. Check the current state before retrying.",
};
export async function api(path, options = {}) {
  const headers = {
    "X-CSRF-Token": $('meta[name="csrf"]').content,
    ...options.headers,
  };
  const response = await fetch("/api/" + path, {
    ...options,
    headers,
    redirect: "error",
  });
  if (response.status === 401) {
    document.body.replaceChildren();
    location.replace("/login");
    throw Error("Session expired.");
  }
  if (!response.ok) {
    const wait = response.headers.get("Retry-After");
    throw Error(
      (errors[response.status] || "Request failed.") +
        (wait ? " Retry after " + wait + " seconds." : ""),
    );
  }
  if (response.status !== 204) return response.json();
}
export function fail(error, retry) {
  const box = el("div", "error", error.message || "Request failed.");
  box.setAttribute("role", "alert");
  if (retry) box.append(button("Retry", retry));
  return box;
}
