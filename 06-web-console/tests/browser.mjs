// Node 22 + Chromium via a private DevTools pipe. Only operates on our own child server.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createInterface } from "node:readline";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import assert from "node:assert/strict";

const python = spawn(
  process.env.PYTHON || "python",
  [
    "-B",
    "-c",
    "import os,sys,runpy;sys.path.append(os.getenv('JINJA_SITE',''));runpy.run_path('tests/demo.py',run_name='__main__')",
  ],
  { stdio: ["ignore", "pipe", "inherit"] },
);
const maxWait = setTimeout(() => {
  console.error("Browser suite timed out");
  process.exit(1);
}, 60000);
let browser;
process.on("exit", () => {
  browser?.kill();
  python.kill();
});
try {
  const lines = createInterface({ input: python.stdout });
  const line = await Promise.race([
    once(lines, "line"),
    once(python, "exit").then(() => null),
  ]);
  if (!line) throw Error("Demo failed to start");
  const fixture = JSON.parse(line[0]);
  browser = spawn(
    process.env.CHROME || "chromium",
    [
      "--remote-debugging-pipe",
      "--headless",
      "--disable-background-networking",
      "--disable-gpu",
      "--no-first-run",
      "--user-data-dir=" + mkdtempSync(join(tmpdir(), "llm-ui-")),
      "about:blank",
    ],
    { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"] },
  );
  const pending = new Map();
  const exceptions = [];
  let id = 0,
    sessionId,
    buffer = "";
  browser.stdio[4].setEncoding("utf8");
  browser.stdio[4].on("data", (chunk) => {
    buffer += chunk;
    const messages = buffer.split("\0");
    buffer = messages.pop();
    for (const message of messages) {
      const packet = JSON.parse(message);
      if (packet.method === "Runtime.exceptionThrown")
        exceptions.push(packet.params.exceptionDetails.exception?.description);
      if (packet.id) {
        pending.get(packet.id)(packet);
        pending.delete(packet.id);
      }
    }
  });
  function send(method, params = {}) {
    return new Promise((resolve, reject) => {
      pending.set(++id, (p) =>
        p.error ? reject(Error(p.error.message)) : resolve(p.result),
      );
      browser.stdio[3].write(
        JSON.stringify({ id, method, params, sessionId }) + "\0",
      );
    });
  }
  const target = await send("Target.createTarget", { url: "about:blank" });
  sessionId = (
    await send("Target.attachToTarget", { ...target, flatten: true })
  ).sessionId;
  await send("Runtime.enable");
  await send("Page.enable");
  const js = async (expression) => {
    const response = await send("Runtime.evaluate", {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (response.exceptionDetails)
      throw Error(response.exceptionDetails.exception.description);
    return response.result.value;
  };
  const until = async (expression) => {
    for (let i = 0; i < 100; i++) {
      if (await js(expression).catch(() => false)) return;
      await delay(65);
    }
    throw Error(
      "Missing state: " +
        expression +
        " " +
        exceptions.join() +
        " " +
        (await js("document.body.innerText.slice(-350)")),
    );
  };
  const seen = (text) =>
    until("document.body.innerText.includes(" + JSON.stringify(text) + ")");
  const click = (selector) =>
    js("document.querySelector(" + JSON.stringify(selector) + ").click()");
  const go = async (route) => {
    await js('location.hash="' + route + '"');
    await until(
      '!document.querySelector(".loading") && document.querySelector("[aria-current]").hash==="#' +
        route +
        '"',
    );
  };
  const size = (width, height) =>
    send("Emulation.setDeviceMetricsOverride", {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: width < 700,
    });
  const fits = async () => {
    await delay(120);
    assert(
      await js("document.documentElement.scrollWidth<=innerWidth"),
      "Horizontal page overflow",
    );
  };
  async function capture(name) {
    await fits();
    if (process.argv.includes("--capture")) {
      const { data } = await send("Page.captureScreenshot", {
        format: "jpeg",
        quality: 91,
      });
      writeFileSync(
        "../docs/console/" + name + ".jpg",
        Buffer.from(data, "base64"),
        { flag: "wx" },
      );
    }
  }
  await size(1440, 1200);
  await send("Page.navigate", { url: fixture.url });
  await seen("Sign in");
  await js(
    'document.querySelector("[name=name]").value="operator";document.querySelector("[type=password]").value=' +
      JSON.stringify(fixture.pass) +
      ';document.querySelector("button").click()',
  );
  await seen("Recent experiments");
  assert(
    await js("document.querySelectorAll('a[rel~=noreferrer]').length===3"),
  );
  // Adversarial text fixture exercises the same DOM primitives as excerpts.
  assert(
    await js(`import('/static/ui.js').then(({el,note})=>{
    const text='<img src=x onerror=alert(1)>';
    const sample=el("section","",note(text));
    return !sample.querySelector("img") && sample.textContent===text;
  })`),
  );
  await seen("Unavailable");
  await go("documents");
  await seen("No documents yet");
  await go("citations");
  await seen("No answer in this tab");
  await go("documents");
  async function upload(encoded) {
    await js(
      '(()=>{const input=document.querySelector("[type=file]");const transfer=new DataTransfer();transfer.items.add(new File([atob(' +
        JSON.stringify(encoded) +
        ')],"Tenant Fees Guide.pdf",{type:"application/pdf"}));input.files=transfer.files;input.onchange();document.querySelector("[name=region]").value="uk";document.querySelector("form").requestSubmit();})()',
    );
  }
  await upload("AAAA");
  await seen("Choose a PDF file");
  await upload(fixture.pdf);
  await seen("Uploading and indexing");
  await seen("Document indexed");
  await capture("documents");
  await upload(fixture.pdf);
  await seen("Replace tenant_fees_guide?");
  await click("dialog .danger");
  await seen("Uploading and indexing");
  await until(
    '!document.querySelector("form button:disabled") && !!document.querySelector(".remove")',
  );
  await go("playground");
  const ask = (question) =>
    js(
      'document.querySelector("textarea").value=' +
        JSON.stringify(question) +
        ';document.querySelector("form").requestSubmit()',
    );
  await ask("cancel this request");
  await seen("Retrieving evidence");
  await click("form [role=status] button");
  await seen("Stopped waiting");
  await ask("not in fixture");
  await seen("Retrieving evidence");
  await until('!!document.querySelector("[role=alert]")');
  await js(
    'window.originalFetch=fetch;window.fetch=async function(url,options){const r=await originalFetch(url,options);if(url==="/api/ask"&&r.ok)window.lastRef=(await r.clone().json()).sources[0];return r}',
  );
  await ask(fixture.question);
  await seen("Review citations (1)");
  assert.equal(
    await js('document.querySelector(".prose").textContent'),
    fixture.answer,
  );
  await click(".ref");
  await seen("If your landlord returns");
  await until('!!document.querySelector(".passage")');
  await capture("citations");
  await go("overview");
  await capture("overview");
  const ref = await js("window.lastRef");
  assert(ref.evidence_id);
  assert(
    await js("!localStorage.length&&!sessionStorage.length&&!document.cookie"),
  );
  await go("benchmarks");
  await seen("534.8");
  await js(
    'const picker=document.querySelector("select");picker.selectedIndex=1;picker.onchange()',
  );
  await seen("8212.2");
  await go("evaluation");
  await seen("No human-reviewed results published.");
  assert(
    await js(
      'document.body.innerText.includes("Positive class is needs_review")',
    ),
    "The evaluation positive class is the review warning",
  );
  for (const page of [
    "overview",
    "documents",
    "playground",
    "citations",
    "benchmarks",
    "evaluation",
  ]) {
    await go(page);
    await fits();
    assert.equal(await js('document.querySelectorAll("main h1").length'), 1);
    assert(
      await js(
        'Array.from(document.querySelectorAll("button")).every(b=>b.innerText.trim() || b.getAttribute("aria-label"))',
      ),
      "Unlabelled button",
    );
  }
  await size(390, 844);
  for (const page of [
    "benchmarks",
    "documents",
    "playground",
    "citations",
    "evaluation",
    "overview",
  ]) {
    await go(page);
    await fits();
  }
  await capture("mobile");
  await click("#menu");
  assert(
    await js('document.activeElement.matches("nav a[aria-current]")'),
    "Mobile menu must move keyboard focus to the active page",
  );
  await js('window.dispatchEvent(new KeyboardEvent("keydown",{key:"Escape"}))');
  assert(
    await js('document.activeElement.id==="menu"'),
    "Escape must return focus to the menu button",
  );
  await click("#menu");
  assert(await js('document.querySelector("aside").offsetWidth>0'));
  await go("documents");
  const logout = async () => {
    await click("#menu");
    await click("#logout");
    await seen("Sign in");
  };
  async function login(name) {
    await js(
      'document.querySelector("[name=name]").value=' +
        JSON.stringify(name) +
        ';document.querySelector("[type=password]").value=' +
        JSON.stringify(fixture.pass) +
        ';document.querySelector("button").click()',
    );
    await seen("Services ready");
  }
  await logout();
  await login("member");
  await go("documents");
  await seen("No documents yet");
  assert(await js('!document.querySelector("a[target]")'));
  const checks = await js(
    '(async (source)=>{const headers={"X-CSRF-Token":document.querySelector("meta[name=csrf]").content};const responses=await Promise.all([fetch("/api/evidence/"+source.evidence_id,{headers}),fetch("/api/documents/"+source.doc_id,{method:"DELETE",headers:{...headers,"If-Match":JSON.stringify(source.version)}}),fetch("/api/reports",{headers}),fetch("/api/ask",{method:"POST",headers:{...headers,"Content-Type":"application/json"},body:JSON.stringify({doc_id:source.doc_id,question:"What is allowed?"})})]);return responses.map(r=>r.status)})(' +
      JSON.stringify(ref) +
      ")",
  );
  assert.deepEqual(checks, [404, 404, 403, 404]);
  await logout();
  await login("operator");
  await go("documents");
  await click(".remove");
  await click("dialog .danger");
  await seen("No documents yet");
  assert.equal(
    await js(
      'fetch("/api/evidence/"+' +
        JSON.stringify(ref.evidence_id) +
        ',{headers:{"X-CSRF-Token":document.querySelector("meta[name=csrf]").content}}).then(r=>r.status)',
    ),
    404,
  );
  await go("citations");
  await seen("No answer in this tab");
  await click("#menu");
  await click("#logout");
  await seen("Sign in");
  assert.deepEqual(exceptions, []);
  console.log(
    "Browser passed: sign-in, all views, upload/error/replace/delete, pending, replay, evidence, charts, mobile, cross-tenant rejection, stale evidence, logout",
  );
} finally {
  clearTimeout(maxWait);
  browser?.kill();
  python.kill();
}
