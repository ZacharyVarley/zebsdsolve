#!/usr/bin/env node
// The web app end to end in headless Chrome (WebGPU), driven over the DevTools protocol with no
// npm packages (Node 22+: the built-in WebSocket).
//
//   node tests/test_web.mjs                        the repo's app (zig build wasm first)
//   node tests/test_web.mjs --dir dist/web         a built site
//   CHROME=/path/to/chrome node tests/test_web.mjs
//   node tests/test_web.mjs --dir dist/web --save-pipelines dist/web/zebsdsolve/pipelines.json
//                                                  … and record the pipelines it compiled: the
//                                                  site's first-visit warm-up (web/zebsdsolve.js)
//
// The example (the nickel scan, read by the wasm module's own HDF5 reader) from a wrong pattern
// centre → Fit pattern centre → Fit plane → Index, then the fitted centre and the orientations
// against what kikuchipy refined for the scan, the same again in two sweeps and on binned
// patterns, the export, and the page's own moving parts: the steps' tabs, the pattern indexed
// on the spot, the search's volume (its slices, and that they follow the pattern centre), the
// averaging's preview, the map's key and zoom. Fails on any error the page logs.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const dir = args.includes("--dir") ? args[args.indexOf("--dir") + 1] : null;
const savePipelines = args.includes("--save-pipelines") ? args[args.indexOf("--save-pipelines") + 1] : null;
const port = 4300 + Math.floor(Math.random() * 500);
const appUrl = `http://127.0.0.1:${port}/${dir ? "" : "web/app/"}`;

function chromePath() {
  if (process.env.CHROME) return process.env.CHROME;
  const c = {
    darwin: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"],
    win32: ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"],
    linux: ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser"],
  }[process.platform] || [];
  const found = c.find((p) => existsSync(p));
  if (!found) throw new Error("no Chrome found; set CHROME");
  return found;
}

const failures = [];
const check = (name, ok, info = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${info ? "  " + info : ""}`);
  if (!ok) failures.push(name);
};

// ── the static server and the browser ──
const server = spawn(process.execPath, [join(ROOT, "scripts", "serve.mjs"), "--port", String(port), ...(dir ? ["--dir", dir] : [])], { stdio: "ignore" });
const profile = mkdtempSync(join(tmpdir(), "zebsdsolve-chrome-"));
const flags = [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
  "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--enable-features=Vulkan", "--window-size=1500,900",
];
const chrome = spawn(chromePath(), [...flags, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const cleanup = () => {
  try { chrome.kill(); } catch { /* gone */ }
  try { server.kill(); } catch { /* gone */ }
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* locked */ }
};
process.on("exit", cleanup);

const wsUrl = await new Promise((res, rej) => {
  let err = "";
  const t = setTimeout(() => rej(new Error("Chrome did not start: " + err.slice(-500))), 30000);
  chrome.stderr.on("data", (d) => {
    err += d;
    const m = /DevTools listening on (ws:\/\/\S+)/.exec(err);
    if (m) { clearTimeout(t); res(m[1]); }
  });
});

// ── a minimal DevTools protocol client ──
const ws = new WebSocket(wsUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let seq = 0;
const pending = new Map();
// the page's console errors and uncaught exceptions, with their stacks: what an error in the
// app's log came from (printed by "no errors in the log")
const pageErrors = [];
const stackOf = (st) => (st?.callFrames || []).slice(0, 6).map((f) => `${f.functionName || "(anonymous)"} ${f.url.split("/").pop()}:${f.lineNumber + 1}:${f.columnNumber + 1}`).join(" < ");
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
    pageErrors.push(`${m.params.args.map((a) => a.description || a.value || "").join(" ")} [${stackOf(m.params.stackTrace)}]`);
  } else if (m.method === "Runtime.exceptionThrown") {
    const d = m.params.exceptionDetails;
    pageErrors.push(`${d.exception?.description || d.text} [${stackOf(d.stackTrace)}]`);
  }
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) rej(new Error(m.error.message)); else res(m.result);
  }
};
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const id = ++seq;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const evaluate = async (expr, timeout = 300000) => {
  const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true, timeout }, sessionId);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
await send("Runtime.enable", {}, sessionId);
await send("Page.navigate", { url: appUrl }, sessionId);

// Set a control of the rail, found by its setting's key, as a user would set it.
const setField = (key, value) => `{
  const el = document.querySelector('.field[data-key=${JSON.stringify(key)}]');
  const input = el.querySelector("input, select");
  if (input.type === "checkbox") input.checked = ${JSON.stringify(value === true)}; else input.value = ${JSON.stringify(String(value))};
  input.dispatchEvent(new Event("change"));
  await new Promise((r) => setTimeout(r, 60));
}`;

// A fit's results as names and values: those shown and those under Fit details.
const KV = `const kvOf = (...ids) => Object.fromEntries(ids.flatMap((id) => [...document.querySelectorAll("#" + id + " dt")].map((dt) => [dt.textContent, dt.nextElementSibling.textContent])));`;

// Click a button and wait for the app's job to finish.
const job = (id) => `
  document.getElementById("${id}").click();
  for (let i = 0; i < 3000 && (document.getElementById("app").dataset.busy === "1" || i < 3); i++) await new Promise((r) => setTimeout(r, 100));`;

// The engine's pictures land once the GPU has drawn them, on a slow one well after any fixed
// wait: changedFrom(look, from) waits until look() differs from what it was (up to 8 s; false
// if it never does), steadyOf(look) until it stops changing.
const PICTURES = `
  const changedFrom = async (look, from) => { for (let i = 0; i < 80; i++) { if (look() !== from) return true; await new Promise((r) => setTimeout(r, 100)); } return look() !== from; };
  const steadyOf = async (look) => { let a = look(); for (let i = 0; i < 60; i++) { await new Promise((r) => setTimeout(r, 150)); const b = look(); if (b === a) return b; a = b; } return a; };`;

try {
  const ready = await evaluate(`
    // the page may not have loaded yet
    for (let i = 0; i < 600 && !/^ready/.test(document.getElementById("status")?.textContent || "") && !document.getElementById("status")?.classList.contains("err"); i++) await new Promise((r) => setTimeout(r, 100));
    return { status: document.getElementById("status").textContent, adapter: document.getElementById("adapter").textContent };`);
  check("the app starts on WebGPU", /^ready/.test(ready.status), `${ready.status} on ${ready.adapter}`);
  if (!/^ready/.test(ready.status)) throw new Error("no WebGPU: " + ready.status);

  // the example: the module reads the HDF5 scan and the master pattern itself
  const opened = await evaluate(`${job("btn-example")}
    const s = window.ze.scan, g = window.ze.geometry;
    return { s, pc: g.pc, phases: window.ze.phases, status: document.getElementById("status").textContent };`);
  check("the example opens", opened.s.rows === 55 && opened.s.cols === 75 && opened.s.patH === 60 && opened.s.format === "kikuchipy h5ebsd" && opened.phases.length === 1 && opened.phases[0].laue === "m-3m",
    `${opened.s.format}, ${opened.s.rows} × ${opened.s.cols}, phase ${opened.phases[0]?.name} (${opened.phases[0]?.pointGroupName})`);
  const pcFile = opened.pc;

  // the example's file stores no quality map (its kind dimmed), so the map is its patterns'
  // contrast, by itself; the steps are tabs
  const seen = await evaluate(`
    for (let i = 0; i < 300 && !/overview:/.test(document.getElementById("log").textContent); i++) await new Promise((r) => setTimeout(r, 100));
    const shown = () => [...document.querySelectorAll("#panels .panel")].filter((p) => !p.hidden).map((p) => p.dataset.tab).join();
    const before = shown();
    document.getElementById("tab-index").click();
    return { overview: (/overview: [^\\n]*/.exec(document.getElementById("log").textContent) || [""])[0], before, after: shown(), done: document.getElementById("tab-data").dataset.done,
      kind: document.querySelector("#map-kind [aria-pressed=true]").dataset.kind, quality: document.querySelector('#map-kind [data-kind="quality"]').disabled, stage: document.getElementById("pat-stage").value };`);
  check("with no stored quality map, the map is every pattern's contrast", /overview: 4,125 patterns/.test(seen.overview) && seen.kind === "contrast" && seen.quality && seen.stage === "filtered", `${seen.overview}; ${seen.kind}, the pattern ${seen.stage}`);
  check("the steps are tabs, one panel at a time", seen.before === "data" && seen.after === "index" && seen.done === "1", `${seen.before} → ${seen.after}`);

  // before anything is fitted or indexed, the selected pattern is indexed on the spot
  const now = await evaluate(`
    for (let i = 0; i < 200 && !/on the spot/.test(document.getElementById("pat-facts").textContent); i++) await new Promise((r) => setTimeout(r, 100));
    return { facts: document.getElementById("pat-facts").textContent, sim: document.getElementById("pat-sim").width };`);
  check("a pattern nothing has indexed is indexed on the spot", /fromon the spot · L \d+/.test(now.facts) && /NCC0\.\d+/.test(now.facts) && now.sim === 60, now.facts);

  // the fits, from a wrong pattern centre
  const fits = await evaluate(`
    document.getElementById("tab-geometry").click();
    window.ze.setGeometry({ pc: [0.50, 0.30, 0.55] });
    let t0 = performance.now();
    ${job("btn-fit-pc")}
    const vote = { pc: window.ze.geometry.pc, s: (performance.now() - t0) / 1000, votes: window.ze.pcScores().shape };
    // the votes view: every tier of the search, its slices side by side; a click moves the cross-hair
    const grids = [...document.querySelectorAll("#votes-levels button")];
    grids[0].click();
    const all = document.getElementById("votes-all");
    const r = all.getBoundingClientRect();
    const before = document.getElementById("votes-readout").textContent;
    all.dispatchEvent(new MouseEvent("click", { clientX: r.left + (0.5 / all.width) * r.width, clientY: r.top + (8.5 / all.height) * r.height, bubbles: true }));
    // the slices show the ballots' density, or the mean correlation
    const shows = () => document.getElementById("votes-all").getContext("2d").getImageData(0, 0, 9, 9).data.join();
    const asBallots = shows();
    document.querySelector('#votes-what [data-what="mean"]').click();
    vote.what = { differ: asBallots !== shows(), said: document.getElementById("votes-readout").textContent.split("\\n").pop() };
    document.querySelector('#votes-what [data-what="ballots"]').click();
    // the patterns' own favourites are an overlay to ask for: off as the app opens
    const pats = document.getElementById("votes-pats");
    const marksOff = document.querySelectorAll("#votes-all-over circle").length + (pats.checked ? 1000 : 0);
    pats.click();
    vote.view = { marksOff, grids: grids.length, every: all.width, moved: before !== document.getElementById("votes-readout").textContent,
      marks: document.querySelectorAll("#votes-all-over circle").length, readout: document.getElementById("votes-readout").textContent.split("\\n")[1] };
    // through the volume: the slider under a slice steps along its third axis; every slice
    // along an axis shows side by side
    pats.click();
    const cap = () => document.getElementById("votes-all-cap").textContent;
    const slide = document.getElementById("votes-all-slide");
    const at0 = cap();
    slide.value = String((+slide.value + 1) % (+slide.max + 1));
    slide.dispatchEvent(new Event("input"));
    const at1 = cap();
    all.parentElement.dispatchEvent(new WheelEvent("wheel", { deltaY: 120, bubbles: true, cancelable: true }));
    const at2 = cap();
    document.querySelector('#votes-mode [data-mode="y"]').click();
    const alongY = cap();
    document.querySelector('#votes-mode [data-mode="z"]').click();
    vote.volume = { slid: at0 !== at1, scrolled: at1 !== at2, steps: +slide.max + 1, every: all.width, shown: all.getBoundingClientRect().width > 50, cap: at1, alongY };
    grids[grids.length - 1].click();
    t0 = performance.now();
    ${job("btn-fit-plane")}
    // the plane of source points: each fit pattern's own, and the plane through them, in a view of their own
    ${KV}
    const plane = { pc: window.ze.geometry.pc, s: (performance.now() - t0) / 1000, readout: kvOf("fit-readout", "plane-said"), kind: window.ze.geometry.planeKind,
      said: document.getElementById("plane-state").textContent, shown: !document.getElementById("dock-plane").hidden && document.getElementById("plane-canvas").width > 40,
      points: window.ze.planePoints().cells.length, cap: document.getElementById("dock-meta").textContent };
    document.querySelector('#dock-kind [data-dock="votes"]').click();
    // the plane fit moved the pattern centre: the slices cut through it again
    const cross = /cross-hair\\s+([\\d.]+) ([\\d.]+) ([\\d.]+)/.exec(document.getElementById("votes-readout").textContent).slice(1).map(Number);
    const follow = { cross, following: document.getElementById("votes-follow").disabled, grid: document.querySelector("#votes-levels [aria-pressed=true]").textContent };
    // the whole fit by itself, from a pattern centre put well off
    window.ze.setGeometry({ pc: [plane.pc[0] + 0.03, plane.pc[1] - 0.03, plane.pc[2] + 0.02] });
    t0 = performance.now();
    ${job("btn-fit-auto")}
    const auto = { pc: window.ze.geometry.pc, rot: window.ze.geometry.rot, px: window.ze.geometry.pxUm, s: (performance.now() - t0) / 1000, readout: kvOf("fit-readout", "plane-said"),
      grids: document.querySelectorAll("#votes-levels button").length, kind: window.ze.geometry.planeKind,
      // the plane's view came up by itself
      shown: !document.getElementById("dock-plane").hidden && document.getElementById("plane-canvas").width > 40 };
    document.querySelector('#dock-kind [data-dock="votes"]').click();
    await new Promise((r) => setTimeout(r, 50));
    const space = document.getElementById("votes-3d");
    const ink = () => { const d = space.getContext("2d").getImageData(0, 0, space.width, space.height).data; let n = 0, h = 0; for (let i = 0; i < d.length; i += 4) { if (d[i] + d[i + 1] + d[i + 2] > 60) n++; h = (h * 31 + d[i + 1]) | 0; } return [n, h]; };
    const still = ink();
    const box = space.getBoundingClientRect();
    space.dispatchEvent(new MouseEvent("mousedown", { button: 0, clientX: box.left + 40, clientY: box.top + 40, bubbles: true }));
    window.dispatchEvent(new MouseEvent("mousemove", { clientX: box.left + 110, clientY: box.top + 70 }));
    window.dispatchEvent(new MouseEvent("mouseup", { clientX: box.left + 110, clientY: box.top + 70 }));
    auto.volume = { lit: still[0], rotated: ink()[1] !== still[1] };
    // the pattern and its simulation in one frame, either side of a bar that drags
    const cmpSel = document.getElementById("pat-cmp");
    cmpSel.value = "split";
    cmpSel.dispatchEvent(new Event("change"));
    // (the bar shows once the pattern's simulation is drawn: on a slow GPU, well after the change)
    const wipe = document.getElementById("pat-wipe"), cmp = document.getElementById("pat-cmp-well");
    for (let t = 0; t < 100 && wipe.hidden; t++) await new Promise((r) => setTimeout(r, 100));
    await new Promise((r) => setTimeout(r, 100));
    const wipe0 = wipe.getBoundingClientRect().left, cb = cmp.getBoundingClientRect();
    cmp.dispatchEvent(new MouseEvent("mousedown", { button: 0, clientX: cb.left + cb.width * 0.3, clientY: cb.top + cb.height / 2, bubbles: true }));
    window.dispatchEvent(new MouseEvent("mouseup", {}));
    auto.split = { shown: !wipe.hidden, moved: Math.abs(wipe.getBoundingClientRect().left - wipe0) > 5, cap: cmpSel.value };
    cmpSel.value = "diff";
    cmpSel.dispatchEvent(new Event("change"));
    // the static background, in the Patterns step's background view: the file's, then none
    document.getElementById("tab-patterns").click();
    document.querySelector('#dock-kind [data-dock="bg"]').click();
    const bgc = document.getElementById("bg-static"), bgCap = () => document.getElementById("bg-static-cap").textContent;
    const sb = document.querySelector('.fields[data-group="bgstatic"] select');
    const sb0 = sb.value;
    sb.value = "file";
    sb.dispatchEvent(new Event("change"));
    for (let i = 0; i < 100 && !/the file's/.test(bgCap()); i++) await new Promise((r) => setTimeout(r, 50));
    auto.background = { cap: bgCap(), drawn: bgc.width > 1 };
    sb.value = "none";
    sb.dispatchEvent(new Event("change"));
    for (let i = 0; i < 100 && !/none/.test(bgCap()); i++) await new Promise((r) => setTimeout(r, 50));
    auto.background.none = /none/.test(bgCap()) && bgc.width === 1;
    sb.value = sb0;
    sb.dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 100));
    document.getElementById("tab-geometry").click();
    // the region of interest, drawn on the map with its tool, and cleared
    document.getElementById("btn-roi").click();
    const mapc = document.getElementById("map"), mr = mapc.getBoundingClientRect();
    mapc.dispatchEvent(new MouseEvent("mousedown", { button: 0, clientX: mr.left + mr.width * 0.2, clientY: mr.top + mr.height * 0.2, bubbles: true }));
    window.dispatchEvent(new MouseEvent("mousemove", { clientX: mr.left + mr.width * 0.6, clientY: mr.top + mr.height * 0.6 }));
    window.dispatchEvent(new MouseEvent("mouseup", { clientX: mr.left + mr.width * 0.6, clientY: mr.top + mr.height * 0.6 }));
    await new Promise((r) => setTimeout(r, 100));
    auto.roi = { w: window.ze.settings.roi_w, h: window.ze.settings.roi_h, said: document.getElementById("roi-text").textContent, toolOff: document.getElementById("btn-roi").getAttribute("aria-pressed") === "false" };
    document.getElementById("btn-roi-clear").click();
    await new Promise((r) => setTimeout(r, 100));
    auto.roi.cleared = window.ze.settings.roi_w === 0 && document.getElementById("btn-roi-clear").hidden;
    // back to one pattern centre and the scan's steps
    document.getElementById("btn-geo-plane").click();
    await new Promise((r) => setTimeout(r, 150));
    auto.dropped = window.ze.geometry.planeKind;
    // the detector's pixel size: typed in, and cleared back to the scan's own
    const px = document.querySelector('#geometry-fields input[data-geo="pxUm"]');
    px.value = "500";
    px.dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 150));
    auto.pixel = { typed: window.ze.geometry.pxUm, said: document.getElementById("px-src").textContent };
    px.value = "";
    px.dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 150));
    auto.pixel.cleared = window.ze.geometry.pxUm;
    auto.pixel.shown = +px.value;
    // What follows compares the indexed orientations with kikuchipy's, which were refined with
    // the detector at its nominal attitude: the plane's sample frame is the nominal one unless
    // it is asked to follow the plane.
    auto.rotation = window.ze.geometry.rot.map((v) => (v * 180) / Math.PI);
    return { vote, plane, auto, follow };`);
  const err = (pc) => Math.max(...pc.map((v, i) => Math.abs(v - pcFile[i])));
  check("Fit pattern centre votes near the scan's centre", err(fits.vote.pc) < 0.008, `${fits.vote.pc.map((v) => v.toFixed(4)).join(" ")} (${err(fits.vote.pc).toFixed(4)} off) in ${fits.vote.s.toFixed(1)} s`);
  check("the votes view shows how the search went", fits.vote.view.grids >= 3 && fits.vote.view.every > 9 && fits.vote.view.moved && fits.vote.view.marks > 0 && fits.vote.view.marksOff === 0,
    `${fits.vote.view.grids} tiers, slices ${fits.vote.view.every} cells across, ${fits.vote.view.marks} candidates some pattern prefers; ${fits.vote.view.readout}`);
  check("the volume shows the ballots that chose, or the mean correlation", fits.vote.what.differ && /^ballots\s+\d+ \/ \d+ at the winner$/.test(fits.vote.what.said), fits.vote.what.said);
  check("its volume can be gone through slice by slice", fits.vote.volume.slid && fits.vote.volume.scrolled && fits.vote.volume.steps === 5 && fits.vote.volume.every > 9 && fits.vote.volume.shown && /^y [\d.]+ · \d+ \/ \d+$/.test(fits.vote.volume.alongY),
    `${fits.vote.volume.steps} slices along z by the slider and the wheel (${fits.vote.volume.cap.trim()}); every z side by side, ${fits.vote.volume.every} cells across`);
  const off = Math.max(...fits.follow.cross.map((v, i) => Math.abs(v - fits.plane.pc[i])));
  check("the slices follow the pattern centre a fit moves", fits.follow.following && off < 0.006,
    `after Fit plane: cross-hair ${fits.follow.cross.join(" ")} in grid ${fits.follow.grid}, ${off.toFixed(4)} from the pattern centre`);
  check("Fit plane fits the plane of source points and shows it", err(fits.plane.pc) < 0.004 && fits.plane.kind === 1 && fits.plane.shown && fits.plane.points > 100 && fits.plane.readout.model === "affine" && /^[\d,]+ \/ [\d,]+$/.test(fits.plane.readout.used)
    && /^[+−][\d.]+° ± [\d.]+°$/.test(fits.plane.readout.tilt) && /^[\d.]+ [\d.]+ [\d.]+$/.test(fits.plane.readout.scatter) && fits.plane.said === "affine plane" && /^affine plane\s+·\s+[\d,]+ \/ [\d,]+ patterns/.test(fits.plane.cap),
    `${fits.plane.pc.map((v) => v.toFixed(5)).join(" ")} (${err(fits.plane.pc).toFixed(5)} from kikuchipy's) in ${fits.plane.s.toFixed(2)} s; ${fits.plane.points} points; ${["model", "used", "NCC", "tilt"].map((k) => `${k} ${fits.plane.readout[k]}`).join("; ")}`);
  // the pattern centre the file gave beside the fitted one, and in the pattern pane the
  // simulation under either or the two in turn (a click on it holds one, then switches); the
  // geometry in use stays
  const flick = await evaluate(`
    document.getElementById("tab-geometry").click();
    const before = window.ze.geometry.pc.join();
    const sel = document.getElementById("pat-sim-show"), tagEl = document.getElementById("pat-sim-tag");
    const pick = (v) => { sel.value = v; sel.dispatchEvent(new Event("change")); };
    pick("flicker");
    const tag = () => (tagEl.hidden ? "" : tagEl.textContent);
    const said = new Set();
    for (let i = 0; i < 300 && said.size < 2; i++) {
      if (tag()) said.add(tag());
      await new Promise((r) => setTimeout(r, 100));
    }
    document.getElementById("pat-sim-well").click();
    const held = sel.value, heldTag = tagEl.hidden;
    await new Promise((r) => setTimeout(r, 900));
    const still = sel.value;
    document.getElementById("pat-sim-well").click();
    const switched = sel.value;
    const facts = document.getElementById("pat-facts").textContent;
    pick("now");
    document.getElementById("tab-data").click();
    return { said: [...said], table: document.getElementById("pc-grid").innerText, facts, same: window.ze.geometry.pc.join() === before,
      hold: (held === "file" || held === "now") && heldTag && still === held && switched === (held === "file" ? "now" : "file") };`);
  check("the file's pattern centre and the fitted one side by side, and the pattern's simulation under either", /file/.test(flick.table) && /current/.test(flick.table) && /Δ/.test(flick.table)
    && flick.said.length === 2 && flick.hold && flick.same && /NCC0\.\d+NCC file PC0\.\d+/.test(flick.facts),
    `${flick.said.join(" / ")}; ${flick.facts.slice(0, 60)}`);

  // (the scan's file gives the detector's pixel: 70 µm binned by 8)
  const autoSaid = fits.auto.readout;
  check("Auto fit geometry is the vote, then the plane", err(fits.auto.pc) < 0.004 && fits.auto.grids >= 3 && fits.auto.px === 560 && fits.auto.shown && fits.auto.kind === 1 && fits.auto.dropped === 0
    && /^[\d.]+ [\d.]+ [\d.]+$/.test(autoSaid.vote) && autoSaid.model === "affine" && /^centre [\d.]+ line [\d.]+ plane 1\.00$/.test(autoSaid.misfit) && fits.auto.rotation.every((v) => v === 0),
    `from 0.03 off: ${fits.auto.pc.map((v) => v.toFixed(5)).join(" ")} (${err(fits.auto.pc).toFixed(5)} from kikuchipy's), in ${fits.auto.s.toFixed(2)} s; vote ${autoSaid.vote}; ${autoSaid.model}, misfit ${autoSaid.misfit}`);
  check("the detector's pixel size can be typed in, and cleared", fits.auto.pixel.typed === 500 && fits.auto.pixel.said === "typed" && fits.auto.pixel.cleared === 560 && fits.auto.pixel.shown === 560,
    `${fits.auto.pixel.said}; cleared: ${fits.auto.pixel.cleared} µm`);
  check("the pattern centre's volume can be rotated", fits.auto.volume.lit > 200 && fits.auto.volume.rotated, `${fits.auto.volume.lit} pixels lit; a drag redraws it`);
  check("the pattern and its simulation split by a bar", fits.auto.split.shown && fits.auto.split.moved && fits.auto.split.cap === "split", fits.auto.split.cap);
  check("the static background shows in the background view (and none when none is subtracted)", fits.auto.background.drawn && /static background · the file's/.test(fits.auto.background.cap) && fits.auto.background.none, fits.auto.background.cap);
  check("the region of interest is drawn on the map, and cleared", fits.auto.roi.w > 5 && fits.auto.roi.h > 5 && fits.auto.roi.toolOff && /region \d+ × \d+/.test(fits.auto.roi.said) && fits.auto.roi.cleared, fits.auto.roi.said);

  // index, against the orientations kikuchipy refined
  const idx = await evaluate(`
    const banner = document.getElementById("status");
    let eta = "";
    const observer = new MutationObserver(() => { if (banner.textContent.includes(" left")) eta = banner.textContent; });
    observer.observe(banner, { childList: true });
    const t0 = performance.now();
    ${job("btn-index")}
    observer.disconnect();
    const secs = (performance.now() - t0) / 1000;
    const R = window.ze.results();
    const ref = new Float32Array(await (await fetch("./presets/nickel/reference_quaternions.f32")).arrayBuffer());
    const dis = [];
    let n = 0, ncc = 0;
    for (let i = 0; i < R.phase.length; i++) {
      if (R.phase[i] < 0) continue;
      n++; ncc += R.ncc[i];
      dis.push(window.ze.disorientation(0, R.quaternions.subarray(4 * i, 4 * i + 4), ref.subarray(4 * i, 4 * i + 4)) * 180 / Math.PI);
    }
    dis.sort((a, b) => a - b);
    const ang = new TextDecoder().decode(window.ze.exportText("ang")).split("\\n").filter((l) => l && !l.startsWith("#"));
    const map = window.ze.map("ipf_z");
    return { n, ncc: ncc / n, median: dis[dis.length >> 1], within3: dis.filter((d) => d < 3).length / dis.length, secs, eta, finalStatus: banner.textContent, ang: ang.length, map: map.length,
      kind: document.querySelector("#map-kind [aria-pressed=true]").dataset.kind, stats: window.ze.stats(),
      key: { w: document.querySelector("#map-legend canvas")?.width || 0, names: [...document.querySelectorAll("#map-legend .key span")].map((e) => e.textContent).join(" ") } };`);
  check("Index covers the map", idx.n === 4125 && idx.kind === "ipf" && idx.map === 4125 * 4, `${idx.n} patterns in ${idx.secs.toFixed(2)} s (${(idx.n / idx.secs).toFixed(0)} patterns/s)`);
  check("indexing shows an estimate until the job finishes", /~[0-9]+ (s|min|h).* left/.test(idx.eta) && !idx.finalStatus.includes(" left"), idx.eta);
  check("the orientations are the ones kikuchipy refined", idx.median < 0.6 && idx.within3 > 0.97 && idx.ncc > 0.45, `median ${idx.median.toFixed(3)}° apart, within 3°: ${(100 * idx.within3).toFixed(1)} %, mean NCC ${idx.ncc.toFixed(3)}`);
  check("the export has every cell", idx.ang === 4125, `${idx.ang} lines`);
  check("the map says what its colours mean", idx.key.w > 20 && idx.key.names === "001 101 111", `an inverse pole figure key ${idx.key.w} px wide, corners ${idx.key.names}`);
  // the frame the exports write in: the engine's own, named beside the export buttons (the
  // example stores no orientations of its own to find another); kikuchipy's orientations found
  // in it; one set by hand written into the .ctf and found again from it, no misorientation left,
  // the .ang unchanged by it
  const fr = await evaluate(`
    const ze = window.ze;
    const readout0 = document.getElementById("frame-readout").textContent;
    const fileOff = document.getElementById("frame-pick").options[1].disabled;
    const ref = new Float32Array(await (await fetch("./presets/nickel/reference_quaternions.f32")).arrayBuffer());
    const euler = [], zeros = [];
    for (let i = 0; i < ref.length / 4; i++) { euler.push(...ze.reduced(0, ref.subarray(4 * i, 4 * i + 4)).euler); zeros.push(0); }
    const kik = await ze.identifyFrame(euler, zeros);
    const ang0 = new TextDecoder().decode(ze.exportText("ang"));
    ze.frame = { axes: [2, -1, 3], active: true, crystal: "x_a_z_cstar" };
    const sameAng = new TextDecoder().decode(ze.exportText("ang")) === ang0 && ang0.includes("# FRAME: X +x Y +y Z +z, passive, X||a Z||c*");
    const lines = new TextDecoder().decode(ze.exportText("ctf")).split("\\n");
    const line = lines.find((l) => l.startsWith("Prj"));
    const rows = lines.slice(lines.findIndex((l) => l.startsWith("Phase\\tX")) + 1).filter(Boolean).map((l) => l.split("\\t").map(Number));
    ze.frame = null;
    const back = await ze.identifyFrame(rows.flatMap((r) => r.slice(5, 8).map((a) => a * Math.PI / 180)), rows.map((r) => (r[0] === 0 ? -1 : r[0])));
    const pick = document.getElementById("frame-pick");
    pick.value = "engine";
    pick.dispatchEvent(new Event("change"));
    // an .h5oina is made only from an Oxford acquisition: not from this one
    let h5oina = "";
    try { await ze.exportH5oina(); } catch (e) { h5oina = String(e.message || e); }
    return { readout0, fileOff, sameAng, kik: { axes: kik.frame.axes, median: kik.median_deg, mis: Math.hypot(...kik.misorientation) * 180 / Math.PI }, line, back: { axes: back.frame.axes, active: back.frame.active, mis: Math.hypot(...back.misorientation), median: back.median_deg }, after: ze.frame.text,
      h5oina, h5oinaOff: document.getElementById("btn-h5oina").disabled };`);
  check("the exports' frame is named, found from orientations, and written into the .ctf, not the .ang",
    /^frameX \+x Y \+y Z \+z, passive, X\|\|a Z\|\|c\*$/.test(fr.readout0) && fr.fileOff && fr.kik.axes.join() === "1,2,3" && fr.kik.median < 0.6 && fr.kik.mis < 0.3
    && /frame X \+y Y -x Z \+z, active, X\|\|a\* Z\|\|c$/.test(fr.line) && fr.sameAng
    && fr.back.axes.join() === "2,-1,3" && fr.back.active && fr.back.mis < 1e-4 && fr.back.median < 0.01 && fr.after === "X +x Y +y Z +z, passive, X||a Z||c*"
    && /NotAnOxfordAcquisition/.test(fr.h5oina) && fr.h5oinaOff, JSON.stringify(fr));
  // the kikuchipy h5ebsd: an HDF5 file whose end is every pattern as the scan stores it, the
  // same whatever frame the .ctf is written in (kikuchipy's is the format's own)
  const h5 = await evaluate(`
    const ze = window.ze;
    let pieces = 0;
    const plain = new Uint8Array(await (await ze.exportH5ebsd(() => pieces++)).arrayBuffer());
    ze.frame = { axes: [2, -1, 3], active: true, crystal: "x_a_z_cstar" };
    const framed = new Uint8Array(await (await ze.exportH5ebsd()).arrayBuffer());
    ze.frame = null;
    const n = 4125, pb = 60 * 60;
    const last = await ze.pattern(n - 1, "stored", true);
    const tail = plain.subarray(plain.length - pb);
    const text = new TextDecoder("latin1").decode(plain.subarray(0, plain.length - n * pb));
    return { sig: [...plain.subarray(0, 8)].join(), eof: Number(new DataView(plain.buffer).getBigUint64(28, true)), size: plain.length, head: plain.length - n * pb,
      lastAsStored: [...tail].every((v, i) => v === last[i]), sameFramed: framed.length === plain.length && framed.every((v, i) => v === plain[i]), pieces,
      names: ["kikuchipy", "orix", "Scan 1", "patterns", "crystal_map", "pcx", "static_background", "scores", "Ni_master_20kV", "m-3m"].filter((w) => !text.includes(w)),
      enabled: !document.getElementById("btn-h5").disabled };`);
  check("the .h5 is a kikuchipy h5ebsd: its header, then every pattern as stored",
    h5.sig === "137,72,68,70,13,10,26,10" && h5.eof === h5.size && h5.head > 0 && h5.head < 2e6 && h5.lastAsStored && h5.sameFramed && h5.pieces >= 1 && !h5.names.length && h5.enabled,
    `${(h5.size / 1e6).toFixed(2)} MB, ${(h5.head / 1e3).toFixed(0)} kB before the patterns, in ${h5.pieces} piece(s)${h5.names.length ? `; missing ${h5.names.join(", ")}` : ""}`);
  // the File menu: its items, the theme (the chrome light, the wells as they were), and the
  // conventions drawn, the scan's own among them
  const menu = await evaluate(`
    const btn = document.getElementById("btn-file"), list = document.getElementById("file-menu-list");
    btn.click();
    await new Promise((r) => setTimeout(r, 50));
    const opened = !list.hidden && btn.getAttribute("aria-expanded") === "true";
    const items = [...list.querySelectorAll('[role="menuitem"]')].map((b) => b.textContent.trim());
    document.querySelector('#theme-pick [data-theme="light"]').click();
    const light = document.documentElement.dataset.theme;
    const bg = (el) => getComputedStyle(el).backgroundColor;
    const lit = { body: bg(document.body), rail: bg(document.getElementById("rail")), well: bg(document.getElementById("map-well")) };
    document.querySelector('#theme-pick [data-theme="dark"]').click();
    const dark = document.documentElement.dataset.theme, darkBody = bg(document.body);
    document.getElementById("btn-conventions").click();
    await new Promise((r) => setTimeout(r, 100));
    const dlg = document.getElementById("conv-dialog");
    const out = { opened, items, light, lit, dark, darkBody, closed: list.hidden, open: dlg.open, entries: [...document.querySelectorAll("#conv-list button")].map((b) => b.dataset.key),
      first: document.querySelector('#conv-list [aria-selected="true"]').dataset.key, scanKv: document.getElementById("conv-kv").innerText };
    // no two of the drawing's labels on each other, in any convention
    const overlaps = () => {
      const b = [...document.querySelectorAll("#conv-lab text")].map((t) => t.getBBox());
      let n = 0;
      for (let i = 0; i < b.length; i++) for (let j = i + 1; j < b.length; j++) if (b[i].x < b[j].x + b[j].width - 1 && b[j].x < b[i].x + b[i].width - 1 && b[i].y < b[j].y + b[j].height - 1 && b[j].y < b[i].y + b[i].height - 1) n++;
      return n;
    };
    out.overlaps = {};
    for (const key of ["scan", "engine", "oxford", "bruker", "edax", "emsoft"]) { document.querySelector('#conv-list [data-key="' + key + '"]').click(); out.overlaps[key] = overlaps(); }
    document.querySelector('#conv-list [data-key="oxford"]').click();
    out.oxKv = document.getElementById("conv-kv").innerText;
    out.axes = [...document.querySelectorAll("#conv-lab .cv-axis")].length;
    out.labels = [...document.querySelectorAll("#conv-lab .cv-label")].map((e) => e.textContent).filter((s) => /^[XYZ]$/.test(s)).join("");
    dlg.close();
    out.after = dlg.open;
    return out;`);
  check("the File menu opens, sets the theme and draws the conventions",
    menu.opened && menu.items.join("|") === "Open scan…|Open the example|Add master pattern…|Save project .json|View conventions…"
    && menu.light === "light" && menu.lit.body === "rgb(243, 243, 245)" && menu.lit.rail === "rgb(233, 233, 236)" && menu.lit.well === "rgb(10, 10, 11)"
    && menu.dark === "dark" && menu.darkBody === "rgb(14, 14, 16)" && menu.closed && menu.open && !menu.after
    && menu.entries.join() === "scan,engine,oxford,bruker,edax,emsoft" && menu.first === "scan" && /not identified/.test(menu.scanKv) && /from top ÷ height/.test(menu.scanKv)
    && /X \+y · Y −x · Z \+z/.test(menu.oxKv) && /from bottom ÷ width/.test(menu.oxKv) && /X ∥ a\*, Z ∥ c/.test(menu.oxKv) && menu.axes === 3 && menu.labels === "XYZ" && Object.values(menu.overlaps).every((n) => n === 0),
    JSON.stringify(menu));
  // the menus' places: the File menu (three bars) left of the name; .h5oina and the project's
  // .json under the export's "other"; the methods listed hybrid first, the method's own parameters under it, swapped as it changes; the sweeps under Advanced
  const ui = await evaluate(`
    const row = document.querySelector(".brand-row");
    const order = [...row.children].map((c) => c.id || c.className);
    const bars = !!document.querySelector("#btn-file use[href='#i-menu']") && document.getElementById("btn-file").textContent.trim() === "";
    const more = document.getElementById("export-more-list");
    const inMore = more.contains(document.getElementById("btn-h5oina")) && more.contains(document.getElementById("btn-json"));
    const shown = () => [...document.querySelectorAll('.fields[data-group="index"] .field')].filter((f) => !f.hidden).map((f) => f.dataset.key).join();
    const pick = async (v) => { const sel = document.querySelector('.field[data-key="method"] select'); sel.value = v; sel.dispatchEvent(new Event("change")); await new Promise((r) => setTimeout(r, 200)); return shown(); };
    const listed = [...document.querySelectorAll('.field[data-key="method"] select option')].map((o) => o.value).join();
    const methods = { hybrid: shown(), spherical: await pick("spherical"), pca: await pick("pca"), dictionary: await pick("dictionary") };
    await pick("hybrid");
    const adv = document.getElementById("index-advanced");
    return { order, bars, inMore, moreHidden: more.hidden, listed, methods, sweepsInAdvanced: adv.contains(document.querySelector('.field[data-key="sweeps"]')),
      noSweepsSection: ![...document.querySelectorAll(".sub > summary")].some((s) => s.textContent.trim() === "Sweeps"),
      noKeySection: ![...document.querySelectorAll(".sub > summary")].some((s) => s.textContent.trim() === "IPF key"), method: window.ze.settings.method };`);
  check("the menus and the method's parameters are where they belong",
    ui.order[0] === "file-menu" && ui.order[1] === "brand" && ui.bars && ui.inMore && ui.moreHidden
    && ui.listed === "hybrid,spherical,pca,dictionary" && ui.methods.spherical === "method,bandwidth" && ui.methods.dictionary === "method,dict_grid,dict_antialias" && ui.methods.pca === "method,dict_grid,dict_antialias,pca_components,pca_epochs" && ui.methods.hybrid === "method,hybrid_spacing_deg,dict_antialias,hybrid_angles,hybrid_frequencies"
    && ui.sweepsInAdvanced && ui.noSweepsSection && ui.noKeySection && ui.method === "hybrid", JSON.stringify(ui));
  // another colouring from the Index tab: the map and its key follow it
  const keyed = await evaluate(`
    const before = window.ze.map("ipf_z").join().length;
    const pick = async (v) => { const sel = [...document.querySelectorAll("select")].find((s) => [...s.options].some((o) => o.value === "perfect_rotation")); sel.value = v; sel.dispatchEvent(new Event("change")); await new Promise((r) => setTimeout(r, 300)); };
    const c0 = document.getElementById("map").getContext("2d").getImageData(0, 0, 75, 55).data.join();
    await pick("perfect_rotation");
    const c1 = document.getElementById("map").getContext("2d").getImageData(0, 0, 75, 55).data.join();
    const out = { changed: c0 !== c1, setting: window.ze.settings.ipf_colors, w: document.querySelector("#map-legend canvas")?.width || 0,
      names: [...document.querySelectorAll("#map-legend .key span")].map((e) => e.textContent).join(" "), lambdas: document.querySelectorAll('.field[data-key="ipf_lightness"], .field[data-key="ipf_gray"]').length + ("ipf_lightness" in window.ze.settings) + ("ipf_gray" in window.ze.settings) };
    await pick("classic");
    out.back = [...document.querySelectorAll("#map-legend .key span")].map((e) => e.textContent).join(" ");
    return out;`);
  check("the colours can be the paper's, by orientation", keyed.changed && keyed.setting === "perfect_rotation" && keyed.w > 20 && keyed.names === "001 101 111 011" && keyed.back === "001 101 111" && keyed.lambdas === 0,
    `the key's corners ${keyed.names}; its gradients the paper's, not settings`);

  // a toy scan made from the master loaded: it replaces the scan, indexes, and is checked against its own answer
  const toy = await evaluate(`
    const geo = window.ze.geometry, set = { ...window.ze.settings };
    document.getElementById("tab-data").click();
    window.ze.configure({ toy_seed: 3, toy_rows: 24, toy_cols: 32, toy_grains: 9, toy_counts: 20 });
    const enabled = !document.getElementById("btn-toy").disabled;
    ${job("btn-toy")}
    const scan = window.ze.scan, meta = document.getElementById("scan-meta").textContent;
    document.getElementById("tab-index").click();
    ${job("btn-index")}
    const said = [...document.querySelectorAll("#index-readout dd")].map((d) => d.textContent).find((t) => /median/.test(t)) || "";
    const out = { enabled, rows: scan.rows, cols: scan.cols, meta, said, median: +(/median ([\\d.]+)°/.exec(said) || [0, 99])[1] };
    return out;`);
  check("a toy scan can be made from the masters and indexed against its answer", toy.enabled && toy.rows === 24 && toy.cols === 32 && /toy scan, seed 3/.test(toy.meta) && toy.median < 0.5, `${toy.meta}; ${toy.said}`);
  // its noise measured from the scan (counted electrons: variance = mean), shown, and the patterns
  // read through the Anscombe transform
  const noise = await evaluate(`
    document.getElementById("tab-patterns").click();
    ${job("btn-noise")}
    const s = window.ze.settings;
    const kv = [...document.querySelectorAll("#noise-readout dt, #bg-readout dt")].map((d) => d.textContent).join(" ");
    const box = document.querySelector('.field[data-key="anscombe"] input');
    box.checked = true;
    box.dispatchEvent(new Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 300));
    const on = window.ze.settings.anscombe;
    const pat = await window.ze.pattern(5, "filtered");
    box.checked = false;
    box.dispatchEvent(new Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 300));
    // the background view draws it beside the static background and each pixel's noise against
    // its line; the master's smoothing says what it is
    document.querySelector('#dock-kind [data-dock="bg"]').click();
    const noiseCap = () => document.getElementById("bg-noise-cap").textContent;
    for (let i = 0; i < 100 && !/[0-9]/.test(noiseCap()); i++) await new Promise((r) => setTimeout(r, 100));
    const chart = document.getElementById("noise-chart");
    const cd = chart.getContext("2d").getImageData(0, 0, chart.width, chart.height).data;
    let lit = 0;
    for (let i = 0; i < cd.length; i += 4) if (cd[i] + cd[i + 1] + cd[i + 2] > 300) lit++;
    const view = { noise: noiseCap(), still: document.getElementById("bg-static-cap").textContent, map: document.getElementById("bg-noise").width, lit };
    // the weights the noise gives: under shot noise alone (counted electrons) the same for every
    // pixel the patterns light; the same under CLAHE
    const pick = document.getElementById("bg-map");
    pick.value = "weights";
    pick.dispatchEvent(new Event("change"));
    // (the weights' key starts at 0, the noise map's does not)
    for (let i = 0; i < 100 && !/^\\s*0\\.00\\s/.test(noiseCap()); i++) await new Promise((r) => setTimeout(r, 100));
    const wts = await window.ze.pattern(0, "weights");
    const lighted = [...wts].filter((v) => v > 0.05);
    const weights = { cap: noiseCap(), spread: Math.max(...lighted) - Math.min(...lighted), share: lighted.length / wts.length };
    const clahe = document.querySelector('.field[data-key="clahe"] input');
    clahe.checked = true;
    clahe.dispatchEvent(new Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 300));
    for (let i = 0; i < 100 && !/^\\s*0\\.00\\s/.test(noiseCap()); i++) await new Promise((r) => setTimeout(r, 100));
    weights.clahe = noiseCap();
    const under = await window.ze.pattern(0, "weights");
    weights.same = under.every((v, i) => v === wts[i]);
    weights.dim = document.querySelector('.field[data-key="noise_weights"]').dataset.off;
    clahe.checked = false;
    clahe.dispatchEvent(new Event("change", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 300));
    pick.value = "noise";
    pick.dispatchEvent(new Event("change"));
    const smooth = [...document.querySelectorAll("#angle-readout dt")].map((d) => d.textContent).join(" ");
    const n = window.ze.noise;
    return { a: n.a, b: n.b, set: s.noise_a, kv, on, finite: pat.every(Number.isFinite), off: !window.ze.settings.anscombe, view, smooth, weights };`);
  check("the noise is measured from the scan and the patterns read through the Anscombe transform",
    Math.abs(noise.a - 1) < 0.1 && Math.abs(noise.b) < 1 && noise.set === 0 && /var/.test(noise.kv) && /row σ/.test(noise.kv) && /averaged/.test(noise.kv) && noise.on && noise.finite && noise.off,
    `variance ${noise.a} × mean + ${noise.b} (counted electrons: 1 and 0), the setting left at ${noise.set}; ${noise.kv}`);
  check("the noise is drawn beside the static background, and the master's smoothing says what it is",
    /^\s*[\d.]+\s+[\d.]+$/.test(noise.view.noise) && /^static background · [\d,]+ patterns/.test(noise.view.still) && noise.view.map > 1 && noise.view.lit > 100 && /footprint/.test(noise.smooth) && /levels/.test(noise.smooth),
    `${noise.view.still}; ${noise.view.noise}; ${noise.view.lit} pixels of the curve; ${noise.smooth}`);
  check("the noise's weights: the same for every pixel under shot noise alone, and under CLAHE",
    /^\s*[\d.]+\s+[\d.]+$/.test(noise.weights.cap) && noise.weights.spread < 0.05 && noise.weights.share > 0.5 && /^\s*[\d.]+\s+[\d.]+$/.test(noise.weights.clahe) && noise.weights.same && noise.weights.dim !== "1",
    JSON.stringify(noise.weights));
  // back to the example for what follows
  await evaluate(`${job("btn-example")} return 1;`);
  await evaluate(`${job("btn-index")} return 1;`);

  // the same in two sweeps, then with the search on binned patterns and refinement at the stored size
  const again = () => evaluate(`
    const t0 = performance.now();
    ${job("btn-index")}
    const secs = (performance.now() - t0) / 1000;
    const R = window.ze.results();
    const ref = new Float32Array(await (await fetch("./presets/nickel/reference_quaternions.f32")).arrayBuffer());
    const dis = [];
    const bySweep = {};
    let ncc = 0;
    for (let i = 0; i < R.phase.length; i++) {
      ncc += R.ncc[i] / R.phase.length;
      bySweep[R.sweep[i]] = (bySweep[R.sweep[i]] || 0) + 1;
      dis.push(window.ze.disorientation(0, R.quaternions.subarray(4 * i, 4 * i + 4), ref.subarray(4 * i, 4 * i + 4)) * 180 / Math.PI);
    }
    dis.sort((a, b) => a - b);
    return { median: dis[dis.length >> 1], within3: dis.filter((d) => d < 3).length / dis.length, secs, bySweep, ncc, shape: window.ze.patternShape };`);
  // (sweeps climb the spherical correlation's bandwidth: the hybrid search, the default, has none)
  await evaluate(`${setField("method", "spherical")} ${setField("sweeps", 2)} return 1;`);
  const sw = await again();
  // (on a scan this small a pass is a third of a second, most of it the round trips of its 17
  // batches, which two sweeps make too: the sweeps' gain shows on large scans; six iterations
  // from bandwidth 32's starts, a median 2.4° off, leave about a fifth for the second sweep)
  check("two sweeps index it as one pass does", sw.median < 0.6 && sw.within3 > 0.965 && sw.bySweep[0] > 2900 && sw.bySweep[1] > 0 && sw.secs < 1.5 * idx.secs,
    `median ${sw.median.toFixed(3)}°, within 3°: ${(100 * sw.within3).toFixed(1)} %, accepted at bandwidth 32: ${sw.bySweep[0]}, at 64: ${sw.bySweep[1]}, never: ${sw.bySweep[-1] || 0}; ${sw.secs.toFixed(2)} s (one pass: ${idx.secs.toFixed(2)} s)`);
  // Tune speed: trials timed in the page; the settings it lands on show in the controls
  const tune = await evaluate(`
    const before = window.ze.settings.batch;
    ${job("btn-tune")}
    const said = (/tuned on .*?per second/.exec(document.getElementById("log").textContent) || [""])[0];
    const s = window.ze.settings;
    const shown = document.querySelector('.field[data-key="batch"] input').value;
    return { said, batch: s.batch, shown, before };`);
  check("Tune speed times a sample and sets the batch", tune.said.startsWith("tuned on") && String(tune.batch) === tune.shown, tune.said);
  await evaluate(`${setField("batch", 256)} ${setField("refine_pixels", 64)} ${setField("tile_mb", 256)} ${setField("wg_fft", 64)} ${setField("wg_refine", 64)} return 1;`);

  // averaged with their neighbours first (NLPAR): the pattern view shows the average, and
  // shows another when the averaging's settings change
  const look = `
    const run = async () => {
      await new Promise((r) => setTimeout(r, 150));
      for (let i = 0; i < 100 && !/averaged/.test(document.getElementById("pat-exp-cap").textContent); i++) await new Promise((r) => setTimeout(r, 100));
      await new Promise((r) => setTimeout(r, 400));
      const c = document.getElementById("pat-exp");
      return { px: Array.from(c.getContext("2d").getImageData(0, 0, c.width, c.height).data.filter((_, i) => i % 4 === 0)), cap: document.getElementById("pat-exp-cap").textContent,
        said: document.getElementById("nlpar-readout").textContent, shares: document.getElementById("pat-shares").hidden ? 0 : document.getElementById("pat-shares").width };
    };`;
  const pre = await evaluate(`${setField("sweeps", 1)} ${look}
    const c = document.getElementById("pat-exp");
    const plain = Array.from(c.getContext("2d").getImageData(0, 0, c.width, c.height).data.filter((_, i) => i % 4 === 0));
    ${setField("nlpar", true)}
    const on = await run();
    ${setField("nlpar_lambda", 1.4)}
    const wide = await run();
    ${setField("nlpar_lambda", 0.7)}
    ${setField("nlpar_radius", 1)}
    const small = await run();
    ${setField("nlpar_radius", 3)}
    const differ = (a, b) => a.reduce((n, v, i) => n + (v !== b[i]), 0) / a.length;
    return { on: differ(plain, on.px), lambda: differ(on.px, wide.px), radius: differ(on.px, small.px), cap: on.cap, said: on.said, saidWide: wide.said, shares: [on.shares, small.shares] };`);
  check("the pattern view shows the averaging, and follows its settings", pre.on > 0.3 && pre.lambda > 0.3 && pre.radius > 0.3 && /averaged 7 × 7/.test(pre.cap) && pre.shares.join() === "7,3" && /left/.test(pre.said) && pre.said !== pre.saidWide,
    `${pre.cap}: ${(100 * pre.on).toFixed(0)} % of its pixels changed; λ 0.7 → 1.4 changed ${(100 * pre.lambda).toFixed(0)} %, 7 × 7 → 3 × 3 ${(100 * pre.radius).toFixed(0)} %; ${pre.said}`);
  const nl = await again();
  const said = await evaluate(`return (/neighbour averaging: .*?itself/.exec(document.getElementById("log").textContent) || [""])[0];`);
  check("patterns averaged with their neighbours index better", nl.median < 0.6 && nl.within3 > 0.965 && nl.ncc > idx.ncc + 0.03 && said.includes("% of it left"),
    `median ${nl.median.toFixed(3)}°, within 3°: ${(100 * nl.within3).toFixed(1)} %, mean NCC ${idx.ncc.toFixed(3)} → ${nl.ncc.toFixed(3)}; ${said}`);
  await evaluate(`${setField("nlpar", false)} return 1;`);
  await evaluate(`${setField("sweeps", 1)} ${setField("binning", 2)} ${setField("full_resolution", "refine")} return 1;`);
  const bin = await again();
  check("a search on binned patterns, refined at the stored size", bin.shape.join() === "30,30" && bin.median < 0.6 && bin.within3 > 0.965,
    `search at ${bin.shape.join(" × ")}: median ${bin.median.toFixed(3)}°, within 3°: ${(100 * bin.within3).toFixed(1)} %`);
  await evaluate(`${setField("binning", 1)} return 1;`);

  // a first sweep on the dictionary's components, the correlation for what it leaves
  await evaluate(`${setField("sweeps", 2)} ${setField("sweep_method", "pca")} ${setField("sweep_dict_grid", 40)} return 1;`);
  const mix = await again();
  check("dictionary components first, the correlation for the rest", mix.median < 0.6 && mix.within3 > 0.965 && mix.bySweep[0] > 3300 && mix.bySweep[1] > 0,
    `median ${mix.median.toFixed(3)}°, within 3°: ${(100 * mix.within3).toFixed(1)} %, accepted by the components: ${mix.bySweep[0]}, by the correlation: ${mix.bySweep[1]}, never: ${mix.bySweep[-1] || 0}`);
  // the same with the hybrid search first: the plan names it, and it indexes
  await evaluate(`${setField("sweep_method", "hybrid")} return 1;`);
  const mixt = await again();
  const plan = await evaluate(`return window.ze.sweepPlan.map((p) => p.method).join();`);
  check("the hybrid search first, the correlation for the rest", plan === "hybrid,spherical" && mixt.median < 0.6 && mixt.within3 > 0.965 && mixt.bySweep[0] > 3300,
    `plan ${plan}; median ${mixt.median.toFixed(3)}°, within 3°: ${(100 * mixt.within3).toFixed(1)} %, accepted by the hybrid search: ${mixt.bySweep[0]}, by the correlation: ${mixt.bySweep[1]}`);
  await evaluate(`${setField("sweeps", 1)} ${setField("sweep_method", "same")} ${setField("method", "hybrid")} return 1;`);

  // the map zooms in about the pointer and never out past the whole map
  const zoom = await evaluate(`
    const well = document.getElementById("map-well"), map = document.getElementById("map");
    const r = well.getBoundingClientRect();
    const size = () => [map.getBoundingClientRect().width, map.getBoundingClientRect().height];
    const whole = size();
    const wheel = (dy) => well.dispatchEvent(new WheelEvent("wheel", { deltaY: dy, clientX: r.left + r.width / 3, clientY: r.top + r.height / 3, bubbles: true, cancelable: true }));
    for (let i = 0; i < 5; i++) wheel(-300);
    const zin = size();
    for (let i = 0; i < 40; i++) wheel(300);
    const out = size();
    for (let i = 0; i < 5; i++) wheel(-300);
    document.getElementById("btn-zoom").click();
    return { whole, zin, out, reset: size(), fits: whole[0] <= r.width + 1 && whole[1] <= r.height + 1 };`);
  check("the map zooms in, and out only to the whole map", zoom.fits && zoom.zin[0] > 3 * zoom.whole[0] && Math.abs(zoom.out[0] - zoom.whole[0]) < 1 && Math.abs(zoom.reset[0] - zoom.whole[0]) < 1,
    `whole ${zoom.whole.map((v) => v.toFixed(0)).join(" × ")}, zoomed ${zoom.zin.map((v) => v.toFixed(0)).join(" × ")}, back out ${zoom.out.map((v) => v.toFixed(0)).join(" × ")}`);
  // the arrow keys move the selected pattern, the map focused or not
  const keys = await evaluate(`
    document.body.focus();
    const was = document.getElementById("pat-cell").textContent;
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }));
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
    await new Promise((r) => setTimeout(r, 200));
    return { was, now: document.getElementById("pat-cell").textContent };`);
  const rc = (t) => (/row (\d+), col (\d+)/.exec(t) || []).slice(1).map(Number);
  check("the arrow keys move the selected pattern on the map", rc(keys.now)[0] === rc(keys.was)[0] + 1 && rc(keys.now)[1] === rc(keys.was)[1] + 1, `${keys.was} → ${keys.now}`);

  // the pattern view follows the map
  const view = await evaluate(`
    for (let i = 0; i < 100 && !/NCC/.test(document.getElementById("pat-facts").textContent); i++) await new Promise((r) => setTimeout(r, 100));
    return { facts: document.getElementById("pat-facts").textContent, sim: document.getElementById("pat-sim").width };`);
  check("the selected pattern shows its simulation", /NCC/.test(view.facts) && view.sim === 60 && /fromindexed/.test(view.facts), view.facts);

  // a project file dropped on the window brings its settings and geometry back
  const proj = await evaluate(`
    const g = window.ze.geometry;
    const file = new File([JSON.stringify({ zebsdsolve: window.ze.version, geometry: { ...g, pc: [0.41, 0.22, 0.51] }, settings: { ...window.ze.settings, bandwidth: 48, accept_z: 12, pose_grid: 15 } })], "saved.zebsdsolve.json");
    const dt = new DataTransfer();
    dt.items.add(file);
    window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
    for (let i = 0; i < 100 && window.ze.settings.bandwidth !== 48; i++) await new Promise((r) => setTimeout(r, 50));
    await new Promise((r) => setTimeout(r, 300));
    const shown = (key) => document.querySelector('.field[data-key="' + key + '"] input').value;
    const out = { s: window.ze.settings, pc: window.ze.geometry.pc, bw: shown("bandwidth"), pcShown: [...document.querySelectorAll('#pc-grid input[data-geo="pc"]')].map((i) => +i.value) };
    window.ze.configure({ bandwidth: 64, accept_z: 15 });
    window.ze.setGeometry(g);
    return out;`);
  // (pose_grid: a setting of an earlier version, which this one leaves out and says so)
  check("a project file brings its settings and geometry back", proj.s.bandwidth === 48 && proj.s.accept_z === 12 && Math.abs(proj.pc[0] - 0.41) < 1e-12 && proj.pcShown.join() === "0.41,0.22,0.51",
    `bandwidth ${proj.s.bandwidth}, accept at z ≥ ${proj.s.accept_z}, pattern centre ${proj.pcShown.join(" ")}`);

  // the Simulate step: a preset crystal (GaN: no centre of symmetry, both hemispheres solved),
  // its master simulated and shown, then added as a candidate phase
  const sim = await evaluate(`
    document.getElementById("tab-simulate").click();
    const sel = document.getElementById("cif-preset");
    sel.value = "GaN";
    sel.dispatchEvent(new Event("change"));
    for (let i = 0; i < 100 && !document.getElementById("crystal-group").textContent; i++) await new Promise((r) => setTimeout(r, 50));
    ${setField("sim_halfw", 60)}
    const before = window.ze.phases.length;
    ${job("btn-simulate")}
    const readout = [...document.querySelectorAll("#log > div")].map((d) => d.textContent).filter((t) => /the fundamental sector of/.test(t)).pop() || "";
    // shown in the master view (the engine's picture), in each of its projections
    await new Promise((r) => setTimeout(r, 400));
    const mc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0, n = 0; for (let i = 0; i < d.length; i += 4) { h = (h * 31 + d[i]) | 0; if (d[i] > 40) n++; } return [h, n]; };
    const shown = !mc.hidden && mc.width > 100 && document.getElementById("master-src").value === "-1";
    const dock = document.querySelector("#dock-kind [aria-pressed=true]").dataset.dock;
    ${PICTURES}
    const views = {};
    let prev = null;
    for (const p of ["globe", "lambert", "stereographic", "joint"]) {
      document.querySelector('#view-mode [data-view="' + p + '"]').click();
      await new Promise((r) => setTimeout(r, 500));
      if (prev !== null) await changedFrom(() => inkOf(mc)[0], prev);
      await steadyOf(() => inkOf(mc)[0]);
      views[p] = inkOf(mc);
      prev = views[p][0];
    }
    document.querySelector('#view-mode [data-view="globe"]').click();
    const distinct = new Set(Object.values(views).map((v) => v[0])).size;
    // the cell beside it, and how the electrons spread
    const cc = document.querySelector("#cell-well canvas");
    const cell = { drawn: !cc.hidden && cc.width > 100 && inkOf(cc)[1] > 500, legend: document.querySelector("#cell-well .cell-legend").textContent, labels: [...document.querySelectorAll("#cell-well .edge-label")].map((e) => e.textContent).join(""),
      energy: document.getElementById("energy-readout").textContent, depth: document.getElementById("energy-z").textContent, bars: document.querySelectorAll("#energy-e .bar.on").length };
    ${job("btn-sim-phase")}
    const ph = window.ze.phases;
    return { group: document.getElementById("crystal-group").textContent, readout, shown, dock, distinct, cell, added: ph.length - before, last: ph[ph.length - 1], npz: window.ze.simulationNpz().length,
      sources: [...document.getElementById("master-src").options].map((o) => o.value).join(",") };`);
  check("the Simulate step simulates a crystal's master and adds it as a phase", /P 63 m c\s*\(186\)/.test(sim.group) && /directions/.test(sim.readout) && sim.shown && sim.dock === "master" && sim.added === 1 && sim.last.name === "GaN" && sim.last.side === 121 && sim.npz > 1000,
    `${sim.readout.split("\n")[0]}; phase ${sim.last?.name} ${sim.last?.pointGroupName} ${sim.last?.side} px a side`);
  check("the master view draws four projections, and lists every master", sim.distinct === 4 && sim.sources.split(",").includes("-1") && sim.sources.split(",").length >= 2, `${sim.distinct} distinct pictures; sources ${sim.sources}`);
  // the flat projections' lock, control-scroll's spin, the cell and the master rotating together,
  // the arrow keys through the energy bins and the integrated button
  const views = await evaluate(`
    const mc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i]) | 0; return h; };
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    ${PICTURES}
    const look = () => inkOf(mc);
    document.querySelector('#view-mode [data-view="lambert"]').click();
    await wait(500);
    const r = mc.getBoundingClientRect();
    const drag = (el, x0, y0, x1, y1) => { const ev = (t, x, y) => el.dispatchEvent(new PointerEvent(t, { clientX: x, clientY: y, button: 0, pointerId: 1, bubbles: true })); ev("pointerdown", x0, y0); ev("pointermove", (x0 + x1) / 2, (y0 + y1) / 2); ev("pointermove", x1, y1); ev("pointerup", x1, y1); };
    const before = await steadyOf(look);
    drag(mc, r.left + r.width * 0.3, r.top + r.height * 0.5, r.left + r.width * 0.35, r.top + r.height * 0.4);
    const panned = await changedFrom(look, before);
    mc.dispatchEvent(new WheelEvent("wheel", { deltaY: -200, ctrlKey: true, bubbles: true, cancelable: true }));
    const spun = await changedFrom(look, before);
    const flat = await steadyOf(look);
    document.querySelector('#view-mode [data-view="globe"]').click();
    await changedFrom(look, flat);
    const link = document.getElementById("cell-link");
    link.checked = true;
    link.dispatchEvent(new Event("change"));
    await wait(400);
    const g0 = await steadyOf(look);
    const cc = document.querySelector("#cell-well canvas");
    const cr = cc.getBoundingClientRect();
    drag(cc, cr.left + cr.width * 0.5, cr.top + cr.height * 0.5, cr.left + cr.width * 0.62, cr.top + cr.height * 0.45);
    const linked = await changedFrom(look, g0);
    link.checked = false;
    link.dispatchEvent(new Event("change"));
    document.body.focus();
    const key = (k) => document.body.dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }));
    key("ArrowRight");
    await wait(300);
    const picked = () => { const b = document.querySelector("#energy-e .bar.picked"); return b ? b.dataset.bin : ""; };
    const right = picked();
    key("ArrowRight");
    await wait(300);
    const right2 = picked();
    const allOff = document.getElementById("energy-all").getAttribute("aria-pressed") === "false";
    document.getElementById("energy-all").click();
    await wait(300);
    return { panned, spun, linked, right, right2, allOff, back: picked() === "" && document.getElementById("energy-all").getAttribute("aria-pressed") === "true" };`);
  check("a locked flat projection pans on a drag and spins on control-scroll; linked, the cell rotates the master", views.panned && views.spun && views.linked, JSON.stringify(views));
  check("the arrow keys step the energy bins, and integrated goes back to them all", views.right === "0" && views.right2 === "1" && views.allOff && views.back, `bins ${views.right}, ${views.right2}`);
  // the Simulate step's bench is the master's alone; a bin's bar and a site's name show their own
  // master; a site's B and the free lattice parameters are typed in, the tied ones following
  const parts = await evaluate(`
    const mc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i]) | 0; return h; };
    const docks = [...document.getElementById("dock-kind").children].filter((b) => !b.hidden).map((b) => b.dataset.dock).join() === "master";
    document.querySelector('#master-src').value = "-1";
    document.querySelector('#master-src').dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 400));
    ${PICTURES}
    const look = () => inkOf(mc);
    const all = await steadyOf(look);
    const bar = document.querySelector("#energy-e .bar.pickable");
    bar.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 500));
    const binOther = await changedFrom(look, all);
    const bin = { value: (document.querySelector("#energy-e .bar.picked") || { dataset: { bin: "" } }).dataset.bin, other: binOther, marked: !!document.querySelector("#energy-e .bar.picked") };
    const binPicture = await steadyOf(look);
    document.querySelector("#energy-e .bar.picked").dispatchEvent(new MouseEvent("click", { bubbles: true }));
    document.querySelector('#crystal-sites .site[data-site="1"] .sym').click();
    await new Promise((r) => setTimeout(r, 500));
    await changedFrom(look, binPicture);
    const site = { value: String([...document.getElementById("master-site").children].findIndex((b) => b.getAttribute("aria-pressed") === "true") - 1), binBack: !document.querySelector("#energy-e .bar.picked"), other: await changedFrom(look, all) };
    document.querySelector('#crystal-sites .site[data-site="1"] .sym').click();
    const b = document.querySelectorAll('#crystal-sites .site[data-site="0"] input')[1];
    b.value = "0.8";
    b.dispatchEvent(new Event("change"));
    const a = document.querySelector("#cellpars .par input");
    a.value = "3.2";
    a.dispatchEvent(new Event("change"));
    const c = window.ze.crystal();
    return { docks, bin, site, b: c.sites[0].b_iso, cell: c.cell, free: c.free.join(), reading: !!c.reading };`);
  check("on the Simulate step the bench is the master's, and a bin's bar or a site shows its own", parts.docks && parts.bin.value === "0" && parts.bin.other && parts.bin.marked && parts.site.value === "1" && parts.site.binBack && parts.site.other,
    `bin ${parts.bin.value}, site ${parts.site.value}`);
  // a master switched off stays listed and leaves the engine; the globe zooms about its middle; the
  // cell as 3 × 3 × 3 cells
  const more = await evaluate(`
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const n0 = window.ze.phases.length;
    const items = () => [...document.querySelectorAll("#phases li")];
    const last = items().length - 1;
    items()[last].querySelector("input.on").click();
    await wait(1200);
    const off = { engine: window.ze.phases.length, listed: items().length, dimmed: items()[last].dataset.on === "0" };
    items()[last].querySelector("input.on").click();
    await wait(1200);
    const on = { engine: window.ze.phases.length, back: items()[last].dataset.on === "1" };
    // switched while the pattern view is drawing (which, on a slow GPU, it still is when the
    // engine's phases are emptied and filled again): no error, and the view names a phase
    // that is there
    // (each phase taken back 400 ms late, as a slow GPU takes it: the view's drawing goes on
    // while the list is empty or half full)
    const errsBefore = document.querySelectorAll("#log .err").length;
    const stage = document.getElementById("pat-stage");
    const addPhase = window.ze.addPhase;
    window.ze.addPhase = async function (f) { await wait(400); return addPhase.call(this, f); };
    try {
      for (let t = 0; t < 4; t++) {
        const k = t % 2 ? last : 0;
        stage.dispatchEvent(new Event("change"));
        await wait(t * 40);
        items()[k].querySelector("input.on").click();
        await wait(1500);
        stage.dispatchEvent(new Event("change"));
        items()[k].querySelector("input.on").click();
        await wait(1500);
      }
    } finally {
      window.ze.addPhase = addPhase;
    }
    on.raced = { errors: document.querySelectorAll("#log .err").length - errsBefore, engine: window.ze.phases.length, said: [...document.querySelectorAll("#log .err")].slice(errsBefore).map((e) => e.textContent).join(" | ") };
    document.querySelector("#tab-simulate").click();
    document.querySelector('#view-mode [data-view="globe"]').click();
    const gc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i]) | 0; return h; };
    // (the picture once it stops changing: on a slow GPU the step's switch and the phases put back
    // above are still being drawn well after a fixed wait)
    const settled = async () => { let a = inkOf(gc); for (let i = 0; i < 60; i++) { await wait(150); const b = inkOf(gc); if (b === a) return b; a = b; } return a; };
    await wait(300);
    await settled();
    const r = gc.getBoundingClientRect();
    const zoomAt = async (fx) => { gc.dispatchEvent(new WheelEvent("wheel", { deltaY: -300, clientX: r.left + r.width * fx, clientY: r.top + r.height * 0.5, bubbles: true, cancelable: true })); await wait(300); return settled(); };
    const left = await zoomAt(0.1);
    gc.dispatchEvent(new WheelEvent("wheel", { deltaY: 300, bubbles: true, cancelable: true }));
    await wait(300);
    await settled();
    const right = await zoomAt(0.9);
    gc.dispatchEvent(new WheelEvent("wheel", { deltaY: 300, bubbles: true, cancelable: true }));
    await wait(300);
    await settled();
    ${PICTURES}
    const cell = document.querySelector("#cell-well canvas");
    const c1 = await steadyOf(() => inkOf(cell));
    const sup = document.getElementById("cell-super");
    sup.checked = true;
    sup.dispatchEvent(new Event("change"));
    const cellChanged = await changedFrom(() => inkOf(cell), c1);
    const atoms3 = window.ze.cellInfo(3).atoms, atoms1 = window.ze.cellInfo(1).atoms;
    sup.checked = false;
    sup.dispatchEvent(new Event("change"));
    await wait(300);
    return { n0, off, on, sameZoom: left === right, cellChanged, atoms1, atoms3 };`);
  check("a master pattern can be switched off and on without removing it", more.off.engine === more.n0 - 1 && more.off.listed === more.n0 && more.off.dimmed && more.on.engine === more.n0 && more.on.back
    && more.on.raced.errors === 0 && more.on.raced.engine === more.n0, JSON.stringify(more));
  check("the globe zooms about its middle, wherever the pointer is", more.sameZoom, "");
  check("the cell can be drawn as 3 × 3 × 3 cells", more.cellChanged && more.atoms3 > 20 * more.atoms1 * 0.5 && more.atoms3 > more.atoms1, `${more.atoms1} atoms, ${more.atoms3} in 27 cells`);

  // the globe as a stereogram (two views as far apart as the eyes), and the Simulate panel's order
  const ster = await evaluate(`
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    document.querySelector('#view-mode [data-view="globe"]').click();
    await wait(400);
    const mc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i]) | 0; return h; };
    ${PICTURES}
    const look = () => inkOf(mc);
    const before = await steadyOf(look);
    const st = document.getElementById("view-stereo");
    st.checked = true;
    st.dispatchEvent(new Event("input"));
    await wait(700);
    const on = { changed: await changedFrom(look, before), bar: !document.getElementById("stereo-bar").hidden, labels: document.getElementById("stereo-dist-out").textContent + "/" + document.getElementById("stereo-ipd-out").textContent, labelsOver: document.querySelectorAll("#master-well .axis-label").length };
    const ipd = document.getElementById("stereo-ipd");
    ipd.value = "70";
    ipd.dispatchEvent(new Event("input"));
    await wait(600);
    const wider = await changedFrom(look, before);
    st.checked = false;
    st.dispatchEvent(new Event("input"));
    await wait(500);
    ipd.value = "60";
    ipd.dispatchEvent(new Event("input"));
    const panel = document.querySelector('.panel[data-tab="simulate"]');
    const order = ["btn-simulate", "sim-result"].map((id) => document.getElementById(id).getBoundingClientRect().top);
    const beam = panel.querySelector('[data-group="simbeam"]').getBoundingClientRect().top;
    return { on, wider, simAbove: order[0] < beam && order[1] < beam, bar: document.querySelector(".dock-pane > .pane-bar").offsetParent !== null && document.getElementById("master-src").offsetParent !== null && document.getElementById("view-mode").offsetParent !== null };`);
  check("the globe can be a stereogram, the Simulate button and its result sit above the beam settings, the bench's bar holds the master's controls there", ster.on.changed && ster.on.bar && ster.on.labels === "500 mm/60 mm" && ster.on.labelsOver >= 2 && ster.wider && ster.simAbove && ster.bar, JSON.stringify(ster));

  // one hemisphere for a crystal with a centre of symmetry, both (and their difference) without;
  // zoom about the pointer and pan on the flat projections
  const halves = await evaluate(`
    const mc = document.querySelector("#master-well canvas");
    const inkOf = (c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let h = 0; for (let i = 0; i < d.length; i += 4) h = (h * 31 + d[i] + 7 * d[i + 2]) | 0; return h; };
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const pressed = () => [...document.getElementById("view-half").children].filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.half).join();
    const src = document.getElementById("master-src");
    document.querySelector('#view-mode [data-view="lambert"]').click();
    src.value = "0";
    src.dispatchEvent(new Event("change"));
    await wait(500);
    const centro = { pressed: pressed(), diffOff: document.querySelector('#view-half [data-half="diff"]').disabled };
    src.value = "-1";
    src.dispatchEvent(new Event("change"));
    await wait(500);
    ${PICTURES}
    const look = () => inkOf(mc);
    const non = { pressed: pressed(), diffOn: !document.querySelector('#view-half [data-half="diff"]').disabled };
    const both = await steadyOf(look);
    document.querySelector('#view-half [data-half="north"]').click();
    await changedFrom(look, both);
    const north = await steadyOf(look);
    document.querySelector('#view-half [data-half="diff"]').click();
    await changedFrom(look, north);
    const diff = await steadyOf(look);
    document.querySelector('#view-half [data-half="both"]').click();
    await changedFrom(look, diff);
    await steadyOf(look);
    const r = mc.getBoundingClientRect();
    mc.dispatchEvent(new WheelEvent("wheel", { deltaY: -500, clientX: r.left + r.width * 0.3, clientY: r.top + r.height * 0.5, bubbles: true, cancelable: true }));
    const zoomed = await changedFrom(look, both);
    return { centro, non, distinct: new Set([both, north, diff]).size, zoomed };`);
  check("a crystal with a centre of symmetry shows one hemisphere, one without both and their difference; the projections zoom", halves.centro.pressed === "north" && halves.centro.diffOff && halves.non.pressed === "both" && halves.non.diffOn && halves.distinct === 3 && halves.zoomed, JSON.stringify(halves));
  check("a site's B and the free lattice parameters can be typed in, the tied ones following", Math.abs(parts.b - 0.8) < 1e-9 && parts.cell[0] === 3.2 && parts.cell[1] === 3.2 && parts.cell[5] === 120 && parts.free === "true,false,true,false,false,false" && parts.reading,
    `B ${parts.b} Å², cell ${parts.cell.map((v) => +v.toFixed(4)).join(" ")}`);
  check("the crystal's cell is drawn and named, with its electrons' energy and depth", sim.cell.drawn && /Ga/.test(sim.cell.legend) && /N/.test(sim.cell.legend) && sim.cell.labels === "abc" && /mean loss/.test(sim.cell.energy) && /mean depth/.test(sim.cell.depth) && sim.cell.bars > 0,
    `legend ${sim.cell.legend}; ${sim.cell.energy}`);

  // UP and ANG files: selected together, or the ANG added from the scan facts after the UP opened alone
  const upGuide = await evaluate(`
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const live = document.getElementById("pat-live");
    live.checked = false; live.dispatchEvent(new Event("change"));
    const bytes = new Uint8Array(16 + 6 * 128 * 156);
    const header = new DataView(bytes.buffer);
    [1, 128, 156, 16].forEach((v, i) => header.setUint32(i * 4, v, true));
    for (let i = 16; i < bytes.length; i++) bytes[i] = (i * 17 + (i >> 8)) % 256;
    const up = new File([bytes], "guided.up1");
    const lines = ["# HEADER: Start", "# VERSION 7", "# x-star .43", "# y-star .27", "# z-star .61",
      "# GRID: SqrGrid", "# XSTEP: .025", "# YSTEP: .05", "# NCOLS_ODD: 3", "# NCOLS_EVEN: 3", "# NROWS: 2"];
    for (let i = 0; i < 6; i++) lines.push([0, 0, 0, (i % 3) * .025, Math.floor(i / 3) * .05, i, .9, 1, 0, 0].join(" "));
    const ang = new File([lines.join("\\n")], "guided.ang");
    const select = (input, ...files) => {
      const dt = new DataTransfer();
      for (const file of files) dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event("change"));
    };
    const scanInput = document.getElementById("file-scan");
    const idle = () => document.getElementById("app").dataset.busy !== "1";
    // a UP file alone opens by itself, and its scan facts offer its ANG
    select(scanInput, up);
    for (let i = 0; i < 300 && !(window.ze.scan?.rows === 1 && idle()); i++) await wait(100);
    const raw = window.ze.scan;
    const offered = !!document.getElementById("btn-add-ang") && !document.querySelector("dialog[open]");
    select(document.getElementById("file-ang"), ang);
    for (let i = 0; i < 300 && !(window.ze.scan?.rows === 2 && idle()); i++) await wait(100);
    const paired = { scan: window.ze.scan, overview: await window.ze.storedOverview() };
    const filePc = paired.scan.hasPc && window.ze.geometry.pc.every((v, i) => Math.abs(v - [.43, .73, .61 * 128 / 156][i]) < 1e-12);
    const named = document.getElementById("scan-facts").textContent.includes("guided.ang") && !document.getElementById("btn-add-ang");

    const wide = new Uint8Array(16 + 2 * (bytes.length - 16));
    wide.set(bytes.subarray(0, 16));
    const up2 = new File([wide], "together.up2");
    select(scanInput, ang, up2);
    for (let i = 0; i < 300 && !(window.ze.scan?.dtype === "uint16" && idle()); i++) await wait(100);
    const direct = { scan: window.ze.scan, overview: await window.ze.storedOverview() };
    const summary = ({ scan, overview }) => ({
      rows: scan.rows, cols: scan.cols, dtype: scan.dtype, values: Array.from(overview?.values || []),
    });
    return { offered, filePc, named, paired: summary(paired), raw, direct: summary(direct) };
  `);
  check("a UP file opened alone takes its ANG from the scan facts", upGuide.offered && upGuide.raw.rows === 1 && upGuide.raw.cols === 6 && upGuide.filePc && upGuide.named
    && upGuide.paired.rows === 2 && upGuide.paired.cols === 3 && upGuide.paired.values.join() === "0,1,2,3,4,5", JSON.stringify(upGuide));
  check("selecting UP2 and ANG together opens the pair", upGuide.direct.rows === 2
    && upGuide.direct.cols === 3 && upGuide.direct.dtype === "uint16" && upGuide.direct.values.join() === "0,1,2,3,4,5", JSON.stringify(upGuide.direct));

  const errs = await evaluate(`return [...document.querySelectorAll("#log .err")].map((e) => e.textContent).slice(0, 5);`);
  check("no errors in the log", errs.length === 0, [...errs, ...(errs.length ? pageErrors.slice(0, 5).map((e) => `console: ${e}`) : [])].join(" | "));

  const roi = await evaluate(`
    const bytes = new Uint8Array(16 + 6 * 16 * 16);
    const header = new DataView(bytes.buffer);
    [1, 16, 16, 16].forEach((v, i) => header.setUint32(i * 4, v, true));
    const saved = { roi_x: 1, roi_y: 0, roi_w: 3, roi_h: 1 };
    const project = new File([JSON.stringify({ settings: saved })], "roi.json");
    const banner = document.getElementById("status");
    const open = async (name, data, ...companions) => {
      const dt = new DataTransfer();
      dt.items.add(new File([data], name));
      for (const file of companions) dt.items.add(file);
      window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
      for (let i = 0; i < 100; i++) {
        if ((banner.classList.contains("err") || document.getElementById("scan-meta").textContent.startsWith(name)) && document.getElementById("app").dataset.busy !== "1") break;
        await new Promise((r) => setTimeout(r, 50));
      }
      const settings = window.ze.settings;
      return Object.keys(saved).map((key) => settings[key]).join(",");
    };
    const withProject = await open("with-roi.up1", bytes, project);
    const differentRoi = new File([JSON.stringify({ settings: { ...saved, roi_w: 2 } })], "different-roi.json");
    const failed = await open("broken.up1", new Uint8Array(4), differentRoi);
    const keptScan = document.getElementById("scan-meta").textContent.startsWith("with-roi.up1");
    const errorShown = banner.classList.contains("err");
    const plain = await open("new-scan.up1", bytes);
    return { withProject, failed, keptScan, errorShown, plain };
  `);
  check("a new scan clears the ROI and a project restores it", roi.withProject === "1,0,3,1" && roi.failed === roi.withProject && roi.keptScan && roi.errorShown && roi.plain === "0,0,0,0", JSON.stringify(roi));

  // a CIF the reader cannot take: refused, with the reason (and an error in the log, rightly)
  const refused = await evaluate(`
    const dt = new DataTransfer();
    dt.items.add(new File(["data_x\\n_cell_length_a 3\\n"], "broken.cif"));
    window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
    await new Promise((r) => setTimeout(r, 300));
    return document.getElementById("status").textContent;`);
  check("a CIF the reader cannot take is refused, saying why", /broken\.cif: the CIF is missing one or more cell parameters/.test(refused), refused);

  if (savePipelines) {
    const rec = await evaluate(`return window.ze.warmList();`);
    check("the pipelines it compiled", rec?.list?.length > 0, `${rec?.list?.length} pipelines → ${savePipelines}`);
    if (rec?.list?.length) writeFileSync(savePipelines, JSON.stringify(rec));
  }

  // Losing the device is terminal for this page, so test it after the other WebGPU jobs.
  const loss = await evaluate(`
    document.getElementById("pat-live").checked = false;
    ${job("btn-example")}
    const ze = window.ze, index = document.getElementById("btn-index");
    await ze._queue;
    ze.configure({ static_background: "none", dynamic_background: "none", binning: 1, nlpar: false,
      bandwidth: 16, fit_bandwidth: 8, master_smooth: 0, refine_iters: 1, method: "spherical",
      sweeps: 2, sweep_method: "same", sweep_bandwidth: 8, roi_x: 0, roi_y: 0, roi_w: 12, roi_h: 8 });
    ${setField("batch", 2)}
    const step = ze.indexStep.bind(ze);
    const nativeStep = ze.x.ze_index_step;
    let attempts = 0, nativeCalls = 0, before;
    const exportText = (format) => new TextDecoder().decode(ze.exportText(format));
    ze.x.ze_index_step = (...args) => { nativeCalls++; return nativeStep(...args); };
    ze.indexStep = async () => {
      if (++attempts === 3) {
        before = { ang: exportText("ang"), ctf: exportText("ctf"), indexed: ze.results().phase.filter((p) => p >= 0).length };
        ze.device.destroy();
        await ze.device.lost;
      }
      return step();
    };
    ${job("btn-index")}
    return { reason: ze.deviceLost?.reason, attempts, nativeCalls,
      retained: ze.results().phase.filter((p) => p >= 0).length, indexed: before?.indexed,
      exportsMatch: !!before && exportText("ang") === before.ang && exportText("ctf") === before.ctf,
      exportsEnabled: !document.getElementById("btn-ang").disabled && !document.getElementById("btn-ctf").disabled,
      indexDisabled: index.disabled, done: document.getElementById("tab-index").dataset.done,
      loggedBandwidth: document.getElementById("log").textContent.includes('"bandwidth":8,"batch":2,"tile_mb":'),
      status: document.getElementById("status").textContent };
  `);
  check("device loss stops indexing and preserves partial ANG and CTF exports",
    loss.reason === "destroyed" && loss.attempts === 3 && loss.nativeCalls === 2 && loss.retained > 0 && loss.retained === loss.indexed
    && loss.exportsMatch && loss.exportsEnabled && loss.indexDisabled && loss.done === "0" && loss.loggedBandwidth
    && new RegExp(`GPU device lost.*${loss.retained.toLocaleString()} indexed results retained.*Export before reloading`).test(loss.status), JSON.stringify(loss));
} catch (e) {
  check("the browser run", false, String(e.stack || e));
} finally {
  ws.close();
  cleanup();
}
console.log("web", failures.length ? `FAILED: ${failures.join(", ")}` : "OK");
process.exit(failures.length ? 1 : 0);
