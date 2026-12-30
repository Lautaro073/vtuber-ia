import { test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { tmpdir } from "node:os";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";

// Run the Minecraft wiring without importing server.js (which starts NYRA).
const source = readFileSync(new URL("../server.js", import.meta.url), "utf8");
const wiring = source.slice(source.indexOf("const minecraftSource ="), source.indexOf("// ─── Kick OAuth"));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const moduleCode = version => `
import { marker } from "./facts.js";
export const ACTIONS = { version: ${version}, marker };
export const available = () => [${version}];
export class MinecraftGame {
  constructor(options) { this.options = options; this.version = ${version}; this.starts = 0; this.stops = 0; }
  async start() { this.starts++; }
  async stop() { this.stops++; this.stopStarted?.(); if (this.waitForStop) await this.waitForStop; }
  ready() { return true; }
}
`;

async function harness(t, enabled = "1") {
  assert.ok(wiring.startsWith("const minecraftSource ="), "Minecraft wiring must be available to exercise offline");
  const dir = mkdtempSync(join(tmpdir(), "nyra-mc-reload-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(join(dir, "lib"));
  writeFileSync(join(dir, "package.json"), '{"type":"module"}');
  writeFileSync(join(dir, "lib", "facts.js"), 'export const marker = "relative import works";');
  writeFileSync(join(dir, "lib", "minecraft.js"), moduleCode(1));
  writeFileSync(join(dir, "lib", ".mc-live-old.js"), "old copy");
  const warnings = [], logs = [], routes = new Map(), watchers = [], timers = [];
  const streamChat = { minecraftEvent() {}, connections: new Map() };
  const run = new AsyncFunction("__dirname", "process", "copyFileSync", "readdirSync", "unlinkSync", "pathToFileURL", "join",
    "streamChat", "broadcast", "ai", "console", "watch", "setTimeout", "clearTimeout", "app", "createHash", "readFileSync", "existsSync", "tmpdir", "execFile", "PRI", `${wiring}
return { reloadMinecraft, state: () => ({ minecraft, MC_ACTIONS, mcAvailable }), lookAtMinecraft };`);
  const controller = await run(dir, { env: { MC_ENABLED: enabled } }, copyFileSync, readdirSync, unlinkSync, pathToFileURL, join,
    streamChat, () => {}, { aux: { run() {} } }, { warn: text => warnings.push(text), log: text => logs.push(text) },
    (file, onChange) => {
      const watcher = Object.assign(new EventEmitter(), { file, onChange, unref() {} });
      watchers.push(watcher);
      return watcher;
    },
    (fn, ms) => { if (ms === 1000) return void queueMicrotask(fn); const timer = { fn, ms, unref() {} }; timers.push(timer); return timer; },
    timer => { if (timer) timer.cancelled = true; },
    { post: (path, handler) => routes.set(path, handler) }, createHash, readFileSync, existsSync, tmpdir, execFile, {});
  return { ...controller, warnings, logs, routes, watchers, timers,
    copies: () => readdirSync(join(dir, "lib")).filter(file => file.startsWith(".mc-live-")),
    edit: code => writeFileSync(join(dir, "lib", "minecraft.js"), code) };
}

test("Minecraft reload imports a fresh copy before stopping, shares concurrent reloads and updates exports", async t => {
  const h = await harness(t);
  const old = h.state().minecraft;
  assert.equal(h.copies().length, 1, "stale copies are removed only at startup");
  assert.equal(old.starts, 1);
  assert.equal(h.state().MC_ACTIONS.marker, "relative import works");
  let finishStop;
  const stopStarted = new Promise(resolve => { old.stopStarted = resolve; });
  old.waitForStop = new Promise(resolve => { finishStop = resolve; });
  h.edit(moduleCode(2));
  const first = h.reloadMinecraft(), second = h.reloadMinecraft();
  try {
    await Promise.race([stopStarted, first.then(() => assert.fail("reload finished without stopping the old bot"))]);
    assert.equal(old.stops, 1);
    assert.equal(h.state().minecraft, old, "do not replace the bot until stop finishes");
  } finally { finishStop(); }
  assert.deepEqual(await Promise.all([first, second]), [true, true]);
  const current = h.state().minecraft;
  assert.notEqual(current, old);
  assert.equal(current.version, 2);
  assert.equal(current.starts, 1);
  const settings = options => Object.fromEntries(Object.entries(options).filter(([, value]) => typeof value !== "function"));
  assert.deepEqual(settings(current.options), settings(old.options));
  for (const key of ["onEvent", "onHud", "onLook", "canLook", "onPlan"]) assert.equal(typeof current.options[key], "function");
  assert.equal(h.state().MC_ACTIONS.version, 2);
  assert.deepEqual(h.state().mcAvailable(), [2]);
  assert.equal(h.copies().length, 2, "loaded copies remain on disk during the live");
  assert.deepEqual(h.logs, ["♻️ Minecraft recargado"]);
});

test("Minecraft syntax errors preserve the current game and allow the next reload", async t => {
  const h = await harness(t);
  const before = h.state();
  h.edit("export class MinecraftGame { syntax error");
  assert.equal(await h.reloadMinecraft(), false);
  assert.deepEqual(h.state(), before);
  assert.equal(before.minecraft.stops, 0);
  assert.equal(h.warnings.length, 1);
  assert.match(h.warnings[0], /^⚠️ Minecraft: no recargué, el código nuevo tiene un error: [^\r\n]+$/);
  h.edit(moduleCode(3));
  assert.equal(await h.reloadMinecraft(), true);
  assert.equal(h.state().minecraft.version, 3);
  assert.equal(h.copies().length, 3);
});

test("Minecraft watches only its source with a debounce and exposes the manual reload handler", async t => {
  const h = await harness(t);
  assert.equal(h.watchers.length, 1);
  assert.ok(h.watchers[0].file.endsWith("lib"));
  h.watchers[0].onChange("change", "otro.js"); // se vigila la carpeta: los demás archivos no recargan
  assert.equal(h.timers.length, 0);
  h.watchers[0].onChange("change", "minecraft.js");
  h.watchers[0].onChange("change", "minecraft.js");
  assert.equal(h.timers[0].cancelled, true);
  assert.equal(h.timers[1].ms, 1500);
  h.edit(moduleCode(4));
  const res = { status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
  await h.routes.get("/api/minecraft/reload")({}, res);
  assert.equal(res.code, 200);
  assert.deepEqual(res.body, { ok: true });
  assert.equal(h.state().minecraft.version, 4);
  h.edit(moduleCode(5));
  h.timers[1].fn();
  // The debounced watcher and manual route share the same in-flight reload.
  assert.equal(await h.reloadMinecraft(), true);
  assert.equal(h.state().minecraft.version, 5);
});

test("Minecraft manual reload reports a startup failure instead of claiming success", async t => {
  const h = await harness(t);
  h.edit(moduleCode(2).replace("this.starts++;", 'throw new Error("failed to start");'));
  const res = { status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
  await h.routes.get("/api/minecraft/reload")({}, res);
  assert.equal(res.code, 500);
  assert.deepEqual(res.body, { ok: false });
  assert.deepEqual(h.logs, []);
  assert.match(h.warnings[0], /no pude recargar: failed to start/);
  h.edit(moduleCode(3));
  assert.equal(await h.reloadMinecraft(), true, "startup failure must release the reload guard");
});

test("Minecraft disabled keeps exports available without starting a game or watching edits", async t => {
  const h = await harness(t, "0");
  assert.equal(h.state().minecraft, null);
  assert.equal(h.state().MC_ACTIONS.version, 1);
  assert.deepEqual(h.state().mcAvailable(), [1]);
  assert.equal(h.watchers.length, 0);
  assert.equal(await h.reloadMinecraft(), false);
  assert.equal(h.copies().length, 1);
  const res = { status(code) { this.code = code; return this; }, json(body) { this.body = body; return this; } };
  await h.routes.get("/api/minecraft/reload")({}, res);
  assert.equal(res.code, 400);
  assert.equal(res.body.ok, false);
});
