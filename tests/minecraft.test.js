import { test } from "node:test";
import assert from "node:assert/strict";
import { available, nextAuto, nightStarted } from "../lib/minecraft.js";

const pos = d => ({ distanceTo: () => d });
const fakeBot = ({ logs = false, animal = null, hostile = null } = {}) => ({
  registry: { blocksByName: { oak_log: { id: 1, name: "oak_log" }, stone: { id: 2, name: "stone" } } },
  entity: { position: pos(0) },
  findBlocks: ({ matching }) => (logs && matching.includes(1) ? [{}] : []),
  nearestEntity: f => [animal, hostile].filter(Boolean).find(f) || null,
});

test("solo ofrece acciones posibles", () => {
  assert.deepEqual(available(fakeBot()), ["explorar"]);
  const all = available(fakeBot({ logs: true, animal: { name: "cow", position: pos(10) }, hostile: { name: "zombie", position: pos(10) } }));
  assert.deepEqual(all, ["madera", "explorar", "cazar", "pelear"]);
  assert.deepEqual(available(fakeBot({ hostile: { name: "zombie", position: pos(50) } })), ["explorar"]); // lejos no cuenta
});

test("la acción sola no repite las últimas 2 si hay otra", () => {
  const bot = fakeBot({ logs: true, animal: { name: "pig", position: pos(5) } });
  for (let i = 0; i < 20; i++) assert.equal(nextAuto(bot, ["madera", "explorar"]), "cazar");
  assert.equal(nextAuto(fakeBot(), ["explorar"]), "explorar"); // única opción
});

test("detecta cuando arranca la noche", () => {
  assert.equal(nightStarted(12900, 13010), true);
  assert.equal(nightStarted(13010, 13100), false);
  assert.equal(nightStarted(23500, 100), false);
});
