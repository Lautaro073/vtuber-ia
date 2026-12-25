import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { findAvatarModel } from "../lib/avatar-models.js";

const dir = new URL("../public/avatar3d/", import.meta.url);
const models = JSON.parse(readFileSync(new URL("avatar-models.json", dir), "utf8"));

test("cada versión del catálogo tiene su modelo y su preview en disco, sin ids repetidos", () => {
  assert.equal(new Set(models.map(m => m.id)).size, models.length);
  for (const m of models) {
    assert.ok(m.name && m.detail && m.outfits.length, m.id);
    assert.equal(new Set(m.outfits.map(o => o.id)).size, m.outfits.length, m.id);
    for (const o of m.outfits) for (const f of [o.file, o.preview]) assert.ok(existsSync(new URL(f, dir)), `${m.id}/${o.id}: falta ${f}`);
  }
});

test("solo acepta una versión y una ropa que existan juntas", () => {
  const [m] = models, pick = { model: m.id, outfit: m.outfits[0].id };
  assert.deepEqual(findAvatarModel(models, { ...pick, otra: 1 }), pick);
  assert.equal(findAvatarModel(models, { ...pick, outfit: "no-existe" }), null);
  assert.equal(findAvatarModel(models, { ...pick, model: "no-existe" }), null);
  assert.equal(findAvatarModel(models, undefined), null);
});
