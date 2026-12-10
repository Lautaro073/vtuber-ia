import test from "node:test";
import assert from "node:assert/strict";
import { pickAvoiding } from "../lib/facts.js";

test("pickAvoiding evita los últimos n", () => {
  for (let i = 0; i < 50; i++) assert.equal(pickAvoiding(["a", "b", "c", "d"], ["a", "b", "c"], 3), "d");
  for (let i = 0; i < 50; i++) assert.notEqual(pickAvoiding(["a", "b", "c"], ["x", "a", "b"], 2), "b");
});

test("pickAvoiding con todo excluido devuelve alguno igual", () => {
  assert.ok(["a", "b"].includes(pickAvoiding(["a", "b"], ["a", "b"], 3)));
});
