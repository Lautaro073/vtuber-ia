import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { FactDeck, FACT_ASK_RE, factTopic } from "../lib/facts.js";

const FACTS = ["Los pulpos tienen tres corazones.", "Un día en Venus dura más que un año.", "La miel no se echa a perder."];

test("FactDeck no repite hasta agotar y lo recuerda tras reiniciar", () => {
  const file = join(mkdtempSync(join(tmpdir(), "facts-")), "dichos.json");
  const a = new FactDeck(FACTS, file);
  const first = [a.pick(), a.pick()];
  const b = new FactDeck(FACTS, file); // reinicio del server
  const third = b.pick();
  assert.equal(new Set([...first, third]).size, 3);
  assert.notEqual(b.pick(), third); // agotado: vuelve uno de los más viejos, no el último
});

test("FactDeck por tema", () => {
  const deck = new FactDeck(FACTS, join(mkdtempSync(join(tmpdir(), "facts-")), "d.json"));
  assert.equal(deck.pick("los pulpos"), FACTS[0]);
  assert.equal(deck.pick("dinosaurios"), null);
});

test("FactDeck con objetos (trivia) usa la clave", () => {
  const items = [{ q: "¿A?", a: ["a"] }, { q: "¿B?", a: ["b"] }];
  const file = join(mkdtempSync(join(tmpdir(), "facts-")), "t.json");
  const first = new FactDeck(items, file, t => t.q).pick();
  assert.notEqual(new FactDeck(items, file, t => t.q).pick().q, first.q);
});

test("detecta pedidos de facto y su tema", () => {
  for (const t of ["nyra tirá un facto", "decime un dato curioso", "un fun fact porfa", "tirame otro facto", "contanos un facto sobre gatos", "sabés algún dato random?"]) assert.ok(FACT_ASK_RE.test(t), t);
  for (const t of ["eso es un hecho", "dame tus datos", "qué artefacto", "facto, tiene razón", "eso es facto", "facto facto"]) assert.ok(!FACT_ASK_RE.test(t), t);
  assert.equal(factTopic("tirá un facto sobre los pulpos?"), "los pulpos");
  assert.equal(factTopic("nyra un dato curioso"), "");
});

test("FactDeck.pick con filtro elige solo del filtro y cae a todos si queda vacío", () => {
  const items = [{ q: "¿A?", lvl: 1 }, { q: "¿B?", lvl: 2 }, { q: "¿C?", lvl: 2 }];
  const deck = new FactDeck(items, join(mkdtempSync(join(tmpdir(), "facts-")), "f.json"), t => t.q);
  for (let i = 0; i < 2; i++) assert.equal(deck.pick("", t => t.lvl === 2).lvl, 2);
  assert.equal(deck.pick("", t => t.lvl === 1).q, "¿A?");
  assert.ok(deck.pick("", t => t.lvl === 9)); // sin nada en ese nivel: cualquiera
});
