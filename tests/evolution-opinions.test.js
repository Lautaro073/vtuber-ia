import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { NyraPersonality, OPINION_REPLY_RE, OPINION_CONFIRM_GAP_MS } from "../lib/personality.js";
import { Evolution } from "../memoria.js";

const dir = () => mkdtempSync(join(tmpdir(), "evo-"));
const newP = () => new NyraPersonality(join(dir(), "p.json"), { log() { } });
const MIN = 60e3, T0 = 1_700_000_000_000;

test("primera vez: candidata; a los 30 min: activa; antes de 30 min: sigue candidata", () => {
  const p = newP();
  p.setOpinion("Pizza", "está buena", { now: T0 });
  assert.deepEqual([p.data.opinions.pizza.status, p.data.opinions.pizza.confirmations], ["candidate", 1]);
  p.setOpinion("pizza", "está buena", { now: T0 + 10 * MIN });
  assert.equal(p.data.opinions.pizza.status, "candidate");
  assert.equal(p.data.opinions.pizza.confirmations, 1);
  p.setOpinion("pizza", "está buenísima", { now: T0 + OPINION_CONFIRM_GAP_MS });
  assert.equal(p.data.opinions.pizza.status, "active");
});

test("tema inyectado en el prompt no confirma", () => {
  const p = newP();
  p.setOpinion("pizza", "x", { now: T0 });
  assert.equal(p.setOpinion("pizza", "x", { now: T0 + 60 * MIN, injected: ["pizza"] }), false);
  assert.equal(p.data.opinions.pizza.confirmations, 1);
});

test("activa no se pisa", () => {
  const p = newP();
  p.setOpinion("pizza", "original", { now: T0 });
  p.setOpinion("pizza", "original", { now: T0 + 31 * MIN });
  p.setOpinion("pizza", "cambiada", { now: T0 + 90 * MIN });
  assert.equal(p.data.opinions.pizza.opinion, "original");
  assert.equal(p.data.opinions.pizza.lastSeenAt, T0 + 90 * MIN);
});

test("getRelevantOpinions solo activas; legacy sin status cuenta como activa", () => {
  const p = newP();
  p.data.opinions.gatos = { opinion: "los amo", updatedAt: "2024-01-01" }; // legacy
  p.setOpinion("gatos negros", "dan suerte", { now: T0 }); // candidata
  assert.deepEqual(p.getRelevantOpinions("hablemos de gatos"), ['Sobre "gatos": los amo']);
  assert.equal(p.getRelevant("gatos")[0].topic, "gatos");
});

test("candidatas de más de 30 días se descartan al guardar", () => {
  const p = newP();
  p.setOpinion("viejo", "x", { now: T0 });
  p.setOpinion("nuevo", "y", { now: T0 + 31 * 24 * 60 * MIN });
  assert.ok(!p.data.opinions.viejo && p.data.opinions.nuevo);
});

test("regex de opinión explícita", () => {
  assert.ok(OPINION_REPLY_RE.test("Uf, ODIO los lunes"));
  assert.ok(OPINION_REPLY_RE.test("para mí está sobrevalorado"));
  assert.ok(!OPINION_REPLY_RE.test("Hola, bienvenido al stream"));
  assert.ok(!OPINION_REPLY_RE.test("reclamo")); // sin letra pegada antes
  assert.ok(!OPINION_REPLY_RE.test("qué amor de chat")); // "amo" no matchea "amor"
});

test("opinión manual del panel: activa al instante y pisa la anterior", () => {
  const p = newP();
  p.setOpinion("pizza", "original", { now: T0 });
  p.setOpinion("pizza", "la mejor comida", { now: T0 + MIN, manual: true });
  assert.deepEqual([p.data.opinions.pizza.status, p.data.opinions.pizza.opinion], ["active", "la mejor comida"]);
});

function evo(notes) {
  const e = new Evolution({ file: join(dir(), "e.json"), clean: s => s, ask: async () => "NADA" });
  e.data.comunidad = notes;
  return e;
}
const lines = (s) => s.replace(/]$/, "").split("\n").filter(l => l.startsWith("- "));

test("cuaderno de 30 notas: máx 7, sin duplicados", () => {
  const kinds = ["HABLA", "COSTUMBRE", "TEMA", "CHISTE"];
  const notes = Array.from({ length: 30 }, (_, i) => ({ id: "n" + i, kind: kinds[i % 4], text: `nota sobre pizza numero${i}`, at: i }));
  const out = lines(evo(notes).context("comunidad", "me encanta la PIZZA"));
  assert.ok(out.length <= 7 && out.length >= 5);
  assert.equal(new Set(out).size, out.length);
});

test("acentos ignorados y sin coincidencias: solo hasta 2 recientes HABLA/COSTUMBRE", () => {
  const notes = [
    { id: "a", kind: "TEMA", text: "les gusta la música", at: 1 },
    { id: "b", kind: "HABLA", text: "dicen che", at: 2 },
    { id: "c", kind: "COSTUMBRE", text: "juegan de noche", at: 3 },
    { id: "d", kind: "HABLA", text: "dicen boludo", at: 4 },
  ];
  const e = evo(notes);
  assert.ok(lines(e.context("comunidad", "la musica está buena")).some(l => l.includes("música")));
  const out = lines(e.context("comunidad", "zzzz qqqq"));
  assert.deepEqual(out, ["- habla: dicen boludo", "- costumbre: juegan de noche"]);
});
