import test from "node:test";
import assert from "node:assert/strict";

import { Arena, creatureFor, fuzzyMatch, SPECIES } from "../lib/arena.js";

const mk = (t = { v: 1000 }) => ({ t, a: new Arena({ now: () => t.v }) });

test("creatureFor: determinista, sin importar mayúsculas ni @", () => {
  assert.deepEqual(creatureFor("Juan"), creatureFor("@juan"));
  const c = creatureFor("ana");
  assert.ok(SPECIES.includes(c.species));
  assert.ok(c.hue >= 0 && c.hue < 360);
  for (const k of ["atk", "def", "spd", "hp"]) assert.ok(c[k] >= 1 && c[k] <= 10, k);
});

test("fuzzyMatch: exacto, empieza con, contiene", () => {
  const n = ["xJuanx", "Juancho", "juan"];
  assert.equal(fuzzyMatch("@JUAN", n), "juan");
  assert.equal(fuzzyMatch("juanc", n), "Juancho");
  assert.equal(fuzzyMatch("anx", n), "xJuanx");
  assert.equal(fuzzyMatch("pepe", n), null);
});

test("fight: siempre hay ganador y la vida nunca es negativa", () => {
  const { a } = mk();
  for (let i = 0; i < 200; i++) {
    const r = a.fight(`u${i}`, `v${i * 7}`);
    assert.ok([`u${i}`, `v${i * 7}`].includes(r.winner));
    assert.notEqual(r.winner, r.loser);
    assert.ok(r.turns.length > 0 && r.highlights.length <= 4);
    for (const t of r.turns) assert.ok(t.hpA >= 0 && t.hpB >= 0);
    const last = r.turns.at(-1);
    assert.ok(last.hpA === 0 || last.hpB === 0);
  }
});

test("royale: la simulación es determinista, el ganador es uno de los users y caen n-1", async () => {
  const { runRoyale } = await import("../public/arena-sim.js");
  const users = ["a", "b", "c", "d", "e", "f"];
  const parts = users.map(user => ({ user, creature: creatureFor(user) }));
  for (let seed = 1; seed < 40; seed++) {
    const r = runRoyale(parts, seed);
    assert.ok(users.includes(r.winner));
    assert.equal(r.order.length, users.length - 1);
    assert.ok(!r.order.includes(r.winner));
    assert.equal(new Set(r.order).size, r.order.length);
    const again = runRoyale(parts, seed); // el overlay tiene que ver exactamente lo mismo
    assert.equal(again.winner, r.winner);
    assert.equal(again.t, r.t);
    for (const h of r.hits) assert.ok(h.attacker !== h.target);
  }
});

test("las estadísticas suman lo mismo para todos", () => {
  for (const u of ["ana", "beto", "x_x", "kkkkk", "tomás.gg"]) {
    const c = creatureFor(u);
    assert.equal(c.atk + c.def + c.spd + c.hp, 24);
  }
});

test("predicciones: premian solo a quien acierta y nunca restan", () => {
  const { a } = mk();
  a.addPoints("perdedor", 10);
  a.openPrediction("pvp", ["ana", "beto"]);
  assert.equal(a.predict("gana", "a").choice, "ana");
  assert.equal(a.predict("perdedor", "b").ok, true);
  a.predict("cambia", "b"); a.predict("cambia", "ana"); // el último voto pisa
  assert.equal(a.predict("x", "zzz").ok, false);
  const right = a.closePrediction("ana");
  assert.deepEqual(right.sort(), ["cambia", "gana"]);
  assert.equal(a.pointsOf("gana"), 30);
  assert.equal(a.pointsOf("perdedor"), 10);
  a.openPrediction("royale", ["ana", "beto"]);
  a.predict("gana", "bet");
  a.closePrediction("beto");
  assert.equal(a.pointsOf("gana"), 80);
});

test("presencia: vence a los 20 min y tickPoints suma 5 a los presentes", () => {
  const { t, a } = mk();
  a.seen("viejo");
  t.v += 15 * 60000;
  a.seen("nuevo");
  a.tickPoints();
  assert.equal(a.pointsOf("viejo"), 5);
  t.v += 6 * 60000; // viejo: 21 min sin verse
  assert.deepEqual(a.present().map(p => p.user), ["nuevo"]);
  a.tickPoints();
  assert.equal(a.pointsOf("viejo"), 5);
  assert.equal(a.pointsOf("nuevo"), 10);
});

test("presencia: tope de 30, se va el más viejo", () => {
  const { a } = mk();
  for (let i = 0; i < 35; i++) a.seen(`u${i}`);
  assert.equal(a.present().length, 30);
  assert.ok(!a.names().includes("u0"));
});

test("desafío: solo el desafiado acepta y vence a los 30 s", () => {
  const { t, a } = mk();
  a.seen("ana"); a.seen("juancho");
  assert.equal(a.challenge("ana", "pepe").ok, false);
  assert.equal(a.challenge("ana", "@juan").b, "juancho");
  assert.equal(a.challenge("x", "ana").reason, "busy");
  assert.equal(a.accept("ana").ok, false);
  assert.equal(a.accept("Juancho").ok, true);
  assert.equal(a.challenge("x", "ana").reason, "busy"); // pelea en curso
  a.end();
  assert.equal(a.challenge("ana", "juancho").ok, true);
  t.v += 31000;
  assert.equal(a.accept("juancho").ok, false);
});
