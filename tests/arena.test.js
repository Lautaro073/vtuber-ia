import test from "node:test";
import assert from "node:assert/strict";

import { Arena, creatureFor, fuzzyMatch, SPECIES, DEFAULT_CONFIG, POSES, setSpecies, eligibleSpecies, validateSprite, fileFor } from "../lib/arena.js";

const mk = (t = { v: 1000 }) => ({ t, a: new Arena({ now: () => t.v, points: true }) });

test("los puntos vienen apagados: no se suman ni hay ranking", () => {
  const a = new Arena();
  a.addPoints("ana", 50);
  assert.equal(a.pointsOf("ana"), 0);
  assert.deepEqual(a.top(3), []);
});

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

test("presencia: vence a los 20 min y tickPoints suma lo configurado a los presentes", () => {
  const { t, a } = mk();
  assert.equal(a.config.tickPoints, 0); // por defecto no se dan puntos por quedarse (TikTok: interacción incentivada)
  a.tickPoints();
  a.setConfig({ tickPoints: 5 });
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

test("desafío: solo el desafiado acepta y vence a los 50 s", () => {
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
  t.v += 51000;
  assert.equal(a.accept("juancho").ok, false);
});

// ── Config, especies y sprites ──
const png = (w, h, extra = 0) => { // PNG mínimo: firma + IHDR (alcanza para validateSprite)
  const b = Buffer.alloc(33 + extra);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(b);
  b.write("IHDR", 12, "ascii"); b.writeUInt32BE(w, 16); b.writeUInt32BE(h, 20);
  return b;
};

test("config: arranca con los defaults, acota números y se guarda", () => {
  const a = new Arena();
  assert.deepEqual(a.config, DEFAULT_CONFIG);
  a.setConfig({ predictSec: 5, royaleReward: 99999, tickPoints: "12", bg: false, winnerPvp: "abc", otra: 1 });
  assert.equal(a.config.predictSec, 15);
  assert.equal(a.config.royaleReward, 1000);
  assert.equal(a.config.tickPoints, 12);
  assert.equal(a.config.bg, false);
  assert.equal(a.config.winnerPvp, 20);
  assert.equal(a.config.otra, undefined);
});

test("config: los puntos usan los valores configurados", () => {
  const { a } = mk();
  a.setConfig({ tickPoints: 7, pvpReward: 11 });
  a.seen("ana"); a.tickPoints();
  assert.equal(a.pointsOf("ana"), 7);
  a.openPrediction("pvp", ["ana", "beto"]); a.predict("ana", "a");
  a.closePrediction("ana");
  assert.equal(a.pointsOf("ana"), 18);
});

test("especies: solo entran las que tienen las 5 poses", () => {
  const sp = [{ name: "Completa", file: "completa" }, { name: "Coja", file: "coja" }];
  const has = (f, p) => f === "completa" || p !== "faint";
  assert.deepEqual(eligibleSpecies(sp, has), ["Completa"]);
  assert.equal(POSES.length, 5);
});

test("creatureFor: con la lista por defecto las criaturas no cambian", () => {
  const before = [...SPECIES];
  new Arena({ hasFile: () => true }); // todas las poses presentes → misma lista, mismo orden
  assert.deepEqual(SPECIES, before);
  assert.equal(creatureFor("Juan").species, "Umbra");
  assert.equal(creatureFor("juancito").species, "Padoru");
  setSpecies(["Solo"]);
  assert.equal(creatureFor("Juan").species, "Solo");
  setSpecies(before); // no contaminar el resto de los tests
});

test("especies: agregar y sacar, sin repetir", () => {
  const a = new Arena({ hasFile: () => true });
  assert.equal(a.addSpecies("Púa").ok, false); // ya existe
  assert.equal(a.addSpecies("Ñandú Rojo").file, "nandu-rojo");
  assert.ok(SPECIES.includes("Ñandú Rojo"));
  assert.equal(a.removeSpecies("nandu-rojo"), true);
  assert.ok(!SPECIES.includes("Ñandú Rojo"));
  assert.equal(a.removeSpecies("nandu-rojo"), false);
  assert.equal(fileFor("../x"), "x");
});

test("validateSprite: acepta PNG cuadrado y rechaza el resto", () => {
  assert.equal(validateSprite(png(384, 384)).ok, true);
  assert.equal(validateSprite(Buffer.from("GIF89a" + "x".repeat(40))).ok, false);
  assert.equal(validateSprite(png(384, 300)).ok, false);
  assert.equal(validateSprite(png(16, 16)).ok, false);
  assert.equal(validateSprite(png(2048, 2048)).ok, false);
  assert.equal(validateSprite(png(384, 384, 2 * 1024 * 1024)).ok, false);
});
