import test from "node:test";
import assert from "node:assert/strict";

import { diceNote, rouletteNote, TRIVIA_RE, TRIVIA, nextTrivia, isTriviaAnswer, nextTriviaLevel } from "../lib/games.js";

test("dice: the server rolls and hands NYRA the exact result", () => {
  for (let i = 0; i < 50; i++) {
    const n = Number(diceNote("nyra tirá un dado").match(/salió (\d+)/)[1]);
    assert.ok(n >= 1 && n <= 6, String(n));
    const d20 = Number(diceNote("nyra tirame un d20").match(/salió (\d+)/)[1]);
    assert.ok(d20 >= 1 && d20 <= 20, String(d20));
  }
  assert.match(diceNote("nyra tirá dos dados"), /dos dados de 6 caras: .* salió \d+ y \d+ \(total \d+\)/);
  assert.equal(diceNote("hola nyra, qué dados te gustan"), "");
});

test("roulette: picks an activity, never the gun game", () => {
  assert.match(rouletteNote("nyra girá la ruleta"), /salió «.+»/);
  assert.equal(rouletteNote("nyra jugamos a la ruleta rusa"), "");
  assert.equal(rouletteNote("hola nyra"), "");
});

test("trivia: whole-word answers, accents don't matter, deck doesn't repeat", () => {
  assert.ok(TRIVIA_RE.test("nyra hacé una trivia"));
  const spider = { q: "¿Cuántas patas tiene una araña?", a: ["8", "ocho"] };
  assert.ok(isTriviaAnswer("son 8 patas", spider));
  assert.ok(isTriviaAnswer("OCHO!!", spider));
  assert.ok(!isTriviaAnswer("18", spider));
  assert.ok(!isTriviaAnswer("ni idea", spider));
  assert.ok(isTriviaAnswer("jupiter", { q: "", a: ["Júpiter"] }));
  assert.ok(!isTriviaAnswer("8", null));
  const qs = new Set(Array.from({ length: 25 }, () => nextTrivia().q));
  assert.equal(qs.size, 25);
});

test("trivia: todas tienen nivel 1-3", () => {
  for (const t of TRIVIA) assert.ok([1, 2, 3].includes(t.lvl), t.q);
});

test("nextTriviaLevel: 3 aciertos suben, 2 fallos con chat bajan, sin participación no cambia", () => {
  const run = (s, ...ev) => ev.reduce(nextTriviaLevel, s);
  const s0 = { lvl: 2, hits: 0, misses: 0 };
  assert.deepEqual(run(s0, "hit", "hit"), { lvl: 2, hits: 2, misses: 0 });
  assert.deepEqual(run(s0, "hit", "hit", "hit"), { lvl: 3, hits: 0, misses: 0 });
  assert.equal(run({ lvl: 3, hits: 2, misses: 0 }, "hit").lvl, 3); // tope
  assert.deepEqual(run(s0, "miss", "miss"), { lvl: 1, hits: 0, misses: 0 });
  assert.equal(run({ lvl: 1, hits: 0, misses: 1 }, "miss").lvl, 1); // piso
  assert.deepEqual(run(s0, "hit", "hit", "miss"), { lvl: 2, hits: 0, misses: 1 }); // un fallo corta la racha
  assert.deepEqual(run(s0, "miss", "ignored", "miss").lvl, 1); // ignorada no resetea ni cuenta
  assert.deepEqual(run({ lvl: 2, hits: 1, misses: 1 }, "ignored"), { lvl: 2, hits: 1, misses: 1 });
});
