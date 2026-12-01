import test from "node:test";
import assert from "node:assert/strict";

import { diceNote, rouletteNote, TRIVIA_RE, nextTrivia, isTriviaAnswer } from "../lib/games.js";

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
