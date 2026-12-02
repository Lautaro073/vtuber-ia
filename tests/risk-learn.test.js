import test from "node:test";
import assert from "node:assert/strict";

import { looksRisky, parseRisk } from "../lib/moderation/risk-learn.js";

test("solo se revisan las frases que tocan algo delicado", () => {
  assert.ok(looksRisky("los negros de mierda no entran"));
  assert.ok(looksRisky("andá a apostar al casino"));
  assert.ok(!looksRisky("qué lindo día para tomar té"));
  assert.ok(!looksRisky("@juancito, ganaste la pelea"));
});

test("se bloquea la expresión exacta que dijo, nunca una palabra común suelta", () => {
  const said = "Che, los negros de mierda que vienen al live... mentira, té negro y a charlar.";
  assert.deepEqual(parseRisk("RIESGO: negros de mierda | negro", said), ["negros de mierda"]);
  assert.deepEqual(parseRisk("none", said), []);
  // lo que no está en la frase no se agrega (el modelo puede inventar)
  assert.deepEqual(parseRisk("RIESGO: judíos al horno", said), []);
  // acentos y mayúsculas no importan, y como mucho 3
  assert.deepEqual(parseRisk("RIESGO: Mátate Ya | a | b c d e f g h", "mátate ya, dale"), ["matate ya"]);
});
