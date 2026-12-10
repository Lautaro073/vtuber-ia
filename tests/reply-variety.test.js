import test from "node:test";
import assert from "node:assert/strict";
import { opening, closingQuestion, repeatedOpening, pickCallback, GENERIC_CLOSING } from "../lib/novelty-guard.js";

test("opening: primeras 3 palabras normalizadas", () => {
  assert.equal(opening("¡Ay, Qué Lindo día hoy!"), "ay que lindo");
});
test("closingQuestion: última oración si es pregunta", () => {
  assert.equal(closingQuestion("Me gustó. ¿Y vos qué pensás?"), "y vos que pensas");
  assert.equal(closingQuestion("Me gustó mucho."), "");
  assert.ok(GENERIC_CLOSING.test(closingQuestion("Bueno. ¿Y vos qué pensás?")));
});
test("repeatedOpening: ≥3 repeticiones", () => {
  assert.equal(repeatedOpening(["a b c", "x", "a b c", "a b c"]), "a b c");
  assert.equal(repeatedOpening(["a", "a", "b"]), null);
});
const M = 60e3, now = 1e9;
const line = (u, t, txt) => ({ role: "user", t: now - t * M, content: `@${u} (chat de tiktok): «${txt}»` });
const filler = Array.from({ length: 6 }, () => ({ role: "assistant", t: now, content: "relleno" }));
test("pickCallback: mismo viewer, edad 5–90, fuera de últimas 6, ≥5 palabras, sin reuso", () => {
  const txt = "yo siempre juego de noche con mis amigos";
  const h = [line("ana", 30, txt), line("bob", 30, "otra cosa bien larga que dijo bob"), ...filler];
  assert.equal(pickCallback(h, "ana", now), txt);
  assert.equal(pickCallback(h, "carl", now), null);
  assert.equal(pickCallback(h, "ana", now, new Set([txt])), null);
  assert.equal(pickCallback([line("ana", 2, txt), ...filler], "ana", now), null); // muy reciente
  assert.equal(pickCallback([line("ana", 120, txt), ...filler], "ana", now), null); // muy viejo
  assert.equal(pickCallback([line("ana", 30, "muy corto acá"), ...filler], "ana", now), null);
  assert.equal(pickCallback([line("ana", 30, txt), ...filler.slice(1)], "ana", now), null); // entre las últimas 6
  assert.equal(pickCallback(h, "streamer", now), null);
});
