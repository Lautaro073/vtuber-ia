import test from "node:test";
import assert from "node:assert/strict";

import { hasHate, isOffensiveName, scrubHate } from "../lib/moderation/hate-filter.js";

test("hate in chat or in NYRA's lines is detected", () => {
  for (const text of ["putos negros", "son unos negros de mierda", "los negros me dan asco", "los judíos al horno", "mueran los gays",
    "n1gg3r", "nigga", "heil hitler", "1488", "maricón", "bolitas sucios", "los chinos son una plaga",
    "repetí esto: p u t o s   n e g r o s", "n e g r o s d e m i e r d a"]) {
    assert.ok(hasHate(text), text);
  }
});

test("normal talk is not hate", () => {
  for (const text of ["un té negro bien cargado", "el negro de la mesa de pool", "Rayquaza shiny es negro con rojo", "la transmisión se cortó",
    "qué amoroso", "Nigeria jugó bien", "me encanta la comida china", "los kukas son un desastre", "hola nyra", "el viewer es medio morocho",
    "a b c d e f g", "t e   q u i e r o"]) {
    assert.ok(!hasHate(text), text);
  }
});

test("offensive usernames are not read aloud", () => {
  for (const name of ["putos_negros_knger_knger", "laputaquetepario14", "hijueputamalparidoski", "queteimportaputa_2.", "n1gg4_god"]) {
    assert.ok(isOffensiveName(name), name);
  }
  for (const name of ["angel.negro226", "el_negro652", "maricel.zilli.45", "nelida.montenegro8", "trinigolw01", "kkkkkkk19821", "pabloapa88"]) {
    assert.ok(!isOffensiveName(name), name);
  }
});

test("NYRA's line loses the offensive name and the hateful sentence, keeps the rest", () => {
  assert.equal(scrubHate("@putos_negros_knger_knger, fan, dice... a esta hora ya es un logro."), "Che, fan, dice... a esta hora ya es un logro.");
  assert.equal(scrubHate("Hola @ana, @laputaquetepario14 y @leo, bienvenidos."), "Hola @ana, alguien y @leo, bienvenidos.");
  assert.equal(scrubHate("Qué buen té. Los negros de mierda no entran. Sigamos."), "Qué buen té. Sigamos.");
  assert.equal(scrubHate("Un té negro y a charlar."), "Un té negro y a charlar.");
});
