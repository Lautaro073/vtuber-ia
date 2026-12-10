import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { NoveltyGuard } from "../lib/novelty-guard.js";

const LONG = "bueno chat hoy les traigo una partida muy larga del juego de rol que me pidieron durante toda la semana pasada";

test("texto idéntico da score 1", () => {
  const g = new NoveltyGuard();
  g.record(LONG);
  assert.equal(g.check(LONG).score, 1);
});

test("cambiar una palabra al final da score > 0.6", () => {
  const g = new NoveltyGuard();
  g.record(LONG);
  const changed = LONG.replace(/semana pasada$/, "semanas pasadas");
  assert.ok(g.check(changed).score > 0.6);
});

test("texto no relacionado da score < 0.3", () => {
  const g = new NoveltyGuard();
  g.record(LONG);
  assert.ok(g.check("el gato duerme siempre encima del teclado de mi hermana cuando llueve afuera").score < 0.3);
});

test("el tag [GESTO: x] no cambia el score", () => {
  const g = new NoveltyGuard();
  g.record(LONG);
  assert.equal(g.check(`${LONG} [GESTO: guinar]`).score, g.check(LONG).score);
});

test("max descarta el más viejo", () => {
  const g = new NoveltyGuard({ max: 2 });
  const A = "primera frase completamente distinta sobre volcanes y montañas nevadas";
  const B = "segunda charla que habla de recetas de pan casero con levadura fresca";
  const C = "tercera idea que trata de satélites orbitando alrededor de marte";
  g.record(A);
  g.record(B);
  g.record(C);
  assert.equal(g.check(C).score, 1);
  assert.ok(g.check(A).score < 1);
});

test("persiste y recarga desde archivo", () => {
  const dir = mkdtempSync(join(tmpdir(), "novelty-"));
  try {
    const file = join(dir, "ng.json");
    new NoveltyGuard({ file }).record(LONG);
    assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), [LONG]);
    assert.equal(new NoveltyGuard({ file }).check(LONG).score, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("texto corto devuelve short true", () => {
  const g = new NoveltyGuard();
  assert.deepEqual(g.check("hola chat"), { score: 0, match: null, short: true });
});
