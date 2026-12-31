// Boca 3D: qué forma y cuánto abre según el audio (voiceTrack de obs.html). Audio sintético, no es la voz real.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync(new URL("../public/obs.html", import.meta.url), "utf8");
const grab = name => html.match(new RegExp(`function ${name}[\\s\\S]*?\\n  }`))[0];
const voiceTrack = new Function(`${["charToViseme", "readDigits", "voiceTrack"].map(grab).join("\n")}\nreturn voiceTrack`)();
const RATE = 8000;
const audio = (...parts) => Float32Array.from(parts.flatMap(([sec, amp]) => Array.from({ length: sec * RATE }, (_, i) => amp * Math.sin(i * 0.3))));

test("se cierra en la pausa y cada frase usa sus propias letras", () => {
  const at = voiceTrack(audio([1, 0.3], [0.5, 0], [1, 0.3]), RATE, "aaaa, oooo");
  assert.equal(at(0.5).mouth, "a");
  assert.deepEqual(at(1.2), { mouth: "closed", level: 0 });
  assert.equal(at(2).mouth, "o");
  assert.equal(at(3).mouth, "closed"); // ya no hay audio
});

test("abre más cuando suena más fuerte", () => {
  const at = voiceTrack(audio([1, 0.1], [1, 0.3]), RATE, "aaaaaaaa");
  assert.ok(at(1.5).level > at(0.5).level * 2);
});

test("lee los números y no se rompe sin letras o sin sonido", () => {
  const at = voiceTrack(audio([1, 0.3]), RATE, "8"); // "ocho"
  assert.deepEqual([at(0.05).mouth, at(0.8).mouth], ["o", "o"]);
  assert.equal(voiceTrack(audio([1, 0.3]), RATE, "¡¿...!?")(0.5).mouth, "closed");
  assert.equal(voiceTrack(audio([1, 0]), RATE, "hola")(0.5).mouth, "closed");
});

test("la lengua sigue a cada letra", () => {
  const cues = text => { const at = voiceTrack(audio([1, 0.3]), RATE, text), n = text.length; return [...text].map((_, i) => at((i + 0.5) / n - 0.08).tongue); };
  assert.deepEqual(cues("lana"), ["tip", "", "tip", ""]);
  assert.deepEqual(cues("mica"), ["", "high", "back", ""]); // la c de "ca" va atrás
  assert.deepEqual(cues("doce"), ["tip", "", "tip", ""]); // y la de "ce", adelante
  assert.deepEqual(cues("ÑIÑO"), ["tip", "high", "tip", ""]);
});

test("sabe cuándo suena cada letra, aunque haya una pausa sin coma o una coma sin pausa", () => {
  const at = (text, ...parts) => letter => voiceTrack(audio(...parts), RATE, text).when(letter);
  const near = (got, want) => assert.ok(Math.abs(got - want) < 0.2, `${got} en vez de ${want}`);
  const pause = at("aaaaaaaaaa, oooooooooo", [1, 0.3], [1, 0], [1, 0.3]);
  near(pause(0), 0.1); near(pause(10), 2.1); near(pause(19), 2.9);
  // «aaaa aaaa» para a respirar en el medio y la coma llega después: la segunda frase no arranca en esa pausa
  const breath = at("aaaaaaaaaaaaaaaaaaaa, oooooooooo", [1, 0.3], [0.2, 0], [1, 0.3], [0.4, 0], [1, 0.3]);
  near(breath(20), 2.7); near(breath(10), 1.3);
  near(at("aaaaaaaaaa, oooooooooo", [2, 0.3])(10), 1.05); // de corrido
});
