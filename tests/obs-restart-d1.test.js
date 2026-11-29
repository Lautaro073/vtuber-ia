// D1 (Fase 4B.4): la vista /obs ante un reinicio del servidor. Ejecuta el código REAL de obs.html (ws.onclose y
// onStreamCancel) sobre el StreamPlayer real (AudioWorklet simulado con el mismo PcmPlaybackCore del hilo de audio).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { PcmPlaybackCore } from "../public/tts-stream/pcm-core.js";
import { encodeFrame } from "../lib/tts/sglang-stream.js";

const OBS = readFileSync(new URL("../public/obs.html", import.meta.url), "utf8");
const onclose = OBS.match(/ws\.onclose = (\(\) => \{[\s\S]*?\});\r?\n/)?.[1];
const onStreamCancelSrc = OBS.match(/function onStreamCancel\(id\) \{[^\n]*\}/)?.[0];

async function player() {
  globalThis.AudioWorkletNode = class {
    constructor(_c, _n, o) {
      this.core = new PcmPlaybackCore(44100, o.processorOptions.inRate);
      this.port = { onmessage: null, postMessage: d => { if (d.type === "push") this.core.push(d.pcm); else if (d.type === "end") this.core.end(); else if (d.type === "play") this.core.play(); else if (d.type === "stop") this.core.stop(); } };
    }
    connect(g) { return g; } disconnect() {}
  };
  const { StreamPlayer } = await import("../public/tts-stream/stream-player.js");
  const p = new StreamPlayer();
  p.ctx = { state: "running", sampleRate: 44100, outputLatency: 0, baseLatency: 0, destination: {}, createGain: () => ({ gain: { value: 1 }, connect: x => x, disconnect() {} }), resume: async () => {} };
  return p;
}
const frame = (id, seq, n) => { const b = encodeFrame(id, seq, 0, Buffer.alloc(n * 2, 1)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
// Misma regla de inicios repetidos que obs.html (_seenStreamIds); el primer test verifica que obs.html la conserva
const seen = new Set();
const start = (p, m, cb) => { if (seen.has(m.id)) return null; seen.add(m.id); if (seen.size > 64) seen.delete(seen.values().next().value); return p.createSession(m, cb); };
const runOnclose = (p, onReconnect = () => {}) => new Function("_sp", "setTimeout", "connectWS", `(${onclose})()`)(p, fn => fn(), onReconnect);

test("D1: al desconectarse, obs.html cancela todas las sesiones PCM (también las de audio completo) y conserva el historial acotado", async () => {
  assert.ok(onclose, "ws.onclose encontrado en obs.html");
  assert.match(OBS, /_seenStreamIds\.has\(m\.id\)\) return;/, "los inicios repetidos se siguen rechazando");
  assert.match(OBS, /_seenStreamIds\.size > 64/, "historial acotado");
  const p = await player();
  const fin = [];
  const sinFin = start(p, { id: 501, url: "stream:501", sampleRate: 44100 }, { onFinish: (_s, r, why) => fin.push([501, r, why]) });
  const completa = start(p, { id: 502, url: "stream:502", sampleRate: 44100 }, { onFinish: (_s, r, why) => fin.push([502, r, why]) });
  for (const s of [sinFin, completa]) { s.begin(); clearInterval(s.timer); }
  assert.equal(p.onBinary(frame(501, 0, 4410)), true);
  assert.equal(p.onBinary(frame(502, 0, 4410)), true);
  completa.end(4410, false);
  let reconectado = 0;
  runOnclose(p, () => { reconectado += 1; });
  assert.deepEqual(fin.sort(), [[501, "cancelled", "disconnected"], [502, "cancelled", "disconnected"]],
    "el servidor ya dio por terminadas esas sesiones: ninguna queda sonando sin poder cortarse");
  assert.equal(p.sessions.size, 0);
  assert.equal(reconectado, 1, "reconecta como antes");
  assert.equal(p.onBinary(frame(501, 1, 4410)), false, "frames tardíos de una sesión cancelada se ignoran: no se reanuda");
  delete globalThis.AudioWorkletNode;
});

test("D1: reinicio con audio completo pendiente → la respuesta nueva suena sola, sin mezclarse ni esperar a la vieja", async () => {
  const p = await player();
  const vieja = start(p, { id: 700, url: "stream:700", sampleRate: 44100 }, {});
  vieja.begin(); clearInterval(vieja.timer);
  p.onBinary(frame(700, 0, 44100));
  vieja.end(44100, false); // la vista tiene todo el audio y todavía lo está reproduciendo
  vieja.node.core.play(); vieja.node.core.render(new Float32Array(4410)); // ya sonaron 0,1 s
  runOnclose(p); // reinicio del servidor
  assert.equal(vieja.closed, true, "la vieja se cancela: no puede solaparse con la nueva");
  const nueva = start(p, { id: 1_234_567, url: "stream:1234567", sampleRate: 44100 }, {}); // id del arranque nuevo
  assert.ok(nueva, "el id nuevo no está en el historial: se acepta");
  nueva.begin(); clearInterval(nueva.timer);
  assert.equal(p.onBinary(frame(1_234_567, 0, 4410)), true);
  assert.equal(p.onBinary(frame(700, 1, 4410)), false, "audio de la sesión vieja: ignorado");
  assert.deepEqual([...p.sessions.keys()], [1_234_567], "una sola sesión audible");
  assert.equal(nueva.received, 4410);
  nueva.cancel("fin del test");
  delete globalThis.AudioWorkletNode;
});

test("D1: cancelación tardía de una sesión antigua no afecta a la sesión activa (onStreamCancel real de obs.html)", async () => {
  assert.ok(onStreamCancelSrc, "onStreamCancel encontrado en obs.html");
  const p = await player();
  const onStreamCancel = new Function("_sp", `${onStreamCancelSrc}; return onStreamCancel;`)(p);
  const activa = start(p, { id: 800, url: "stream:800", sampleRate: 44100 }, {});
  activa.begin(); clearInterval(activa.timer);
  p.onBinary(frame(800, 0, 2000));
  onStreamCancel(799); // tts_stream_cancel de una sesión anterior (o de otro arranque)
  assert.equal(activa.closed, false, "la sesión activa sigue");
  assert.equal(p.onBinary(frame(800, 1, 2000)), true);
  onStreamCancel(800); // el Stop correcto sí la corta
  assert.equal(activa.closed, true);
  delete globalThis.AudioWorkletNode;
});

test("D1: reconexión al mismo proceso no reproduce un stream viejo; frames de otra instancia y duplicados no contaminan", async () => {
  const p = await player();
  const s = start(p, { id: 900, url: "stream:900", sampleRate: 44100 }, {});
  assert.ok(s);
  assert.equal(start(p, { id: 900, url: "stream:900", sampleRate: 44100 }, {}), null, "tts_stream_start repetido: rechazado");
  assert.equal(p.onBinary(frame(900, 0, 1000)), true);
  assert.equal(p.onBinary(frame(900, 0, 1000)), false, "frame duplicado (mismo seq) rechazado");
  assert.equal(s.stats.duplicates, 1);
  assert.equal(p.onBinary(frame(1, 0, 1000)), false, "frame con id de otra instancia: ignorado");
  assert.equal(s.received, 1000, "la sesión activa no recibió muestras ajenas");
  s.cancel("stop");
  assert.equal(start(p, { id: 900, url: "stream:900", sampleRate: 44100 }, {}), null, "tras Stop o reconexión, el mismo id no vuelve a sonar");
  delete globalThis.AudioWorkletNode;
});
