// Fase 4B.1: regresión de la fragmentación real (un bloque del códec en 15–20 lecturas TCP en ~0,4–0,7 s) y
// reproductor real (StreamPlayer + PcmPlaybackCore) drenando muestra a muestra en quanta de 128 a 44100 y 48000 Hz.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { AdaptiveStartPolicy, simulatePlayback } from "../public/tts-stream/buffer-policy.js";
import { PcmPlaybackCore } from "../public/tts-stream/pcm-core.js";
import { encodeFrame } from "../lib/tts/sglang-stream.js";

const FX = JSON.parse(readFileSync(new URL("./fixtures/sglang-arrival-traces-4b.json", import.meta.url), "utf8"));
const real = c => FX.traces.find(t => t.case === c);
const asSec = t => t.trace.map(([ms, s]) => [ms / 1000, s / 44100]);
const est = t => Number((t.chars / 14).toFixed(2)); // estimateDurationSec del servidor (14 cps)

test("4B.1: las trazas reales (mediana/emocional) ya no se cortan; la decisión vieja arrancaba con el primer bloque solo", () => {
  for (const c of ["short", "medium", "emotional", "long"]) {
    const r = simulatePlayback(asSec(real(c)), new AdaptiveStartPolicy({ estDurationSec: est(real(c)) }));
    assert.equal(r.underruns, 0, `${c}: sin cortes`);
    assert.ok(Math.abs(r.playedSec - r.totalSec) < 0.001);
  }
  // el primer bloque (1,846 s en 20 lecturas durante ~0,67 s) no dice nada de la velocidad: se usa la previa
  const p = new AdaptiveStartPolicy({ estDurationSec: est(real("medium")) });
  for (const [t, a] of asSec(real("medium")).filter(([t]) => t < 5.5)) p.onArrival(t, a);
  assert.ok(Math.abs(p.received - 1.846) < 0.01);
  assert.equal(p.rate(), p.priorRate);
  assert.equal(p.blockSec(), p.priorBlockSec);
  assert.equal(p.shouldPlay(5.45), false, "con 1,85 s y el 2.º bloque a ~3,3 s, no arranca");
});

test("4B.1: misma disponibilidad con más lecturas → la misma decisión (invariante a la fragmentación)", () => {
  const base = asSec(real("long"));
  const split = k => base.flatMap(([t, a], i) => { const a0 = i ? base[i - 1][1] : 0; return Array.from({ length: k }, (_, j) => [t, a0 + (a - a0) * (j + 1) / k]); });
  const ref = simulatePlayback(base, new AdaptiveStartPolicy({ estDurationSec: est(real("long")) }));
  for (const k of [2, 5, 17]) assert.deepEqual(simulatePlayback(split(k), new AdaptiveStartPolicy({ estDurationSec: est(real("long")) })), ref, `k=${k}`);
});

test("4B.1: primer bloque en 1, 3, 20 o 60 lecturas durante 0,7 s → velocidad = previa y sin corte", () => {
  for (const n of [1, 3, 20, 60]) {
    // 1.846 s repartidos en n lecturas; 2.º bloque 2.09 s a +3.28 s; final 1.0 s a +6.56 s (velocidad previa ~0.637)
    const tr = [];
    for (let i = 1; i <= n; i++) tr.push([4.2 + 0.7 * i / n, 1.846 * i / n]);
    for (let i = 1; i <= 18; i++) tr.push([7.48 + 0.5 * i / 18, 1.846 + 2.09 * i / 18]);
    for (let i = 1; i <= 8; i++) tr.push([10.76 + 0.3 * i / 8, 3.936 + 1.0 * i / 8]);
    const p = new AdaptiveStartPolicy({ estDurationSec: 5.8 });
    for (const [t, a] of tr.filter(([t]) => t <= 4.9 + 1e-9)) p.onArrival(t, a);
    assert.equal(p.rate(), p.priorRate, `n=${n}`);
    assert.equal(simulatePlayback(tr, new AdaptiveStartPolicy({ estDurationSec: 5.8 })).underruns, 0, `n=${n}`);
  }
});

// ── Reproductor real con AudioWorklet simulado (mismo núcleo PcmPlaybackCore que corre en el hilo de audio) ──────
async function runPlayer(trace, { outRate = 44100, mute = false, stopAtSec = null, policyEst = null } = {}) {
  let clockMs = 0;
  const realPerf = globalThis.performance;
  Object.defineProperty(globalThis, "performance", { value: { now: () => clockMs }, configurable: true, writable: true });
  const nodes = [];
  globalThis.AudioWorkletNode = class {
    constructor(_ctx, _name, opts) {
      this.core = new PcmPlaybackCore(outRate, opts.processorOptions.inRate);
      this.alive = true;
      this.port = { onmessage: null, postMessage: d => {
        if (d.type === "push") this.core.push(d.pcm); else if (d.type === "end") this.core.end();
        else if (d.type === "play") this.core.play(); else if (d.type === "stop") { this.core.stop(); this.alive = false; }
      } };
      nodes.push(this);
    }
    connect(g) { return g; } disconnect() {}
  };
  try {
    const { StreamPlayer } = await import("../public/tts-stream/stream-player.js");
    const ctx = { state: "running", sampleRate: outRate, outputLatency: 0, baseLatency: 0, destination: {}, createGain: () => ({ gain: { value: 1 }, connect: x => x, disconnect() {} }), resume: async () => {} };
    const player = new StreamPlayer();
    player.ctx = ctx;
    let finished = null, levelWhilePlaying = 0, levelWhileBuffering = 0;
    const s = player.createSession({ id: 7, url: "stream:7", sampleRate: 44100, estDurationSec: policyEst, priorRate: 0.63, mute }, { onFinish: (_s, result) => { finished = result; } });
    const gain = s.gain.gain.value;
    s.begin(); clearInterval(s.timer); // el tick de 50 ms lo maneja el reloj virtual
    const t0 = trace[0][0];
    const frames = trace.map(([ms, cum], i) => ({ at: ms - t0, samples: cum - (i ? trace[i - 1][1] : 0) }));
    const node = nodes.at(-1), out = new Float32Array(128);
    let fi = 0, seq = 0, nextTick = 0, ended = false, sent = 0;
    const endAt = frames.at(-1).at + 1;
    while (finished === null && clockMs < 120000) {
      while (fi < frames.length && frames[fi].at <= clockMs) {
        const pcm = new Int16Array(frames[fi].samples);
        for (let k = 0; k < pcm.length; k++) pcm[k] = ((sent + k) % 20000) - 10000 || 1; // muestras numeradas (nunca 0)
        sent += pcm.length;
        const b = encodeFrame(7, seq++, 0, Buffer.from(pcm.buffer));
        player.onBinary(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
        fi++;
      }
      if (!ended && fi === frames.length && clockMs >= endAt) { s.end(sent, false); ended = true; }
      if (stopAtSec !== null && clockMs >= stopAtSec * 1000) { s.cancel("stop"); break; }
      if (clockMs >= nextTick) { s._tick(); nextTick += 50; }
      if (node.alive) {
        const before = node.core.state;
        const level = node.core.render(out);
        if (before === "playing") levelWhilePlaying = Math.max(levelWhilePlaying, level); else levelWhileBuffering = Math.max(levelWhileBuffering, level);
        for (const ev of node.core.events.splice(0)) s._onWorklet({ type: ev, consumed: node.core.consumed });
        s._onWorklet({ type: "tick", consumed: node.core.consumed, level, state: node.core.state });
      }
      clockMs += 128 / outRate * 1000;
    }
    return { stats: s.stats, finished, sent, gain, levelWhilePlaying, levelWhileBuffering, coreConsumed: node.core.consumed, httpEndMs: endAt };
  } finally {
    Object.defineProperty(globalThis, "performance", { value: realPerf, configurable: true, writable: true });
    delete globalThis.AudioWorkletNode;
  }
}

test("4B.1: reproductor real con las llegadas reales (mediana y emocional) a 44100 y 48000 Hz → sin cortes, completo, sin duplicados", async () => {
  for (const c of ["medium", "emotional"]) for (const outRate of [44100, 48000]) {
    const t = real(c);
    const r = await runPlayer(t.trace, { outRate, policyEst: est(t) });
    assert.equal(r.finished, "done", `${outRate}`);
    assert.equal(r.stats.underruns, 0, `${outRate}: sin cortes`);
    assert.equal(r.stats.underrunMs, 0);
    assert.equal(r.stats.receivedSamples, r.sent);
    assert.equal(r.stats.playedSamples, r.sent, `${outRate}: todas las muestras sonaron`);
    assert.equal(r.stats.duplicates, 0); assert.equal(r.stats.seqGaps, 0);
    assert.ok(r.stats.playbackEndMs > r.httpEndMs, "el fin de la reproducción es posterior al fin HTTP");
    assert.ok(r.levelWhilePlaying > 0 && r.levelWhileBuffering === 0, "lip-sync solo mientras suena");
  }
});

// Reconstrucción con la traza aislada del mismo texto: las llegadas del turno /obs que cortó 2,8 s no se registraron
test("4B.1: la estimación anterior, con la traza real de la mediana, arranca en el 1.er bloque y corta (simulador de drenaje)", async () => {
  const t = real("medium");
  const { AdaptiveStartPolicy: Cur } = await import("../public/tts-stream/buffer-policy.js");
  // misma fórmula con la ventana de fusión de 150 ms contando lecturas: se fuerza velocidad y bloque viejos
  class Old extends Cur {
    rate() { const ev = this.events; if (ev.length < 2) return this.priorRate; const span = ev.at(-1).t - ev[0].t, gen = ev.at(-1).a - ev[0].a; if (span < 0.5 || gen <= 0) return this.priorRate; const n = ev.length - 1, obs = Math.min(1.5, Math.max(0.2, gen / span)); return (n * obs + 2 * this.priorRate) / (n + 2); }
    blockSec() { const ev = this.events; if (ev.length < 2) return this.priorBlockSec; let s = 0; for (let i = 1; i < ev.length; i++) s += ev[i].a - ev[i - 1].a; return (s + 2 * this.priorBlockSec) / (ev.length + 1); }
  }
  const r = simulatePlayback(asSec(t), new Old({ estDurationSec: est(t) }));
  assert.ok(r.underruns >= 1, "con la estimación vieja hay corte");
  assert.ok(r.firstAudibleSec < 5.5, "arrancaba durante el primer bloque");
});

test("4B.1: Stop durante el buffering y vista silenciada", async () => {
  const t = real("long");
  const stopped = await runPlayer(t.trace, { policyEst: est(t), stopAtSec: 2 });
  assert.equal(stopped.finished, "cancelled");
  assert.equal(stopped.stats.playedSamples, 0, "nada sonó después de Stop");
  const muted = await runPlayer(real("short").trace, { mute: true, policyEst: est(real("short")) });
  assert.equal(muted.gain, 0, "vista ?mute: ganancia 0");
  assert.equal(muted.finished, "done");
  assert.equal(muted.stats.playedSamples, muted.sent, "consume igual (ACK y lip-sync)");
  assert.ok(muted.levelWhilePlaying > 0, "el nivel para el lip-sync sigue");
});
