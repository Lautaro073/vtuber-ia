import { existsSync, readFileSync, writeFileSync, renameSync } from "node:fs";

// Observación de repetición: nunca bloquea, solo puntúa qué tan parecida es una respuesta a las anteriores.
export function normalize(text) {
  return String(text)
    .replace(/\[[\p{Lu} _]+:[^\]]*\]/gu, " ") // tags tipo [GESTO: x]
    .toLowerCase()
    .normalize("NFD").replace(/[̀-ͯ]/g, "")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ").trim();
}

export function trigrams(text) {
  const w = normalize(text).split(" ").filter(Boolean);
  const set = new Set();
  for (let i = 0; i + 2 < w.length; i++) set.add(`${w[i]} ${w[i + 1]} ${w[i + 2]}`);
  return set;
}

export function jaccard(a, b) {
  if (!a.size && !b.size) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  return inter / (a.size + b.size - inter);
}

export class NoveltyGuard {
  constructor({ max = 200, file = null } = {}) {
    this.max = max;
    this.file = file;
    this.texts = [];
    if (file && existsSync(file)) {
      try {
        const data = JSON.parse(readFileSync(file, "utf8"));
        if (Array.isArray(data)) this.texts = data.filter((s) => typeof s === "string").slice(-max);
      } catch (e) {
        console.warn("novelty-guard: no se pudo leer", file, e.message);
      }
    }
  }

  check(text) {
    if (normalize(text).split(" ").filter(Boolean).length < 6) return { score: 0, match: null, short: true };
    const t = trigrams(text);
    let score = 0;
    let match = null;
    for (const prev of this.texts) {
      const s = jaccard(t, trigrams(prev));
      if (s > score) { score = s; match = prev; }
    }
    return { score, match };
  }

  record(text) {
    this.texts.push(text);
    if (this.texts.length > this.max) this.texts.splice(0, this.texts.length - this.max);
    if (this.file) {
      try {
        writeFileSync(`${this.file}.tmp`, JSON.stringify(this.texts));
        renameSync(`${this.file}.tmp`, this.file);
      } catch (e) {
        console.warn("novelty-guard: no se pudo guardar", e.message);
      }
    }
  }
}

// Variedad de aperturas y cierres: solo helpers puros, nunca tocan el texto generado.
export function opening(text) {
  return normalize(text).split(" ").filter(Boolean).slice(0, 3).join(" ");
}

// Última oración si termina en "?", normalizada; si no, "".
export function closingQuestion(text) {
  const t = String(text).replace(/\[[\p{Lu} _]+:[^\]]*\]/gu, " ").trim();
  if (!t.endsWith("?")) return "";
  const last = t.split(/(?<=[.!?…])\s+/).pop();
  return normalize(last);
}

export const GENERIC_CLOSING = /qu[eé] (?:opin|pens|dec)|y (?:vos|ustedes)|chat\??$/;

// Aperturas repetidas ≥3 veces en la lista → devuelve la apertura, si no null.
export function repeatedOpening(list, min = 3) {
  const c = {};
  for (const o of list) if (o) c[o] = (c[o] || 0) + 1;
  return Object.keys(c).find((k) => c[k] >= min) ?? null;
}

// Callback viewer-scoped: una línea vieja del MISMO viewer (5–90 min, fuera de las últimas 6, ≥5 palabras, sin reusar).
export function pickCallback(history, username, now = Date.now(), used = new Set()) {
  if (!username || /^(nyra|panel|streamer)$/i.test(username)) return null;
  const prefix = `@${username} (chat de `.toLowerCase();
  for (let i = history.length - 7; i >= 0; i--) {
    const h = history[i];
    if (h?.role !== "user" || !h.t || !h.content.toLowerCase().startsWith(prefix)) continue;
    const age = now - h.t;
    if (age < 5 * 60e3 || age > 90 * 60e3) continue;
    const m = h.content.match(/«(.*)»\s*$/);
    const text = (m ? m[1] : "").trim();
    if (text.split(/\s+/).filter(Boolean).length < 5 || used.has(text)) continue;
    return text.slice(0, 160);
  }
  return null;
}
