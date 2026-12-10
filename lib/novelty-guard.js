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
