import { readFileSync, writeFileSync, renameSync } from "fs";

// Datos curiosos verificados: el modelo los cuenta, no los elige. Lo ya dicho se guarda en disco (sobrevive reinicios)
// Tiene que ser un pedido: "facto" solo también es "es verdad" ("facto, tiene razón")
export const FACT_ASK_RE = /(?<!\p{L})(?:(?:un|otro|alg[uú]n|tir[aá]\p{L}*|dec[ií]\p{L}*|cont[aá]\p{L}*|d[aá]me|sab[eé]s|ten[eé]s)\s+(?:(?:un|otro|alg[uú]n)\s+)?(?:fact[oa]s?|fun ?facts?|datos? (?:curios[oa]s?|random|interesantes?))|fun ?facts?|datos? curios[oa]s?)(?!\p{L})/iu;
const plain = s => String(s).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");

// "tirá un facto sobre los pulpos" → "los pulpos"
export const factTopic = text => String(text).split(FACT_ASK_RE).at(-1).match(/(?:sobre|de|acerca de)\s+(.{3,40})/i)?.[1].replace(/[?!.¿¡]+$/, "").trim() || "";

export class FactDeck {
  // key: texto que identifica cada item (la trivia son objetos {q, a})
  constructor(facts, file, key = x => x) {
    this.facts = facts;
    this.file = file;
    this.key = key;
    try { this.said = JSON.parse(readFileSync(file, "utf8")); } catch { this.said = {}; } // { texto del dato: cuándo lo dijo }
  }

  // Uno que no haya dicho; si ya dijo todos, el que dijo hace más tiempo. null si ninguno trata del tema
  // filter (opcional): se aplica al pool antes de elegir; si deja el pool vacío, se ignora
  pick(topic = "", filter = null) {
    const words = (plain(topic).match(/\p{L}{4,}/gu) || []).map(w => w.replace(/e?s$/, ""));
    const k = this.key;
    let pool = words.length ? this.facts.filter(f => words.some(w => plain(k(f)).includes(w))) : this.facts;
    if (filter) pool = pool.filter(filter).length ? pool.filter(filter) : pool;
    if (!pool.length) return null;
    const fresh = pool.filter(f => !this.said[k(f)]);
    const fact = fresh.length ? fresh[Math.floor(Math.random() * fresh.length)] : pool.reduce((a, b) => (this.said[k(a)] <= this.said[k(b)] ? a : b));
    this.said[k(fact)] = Date.now(); // se marca al elegir: la respuesta que se prepara por adelantado no puede repetirlo
    try {
      writeFileSync(`${this.file}.tmp`, JSON.stringify(this.said));
      renameSync(`${this.file}.tmp`, this.file);
    } catch (e) { console.warn("⚠️ No pude guardar los datos dichos:", e.message); }
    return fact;
  }
}

// Uno al azar que no esté entre los últimos n usados (si no queda ninguno, cualquiera)
export function pickAvoiding(list, recent = [], n = 3) {
  const avoid = recent.slice(-n);
  const pool = list.filter(x => !avoid.includes(x));
  const from = pool.length ? pool : list;
  return from[Math.floor(Math.random() * from.length)];
}
