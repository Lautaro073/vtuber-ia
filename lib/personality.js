import { existsSync, readFileSync, writeFileSync } from "node:fs";

// ─── Ajustes (tocar acá) ─────────────────────────────────────────────────────
export const OPINION_CONFIRM_GAP_MS = 30 * 60 * 1000;       // una confirmación cuenta si pasó al menos esto desde la última
export const OPINION_CONFIRMATIONS_TO_ACTIVATE = 2;         // confirmaciones para pasar de candidata a activa
export const OPINION_CANDIDATE_TTL_MS = 30 * 24 * 3600e3;   // candidatas sin activar se descartan pasado esto
export const OPINION_MAX_INJECTED = 2;                      // opiniones activas por turno
// Solo si la respuesta de NYRA suena a opinión explícita vale la pena gastar la llamada al extractor
export const OPINION_REPLY_RE = /(?<!\p{L})(?:(?:me encanta|me gusta|odio|detesto|amo|prefiero|para m[ií]|creo que|me parece|lo mejor|lo peor|no soporto)(?!\p{L})|sobrevalorad)/iu;

// Opiniones formadas con el tiempo (nyra_personality.json → data.opinions)
export class NyraPersonality {
  constructor(filePath, { defiance = /$^/, log = console.log } = {}) {
    this.filePath = filePath;
    this.defiance = defiance;
    this.data = { opinions: {} };
    if (existsSync(filePath)) {
      try {
        this.data = { opinions: {}, ...JSON.parse(readFileSync(filePath, "utf8")) };
        const n = Object.keys(this.data.opinions).length;
        if (n > 0) log(`💜 Personalidad cargada: ${n} opiniones`);
      } catch { }
    }
  }

  save() { writeFileSync(this.filePath, JSON.stringify(this.data, null, 2)); }

  // sin status = entrada vieja = activa (no se pierde lo que ya tenía)
  static isActive(o) { return !o.status || o.status === "active"; }

  // topics: los que ya se inyectaron en el prompt de este turno (no cuentan como confirmación)
  // manual: la cargó el creador desde el panel → activa al instante y pisa la anterior
  setOpinion(topic, opinion, { injected = [], now = Date.now(), manual = false } = {}) {
    const key = topic.toLowerCase().trim();
    if (injected.includes(key)) return false;
    const ops = this.data.opinions;
    if (manual) {
      ops[key] = { opinion: opinion.slice(0, 200), status: "active", confirmations: OPINION_CONFIRMATIONS_TO_ACTIVATE, firstSeenAt: now, lastSeenAt: now, updatedAt: new Date(now).toISOString() };
      this.save();
      return true;
    }
    for (const [k, o] of Object.entries(ops)) // candidatas vencidas
      if (!NyraPersonality.isActive(o) && now - (o.firstSeenAt ?? 0) > OPINION_CANDIDATE_TTL_MS) delete ops[k];
    const cur = ops[key], iso = new Date(now).toISOString();
    if (!cur) {
      ops[key] = { opinion: opinion.slice(0, 200), status: "candidate", confirmations: 1, firstSeenAt: now, lastSeenAt: now, updatedAt: iso };
    } else if (NyraPersonality.isActive(cur)) {
      cur.lastSeenAt = now; // no se pisa el texto
    } else if (now - cur.lastSeenAt >= OPINION_CONFIRM_GAP_MS) {
      cur.confirmations = (cur.confirmations || 1) + 1;
      cur.lastSeenAt = now;
      cur.opinion = opinion.slice(0, 200);
      cur.updatedAt = iso;
      if (cur.confirmations >= OPINION_CONFIRMATIONS_TO_ACTIVATE) cur.status = "active";
    }
    this.save();
    return true;
  }

  getRelevant(query, topN = OPINION_MAX_INJECTED) {
    const words = query.toLowerCase().split(/\s+/).filter(w => w.length > 3);
    const hits = [];
    for (const [topic, o] of Object.entries(this.data.opinions)) {
      if (!NyraPersonality.isActive(o)) continue;
      if (!this.defiance.test(`${topic} ${o.opinion}`) && words.some(w => topic.includes(w) || w.includes(topic)))
        hits.push({ topic, text: `Sobre "${topic}": ${o.opinion}` });
      if (hits.length >= topN) break;
    }
    return hits;
  }

  getRelevantOpinions(query, topN) { return this.getRelevant(query, topN).map(h => h.text); }

  getStats() { return { opinions: Object.keys(this.data.opinions).length }; }

  clear() { this.data = { opinions: {} }; this.save(); }
}
