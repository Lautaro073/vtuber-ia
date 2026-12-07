// Arena: cada viewer presente tiene una criatura (sale de su nombre) que pelea en pantalla.
// El azar y los resultados los pone el server; NYRA solo los relata.
// Sin apuestas: las predicciones son gratis y perder nunca resta puntos (reglas de TikTok sobre juegos de azar).
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

export const POSES = ["idle_1", "idle_2", "attack", "hurt", "faint"];
export const DEFAULT_CONFIG = {
  bg: true, spriteSize: 100, predictSec: 60, royaleCooldownMin: 5, tickPoints: 0, pvpReward: 30, royaleReward: 50, winnerPvp: 20, winnerRoyale: 50, // tickPoints en 0: premiar quedarse en el live es interacción incentivada para TikTok
  species: [ // Padoru = NYRA de Papá Noel (sprite del streamer, sin cambio de color)
    { name: "Brasín", file: "brasin", hue: true }, { name: "Gotín", file: "gotin", hue: true }, { name: "Musgo", file: "musgo", hue: true },
    { name: "Chispa", file: "chispa", hue: true }, { name: "Umbra", file: "umbra", hue: true }, { name: "Pedrusco", file: "pedrusco", hue: true },
    { name: "Nimbo", file: "nimbo", hue: true }, { name: "Púa", file: "pua", hue: true }, { name: "Padoru", file: "padoru-nyra", hue: false },
  ],
};
// Rangos válidos de cada número del panel
const RANGES = { spriteSize: [50, 300], predictSec: [15, 300], royaleCooldownMin: [0, 60], tickPoints: [0, 100], pvpReward: [0, 1000], royaleReward: [0, 1000], winnerPvp: [0, 1000], winnerRoyale: [0, 1000] };
export const MAX_SPECIES = 30;
const SPRITES_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "arena-sprites");

// Lista viva: creatureFor la lee en cada llamada (la actualiza setSpecies). Mismo orden que el default = mismas criaturas de siempre
export const SPECIES = DEFAULT_CONFIG.species.map(s => s.name);
export function setSpecies(names) { if (names.length) SPECIES.splice(0, SPECIES.length, ...names); }
// Una especie entra solo si tiene sus 5 poses (hasFile(file, pose) → bool)
export const eligibleSpecies = (species, hasFile) => species.filter(s => POSES.every(p => hasFile(s.file, p))).map(s => s.name);

export const fileFor = name => String(name || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "");

// Devuelve solo lo válido del parche, con los números acotados
export function sanitizeConfig(patch = {}) {
  const out = {};
  if (typeof patch.bg === "boolean") out.bg = patch.bg;
  for (const [k, [lo, hi]] of Object.entries(RANGES)) {
    const n = Number(patch[k]);
    if (patch[k] !== undefined && patch[k] !== "" && Number.isFinite(n)) out[k] = Math.min(hi, Math.max(lo, Math.round(n)));
  }
  return out;
}

// PNG cuadrado de 32 a 1024 px y hasta 2 MB (el ancho/alto salen del IHDR)
export function validateSprite(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 33) return { ok: false, reason: "No es un PNG" };
  if (buf.length > 2 * 1024 * 1024) return { ok: false, reason: "Pesa más de 2 MB" };
  if (!buf.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) || buf.toString("ascii", 12, 16) !== "IHDR") return { ok: false, reason: "No es un PNG" };
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  if (w !== h) return { ok: false, reason: `Tiene que ser cuadrado (es ${w}×${h})` };
  if (w < 32 || w > 1024) return { ok: false, reason: "El lado tiene que medir entre 32 y 1024 px" };
  return { ok: true, width: w, height: h };
}
const PRESENCE_MS = 20 * 60 * 1000;
const MAX_PRESENT = 30;
const CHALLENGE_MS = 50000;

const clean = s => String(s || "").trim().replace(/^@+/, "");
const same = (a, b) => clean(a).toLowerCase() === clean(b).toLowerCase();

function hash(str) { // FNV-1a
  let h = 2166136261;
  for (const c of String(str)) { h ^= c.codePointAt(0); h = Math.imul(h, 16777619) >>> 0; }
  return h;
}

export function creatureFor(username) {
  let s = hash(clean(username).toLowerCase());
  const next = n => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return (s >>> 8) % n; };
  const species = SPECIES[next(SPECIES.length)], hue = next(360);
  // mismo total para todos (3 de base + 12 repartidos): uno pega más, otro aguanta más, pero nadie nace perdedor
  const st = [3, 3, 3, 3];
  for (let i = 0; i < 12; i++) st[next(4)]++;
  return { species, hue, atk: st[0], def: st[1], spd: st[2], hp: st[3] };
}

// exacto → empieza con → contiene (sin importar mayúsculas ni la @ del principio)
export function fuzzyMatch(query, names) {
  const q = clean(query).toLowerCase();
  if (!q) return null;
  const low = names.map(n => String(n).toLowerCase());
  const i = [low.indexOf(q), low.findIndex(n => n.startsWith(q)), low.findIndex(n => n.includes(q))].find(i => i >= 0);
  return i === undefined ? null : names[i];
}

export class Arena {
  // points: apagado por defecto. TikTok restringió el LIVE dos veces con el sistema de puntos (interacción incentivada):
  // no se suman ni se muestran; los guardados quedan en el archivo por si algún día se vuelven a usar
  constructor({ file = null, now = Date.now, rng = Math.random, hasFile = null, points = false } = {}) {
    this.file = file; this.now = now; this.rng = rng; this.pointsOn = points;
    this.hasFile = hasFile || ((f, p) => existsSync(join(SPRITES_DIR, `${f}_${p}.png`)));
    this.points = {};
    this.config = structuredClone(DEFAULT_CONFIG);
    this.seenAt = new Map(); // usuario → última vez visto
    this.pending = null;     // desafío esperando respuesta
    this.active = null;      // { kind: "pvp"|"royale" } mientras hay pelea o predicción
    this.prediction = null;
    if (file && existsSync(file)) {
      try {
        const j = JSON.parse(readFileSync(file, "utf8"));
        this.points = j.points || {};
        Object.assign(this.config, sanitizeConfig(j.config));
        if (Array.isArray(j.config?.species)) this.config.species = j.config.species.filter(s => s?.name && s.file === fileFor(s.file)).slice(0, MAX_SPECIES).map(s => ({ name: String(s.name), file: s.file, hue: s.hue !== false }));
      } catch { /* archivo roto: se arranca de cero */ }
    }
    if (file || hasFile) this.applySpecies();
  }

  // Deja en creatureFor solo las especies con sus 5 poses; si no queda ninguna, no se toca
  applySpecies() { setSpecies(eligibleSpecies(this.config.species, this.hasFile)); }
  setConfig(patch) { Object.assign(this.config, sanitizeConfig(patch)); this._save(); }
  addSpecies(name, hue = true) {
    name = String(name || "").trim().slice(0, 20);
    const file = fileFor(name);
    if (!name || !file) return { ok: false, error: "Poné un nombre" };
    if (this.config.species.length >= MAX_SPECIES) return { ok: false, error: `Máximo ${MAX_SPECIES} especies` };
    if (this.config.species.some(s => s.file === file || s.name.toLowerCase() === name.toLowerCase())) return { ok: false, error: "Ya existe una especie con ese nombre" };
    this.config.species.push({ name, file, hue: hue !== false });
    this.applySpecies(); this._save();
    return { ok: true, file };
  }
  removeSpecies(file) {
    const n = this.config.species.length;
    this.config.species = this.config.species.filter(s => s.file !== file);
    if (this.config.species.length === n) return false;
    this.applySpecies(); this._save();
    return true;
  }
  setHue(file, hue) {
    const s = this.config.species.find(s => s.file === file);
    if (!s) return false;
    s.hue = !!hue; this._save();
    return true;
  }
  resetPoints() { this.points = {}; this._save(); }

  _save() {
    if (!this.file || this._timer) return;
    this._timer = setTimeout(() => { this._timer = null; this.flush(); }, 2000);
    this._timer.unref?.();
  }
  flush() { if (this.file) try { writeFileSync(this.file, JSON.stringify({ points: this.points, config: this.config })); } catch { /* disco bloqueado: no frena el directo */ } }

  // ── Presencia ──
  _expire() {
    const t = this.now();
    for (const [u, at] of this.seenAt) if (t - at > PRESENCE_MS) this.seenAt.delete(u);
  }
  seen(user) {
    const u = clean(user);
    if (!u) return;
    for (const k of this.seenAt.keys()) if (same(k, u)) this.seenAt.delete(k); // mismo nombre con otra mayúscula
    this.seenAt.set(u, this.now());
    this._expire();
    while (this.seenAt.size > MAX_PRESENT) this.seenAt.delete(this.seenAt.keys().next().value); // se va el más viejo
  }
  names() { this._expire(); return [...this.seenAt.keys()]; }
  present() { return this.names().map(user => ({ user, creature: creatureFor(user), points: this.pointsOf(user) })); }

  // ── Puntos ──
  pointsOf(user) { return this.points[clean(user).toLowerCase()] || 0; }
  addPoints(user, n) {
    const k = clean(user).toLowerCase();
    if (!k || !this.pointsOn) return;
    this.points[k] = Math.max(0, (this.points[k] || 0) + n);
    this._save();
  }
  tickPoints() { for (const u of this.names()) this.addPoints(u, this.config.tickPoints); }
  top(n = 3) {
    if (!this.pointsOn) return [];
    return Object.entries(this.points).sort((a, b) => b[1] - a[1]).slice(0, n).map(([user, points]) => ({ user, points }));
  }

  // ── PvP ──
  busy() { return !!(this.active || (this.pending && this.pending.until > this.now())); }
  challenge(a, b) {
    if (this.busy()) return { ok: false, reason: "busy" };
    const target = fuzzyMatch(b, this.names());
    if (!target) return { ok: false, reason: "not_present" };
    if (same(target, a)) return { ok: false, reason: "self" };
    this.pending = { a: clean(a), b: target, until: this.now() + CHALLENGE_MS };
    return { ok: true, a: this.pending.a, b: target };
  }
  cancelPending() { const p = this.pending; this.pending = null; return p; }
  accept(user) {
    const p = this.pending;
    if (!p || p.until < this.now() || !same(p.b, user)) return { ok: false, reason: "no_challenge" };
    this.pending = null;
    this.active = { kind: "pvp" };
    this.openPrediction("pvp", [p.a, p.b]);
    return { ok: true, a: p.a, b: p.b };
  }
  end() { this.active = null; this.prediction = null; }

  fight(a, b) {
    const ca = creatureFor(a), cb = creatureFor(b);
    // pesos medidos con miles de duelos simulados: +1 en cualquier stat vale parecido (antes el ataque decidía casi todo)
    // vida 30+5/punto, daño 6+1.2/ataque, defensa -5% de daño por punto, velocidad: 3.5% de esquive y 1.5% de crítico por punto
    const F = [{ name: a, c: ca, hp: 30 + ca.hp * 5 }, { name: b, c: cb, hp: 30 + cb.hp * 5 }];
    const turns = [];
    const hl = { dodge: null, crit: null };
    const tag = f => `el ${f.c.species} de @${f.name}`;
    let turn = F[0].c.spd === F[1].c.spd ? (this.rng() < 0.5 ? 0 : 1) : F[0].c.spd > F[1].c.spd ? 0 : 1; // el más rápido pega primero
    let last = null;
    for (let i = 0; i < 100 && F[0].hp > 0 && F[1].hp > 0; i++, turn = 1 - turn) {
      const at = F[turn], tg = F[1 - turn];
      const dodge = this.rng() < tg.c.spd * 0.035;
      const crit = !dodge && this.rng() < 0.05 + at.c.spd * 0.015;
      let dmg = 0;
      if (!dodge) {
        dmg = Math.max(1, Math.round((6 + at.c.atk * 1.2) * (0.8 + this.rng() * 0.4) * (1 - tg.c.def * 0.05)));
        if (crit) dmg *= 2;
        tg.hp = Math.max(0, tg.hp - dmg);
      }
      last = at;
      if (dodge && !hl.dodge) hl.dodge = `${tag(tg)} esquivó`;
      if (crit && !hl.crit) hl.crit = `crítico de @${at.name}`;
      turns.push({ attacker: at.name, target: tg.name, dmg, crit, dodge, hpA: F[0].hp, hpB: F[1].hp });
    }
    // Tope de 100 turnos (dos tanques que no se pueden dañar): gana el que quedó con más vida
    const w = F[0].hp === F[1].hp ? F[this.rng() < 0.5 ? 0 : 1] : F[0].hp > F[1].hp ? F[0] : F[1];
    const l = w === F[0] ? F[1] : F[0];
    const highlights = [hl.dodge, hl.crit, last && `golpe final de @${last.name}`].filter(Boolean).slice(0, 4);
    return { winner: w.name, loser: l.name, turns, highlights };
  }

  // ── Predicciones (gratis: acertar suma, errar no resta) ──
  openPrediction(kind, options) {
    this.prediction = { kind, options: options.map(clean), votes: new Map() };
  }
  predict(user, choice) {
    const p = this.prediction;
    if (!p) return { ok: false, reason: "closed" };
    const c = String(choice || "").trim();
    const pick = p.kind === "pvp" && /^[ab]$/i.test(c) ? p.options[c.toLowerCase() === "a" ? 0 : 1] : fuzzyMatch(c, p.options);
    if (!pick) return { ok: false, reason: "unknown" };
    p.votes.set(clean(user).toLowerCase(), pick); // el último voto pisa al anterior
    return { ok: true, choice: pick };
  }
  closePrediction(winner) {
    const p = this.prediction;
    this.prediction = null;
    if (!p) return [];
    const reward = p.kind === "royale" ? this.config.royaleReward : this.config.pvpReward;
    const right = [...p.votes].filter(([, c]) => same(c, winner)).map(([u]) => u);
    right.forEach(u => this.addPoints(u, reward));
    return right;
  }
}
