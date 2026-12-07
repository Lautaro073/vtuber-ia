// Battle royale de la Arena: la misma simulación la corre el server (para saber quién gana y dar los puntos)
// y el overlay /arena (para mostrarla). Con la misma semilla y el mismo paso fijo dan exactamente lo mismo,
// así que lo que se ve en pantalla es lo que pasó. No usar Math.random acá: rompería esa igualdad.

export const SIM_DT = 1 / 30;
const W = 1920, MIN_X = 70, MAX_X = W - 70;
const REACH = 95;        // hasta dónde llega un golpe hacia adelante
const ZONE_START = 20;   // segundos: después la zona se va cerrando hacia el centro
const ZONE_CLOSE = 25;   // segundos que tarda en cerrarse
const MAX_T = 120;       // tope por si dos tanques no se pueden matar

function rng32(seed) { // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function zone(t) {
  const k = Math.min(1, Math.max(0, (t - ZONE_START) / ZONE_CLOSE));
  const half = ((MAX_X - MIN_X) / 2) * (1 - k) + 180 * k; // al final quedan ~360 px
  return { lo: W / 2 - half, hi: W / 2 + half, closing: k > 0 };
}

// parts: [{ user, creature }] (creature de creatureFor)
export function createRoyale(parts, seed) {
  const rnd = rng32(seed);
  const lineup = [...parts];
  for (let i = lineup.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [lineup[i], lineup[j]] = [lineup[j], lineup[i]]; }
  const n = lineup.length;
  const f = lineup.map((p, i) => {
    const hp = 30 + p.creature.hp * 5; // mismos pesos que el duelo (lib/arena.js fight)
    return {
      user: p.user, c: p.creature, hp, max: hp,
      x: MIN_X + ((i + 0.5) * (MAX_X - MIN_X)) / n, dir: rnd() < 0.5 ? -1 : 1, y: 0, vy: 0,
      cd: 0.6 + rnd() * 1.6, swing: -1, hurt: 0, kb: 0, outAt: null,
    };
  });
  return { t: 0, f, rnd, hits: [], order: [], done: n < 2, winner: n === 1 ? f[0].user : null, bigCrit: null, lastBlow: null };
}

function eliminate(s, b) {
  b.hp = 0; b.outAt = s.t; s.order.push(b.user);
}

function swingHits(s, a) {
  // solo le pega a alguien que esté adelante (hacia donde mira), cerca y a la misma altura más o menos
  let best = null, bestD = Infinity;
  for (const b of s.f) {
    if (b === a || b.outAt !== null) continue;
    const d = (b.x - a.x) * a.dir;
    if (d < -10 || d > REACH || Math.abs(a.y - b.y) > 70) continue;
    if (d < bestD) { best = b; bestD = d; }
  }
  if (!best) return; // golpe al aire
  const b = best;
  const miss = s.rnd() < 0.05 + b.c.spd * 0.035;
  const crit = !miss && s.rnd() < 0.05 + a.c.spd * 0.015;
  const dmg = miss ? 0 : Math.max(2, Math.round((6 + a.c.atk * 1.2) * (0.6 + s.rnd() * 0.8) * (1 - b.c.def * 0.05))) * (crit ? 2 : 1); // con azar: no gana siempre el de mejores números
  b.hp = Math.max(0, b.hp - dmg);
  if (!miss) { b.hurt = 0.35; b.kb = a.dir * 280; }
  s.hits.push({ t: s.t, attacker: a.user, target: b.user, dmg, crit, miss });
  if (crit && (!s.bigCrit || dmg > s.bigCrit.dmg)) s.bigCrit = { by: a.user, to: b.user, dmg };
  if (b.hp === 0) { eliminate(s, b); s.lastBlow = a.user; }
}

export function stepRoyale(s) {
  if (s.done) return;
  const dt = SIM_DT;
  s.t += dt;
  const { lo, hi } = zone(s.t);
  for (const a of s.f) {
    if (a.outAt !== null) continue;
    if (a.swing < 0) { // camina como siempre: para adelante y a veces se da vuelta
      a.x += a.dir * 45 * dt;
      if (s.rnd() < dt * 0.3) a.dir = -a.dir;
    }
    a.x += a.kb * dt; a.kb *= 0.85;
    if (a.x < lo) { a.x = lo; a.dir = 1; } else if (a.x > hi) { a.x = hi; a.dir = -1; }
    if (a.y === 0 && a.vy === 0 && s.rnd() < dt * 0.15) a.vy = 300 + s.rnd() * 180; // salta
    if (a.y > 0 || a.vy !== 0) { a.y += a.vy * dt; a.vy -= 1100 * dt; if (a.y <= 0) { a.y = 0; a.vy = 0; } }
    if (a.hurt > 0) a.hurt -= dt;
    if (a.swing >= 0) { // tira el golpe aunque no haya nadie: pega solo si hay alguien adelante
      const prev = a.swing;
      a.swing += dt;
      if (prev < 0.2 && a.swing >= 0.2) swingHits(s, a);
      if (a.swing >= 0.45) { a.swing = -1; a.cd = 0.5 + s.rnd() * 1.2; }
    } else if ((a.cd -= dt) <= 0) a.swing = 0;
  }
  let alive = s.f.filter(a => a.outAt === null);
  if (s.t >= MAX_T) { // tope: quedan afuera los de menos vida
    alive.sort((x, y) => x.hp - y.hp);
    while (alive.length > 1) eliminate(s, alive.shift());
  }
  if (alive.length <= 1) { s.done = true; s.winner = alive[0]?.user ?? s.order.at(-1); }
}

// corre todo de una (lo usa el server)
export function runRoyale(parts, seed) {
  const s = createRoyale(parts, seed);
  while (!s.done) stepRoyale(s);
  return s;
}
