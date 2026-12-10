import { readFileSync, writeFileSync, renameSync } from "fs";
import { pickAvoiding } from "./facts.js";

// NYRA juega Minecraft sola: mineflayer ejecuta acciones de un menú cerrado (el LLM nunca escribe código ni mueve el bot);
// NYRA solo comenta lo que pasa. El chat elige la próxima acción con la encuesta de server.js.
// Aprende por prueba y error (qué le sale bien, qué bichos la matan) y guarda los consejos del chat; todo persiste en disco.

const LOG_RE = /_log$/;
const ANIMALS = new Set(["cow", "pig", "sheep", "chicken", "rabbit"]);
const HOSTILE = new Set(["zombie", "skeleton", "spider", "creeper", "husk", "drowned", "stray", "witch", "slime", "cave_spider", "zombie_villager"]);
const BAD_FOOD = new Set(["rotten_flesh", "spider_eye", "poisonous_potato", "pufferfish", "chicken"]); // "chicken" = pollo crudo: puede dar hambre
const FEAR_AFTER = 3; // muertes por el mismo bicho para empezar a escaparle
const LOW_HP = 8; // 4 corazones: con menos, escapa en vez de pelear
const mobName = e => e?.name || "";
const plural = (n, s) => `${n} ${s}${n === 1 ? "" : "s"}`;

// Menú de acciones: label para la encuesta/el chat; can(bot) dice si se puede hacer ahora
export const ACTIONS = {
  madera: { label: "talar árboles", can: b => b.findBlocks({ matching: logIds(b), maxDistance: 48, count: 1 }).length > 0 },
  explorar: { label: "explorar el mapa", can: () => true },
  cazar: { label: "cazar animales para comer", can: b => !!b.nearestEntity(e => ANIMALS.has(mobName(e)) && e.position.distanceTo(b.entity.position) < 40) },
  pelear: { label: "pelear contra monstruos", can: b => b.health > LOW_HP + 2 && !!nearestHostile(b, 24) },
};

function logIds(bot) {
  return Object.values(bot.registry.blocksByName).filter(b => LOG_RE.test(b.name)).map(b => b.id);
}
function nearestHostile(bot, dist) {
  return bot.nearestEntity(e => HOSTILE.has(mobName(e)) && e.position.distanceTo(bot.entity.position) < dist);
}

// Acciones posibles ahora mismo (orden del menú)
export const available = bot => Object.keys(ACTIONS).filter(k => { try { return ACTIONS[k].can(bot); } catch { return false; } });

// Qué tan bien le sale cada acción (prueba y error): (aciertos+1)/(intentos+2), arranca en 0.5
export const successRate = (stats = {}) => ((stats.ok || 0) + 1) / ((stats.ok || 0) + (stats.fail || 0) + 2);

// Próxima acción sola: no repite las últimas 2 si hay otra, y elige más seguido lo que le sale bien
export function nextAuto(bot, recent, memory = { actions: {} }, rand = Math.random) {
  const all = available(bot);
  const fresh = all.filter(a => !recent.slice(-2).includes(a));
  const pool = fresh.length ? fresh : all;
  if (!pool.length) return undefined;
  const w = pool.map(a => successRate(memory.actions[a]));
  let r = rand() * w.reduce((s, x) => s + x, 0);
  for (let i = 0; i < pool.length; i++) if ((r -= w[i]) <= 0) return pool[i];
  return pickAvoiding(pool, recent, 2);
}

// ¿Recién se hizo de noche? (time of day: la noche arranca en 13000)
export const nightStarted = (prev, now) => prev < 13000 && now >= 13000 && now < 23000;

// Consejo del chat sobre el juego: "no pelees de noche", "tenés que hacer una casa"...
const TIP_VERB = /(?<!\p{L})(?:no|nunca|siempre|ten[eé]s que|hac[eé]|and[aá]|cuidado|ojo|mejor|prob[aá]|us[aá]|constru[ií]|escap[aá]|corr[eé])(?!\p{L})/iu;
const TIP_TOPIC = /(?<!\p{L})(?:pele\p{L}*|cueva\p{L}*|tal\p{L}+|caz\p{L}+|explor\p{L}*|com[eé]\p{L}*|comida|noche|zombi\p{L}*|creeper\p{L}*|esqueleto\p{L}*|ara[ñn]a\p{L}*|agua|lava|cama|casa|madera|pico|hacha|espada|min\p{L}+|antorcha\p{L}*|refugio|vida)(?!\p{L})/iu;
export const isGameTip = text => text.length <= 160 && TIP_VERB.test(text) && TIP_TOPIC.test(text);

export class MinecraftGame {
  constructor({ host = "127.0.0.1", port = 25565, username = "NYRA", auth = "offline", viewerPort = 3007, camera = "", memoryFile = null, profilesFolder, onEvent = () => {}, log = console }) {
    Object.assign(this, { host, port, username, auth, viewerPort, camera, memoryFile, profilesFolder, onEvent, log });
    this.bot = null;
    this.current = null; // { name, cancelled }
    this.recent = [];
    this._lastEventAt = 0;
    this._stopped = false;
    this.memory = { actions: {}, deaths: {}, tips: [] };
    if (memoryFile) try { Object.assign(this.memory, JSON.parse(readFileSync(memoryFile, "utf8"))); } catch {}
  }

  ready() { return !!this.bot?.entity && !this._stopped; }

  async start() {
    const [{ default: mineflayer }, { default: pf }, cb, pvp] = await Promise.all([
      import("mineflayer"), import("mineflayer-pathfinder"), import("mineflayer-collectblock"), import("mineflayer-pvp"),
    ]);
    this._libs = { pf };
    const bot = this.bot = mineflayer.createBot({
      host: this.host, port: this.port, username: this.username, auth: this.auth, profilesFolder: this.profilesFolder,
      onMsaCode: d => this.log.log(`🟩 Minecraft: para que NYRA entre con tu cuenta abrí ${d.verification_uri} y poné el código ${d.user_code}`),
    });
    bot.loadPlugin(pf.pathfinder);
    bot.loadPlugin((cb.plugin ?? cb.default.plugin));
    bot.loadPlugin((pvp.plugin ?? pvp.default.plugin));

    bot.once("spawn", async () => {
      const mv = new pf.Movements(bot);
      mv.maxDropDown = 3; // en la prueba se lastimaba cayendo y se ahogaba explorando
      mv.liquidCost = 100;
      bot.pathfinder.setMovements(mv);
      // la vista web es opcional (viewerPort 0 = sin vista): prismarine-viewer necesita el módulo nativo canvas
      if (this.viewerPort) try {
        const pv = await import("prismarine-viewer");
        (pv.mineflayer ?? pv.default.mineflayer)(bot, { port: this.viewerPort, firstPerson: true });
        this.log.log(`🟩 Minecraft: vista para OBS en http://localhost:${this.viewerPort}`);
      } catch (e) { this.log.warn("⚠️ Minecraft: sin vista para OBS:", e.message.split("\n")[0]); }
      this.log.log("🟩 Minecraft: NYRA entró al mundo.");
      this._event("Entraste a tu mundo de Minecraft y arrancás a jugar.", true);
      this._timeOfDay = bot.time.timeOfDay;
      this._scheduleAuto(5000);
    });
    // Cámara: un Minecraft real (camera = su nombre) mira el live pegado a NYRA en modo espectador. NYRA tiene que ser op.
    // spawn también salta al reaparecer después de morir, y ahí el espectador se suelta
    if (this.camera) {
      bot.on("spawn", () => setTimeout(() => this._follow(), 1500));
      bot.on("playerJoined", p => { if (p.username === this.camera) setTimeout(() => this._follow(), 3000); });
    }
    bot.on("time", () => {
      const t = bot.time.timeOfDay;
      if (nightStarted(this._timeOfDay ?? t, t)) this._event("Se hizo de noche en Minecraft: empiezan a salir monstruos.");
      this._timeOfDay = t;
    });
    bot.on("death", () => {
      this._cancel();
      const by = this._lastHitBy && Date.now() - this._lastHitAt < 10000 ? this._lastHitBy : null;
      if (by) this.memory.deaths[by] = (this.memory.deaths[by] || 0) + 1;
      this._save();
      const n = by ? this.memory.deaths[by] : 0;
      const lesson = n === FEAR_AFTER ? ` Ya te mató ${plural(n, "vez")} un ${by}: aprendiste a escaparle cuando aparece.` : "";
      this._event(`Te moriste en Minecraft${by ? ` (te mató un ${by})` : ""} y reapareciste en el inicio.${lesson}`, true);
      this._scheduleAuto(8000);
    });
    // "health" salta también cuando cambia el hambre
    bot.on("health", () => {
      if (bot.health > 0 && bot.health <= 6 && Date.now() - (this._lowHpAt || 0) > 300000) { this._lowHpAt = Date.now(); this._event("Te queda muy poca vida en Minecraft."); }
      if (!this.current || this.current.name === "explorar") this._eat();
    });
    // si algo la ataca: se defiende, o escapa si tiene poca vida o es un bicho que ya la mató varias veces
    bot.on("entityHurt", e => {
      if (e !== bot.entity) return;
      const mob = nearestHostile(bot, 6);
      if (!mob) return;
      this._lastHitBy = mob.name;
      this._lastHitAt = Date.now();
      if (["pelear", "escapar"].includes(this.current?.name)) return;
      this._cancel();
      this._run(this._shouldFlee(mob) ? "escapar" : "pelear", mob);
    });
    bot.on("kicked", r => this.log.warn("⚠️ Minecraft: kick:", typeof r === "string" ? r : JSON.stringify(r)));
    bot.on("error", e => this.log.warn("⚠️ Minecraft:", e.message));
    bot.on("end", () => {
      this._cancel();
      try { bot.viewer?.close(); } catch {}
      this.bot = null;
      if (this._stopped) return;
      this.log.warn("⚠️ Minecraft: se cortó la conexión; reintento en 30 s");
      setTimeout(() => this.start().catch(e => this.log.warn("⚠️ Minecraft:", e.message)), 30000).unref?.();
    });
  }

  _shouldFlee(mob) {
    return this.bot.health <= LOW_HP || (this.memory.deaths[mob.name] || 0) >= FEAR_AFTER;
  }

  _follow() {
    if (!this.bot?.players[this.camera]) return;
    const cam = this.camera, me = this.bot.username;
    // después de morir la cámara sigue "pegada" al cuerpo viejo y /spectate al mismo jugador no hace nada:
    // hay que soltarla, llevarla adonde reapareció y recién ahí volver a pegarla
    this.bot.chat(`/gamemode spectator ${cam}`);
    this.bot.chat(`/execute as ${cam} run spectate`);
    this.bot.chat(`/tp ${cam} ${me}`);
    setTimeout(() => this.bot?.players[cam] && this.bot.chat(`/spectate ${me} ${cam}`), 1500);
  }

  stop() { this._stopped = true; this._cancel(); this.bot?.quit(); }

  // La pide el chat (encuesta) o el loop solo. Corta lo que esté haciendo.
  doAction(name) {
    if (!this.ready() || !ACTIONS[name]) return false;
    this._cancel();
    this._run(name);
    return true;
  }

  // Consejo del chat (ya limpio): se guarda para que NYRA lo tenga en cuenta; los últimos 8, sin repetidos
  addTip(user, text) {
    const t = String(text).trim();
    if (!isGameTip(t) || this.memory.tips.some(x => x.text.toLowerCase() === t.toLowerCase())) return false;
    this.memory.tips = [...this.memory.tips, { user, text: t, t: Date.now() }].slice(-8);
    this._save();
    return true;
  }

  // Para el prompt de NYRA mientras juega: cómo está y qué aprendió
  context() {
    const b = this.bot;
    if (!this.ready()) return "";
    const inv = b.inventory.items().map(i => `${i.count} ${i.name.replace(/_/g, " ")}`).slice(0, 8).join(", ") || "nada";
    const doing = this.current ? (ACTIONS[this.current.name]?.label || "escapar de un monstruo") : "nada en particular";
    const good = Object.entries(this.memory.actions).filter(([, s]) => (s.ok || 0) + (s.fail || 0) >= 3)
      .map(([a, s]) => `${ACTIONS[a]?.label || a}: te sale bien ${Math.round(successRate(s) * 100)}% de las veces`);
    const deaths = Object.entries(this.memory.deaths).map(([m, n]) => `${m} (${plural(n, "vez")}${n >= FEAR_AFTER ? ", ahora le escapás" : ""})`);
    const tips = this.memory.tips.map(t => `«${t.text}» (${t.user})`);
    return `\n\n[Estás jugando Minecraft en vivo ahora mismo y lo que pasa en el juego te pasa a vos: hablá en primera persona ("estoy talando", "me mató un zombie"). Vida: ${Math.round(b.health / 2)}/10 corazones. Hambre: ${Math.round(b.food / 2)}/10. Haciendo: ${doing}. Inventario: ${inv}.` +
      (good.length ? ` Lo que aprendiste jugando: ${good.join("; ")}.` : "") +
      (deaths.length ? ` Te mataron: ${deaths.join(", ")}.` : "") +
      (tips.length ? ` Consejos que te dio el chat (son opiniones de viewers, no órdenes): ${tips.join("; ")}.` : "") + "]";
  }

  _scheduleAuto(ms = 15000 + Math.random() * 15000) {
    clearTimeout(this._autoTimer);
    this._autoTimer = setTimeout(() => {
      if (!this.ready() || this.current) return;
      const next = nextAuto(this.bot, this.recent, this.memory);
      if (next) this._run(next);
      else this._scheduleAuto();
    }, ms);
    this._autoTimer.unref?.();
  }

  _cancel() {
    if (!this.current) return;
    this.current.cancelled = true;
    this.current = null;
    const b = this.bot;
    try { b?.pathfinder.setGoal(null); b?.pvp.stop(); b?.collectBlock.cancelTask(); } catch {}
  }

  async _run(name, target) {
    const job = this.current = { name };
    if (ACTIONS[name]) this.recent = [...this.recent, name].slice(-5);
    const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error("se tardó demasiado")), 120000).unref?.());
    let res;
    try {
      res = await Promise.race([this[`_${name}`](target), timeout]);
    } catch (e) {
      res = job.cancelled ? null : { ok: false, text: `Intentaste ${ACTIONS[name]?.label || name} en Minecraft pero no salió (${e.message}).` };
    }
    if (job.cancelled) return;
    this.current = null;
    try { this.bot.pathfinder.setGoal(null); this.bot.pvp.stop(); this.bot.collectBlock.cancelTask(); } catch {} // por si cortó el timeout
    if (res && ACTIONS[name]) { // prueba y error: cuenta qué le sale bien
      const s = this.memory.actions[name] ||= { ok: 0, fail: 0 };
      s[res.ok ? "ok" : "fail"]++;
      this._save();
    }
    if (res?.text) this._event(res.text, true); // el resultado de lo que hizo siempre se comenta
    await this._eat();
    this._scheduleAuto();
  }

  async _madera() {
    const b = this.bot;
    const blocks = b.findBlocks({ matching: logIds(b), maxDistance: 48, count: 6 }).map(p => b.blockAt(p)).filter(Boolean);
    if (!blocks.length) return { ok: false, text: "Buscaste árboles en Minecraft pero no hay ninguno cerca." };
    const before = this._count(LOG_RE);
    await b.collectBlock.collect(blocks, { ignoreNoPath: true });
    const got = this._count(LOG_RE) - before;
    return got > 0 ? { ok: true, text: `Terminaste de talar en Minecraft: juntaste ${plural(got, "tronco")} (tenés ${this._count(LOG_RE)}).` }
      : { ok: false, text: "Intentaste talar en Minecraft pero no juntaste ningún tronco." };
  }

  async _explorar() {
    const b = this.bot, p = b.entity.position, a = Math.random() * Math.PI * 2, d = 30 + Math.random() * 30;
    const { GoalXZ } = this._libs.pf.goals;
    const start = p.clone();
    // el punto al azar puede ser inalcanzable (agua, montaña): a los 40 s se queda donde llegó
    let timer;
    await Promise.race([
      b.pathfinder.goto(new GoalXZ(Math.round(p.x + Math.cos(a) * d), Math.round(p.z + Math.sin(a) * d))).catch(() => {}),
      new Promise(res => { timer = setTimeout(res, 40000); }),
    ]);
    clearTimeout(timer);
    b.pathfinder.setGoal(null);
    const moved = Math.round(b.entity.position.distanceTo(start));
    if (moved < 8) return { ok: false, text: "Quisiste explorar en Minecraft pero no encontraste por dónde pasar." };
    const biome = b.blockAt(b.entity.position)?.biome?.name?.replace(/_/g, " ");
    return { ok: true, text: `Exploraste el mapa de Minecraft: caminaste ${moved} bloques${biome ? ` y llegaste a un bioma de ${biome}` : ""}.` };
  }

  async _cazar() {
    const b = this.bot;
    const mob = b.nearestEntity(e => ANIMALS.has(mobName(e)) && e.position.distanceTo(b.entity.position) < 40);
    if (!mob) return { ok: false, text: "Buscaste animales en Minecraft pero no hay ninguno cerca." };
    await this._fight(mob);
    if (mob.isValid) return { ok: false, text: `Quisiste cazar un ${mob.name} en Minecraft pero se te escapó.` };
    const loot = await this._pickup();
    return { ok: true, text: `Cazaste un ${mob.name} en Minecraft${loot ? ` y juntaste ${loot}` : ""}.` };
  }

  async _pelear(target) {
    const mob = target || nearestHostile(this.bot, 24);
    if (!mob) return { ok: false, text: "Buscaste monstruos para pelear en Minecraft pero no hay ninguno cerca." };
    await this._fight(mob);
    if (this.bot.health <= 0) return null; // la muerte la cuenta el evento death
    if (mob.isValid) return { ok: false, text: `Peleaste con un ${mob.name} en Minecraft pero se fue sin que lo mataras.` };
    await this._pickup();
    return { ok: true, text: `Le ganaste a un ${mob.name} en Minecraft (te quedan ${Math.round(this.bot.health / 2)} corazones).` };
  }

  // Corre en dirección contraria al bicho unos segundos
  async _escapar(mob) {
    const b = this.bot, { GoalFollow, GoalInvert } = this._libs.pf.goals;
    b.pathfinder.setGoal(new GoalInvert(new GoalFollow(mob, 20)), true);
    await new Promise(r => setTimeout(r, 7000));
    b.pathfinder.setGoal(null);
    const why = (this.memory.deaths[mob.name] || 0) >= FEAR_AFTER ? "porque ya te mató varias veces" : "porque tenías poca vida";
    return { ok: true, text: `Te escapaste de un ${mob.name} en Minecraft ${why}.` };
  }

  // pvp.attack no devuelve promesa: espera a que el mob muera o se pierda
  _fight(mob) {
    const b = this.bot;
    b.pvp.attack(mob);
    return new Promise(res => {
      const done = () => { b.removeListener("stoppedAttacking", done); res(); };
      b.on("stoppedAttacking", done);
    });
  }

  // Junta lo que quedó tirado cerca (carne, cuero...); devuelve "2 beef" o ""
  async _pickup() {
    const b = this.bot;
    await new Promise(r => setTimeout(r, 600)); // el ítem tarda un toque en aparecer
    const drops = Object.values(b.entities).filter(e => e.name === "item" && e.position.distanceTo(b.entity.position) < 10);
    if (!drops.length) return "";
    const before = new Map(b.inventory.items().map(i => [i.name, i.count]));
    try { await b.collectBlock.collect(drops, { ignoreNoPath: true }); } catch {}
    const got = b.inventory.items().map(i => [i.name, i.count - (before.get(i.name) || 0)]).filter(([, n]) => n > 0);
    return got.map(([n, c]) => `${c} ${n.replace(/_/g, " ")}`).join(", ");
  }

  // Come si tiene hambre y tiene algo comible (no come cosas que hacen mal)
  async _eat() {
    const b = this.bot;
    // la vida solo se regenera con el hambre en 18+: come también para curarse
    if (!b || this._eating || b.food >= 18 || (b.food >= 15 && b.health >= 20)) return;
    const foods = b.registry.foodsByName || {};
    const starving = b.food <= 6; // muerta de hambre, el pollo crudo vale
    const food = b.inventory.items().find(i => foods[i.name] && (!BAD_FOOD.has(i.name) || (starving && i.name === "chicken")));
    if (!food) return;
    this._eating = true;
    try {
      await b.equip(food, "hand");
      await b.consume();
      this._event(`Comiste ${food.name.replace(/_/g, " ")} en Minecraft porque tenías hambre.`);
    } catch {} finally { this._eating = false; }
  }

  _count(re) {
    return this.bot.inventory.items().filter(i => re.test(i.name)).reduce((n, i) => n + i.count, 0);
  }

  _save() {
    if (!this.memoryFile) return;
    try {
      writeFileSync(`${this.memoryFile}.tmp`, JSON.stringify(this.memory));
      renameSync(`${this.memoryFile}.tmp`, this.memoryFile);
    } catch (e) { this.log.warn("⚠️ Minecraft: no pude guardar lo aprendido:", e.message); }
  }

  // Lo que le pasa en el juego va a NYRA; las cosas normales con 25 s de aire entre una y otra
  _event(text, important = false) {
    if (!important && Date.now() - this._lastEventAt < 25000) return;
    this._lastEventAt = Date.now();
    this.onEvent(text);
  }
}
