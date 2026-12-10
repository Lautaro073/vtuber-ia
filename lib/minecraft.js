import { pickAvoiding } from "./facts.js";

// NYRA juega Minecraft sola: mineflayer ejecuta acciones de un menú cerrado (el LLM nunca escribe código ni mueve el bot);
// NYRA solo comenta lo que pasa. El chat elige la próxima acción con la encuesta de server.js.

const LOG_RE = /_log$/;
const ANIMALS = new Set(["cow", "pig", "sheep", "chicken", "rabbit"]);
const HOSTILE = new Set(["zombie", "skeleton", "spider", "creeper", "husk", "drowned", "stray", "witch", "slime", "cave_spider", "zombie_villager"]);
const mobName = e => e?.name || "";

// Menú de acciones: label para la encuesta/el chat; can(bot) dice si se puede hacer ahora
export const ACTIONS = {
  madera: { label: "talar árboles", can: b => b.findBlocks({ matching: logIds(b), maxDistance: 48, count: 1 }).length > 0 },
  explorar: { label: "explorar el mapa", can: () => true },
  cazar: { label: "cazar animales para comer", can: b => !!b.nearestEntity(e => ANIMALS.has(mobName(e)) && e.position.distanceTo(b.entity.position) < 40) },
  pelear: { label: "pelear contra monstruos", can: b => !!nearestHostile(b, 24) },
};

function logIds(bot) {
  return Object.values(bot.registry.blocksByName).filter(b => LOG_RE.test(b.name)).map(b => b.id);
}
function nearestHostile(bot, dist) {
  return bot.nearestEntity(e => HOSTILE.has(mobName(e)) && e.position.distanceTo(bot.entity.position) < dist);
}

// Acciones posibles ahora mismo (orden del menú)
export const available = bot => Object.keys(ACTIONS).filter(k => { try { return ACTIONS[k].can(bot); } catch { return false; } });

// Próxima acción sola: no repite las últimas 2 si hay otra
export const nextAuto = (bot, recent) => pickAvoiding(available(bot), recent, 2);

// ¿Recién se hizo de noche? (time of day: la noche arranca en 13000)
export const nightStarted = (prev, now) => prev < 13000 && now >= 13000 && now < 23000;

export class MinecraftGame {
  constructor({ host = "127.0.0.1", port = 25565, username = "NYRA", auth = "offline", viewerPort = 3007, profilesFolder, onEvent = () => {}, log = console }) {
    Object.assign(this, { host, port, username, auth, viewerPort, profilesFolder, onEvent, log });
    this.bot = null;
    this.current = null; // { name, token }
    this.recent = [];
    this._lastEventAt = 0;
    this._stopped = false;
  }

  ready() { return !!this.bot?.entity && !this._stopped; }

  async start() {
    const [{ default: mineflayer }, { default: pf }, cb, pvp, pv] = await Promise.all([
      import("mineflayer"), import("mineflayer-pathfinder"), import("mineflayer-collectblock"), import("mineflayer-pvp"), import("prismarine-viewer"),
    ]);
    this._libs = { pf, viewer: pv.mineflayer ?? pv.default.mineflayer };
    const bot = this.bot = mineflayer.createBot({
      host: this.host, port: this.port, username: this.username, auth: this.auth, profilesFolder: this.profilesFolder,
      onMsaCode: d => this.log.log(`🟩 Minecraft: para que NYRA entre con tu cuenta abrí ${d.verification_uri} y poné el código ${d.user_code}`),
    });
    bot.loadPlugin(pf.pathfinder);
    bot.loadPlugin((cb.plugin ?? cb.default.plugin));
    bot.loadPlugin((pvp.plugin ?? pvp.default.plugin));

    bot.once("spawn", () => {
      bot.pathfinder.setMovements(new pf.Movements(bot));
      try { this._libs.viewer(bot, { port: this.viewerPort, firstPerson: true }); } catch (e) { this.log.warn("⚠️ Minecraft: no pude abrir la vista:", e.message); }
      this.log.log(`🟩 Minecraft: NYRA entró al mundo. Vista para OBS: http://localhost:${this.viewerPort}`);
      this._event("Entraste a tu mundo de Minecraft y arrancás a jugar.", true);
      this._timeOfDay = bot.time.timeOfDay;
      this._scheduleAuto(5000);
    });
    bot.on("time", () => {
      const t = bot.time.timeOfDay;
      if (nightStarted(this._timeOfDay ?? t, t)) this._event("Se hizo de noche en Minecraft: empiezan a salir monstruos.");
      this._timeOfDay = t;
    });
    bot.on("death", () => { this._cancel(); this._event("Te moriste en Minecraft y reapareciste en tu cama o en el inicio.", true); this._scheduleAuto(8000); });
    bot.on("health", () => {
      if (bot.health > 0 && bot.health <= 6 && Date.now() - (this._lowHpAt || 0) > 60000) { this._lowHpAt = Date.now(); this._event("Te queda muy poca vida en Minecraft."); }
    });
    // si algo la ataca, se defiende sola
    bot.on("entityHurt", e => {
      if (e !== bot.entity) return;
      const mob = nearestHostile(bot, 6);
      if (mob && this.current?.name !== "pelear") { this._cancel(); this._run("pelear", mob); }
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

  stop() { this._stopped = true; this._cancel(); this.bot?.quit(); }

  // La pide el chat (encuesta) o el loop solo. Corta lo que esté haciendo.
  doAction(name) {
    if (!this.ready() || !ACTIONS[name]) return false;
    this._cancel();
    this._run(name);
    return true;
  }

  _scheduleAuto(ms = 15000 + Math.random() * 15000) {
    clearTimeout(this._autoTimer);
    this._autoTimer = setTimeout(() => {
      if (!this.ready() || this.current) return;
      const next = nextAuto(this.bot, this.recent);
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
    this.recent = [...this.recent, name].slice(-5);
    const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error("se tardó demasiado")), 120000).unref?.());
    let msg;
    try {
      msg = await Promise.race([this[`_${name}`](target), timeout]);
    } catch (e) {
      msg = job.cancelled ? null : `Intentaste ${ACTIONS[name].label} en Minecraft pero no salió (${e.message}).`;
    }
    if (job.cancelled) return;
    this.current = null;
    try { this.bot.pathfinder.setGoal(null); this.bot.pvp.stop(); this.bot.collectBlock.cancelTask(); } catch {} // por si cortó el timeout
    if (msg) this._event(msg);
    this._scheduleAuto();
  }

  async _madera() {
    const b = this.bot;
    const blocks = b.findBlocks({ matching: logIds(b), maxDistance: 48, count: 6 }).map(p => b.blockAt(p)).filter(Boolean);
    if (!blocks.length) return "Buscaste árboles en Minecraft pero no hay ninguno cerca.";
    const before = this._count(LOG_RE);
    await b.collectBlock.collect(blocks, { ignoreNoPath: true });
    const got = this._count(LOG_RE) - before;
    return got > 0 ? `Terminaste de talar en Minecraft: juntaste ${got} tronco${got === 1 ? "" : "s"} (tenés ${this._count(LOG_RE)}).` : "Intentaste talar en Minecraft pero no juntaste ningún tronco.";
  }

  async _explorar() {
    const b = this.bot, p = b.entity.position, a = Math.random() * Math.PI * 2, d = 30 + Math.random() * 30;
    const { GoalXZ } = this._libs.pf.goals;
    await b.pathfinder.goto(new GoalXZ(Math.round(p.x + Math.cos(a) * d), Math.round(p.z + Math.sin(a) * d)));
    const biome = b.blockAt(b.entity.position)?.biome?.name?.replace(/_/g, " ");
    return `Exploraste un poco el mapa de Minecraft${biome ? ` y llegaste a un bioma de ${biome}` : ""}.`;
  }

  async _cazar() {
    const b = this.bot;
    const mob = b.nearestEntity(e => ANIMALS.has(mobName(e)) && e.position.distanceTo(b.entity.position) < 40);
    if (!mob) return "Buscaste animales en Minecraft pero no hay ninguno cerca.";
    await this._fight(mob);
    return `Cazaste un ${mob.name} en Minecraft.`;
  }

  async _pelear(target) {
    const mob = target || nearestHostile(this.bot, 24);
    if (!mob) return "Buscaste monstruos para pelear en Minecraft pero no hay ninguno cerca.";
    await this._fight(mob);
    return this.bot.health > 0 ? `Le ganaste a un ${mob.name} en Minecraft (te quedan ${Math.round(this.bot.health / 2)} corazones).` : null;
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

  _count(re) {
    return this.bot.inventory.items().filter(i => re.test(i.name)).reduce((n, i) => n + i.count, 0);
  }

  // Lo que le pasa en el juego va a NYRA; las cosas normales con 25 s de aire entre una y otra
  _event(text, important = false) {
    if (!important && Date.now() - this._lastEventAt < 25000) return;
    this._lastEventAt = Date.now();
    this.onEvent(text);
  }
}
