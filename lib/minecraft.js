import { readFileSync, writeFileSync, renameSync, appendFileSync } from "fs";
import { isDeepStrictEqual } from "node:util";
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
const BED_DIRS = [[1, 0, "east"], [-1, 0, "west"], [0, 1, "south"], [0, -1, "north"]];
const bedMate = block => {
  const props = block?.getProperties?.(), dir = BED_DIRS.find(d => d[2] === props?.facing);
  if (!/_bed$/.test(block?.name || "") || !dir || !["head", "foot"].includes(props.part)) return null;
  const sign = props.part === "head" ? -1 : 1;
  return block.position.offset(sign * dir[0], 0, sign * dir[1]);
};
const completeBed = (b, block) => {
  const mate = bedMate(block), other = mate && b.blockAt(mate), props = block?.getProperties?.(), pair = other?.getProperties?.();
  return !!other && other.name === block.name && pair?.facing === props.facing
    && pair?.part === (props.part === "head" ? "foot" : "head");
};
const mobName = e => e?.name || "";
// La referencia pertenece a esta conexión. Un nombre guardado tras morir no identifica al agresor.
const angryEnderman = b => b.nyraEnderman?.until > Date.now() && b.nyraEnderman.mob.isValid !== false
  ? b.nyraEnderman.mob : null;
const hostile = (b, e) => HOSTILE.has(mobName(e)) || (e?.name === "enderman" && angryEnderman(b) === e);

function guardEndermanGaze(b) {
  // También cubre el look directo del pathfinder y objetivos detrás de la cara.
  const unsafe = (yaw, pitch) => {
    const p = b.entity.position, eye = p.y + (b.entity.eyeHeight ?? 1.62);
    return Object.values(b.entities || {}).some(e => {
      if (e.name !== "enderman" || e.isValid === false || !e.position || e.position.distanceTo(p) > 16) return false;
      const x = e.position.x - p.x, z = e.position.z - p.z, y = e.position.y + 2.55 - eye;
      const along = -x * Math.sin(yaw) - z * Math.cos(yaw);
      return Math.abs(x * Math.cos(yaw) - z * Math.sin(yaw)) < 0.55
        && along * Math.cos(pitch) + y * Math.sin(pitch) > 0
        && Math.abs(y * Math.cos(pitch) - along * Math.sin(pitch)) < 0.6;
    });
  };
  const look = b.look?.bind(b), lookAt = b.lookAt?.bind(b);
  if (look) b.look = (yaw, pitch, force) => look(yaw, unsafe(yaw, pitch) ? -Math.PI / 2 : pitch, force);
  if (lookAt) b.lookAt = (point, force) => {
    const p = b.entity.position, x = point.x - p.x, z = point.z - p.z;
    const pitch = Math.atan2(point.y - p.y - (b.entity.eyeHeight ?? 1.62), Math.hypot(x, z));
    return lookAt(unsafe(Math.atan2(-x, -z), pitch) ? p.offset(0, -1, 0) : point, force);
  };
}
const plural = (n, s) => `${n} ${n === 1 ? s : s.endsWith("z") ? s.slice(0, -1) + "ces" : s + "s"}`; // vez → veces

const ORES = ["diamond_ore", "deepslate_diamond_ore", "iron_ore", "deepslate_iron_ore", "coal_ore", "deepslate_coal_ore"]; // sin cobre: le gastaba el pico entero (28 cobres) y no le sirve
const STONE = ["stone", "andesite", "diorite", "granite"];
export const ES = { wooden_pickaxe: "un pico de madera", wooden_sword: "una espada de madera", wooden_axe: "un hacha de madera", stone_pickaxe: "un pico de piedra", stone_sword: "una espada de piedra", stone_axe: "un hacha de piedra", stone_shovel: "una pala de piedra", shield: "un escudo", iron_pickaxe: "un pico de hierro", iron_sword: "una espada de hierro", diamond_pickaxe: "un pico de diamante", diamond_sword: "una espada de diamante" };
export const isNight = t => t >= 13000 && t < 23000;
// Luz del cielo + techo real: algunos chunks de superficie llegan con skylight 0.
// Sin chunk cargado, conservar la protección nocturna.
export function underground(bot) {
  const p = bot?.entity?.position;
  const h = bot?.nyraMemory?.house;
  // El techo y el alero también quitan skylight; el túnel debajo sigue siendo cueva.
  if (validHouse(h) && p && p.y >= h.y - 0.5 && p.y < h.y + 4
    && p.x >= h.x - 2 && p.x < h.x + 7 && p.z >= h.z - 2 && p.z < h.z + 7) return false;
  if (!p?.offset || bot.blockAt?.(p.offset(0, 1.62, 0))?.skyLight !== 0) return false;
  if (p.y < 50) return true; // cavernas profundas cuyo techo queda fuera del sondeo
  const head = p.offset(0, 1.62, 0).floored();
  // hojas y troncos no son techo de cueva: en el bosque cortaba la caza con "Saliste de la cueva" en loop
  for (let y = 1; y <= 20; y++) { const r = bot.blockAt?.(head.offset(0, y, 0)); if (r?.boundingBox === "block" && !/leaves|_log$|_wood$|mushroom_block/.test(r.name || "")) return true; }
  return false;
}
const stillDark = t => isNight(t) || t >= 23000 || t < 600; // al amanecer los bichos siguen hasta que el sol los quema
const invNames = b => b.inventory.items().map(i => i.name);
const soundPick = i => (i.count ?? 1) > 0 && (!i.maxDurability || i.maxDurability - (i.durabilityUsed || 0) >= Math.max(12, i.maxDurability * 0.15));
const reservePick = i => soundPick(i) && (!i.maxDurability || i.maxDurability - (i.durabilityUsed || 0) >= 60);
// El pico activo puede tener <60 usos: con un repuesto sano no hace falta fabricar un tercero.
const toolNames = b => {
  const items = b.inventory.items(), hasReserve = items.some(i => /^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name) && reservePick(i));
  return items.filter(i => (i.count ?? 1) > 0 && (/_pickaxe$/.test(i.name) ? soundPick(i)
    && (hasReserve || !/^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name) || reservePick(i))
    : !i.maxDurability || i.maxDurability - (i.durabilityUsed || 0) >= 12)).map(i => i.name);
};
const countIn = (b, re) => b.inventory.items().filter(i => re.test(i.name)).reduce((n, i) => n + i.count, 0);
const usableItem = i => (i.count ?? 1) > 0 && (!i.maxDurability || i.maxDurability > (i.durabilityUsed || 0));
const usableWeapon = (b, re = /_(sword|axe)$/) => b.inventory.items().some(i => re.test(i.name) && usableItem(i));
export function recordLocalDeath(memory, pos, at = Date.now()) {
  const deaths = (memory.localDeaths || []).filter(d => at - d.at < 120000 && at >= d.at);
  deaths.push({ pos: [pos.x, pos.y, pos.z], at });
  memory.localDeaths = deaths;
  if (deaths.length >= 2) memory.spawnCamp = { pos: [pos.x, pos.y, pos.z], pending: true };
}
const respawnThreat = b => b.nyraDeath && Date.now() - b.nyraDeath.at < 60000
  && b.nyraDeath.pos?.distanceTo(b.entity.position) <= 8;
export function combatShouldFlee(bot, mob, deaths = bot.nyraMemory?.deaths || {}) {
  if (bot.health <= LOW_HP) return true;
  if (!usableWeapon(bot, /_sword$/)) return true;
  if (mob.name === "enderman" && !usableWeapon(bot, /^(iron|diamond|netherite)_sword$/)
    && !Object.values(ARMOR_SLOT).some(slot => /_(helmet|chestplate|leggings|boots)$/.test(bot.inventory.slots?.[slot]?.name))) return true;
  if (hostile(bot, mob) && mineDanger(bot, mob)) return true;
  if (mob.name === "witch" && (bot.health < 16 || !usableWeapon(bot, /^(iron|diamond|netherite)_sword$/))) return true;
  if (mob.name === "creeper" && bot.health <= 12) return true;
  const brave = bot.health >= 16 && usableWeapon(bot, /^(stone|iron|diamond|netherite)_sword$/);
  return bot.health <= LOW_HP || !brave && (deaths[mob.name] || 0) >= FEAR_AFTER;
}
const outnumbered = (b, target) => new Set([...Object.values(b.entities || {}), target].filter(e => e && hostile(b, e)
  && e.isValid !== false && e.position?.distanceTo(b.entity.position) < 8 && mobReachable(b, e, true))
  .map(e => e.id ?? e)).size >= 2;
const mineDanger = (b, target) => underground(b) && (b.health < 12 || outnumbered(b, target));
const miningLight = b => countIn(b, /^torch$/) + 4 * Math.min(countIn(b, /^(coal|charcoal)$/), countIn(b, /^stick$/)) >= 8;
export function recoverySafe(bot, killer = bot.nyraDeath?.by || bot.nyraMemory?.lastDeath?.by || bot.nyraLastHitBy) {
  return !HOSTILE.has(killer) || !combatShouldFlee(bot, { name: killer });
}
export const shelterTravelBudget = distance => Number.isFinite(distance) && distance >= 0 && distance <= 150
  ? Math.min(180000, Math.max(60000, Math.ceil(distance * 1000 + 30000))) : 0;

// Nunca perseguir a través de pisos de una cueva. La defensa inmediata sigue disponible.
export function mobReachable(bot, mob, defending = false) {
  const p = bot.entity.position, q = mob?.position;
  if (!q || mob.isValid === false) return false;
  if (defending && q.distanceTo(p) < 4) return true;
  if (Number.isFinite(p.y) && Number.isFinite(q.y) && Math.abs(q.y - p.y) > 6) return false;
  if (ANIMALS.has(mob.name) && underground(bot) && q.offset && bot.blockAt?.(q.offset(0, 1.62, 0))?.skyLight > 0) {
    // El pozo nocturno no es una expedición minera: permitir elegir comida antes de destaparlo.
    const entrance = bot.nyraMemory?.shelterPit?.entrance;
    const foodOutsidePit = Array.isArray(entrance) && entrance.length === 3 && entrance.every(Number.isFinite)
      && p.floored().x === entrance[0] && p.floored().z === entrance[2]
      && p.y >= entrance[1] - 4 && p.y <= entrance[1] - 2
      && q.y >= entrance[1] - 1 && q.y <= entrance[1] + 2
      && needsRecoveryFood(bot) && shelterExitSafe(bot, true);
    if (!foodOutsidePit) return false;
  }
  return !avoidUnderwaterTarget(p, mob, r => bot.blockAt?.(r));
}
const visibleMiningOres = b => {
  const at = p => b.blockAt(p), origin = b.entity.position, center = origin.floored();
  // Filtrar ANTES del count: las vetas enterradas no deben tapar las caras visibles.
  const found = b.findBlocks({ matching: blockIds(b, ORES), maxDistance: 8, count: 100,
    useExtraInfo: block => !!block?.position && exposed(at, block.position) });
  const candidates = new Map(found.map(p => [p.toString(), p]));
  // El octaedro de findBlocks(8) omite esquinas de secciones contiguas aunque
  // queden a 1-4 bloques. Sondear el entorno cargado incluye paredes, techo y piso.
  for (let x = -4; x <= 4; x++) for (let y = -4; y <= 4; y++) for (let z = -4; z <= 4; z++) {
    const p = center.offset(x, y, z);
    if (ORES.includes(at(p)?.name)) candidates.set(p.toString(), p);
  }
  return seenOres(at, [...candidates.values()], origin);
};
const miningBlocked = b => {
  const empty = b.nyraMemory?.miningEmpty, p = b.entity.position;
  return empty?.count >= 2 && !!empty.pos && Math.hypot(p.x - empty.pos.x, p.y - empty.pos.y, p.z - empty.pos.z) < 8;
};

const gearKind = name => name.match(/_(pickaxe|sword|axe|shovel|hoe|helmet|chestplate|leggings|boots)$/)?.[1] || (name === "shield" ? "shield" : null);
const gearRank = i => {
  if (i.maxDurability && i.durabilityUsed >= i.maxDurability) return -1;
  const tier = ["wooden", "leather", "golden", "chainmail", "stone", "iron", "diamond", "netherite"].indexOf(i.name.split("_")[0]);
  return (tier + 1) * 100000 + Math.max(0, (i.maxDurability || 100) - (i.durabilityUsed || 0));
};
const kitFood = n => !BAD_FOOD.has(n) && /^(cooked_\w+|bread|baked_potato|apple|golden_apple|golden_carrot|carrot|potato|beetroot|beef|porkchop|mutton|rabbit|cod|salmon)$/.test(n);
// Referencias a los ítems originales: permiten mover el SLOT del repuesto, no el mejor pico por error.
export function reserveKit(items, worn = [], hunger = 20) {
  const carry = [], store = [], best = new Map();
  for (const i of [...items, ...worn].filter(Boolean)) {
    const kind = gearKind(i.name);
    if (kind === "pickaxe" && !reservePick(i)) continue;
    if (kind && (!best.has(kind) || gearRank(i) > gearRank(best.get(kind)) || worn.includes(i) && gearRank(i) === gearRank(best.get(kind)))) best.set(kind, i);
  }
  const mainPick = best.get("pickaxe");
  const picks = new Set(items.filter(i => gearKind(i.name) === "pickaxe" && reservePick(i)
    && (i === mainPick || /^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name)))
    .sort((a, b) => gearRank(b) - gearRank(a)).slice(0, mainPick && !/^wooden_/.test(mainPick.name) ? 2 : 1));
  // hierro: es el material del camino (pico, espada, 24 de armadura); con tope 3 guardaba el resto y nunca juntaba la armadura
  const remaining = { stone: 32, logs: 8, planks: 16, coal: 8, torch: 32, food: 8, iron: 64, diamond: 3, dirt: 16, wheat: 3, seeds: 16 };
  const cooked = i => /^(cooked_|bread$|baked_potato$|golden_)/.test(i.name) ? 1 : 0;
  for (const item of [...items].sort((a, c) => cooked(c) - cooked(a))) {
    if (!(item.count > 0)) continue;
    const kind = gearKind(item.name);
    const group = /^(cobblestone|cobbled_deepslate)$/.test(item.name) ? "stone" : LOG_RE.test(item.name) ? "logs"
      : /_planks$/.test(item.name) ? "planks" : /^(coal|charcoal)$/.test(item.name) ? "coal"
      : item.name === "torch" ? "torch" : kitFood(item.name) || hunger <= 14 && item.name === "chicken" ? "food" : item.name === "iron_ingot" ? "iron"
      : item.name === "diamond" ? "diamond" : /^(dirt|netherrack)$/.test(item.name) ? "dirt" : item.name === "wheat" ? "wheat" : item.name === "wheat_seeds" ? "seeds" : null;
    let keep = item.count;
    if (kind) keep = (kind === "pickaxe" ? picks.has(item) : best.get(kind) === item && gearRank(item) >= 0) ? 1 : 0;
    else if (group) { keep = Math.min(item.count, remaining[group]); remaining[group] -= keep; }
    else if (/^raw_(iron|gold)$/.test(item.name)) keep = item.count; // para fundir: guardarlo lo dejaba sin hierro en el loop mina→cofre
    else if (/^(raw_\w+|\w+_ingot|emerald|redstone|lapis_lazuli|\w+_wool|chicken)$/.test(item.name)) keep = 0;
    if (keep) carry.push({ item, count: keep });
    if (item.count > keep) store.push({ item, count: item.count - keep });
  }
  return { carry, store };
}
export function reserveDeposit(items, stored = [], worn = [], hunger = 20) {
  let room = Math.max(0, 2 - stored.filter(i => /_pickaxe$/.test(i.name)).reduce((n, i) => n + (i.count || 0), 0));
  return reserveKit(items, worn, hunger).store.filter(e => !/_pickaxe$/.test(e.item.name) || room-- > 0);
}
export function reserveWithdrawal(carried, stored, worn = [], hunger = 20) {
  const chest = new Set(stored);
  // Los suministros que ya lleva consumen primero el cupo del kit.
  const kit = reserveKit([...carried, ...stored], worn).carry.filter(e => chest.has(e.item)
    && (gearKind(e.item.name) || kitFood(e.item.name) || /_(log|planks)$/.test(e.item.name)
      || /^(cobblestone|cobbled_deepslate|coal|charcoal|torch|iron_ingot|raw_iron|raw_gold|diamond|dirt|netherrack|wheat|wheat_seeds|bucket|water_bucket)$/.test(e.item.name)));
  // Pollo crudo: retirarlo para cocinar, sin convertirlo en comida segura para comer ni cambiar el depósito.
  let chicken = Math.max(0, 8 - carried.filter(i => i.name === "chicken").reduce((n, i) => n + i.count, 0));
  for (const item of stored) if (item.name === "chicken" && item.count > 0 && chicken > 0) {
    const count = Math.min(item.count, chicken); kit.push({ item, count }); chicken -= count;
  }
  return hunger <= 14 ? kit.sort((a, b) => Number(kitFood(b.item.name) || b.item.name === "chicken")
    - Number(kitFood(a.item.name) || a.item.name === "chicken")) : kit;
}
const meaningfulWithdrawal = e => e.count >= 8 || gearKind(e.item.name) || kitFood(e.item.name)
  || /^(chicken|raw_iron|raw_gold|iron_ingot|diamond|wheat_seeds|wheat|bucket|water_bucket)$/.test(e.item.name);

// También se aplica al método directo: un plan no debe saltear la reserva.
const storedTool = (b, tool) => tool && b.nyraMemory?.chest?.items?.some(i => i.count > 0
  && gearKind(i.name) === gearKind(tool) && Math.floor(gearRank(i) / 100000) >= Math.floor(gearRank({ name: tool }) / 100000)
  && (!i.maxDurability || i.maxDurability - (i.durabilityUsed || 0) >= (/_pickaxe$/.test(tool) ? 60 : 12)));
const wornItems = b => [5, 6, 7, 8, 45].map(slot => b.inventory.slots?.[slot]).filter(Boolean);
// Mineflayer 4.39 también pisa oxygenLevel y emite breath con air_supply de OTRAS entidades.
// La metadata propia es autoritativa; oxygenLevel sólo respalda el arranque sin metadata.
const oxygenOf = b => Number.isFinite(b.entity?.metadata?.[1]) ? Math.round(b.entity.metadata[1] / 15)
  : Number.isFinite(b.oxygenLevel) ? b.oxygenLevel : undefined;
const wetBlock = blk => /water|kelp|seagrass|bubble_column/.test(blk?.name || "")
  || [true, "true"].includes(blk?.getProperties?.().waterlogged);
// nadando (pose de nado, ojos a ~0.4) o agachada la cabeza real está más abajo que 1.62: se ahogó 2 veces con
// "cabeza afuera" mientras el server la tenía sumergida. Con poco aire cuenta como mojada si los pies y el cuerpo lo están.
const headWet = b => !!b.entity.position?.offset && (wetBlock(b.blockAt?.(b.entity.position.offset(0, 1.62, 0)))
  || (oxygenOf(b) ?? 20) < 20 && [0.1, 1.1].every(dy => wetBlock(b.blockAt?.(b.entity.position.offset(0, dy, 0)))));
const onDryLand = b => !!b.entity.position?.floored && !headWet(b)
  && isDryLanding(p => b.blockAt?.(p), b.entity.position.floored().offset(0, -1, 0));
const airRecovered = b => oxygenOf(b) >= 18 || onDryLand(b);
// Una emergencia sigue pendiente aunque cambie la pose o termine el intento de rescate.
const needsAir = b => oxygenOf(b) <= 10 && headWet(b) || b.nyraAirRecovery === true && !airRecovered(b);
const travelNeedsAir = b => needsAir(b) || headWet(b) && oxygenOf(b) < 18;
const surfaceTravelFloor = (b, pos) => !underground(b) && !headWet(b) && pos.y >= b.entity.position.y - 4
  ? Math.floor(b.entity.position.y) - 4 : null;

export function airEscapeDecision(bot) {
  const head = bot.entity.position.offset(0, 1.62, 0).floored(), at = q => bot.blockAt(q);
  // Una muestra seca a 1.62 no confirma que los ojos de la pose de nado respiren.
  if (airRecovered(bot)) return { kind: "safe" };
  if (!headWet(bot)) return { kind: "breathe", target: head };
  const air = q => /^(air|cave_air)$/.test(at(q)?.name || "");
  if (air(head)) return { kind: "rise", target: head.offset(0, 1, 0) }; // ojos de pie secos, pero la pose de nado sigue bajo agua
  const diggable = q => { const blk = at(q); return blk?.boundingBox === "block" && blk.diggable !== false
    && !/bedrock|obsidian|lava|magma|sand|gravel|_door|_bed|chest/.test(blk.name) && !houseProtected(bot.nyraMemory?.house, q)
    && !FACES.some(v => /lava/.test(at(q.offset(...v))?.name || "")); };
  const ceiling = head.offset(0, 1, 0);
  if (diggable(ceiling)) return { kind: "dig", target: ceiling };
  // La superficie de la columna propia tiene prioridad sobre una bolsa lateral.
  for (let dy = 1; dy <= 32; dy++) {
    const q = head.offset(0, dy, 0);
    if (air(q)) return { kind: "surface", target: ceiling, air: q };
    if (!wetBlock(at(q))) break;
  }
  // Buscar aire por agua conectada: no apuntar a una bolsa detrás de una pared.
  const queue = [{ q: head, first: null, depth: 0 }], visited = new Set([head.toString()]);
  for (let i = 0; i < queue.length && i < 300; i++) {
    const { q, first, depth } = queue[i];
    if (depth >= 10) continue;
    for (const [x, y, z] of [[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]) {
      const n = q.offset(x, y, z), key = n.toString();
      if (visited.has(key) || Math.abs(n.x - head.x) > 4 || Math.abs(n.z - head.z) > 4) continue;
      visited.add(key);
      const next = first || n;
      if (air(n)) return { kind: "surface", target: next, air: n };
      if (at(n)?.name === "water") queue.push({ q: n, first: next, depth: depth + 1 });
    }
  }
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const q = head.offset(x, 0, z);
    if (diggable(q)) return { kind: "dig", target: q };
  }
  return { kind: "rise", target: ceiling };
}

// Simular el hueco ANTES de picar: hasta tres bloques de caída, con piso cargado y seco.
export function safeMineSupport(blockAt, feet, removed = []) {
  const p = feet.floored();
  for (let depth = 1; depth <= 4; depth++) {
    const q = p.offset(0, -depth, 0);
    if (removed.some(r => r.x === q.x && r.y === q.y && r.z === q.z)) continue;
    const blk = blockAt(q);
    if (!blk || wetBlock(blk) || /lava|magma|cactus|campfire/.test(blk.name)) return false;
    if (blk.boundingBox === "block") return true;
  }
  return false;
}
const safeMineFloorDig = (b, pos, feet = b.entity.position) => {
  const p = feet.floored();
  return pos.x !== p.x || pos.z !== p.z || pos.y >= p.y
    || safeMineSupport(q => b.blockAt(q), p, [pos]);
};

// Próxima herramienta que le conviene fabricar según lo que ya tiene (null si no le falta nada que pueda hacer)
export function nextTool(names, cobble = 0, iron = 0, diamond = 0) {
  const has = re => names.some(n => re.test(n));
  if (!has(/_pickaxe$/)) return cobble >= 3 ? "stone_pickaxe" : "wooden_pickaxe"; // con piedra encima, directo a piedra
  if (!has(/_sword$/)) return cobble >= 2 ? "stone_sword" : "wooden_sword";
  if (diamond >= 3 && !has(/^diamond_pickaxe$/)) return "diamond_pickaxe";
  if (diamond >= 2 && !has(/^diamond_sword$/)) return "diamond_sword";
  if (iron >= 3 && !has(/^(iron|diamond)_pickaxe$/)) return "iron_pickaxe";
  if (iron >= 2 && !has(/^(iron|diamond)_sword$/)) return "iron_sword";
  if (iron >= 1 && !has(/^shield$/) && has(/^(iron|diamond)_pickaxe$/)) return "shield"; // 1 hierro + 6 tablas: frena flechas, golpes y explosiones
  if (cobble >= 3 && !has(/^(stone|iron|diamond)_pickaxe$/)) return "stone_pickaxe";
  if (cobble >= 2 && !has(/^(stone|iron|diamond)_sword$/)) return "stone_sword";
  // con pico de piedra ya, el resto del juego de piedra: hacha (madera más rápido) y pala (tierra)
  if (has(/^(stone|iron|diamond)_pickaxe$/)) {
    if (!has(/^(stone|iron|diamond)_axe$/)) { if (cobble >= 3) return "stone_axe"; if (!has(/_axe$/)) return "wooden_axe"; }
    if (cobble >= 1 && !has(/^(stone|iron|diamond)_shovel$/)) return "stone_shovel";
  }
  // un pico de piedra no alcanza para bajar y hacer el túnel (se gasta en ~40 escalones): lleva uno de repuesto
  if (cobble >= 6 && names.filter(n => n === "stone_pickaxe").length < 2 && !has(/^(iron|diamond)_pickaxe$/)) return "stone_pickaxe";
  return null;
}

// Lo mejor que tiene de un tipo (_sword, _pickaxe): hierro > piedra > oro > madera
const TIER = ["diamond_", "iron_", "stone_", "golden_", "wooden_"];
// basura: no la usa para nada (no planta, no decora, la carne podrida enferma) JUNK_RE = /^(rotten_flesh|poisonous_potato|spider_eye|diorite|granite|andesite|tuff|calcite|[a-z_]+_sapling|wheat_seeds|[a-z_]+_tulip|dandelion|poppy|gravel|raw_copper|copper_ingot|cobbled_deepslate)$/;
const bestOf = (b, suffix) => b.inventory.items().filter(i => i.name.endsWith(suffix) && (suffix !== "_sword" || usableItem(i)))
  .sort((x, y) => TIER.findIndex(t => x.name.startsWith(t)) - TIER.findIndex(t => y.name.startsWith(t)))[0];

// Armadura de hierro (en el orden que más protege por lingote) y el slot del cuerpo donde va
export const ARMOR = [
  { item: "iron_chestplate", ingots: 8, slot: "torso", es: "una pechera de hierro" },
  { item: "iron_leggings", ingots: 7, slot: "legs", es: "unas grebas de hierro" },
  { item: "iron_helmet", ingots: 5, slot: "head", es: "un casco de hierro" },
  { item: "iron_boots", ingots: 4, slot: "feet", es: "unas botas de hierro" },
];
const ARMOR_SLOT = { head: 5, torso: 6, legs: 7, feet: 8 }; // slots de armadura en el inventario del jugador
const wearing = (b, piece) => b.inventory.slots[ARMOR_SLOT[piece.slot]]?.name === piece.item;
export const nextArmor = (b, ingots) => ARMOR.find(p => !wearing(b, p) && !invNames(b).includes(p.item) && ingots >= p.ingots) || null;

// Horno (minecraft-data trae las recetas de crafteo pero no las de horno): qué se funde/cocina y en qué sale
const CHARCOAL_WOODS = ["oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak"];
export const SMELT = {
  raw_iron: "iron_ingot", raw_gold: "gold_ingot", // el cobre no le sirve para nada del camino: no gasta carbón en eso
  beef: "cooked_beef", porkchop: "cooked_porkchop", mutton: "cooked_mutton", chicken: "cooked_chicken",
  rabbit: "cooked_rabbit", cod: "cooked_cod", salmon: "cooked_salmon", potato: "baked_potato",
  ...Object.fromEntries(CHARCOAL_WOODS.flatMap(w =>
    [`${w}_log`, `stripped_${w}_log`, `${w}_wood`, `stripped_${w}_wood`].map(n => [n, "charcoal"]))),
};
const SMELT_ORDER = Object.keys(SMELT); // primero metales, después comida
// combustible y cuántos ítems funde cada uno
export const FUEL = { coal: 8, charcoal: 8, stick: 0.5,
  ...Object.fromEntries(CHARCOAL_WOODS.map(w => [`${w}_planks`, 1.5])),
  ...Object.fromEntries(Object.keys(SMELT).filter(n => SMELT[n] === "charcoal").map(n => [n, 1.5])) };
const RAW_FOOD = ["beef", "porkchop", "mutton", "chicken", "cod", "salmon", "potato", "rabbit"];
const needsCarbon = b => countIn(b, /^torch$/) + 4 * countIn(b, /^(coal|charcoal)$/) < 8;
const wantsCharcoal = b => needsCarbon(b) || b.nyraMemory?.plan?.items?.some(i => !i.skip && i.until?.item === "charcoal"
  && countIn(b, /^charcoal$/) < (i.until.count || 1));
const smeltables = b => SMELT_ORDER.map(n => b.inventory.items().find(i => i.name === n && i.count > 0)).filter(i => i
  && (SMELT[i.name] !== "charcoal" || wantsCharcoal(b))
  && (!RAW_FOOD.includes(i.name) || b.food <= 14 || b.nyraMemory?.foodPrep || RAW_FOOD.reduce((t, f) => t + countIn(b, new RegExp(`^${f}$`)), 0) >= 4))
  .sort((a, c) => (b.food <= 8 ? Number(RAW_FOOD.includes(c.name)) - Number(RAW_FOOD.includes(a.name)) : 0)
    || Number(SMELT[c.name] === "charcoal") - Number(SMELT[a.name] === "charcoal")); // hambre crítica: comida; luego asegurar luz
const smeltable = b => smeltables(b)[0];
const furnaceKey = p => `${p.x},${p.y},${p.z}`;
const MAX_FURNACES = 3;

export function pendingFurnaces(entries) {
  const valid = new Map();
  for (const f of Array.isArray(entries) ? entries : []) {
    if (!f?.pos || ![f.pos.x, f.pos.y, f.pos.z].every(Number.isInteger)
      || !Object.hasOwn(SMELT, f.input) || SMELT[f.input] !== f.out
      || !Number.isInteger(f.n) || f.n < 1 || f.n > 64 || !Number.isFinite(f.at) || f.at < 0) continue;
    valid.set(furnaceKey(f.pos), { pos: { x: f.pos.x, y: f.pos.y, z: f.pos.z }, input: f.input, out: f.out, n: f.n, at: f.at });
  }
  return [...valid.values()];
}
export function registerFurnace(entries, entry) {
  const valid = pendingFurnaces([entry])[0];
  return valid ? [...pendingFurnaces(entries).filter(f => furnaceKey(f.pos) !== furnaceKey(valid.pos)), valid] : pendingFurnaces(entries);
}
export function readyFurnaces(entries, origin, now = Date.now()) {
  return pendingFurnaces(entries).filter(f => now >= f.at + f.n * 10000
    && Math.hypot(f.pos.x - origin?.x, f.pos.y - origin?.y, f.pos.z - origin?.z) < 48);
}
// Instantáneas de slots: preferir el mismo input, sin mezclar recetas ni salidas.
export function selectFurnace(furnaces, input) {
  const fits = f => (!f.input || f.input.name === input && f.input.count < 64)
    && (!f.output || f.output.name === SMELT[input]);
  return furnaces.find(f => f.input?.name === input && fits(f)) || furnaces.find(f => !f.input && fits(f));
}
const furnaceBlocks = b => {
  const id = b.registry?.blocksByName?.furnace?.id;
  if (id == null) return [];
  const positions = b.findBlocks?.({ matching: [id], maxDistance: 32, count: MAX_FURNACES }) || [];
  return positions.map(p => b.blockAt(p)).filter(f => f?.name === "furnace");
};
const furnaceInventory = b => {
  const counts = new Map();
  for (const i of b.inventory.items()) if (i.count > 0) counts.set(i.name, (counts.get(i.name) || 0) + i.count);
  return JSON.stringify([...counts].sort(([a], [c]) => a.localeCompare(c)));
};
const furnaceLoadCooling = b => {
  const fail = b.nyraMemory?.furnaceLoadFailure;
  return !!fail && Date.now() - fail.at < 5 * 60000 && fail.inventory === furnaceInventory(b);
};
// Una carga puede fallar después de que Paper haya aceptado el ítem.
// Revisar también hornos sin registro antes de salir a buscar comida.
function urgentFurnaces(b) {
  if (b.food == null || b.food > 6 || furnaceCooling(b) || nearestHostile(b, 8)) return [];
  const p = b.entity.position, pending = pendingFurnaces(b.nyraMemory?.furnaces);
  const limit = needsRecoveryFood(b) ? 16 : 64;
  const distance = f => Math.hypot(f.pos.x - p.x, f.pos.y - p.y, f.pos.z - p.z);
  const meals = pending.filter(f => kitFood(f.out) && distance(f) <= limit
    && Date.now() - (b.nyraOvenCheck?.[furnaceKey(f.pos)] ?? -Infinity) >= 10000);
  if (meals.length) return meals.sort((a, c) => distance(a) - distance(c));
  const failure = b.nyraMemory?.furnaceLoadFailure?.at;
  if (!failure && b.inventory.items().some(i => i.count > 0 && (kitFood(i.name) || RAW_FOOD.includes(i.name)))) return [];
  return furnaceBlocks(b).map(block => ({ pos: block.position, probe: true }))
    .filter(f => {
      const key = furnaceKey(f.pos), checked = b.nyraOvenCheck?.[key];
      return distance(f) <= limit && !pending.some(e => furnaceKey(e.pos) === key)
        && (checked == null || checked < failure || Date.now() - checked >= 300000);
    });
}
const canSmelt = b => {
  if (furnaceLoadCooling(b)) return false;
  const inputs = smeltables(b);
  if (!inputs.some(i => fuelOf(b, undefined, i.name))) return false;
  const blocks = furnaceBlocks(b), pending = pendingFurnaces(b.nyraMemory?.furnaces);
  if (blocks.length < MAX_FURNACES && (invNames(b).includes("furnace") || countIn(b, /^cobblestone$/) >= 8)) return true;
  const slots = blocks.map(block => {
    const f = pending.find(f => furnaceKey(f.pos) === furnaceKey(block.position));
    return { input: f ? { name: f.input, count: f.n } : null };
  });
  return inputs.some(i => !!selectFurnace(slots, i.name))
    || !blocks.length && !!b.nyraMemory?.house?.furniture?.includes("furnace");
};

// Mañas que aprende jugando (como un humano novato): empieza sin saberlas y las aprende por experiencia o por el chat
export const LESSONS = {
  ahorrar_pico: { es: "el pico bueno guardalo para los minerales; la piedra se pica con el más barato que sirva",
    tip: /pico.{0,40}(hierro|piedra|madera|bueno)|(guard|ahorr|gast)\p{L}*.{0,30}pico/iu },
  combustible: { es: "en el horno conviene carbón, y la madera guardala para construir",
    tip: /carb[oó]n|(madera|tablas?).{0,30}horno|horno.{0,30}(madera|tablas?)/iu },
  equiparse: { es: "después de morir, primero equiparte (herramientas, arma, comida) y recién ahí retomar lo que estabas haciendo",
    tip: /(equip|arm[aá]|prepar)\p{L}*.{0,40}(antes|primero|despu[eé]s de morir)|(antes|primero).{0,30}(equip|herramienta|espada|arma)/iu },
  casa_cerca: { es: "la casa conviene cerca de donde reaparecés; si queda lejísimos no llegás nunca",
    tip: /casa.{0,40}(cerca|lejos)|(cerca|lejos).{0,40}casa/iu },
};
export const lessonFromTip = text => Object.keys(LESSONS).find(k => LESSONS[k].tip.test(text)) || null;
const WOOD_FUEL = /(_planks|_log|_wood|^stick)$/;
const KEEP_WOOD = 8; // con la maña aprendida, no quema madera si le quedan menos que esto
// Combustible: de novata quema lo primero que encuentra (madera incluida); sabiendo, carbón primero y guarda madera
export const fuelOf = (b, smart = b.nyraMemory?.lessons?.combustible, input) => {
  const charcoal = SMELT[input] === "charcoal";
  const items = b.inventory.items().map(i => charcoal && i.name === input ? { ...i, count: i.count - 1 } : i)
    .filter(i => FUEL[i.name] * i.count >= 1); // 1 palo suelto no alcanza ni para un item
  // Para fabricar carbón vegetal puede gastar madera reservada; siempre deja un tronco de entrada.
  if (charcoal) return items.find(i => /_planks$/.test(i.name)) || items[0];
  if (!smart) return items[0];
  const wood = items.filter(i => WOOD_FUEL.test(i.name)).reduce((n, i) => n + i.count, 0);
  return items.find(i => !WOOD_FUEL.test(i.name)) || (wood > KEEP_WOOD ? items[0] : undefined);
};
// Pico para un bloque: de novata el mejor que tiene; sabiendo, el más barato que lo pueda sacar
const PICK_CHEAP = ["wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe", "golden_pickaxe"];
export const pickFor = (b, block, smart = b.nyraMemory?.lessons?.ahorrar_pico) => {
  const candidates = b.inventory.items().filter(i => i.name.endsWith("_pickaxe")
    && (!i.maxDurability || i.maxDurability > (i.durabilityUsed || 0))
    && (!block?.harvestTools || block.harvestTools[i.type ?? b.registry.itemsByName?.[i.name]?.id]));
  // Cambiar al repuesto con >=60 usos antes de gastar el pico corto; guardar el 15% para salir.
  const reserve = candidates.filter(reservePick), sound = candidates.filter(soundPick);
  const usable = reserve.length ? reserve : sound.length ? sound : candidates;
  return smart ? PICK_CHEAP.map(n => usable.find(i => i.name === n)).find(Boolean)
    : usable.sort((x, y) => TIER.findIndex(t => x.name.startsWith(t)) - TIER.findIndex(t => y.name.startsWith(t)))[0];
};

const FACES = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const exposed = (blockAt, p) => FACES.some(v => /^(air|cave_air)$/.test(blockAt(p.offset(...v))?.name || ""));
const fluidNear = (blockAt, p) => [[0, 0, 0], ...FACES].some(v => /water|lava/.test(blockAt(p.offset(...v))?.name || ""));

// Leer el chunk no equivale a ver: solo cuentan caras al aire, a ocho bloques.
export const seenOres = (blockAt, positions, origin) => positions.filter(p => p.distanceTo(origin) <= 8
  && ORES.includes(blockAt(p)?.name) && exposed(blockAt, p));

export const torchCraftsNeeded = (stock, fuel, sticks) => Math.max(0, Math.min(Math.ceil((16 - stock) / 4), fuel, sticks));
const coalLit = (b, p) => !isNight(b.time?.timeOfDay ?? 0) && /coal_ore$/.test(b.blockAt(p)?.name || "")
  && FACES.some(v => { const a = b.blockAt(p.offset(...v)); return /^(air|cave_air)$/.test(a?.name || "") && (a.skyLight > 0 || a.light >= 8); });
const safeCoal = b => visibleMiningOres(b).filter(p => coalLit(b, p));
export const isDryLanding = (blockAt, p) => {
  const floor = blockAt(p);
  return floor?.boundingBox === "block" && !wetBlock(floor) && !/lava|magma|cactus|campfire/.test(floor.name)
    && [1, 2].every(y => { const b = blockAt(p.offset(0, y, 0)); return b && b.boundingBox !== "block" && !wetBlock(b) && !/lava/.test(b.name); });
};
// Recorrer celdas contiguas (también en diagonal), sin saltarse un pozo entre muestras.
// Sólo planificar agua cargada, al aire y con una orilla seca comprobada al otro lado.
export function waterCrossing(blockAt, origin, destination) {
  const first = origin.floored(), last = destination.floored(), blocks = [];
  const dx = last.x - first.x, dz = last.z - first.z;
  let p = first, previous = null, start = null, level = null, shallow = true;
  const clear = q => [1, 2].every(y => {
    const b = blockAt(q.offset(0, y, 0));
    return b && b.boundingBox !== "block" && !wetBlock(b) && !/lava/.test(b.name);
  });
  for (let i = 0; i < 32; i++) {
    if (level === null) {
      const surface = [0, -1, -2, -3].map(y => p.offset(0, y, 0))
        .find(q => wetBlock(blockAt(q)) && clear(q));
      if (surface) {
        if (!previous) return null;
        level = surface.y;
        const bank = previous.offset(0, level - previous.y, 0);
        if (!isDryLanding(blockAt, bank)) return null;
        start = bank.offset(0, 1, 0);
      } else if (![0, -1, -2, -3].some(y => isDryLanding(blockAt, p.offset(0, y, 0)))) return null;
    }
    if (level !== null) {
      const q = p.offset(0, level - p.y, 0), b = blockAt(q);
      if (isDryLanding(blockAt, q)) return { start, end: q.offset(0, 1, 0), blocks, shallow };
      if (!b || !wetBlock(b) || !clear(q)) return null;
      const floor = blockAt(q.offset(0, -1, 0));
      shallow &&= !!floor && floor.boundingBox === "block" && !wetBlock(floor)
        && !/lava|magma|cactus|campfire/.test(floor.name);
      blocks.push(q);
    }
    if (p.x === last.x && p.z === last.z) break;
    previous = p;
    const tx = p.x === last.x ? Infinity : (Math.abs(p.x - first.x) + 1) / Math.abs(dx);
    const tz = p.z === last.z ? Infinity : (Math.abs(p.z - first.z) + 1) / Math.abs(dz);
    p = tx <= tz ? p.offset(Math.sign(dx), 0, 0) : p.offset(0, 0, Math.sign(dz));
  }
  return null;
}
const SHELTER_FILL = /^(dirt|cobblestone|cobbled_deepslate)$|_planks$/;
export const dryShelterSpot = (blockAt, feet) => isDryLanding(blockAt, feet.offset(0, -1, 0));
export function safeShelterPit(bot, feet) {
  const at = p => bot.blockAt(p), handOnly = !bot.inventory.items().some(i => SHELTER_FILL.test(i.name) || i.name.endsWith("_pickaxe"));
  return dryShelterSpot(at, feet) && !houseProtected(bot.nyraMemory?.house, feet.offset(0, -1, 0))
    && [1, 2, 3].every(d => {
      const q = feet.offset(0, -d, 0), block = at(q);
      return block?.boundingBox === "block" && block.diggable !== false && !/leaves|log|bedrock|magma/.test(block.name)
        && (!handOnly || /^(dirt|grass_block|podzol|mycelium)$/.test(block.name)) && !fluidNear(at, q);
    }) && at(feet.offset(0, -4, 0))?.boundingBox === "block"
    && [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([x, z]) => at(feet.offset(x, -1, z))?.boundingBox === "block");
}
export const avoidUnderwaterTarget = (origin, mob, blockAt) => !!mob?.position && origin.y - mob.position.y > 3
  && (mob.isInWater || [0, 1].some(y => /water/.test(blockAt(mob.position.offset(0, y, 0))?.name || "")));

// Se consulta después de abrir un mineral; _harvest expande la veta de forma incremental.
export function veinNeighbours(blockAt, p, name) {
  const found = [];
  for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
    if (!x && !y && !z) continue;
    const q = p.offset(x, y, z);
    if (blockAt(q)?.name === name) found.push(q);
  }
  return found;
}

// Casa de 5x5 (adentro 3x3), paredes de 3 de alto, techo, puerta al oeste y muebles. Coordenadas relativas a la esquina.
export function housePlan() {
  const walls = [], roof = [];
  const edge = (x, z) => x === 0 || z === 0 || x === 4 || z === 4;
  for (let y = 0; y < 3; y++) for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) {
    if (edge(x, z) && !(x === 0 && z === 2 && y < 2)) walls.push([x, y, z]); // hueco de la puerta
  }
  for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) roof.push([x, 3, z]);
  // el techo de afuera hacia adentro: cada bloque se apoya en la pared o en uno ya puesto
  const ring = ([x, , z]) => Math.min(x, z, 4 - x, 4 - z);
  roof.sort((a, b) => ring(a) - ring(b));
  return { walls, roof };
}
// stand = dónde se para para ponerlo (la cama crece hacia donde mira: de (1,1) mirando +x queda en (2,1)-(3,1))
export const FURNITURE = [
  { item: "crafting_table", es: "la mesa de crafteo", at: [1, 0, 3], stand: [2, 0, 2] },
  { item: "furnace", es: "el horno", at: [2, 0, 3], stand: [2, 0, 2] },
  { item: "chest", es: "un cofre", at: [3, 0, 3], stand: [2, 0, 2] },
  { item: "bed", es: "la cama", at: [2, 0, 1], stand: [1, 0, 1] },
  { item: "door", es: "la puerta", at: [0, 0, 2], stand: [1, 0, 2] },
];
const validHouse = h => !!h && [h.x, h.y, h.z].every(Number.isFinite);
export const houseProtected = (h, p) => validHouse(h) && !!p
  && p.x >= h.x && p.x < h.x + 5 && p.z >= h.z && p.z < h.z + 5 && p.y >= h.y - 1 && p.y < h.y + 4;
export const insideHouse = (h, p) => validHouse(h) && !!p
  && p.x >= h.x && p.x < h.x + 5 && p.z >= h.z && p.z < h.z + 5 && p.y >= h.y - 1 && p.y < h.y + 3;
export const houseDoor = h => {
  if (!validHouse(h)) return null;
  if (Array.isArray(h.door) && h.door.length === 3 && h.door.every(Number.isFinite)
    && [h.x, h.x + 4].includes(h.door[0]) && h.door[1] === h.y && h.door[2] > h.z && h.door[2] < h.z + 4)
    return { x: h.door[0], y: h.door[1], z: h.door[2] };
  const [x, y, z] = FURNITURE.find(f => f.item === "door").at;
  return { x: h.x + x, y: h.y + y, z: h.z + z };
};
export const shouldBoat = ({ distance, waterRatio = 0, swimming = false, failed = false, hasBoat = false, canCraft = false }) =>
  distance > 20 && (hasBoat || canCraft) && (swimming || waterRatio >= 0.5 || failed);
const BOAT_RE = /(?:_boat|^boat)$/;
const vehicleSneak = (b, state) => {
  b.setControlState?.("sneak", state);
  // Mineflayer 4.39 usa player_input desde 1.21.3, pero hasta 1.21.5
  // Paper necesita PRESS/RELEASE_SHIFT_KEY para el estado real de sneak.
  // 1.21.6 elimina esos comandos: limitar el puente a las versiones afectadas.
  if (/^1\.21\.[3-5]$/.test(b.version)) b._client?.write("entity_action", {
    entityId: b.entity.id, actionId: state ? 0 : 1, jumpBoost: 0,
  });
};
const boatResources = b => {
  if (Object.values(b.entities || {}).some(e => BOAT_RE.test(e.name || "") && e.isValid !== false
    && !e.passengers?.length && e.position.distanceTo(b.entity.position) <= 16)) return true;
  if (b.inventory.items().some(i => BOAT_RE.test(i.name) && i.count > 0)) return true;
  const woods = new Map();
  for (const i of b.inventory.items()) {
    const name = i.name.replace(/_(log|planks)$/, "");
    if (!/_(log|planks)$/.test(i.name) || !b.registry.itemsByName?.[`${name}_boat`]) continue;
    woods.set(name, (woods.get(name) || 0) + i.count * (LOG_RE.test(i.name) ? 4 : 1));
  }
  return [...woods.values()].some(n => n >= 5);
};
// sin pico y lejos de casa no llega al cofre del repuesto: quedaba sin poder cavar (pasó a 45 bloques, bajo tierra)
const strandedNoPick = (b, tool) => {
  const h = b.nyraMemory?.house, p = b.entity?.position;
  return /_pickaxe$/.test(tool || "") && !hasItem(b, /_pickaxe$/) && !!(h && p) && Math.hypot(p.x - h.x, p.z - h.z) > 24;
};
export function protectHouseMovements(mv, b, memory) {
  if (mv.nyraHouseProtected) return;
  mv.maxDropDown = Math.min(mv.maxDropDown ?? 3, 3);
  mv.infiniteLiquidDropdownDistance = false;
  // blocksCantBreak contiene IDs de materiales, no coordenadas: vetar dirt/stone
  // globalmente impediría minar. El veto por posición también debe ser absoluto.
  const safeToBreak = mv.safeToBreak;
  if (safeToBreak) mv.safeToBreak = function (blk) {
    return !houseProtected(memory.house, blk?.position) && safeToBreak.call(this, blk);
  };
  mv.exclusionAreasBreak.push(blk => houseProtected(memory.house, blk.position) ? Infinity : 0);
  // costo Infinity no alcanza: A* igual expande esos nodos como último recurso (sin otro camino rompía la pared). Se descartan.
  const neighbors = mv.getNeighbors;
  if (neighbors) mv.getNeighbors = function (node) {
    return neighbors.call(this, node).filter(n => {
      if (node.y - n.y > 3 || (n.toBreak || []).some(q => houseProtected(memory.house, q))) return false;
      if (!Number.isFinite(node.y) || !b.entity.position?.constructor || !b.blockAt) return true;
      const feet = new b.entity.position.constructor(node.x, node.y, node.z);
      return !(n.toBreak || []).some(q => q.x === node.x && q.z === node.z && q.y < node.y)
        || safeMineSupport(q => b.blockAt(q), feet, n.toBreak);
    });
  };
  mv.exclusionAreasPlace.push(blk => houseProtected(memory.house, blk.position)
    || Date.now() >= (b.nyraBoatRetryAfter || 0) && boatResources(b)
      && [0, -1].some(y => /water/.test(b.blockAt?.(blk.position.offset(0, y, 0))?.name || "")) ? Infinity : 0);
  for (const blk of b.registry.blocksArray) if (/_(bed|door)$/.test(blk.name)) mv.blocksCantBreak.add(blk.id);
  mv.nyraHouseProtected = true;
}

export const cropMature = blk => ["wheat", "carrots", "potatoes"].includes(blk?.name)
  && Number(blk.getProperties?.().age ?? blk.metadata) === 7;
const PLANTS = { wheat_seeds: "wheat", carrot: "carrots", potato: "potatoes" };
const BREED_FOOD = { cow: ["wheat"], sheep: ["wheat"], pig: ["carrot", "potato", "beetroot"],
  chicken: ["wheat_seeds", "beetroot_seeds", "melon_seeds", "pumpkin_seeds", "torchflower_seeds"] };
export const breedingFood = (species, items) => (BREED_FOOD[species] || [])
  .map(n => items.find(i => i.name === n && i.count > 0)).find(Boolean);
const adultAnimal = e => e.metadata?.[16] !== true && !(Number(e.metadata?.[16]) < 0);
export function huntable(b, animal) {
  if (!ANIMALS.has(animal?.name) || animal.isValid === false || !adultAnimal(animal)) return false;
  const herd = new Set([animal, ...Object.values(b.entities || {})].filter(e => e.name === animal.name
    && e.isValid !== false && adultAnimal(e) && e.position?.distanceTo(animal.position) <= 64));
  return herd.size > 3 || needsRecoveryFood(b); // sobrevivir tiene prioridad sobre reservar la pareja de cría
}
export function breedingPair(b, now = Date.now()) {
  const cooldowns = b.nyraMemory?.breedCooldowns || {};
  const animals = Object.values(b.entities || {}).filter(e => BREED_FOOD[e.name] && e.isValid !== false
    && e.position.distanceTo(b.entity.position) <= 16 && adultAnimal(e) && mobReachable(b, e)
    && now - (cooldowns[e.uuid || e.id] ?? -Infinity) >= 300000);
  for (const a of animals) {
    const food = breedingFood(a.name, b.inventory.items());
    const other = animals.find(e => e !== a && e.name === a.name && e.position.distanceTo(a.position) <= 8);
    if (food?.count >= 2 && other) return { animals: [a, other], food };
  }
  return null;
}
const farmWork = b => (b.nyraMemory?.farm?.plots || []).some(p => {
  const V = b.entity.position.constructor;
  const soil = new V(p.x, p.y, p.z), crop = b.blockAt?.(soil.offset(0, 1, 0));
  return soil.distanceTo(b.entity.position) <= 48 && (cropMature(crop)
    || /^(air|cave_air)$/.test(crop?.name || "") && b.inventory.items().some(i => PLANTS[i.name] && i.count > 0));
});
const hydratedSoils = (b, water) => {
  if (water?.name !== "water" || !water.position) return [];
  const h = b.nyraMemory?.house, anchor = validHouse(h) ? h : b.entity.position, out = [];
  for (let x = -4; x <= 4; x++) for (let z = -4; z <= 4; z++) {
    const p = water.position.offset(x, 0, z), above = b.blockAt?.(p.offset(0, 1, 0));
    if (Math.hypot(p.x - anchor.x, p.z - anchor.z) <= 32 && !houseProtected(h, p)
      && /^(dirt|grass_block|farmland)$/.test(b.blockAt?.(p)?.name || "")
      && /^(air|cave_air|short_grass|tall_grass)$/.test(above?.name || "")) out.push(p);
  }
  return out.sort((a, c) => a.distanceTo(b.entity.position) - c.distanceTo(b.entity.position));
};
const farmSource = (b, anchor) => b.findBlock?.({ matching: blockIds(b, ["water"]), point: anchor, maxDistance: 96,
  useExtraInfo: blk => blk?.name === "water" && Number(blk.getProperties?.().level ?? blk.metadata ?? 0) === 0 });
const farmWaterSite = (b, anchor) => {
  const spots = [];
  for (let x = -8; x <= 8; x++) for (let z = -8; z <= 8; z++) {
    const p = anchor.floored().offset(x, -1, z), at = q => b.blockAt?.(q);
    if (houseProtected(b.nyraMemory?.house, p) || !/^(dirt|grass_block)$/.test(at(p)?.name || "")
      || !/^(air|cave_air)$/.test(at(p.offset(0, 1, 0))?.name || "")
      || at(p.offset(0, -1, 0))?.boundingBox !== "block") continue;
    // Una cubeta en un hueco contenido basta para regar hasta cuatro bloques.
    if (![[1, 0], [-1, 0], [0, 1], [0, -1]].every(([dx, dz]) => at(p.offset(dx, 0, dz))?.boundingBox === "block")) continue;
    if (hydratedSoils(b, { name: "water", position: p }).length > 1) spots.push(p);
  }
  return spots.sort((a, c) => a.distanceTo(anchor) - c.distanceTo(anchor))[0];
};
const canFarm = b => {
  if (farmWork(b) || countIn(b, /^wheat$/) >= 3) return true;
  if ((b.nyraMemory?.farm?.plots?.length || 0) >= 8) return false;
  if (!hasItem(b, /_hoe$/) && woodOf(b) < 8) return false;
  if (!b.inventory.items().some(i => PLANTS[i.name] && i.count > 0)
    && !/^(short_grass|tall_grass)$/.test(b.findBlock?.({ matching: blockIds(b, ["short_grass", "tall_grass"]), maxDistance: 16 })?.name || "")) return false;
  const h = b.nyraMemory?.house, p = b.entity.position;
  if (validHouse(h) && Math.hypot(h.x - p.x, h.y - p.y, h.z - p.z) > 48) return false;
  const anchor = validHouse(h) ? new p.constructor(h.x, h.y, h.z) : p;
  const water = b.findBlock?.({ matching: blockIds(b, ["water"]), point: anchor, maxDistance: 32 });
  return hydratedSoils(b, water).length > 0 || !!farmWaterSite(b, anchor)
    && (hasItem(b, /^water_bucket$/) || (hasItem(b, /^bucket$/) || countIn(b, /^iron_ingot$/) >= 3) && !!farmSource(b, anchor));
};
const chestPosition = (b, memory = b.nyraMemory) => {
  const h = memory?.house;
  if (!validHouse(h)) return null;
  const [x, y, z] = FURNITURE.find(f => f.item === "chest").at;
  return new b.entity.position.constructor(h.x + x, h.y + y, h.z + z);
};
const chestAccessible = b => {
  const m = b.nyraMemory, pos = chestPosition(b);
  return !!pos && (m.house.furniture?.includes("chest") || m.chest?.pos || b.blockAt?.(pos)?.name === "chest")
    && pos.distanceTo(b.entity.position) <= 96 && (b.health > 6 || needsRecoveryFood(b)
      && pos.distanceTo(b.entity.position) <= 16 && shelterExitSafe(b)) && !nearestHostile(b, 8)
    && Date.now() >= (m.chest?.retryAfter || 0);
};
const canWithdrawReserve = b => chestAccessible(b) && (b.nyraMemory?.chest?.items
  // reponer 1-2 adoquines no justifica el viaje: iba y volvía del cofre en loop (gear, comida y hierro sí)
  ? reserveWithdrawal(b.inventory.items(), b.nyraMemory.chest.items, wornItems(b))
    .some(meaningfulWithdrawal)
  : b.nyraMemory?.restock && !hasItem(b, /_pickaxe$/));
const chestSummary = m => m.chest ? `Reserva en el cofre de casa: ${(m.chest.items || []).map(i => `${i.count} ${i.name}`).join(", ") || "vacío"}. Podés retirar un kit antes de rehacerlo.` : "";
export const MATERIAL_ES = { planks: "madera", cobblestone: "piedra", dirt: "tierra" };
const MATERIAL_RE = { planks: /_planks$/, cobblestone: /^cobblestone$/, dirt: /^dirt$/ };
const HOUSE_BLOCKS = 71; // 46 de pared + 25 de techo
// Con qué construye: lo que más le gusta entre lo que le alcanza (madera > piedra > tierra); si nada alcanza, de lo que más tenga
export function chooseMaterial(counts) {
  const pref = ["planks", "cobblestone", "dirt"];
  return pref.find(m => (counts[m] || 0) >= 30) || pref.reduce((a, m) => ((counts[m] || 0) > (counts[a] || 0) ? m : a));
}
const materialCounts = b => ({ planks: countIn(b, /_planks$/) + 4 * countIn(b, LOG_RE), cobblestone: countIn(b, /^cobblestone$/), dirt: countIn(b, /^dirt$/) });
const OUTDOOR_ACTIONS = /^(madera|explorar|cazar|minar|profundo|criar|granja|boat|recuperar)$/;
const houseExitCooling = b => insideHouse(b.nyraMemory?.house, b.entity.position)
  && Date.now() < (b.nyraMemory?.house?.exitRetryAfter || 0);
const pitExitCooling = b => !!b.nyraPitExit && Date.now() < b.nyraPitExit.retryAfter
  && b.entity.position.distanceTo(b.nyraPitExit.position) < 2;
const furnaceCooling = b => Date.now() < (b.nyraMemory?.furnaceRetryAfter || 0);

// Menú de acciones: label para la encuesta/el chat; can(bot) dice si se puede hacer ahora
export const ACTIONS = {
  respirar: { label: "salir del agua para recuperar aire", can: needsAir },
  ir_casa: { label: "volver a casa para buscar reservas, guardar o descansar", can: b => canReturnHome(b)
    && (homePlanIntent(b, b.nyraMemory) || criticalHunger(b) && homeFood(b)) },
  guardar: { label: "guardar excedentes y repuestos en el cofre de casa", can: b => chestAccessible(b)
    && reserveDeposit(b.inventory.items(), b.nyraMemory?.chest?.items, wornItems(b), b.food).length > 0 },
  retirar: { label: "retirar un kit de reserva del cofre de casa", can: canWithdrawReserve },
  madera: { label: "talar árboles", can: b => countIn(b, LOG_RE) < 12 && b.findBlocks({ matching: logIds(b), maxDistance: 32, count: 1 }).length > 0 }, // con 12 troncos ya alcanza (si no, talaba para siempre: siempre hay árboles)
  explorar: { label: "explorar el mapa", can: canExplore },
  cazar: { label: "cazar el excedente de animales para comer", can: b => !!b.nearestEntity(e => huntable(b, e) && mobReachable(b, e) && !b.nyraEscaped?.has(e.id) && e.position.distanceTo(b.entity.position) < huntRadius(b)) },
  granja: { label: "cultivar, cosechar y hacer pan", can: canFarm },
  criar: { label: "alimentar parejas de animales para criarlos", can: b => !!breedingPair(b) },
  pelear: { label: "pelear contra monstruos", can: b => {
    const mob = nearestHostile(b, 24);
    return b.health > LOW_HP + 2 && !!mob && !combatShouldFlee(b, mob);
  } },
  herramientas: { label: "fabricar herramientas", can: b => {
    const tool = nextTool(toolNames(b), countIn(b, /^cobblestone$/), countIn(b, /^iron_ingot$/), countIn(b, /^diamond$/));
    // el pico de repuesto ya está en el cofre: guardar se lo lleva y volvía a fabricar otro en loop
    if (storedTool(b, tool) && !strandedNoPick(b, tool)) return false;
    const table = invNames(b).includes("crafting_table") || !!b.findBlock({ matching: b.registry.blocksByName.crafting_table.id, maxDistance: 5 }) ? 0 : 4;
    const planks = countIn(b, LOG_RE) * 4 + countIn(b, /_planks$/); // los palos no sirven para la mesa
    const head = tool?.startsWith("wooden") ? 3 : tool === "shield" ? 6 : 0, left = planks - table - head; // palos: los que tiene + 4 por cada 2 tablas que sobran
    return !!tool && left >= 0 && (tool === "shield" || countIn(b, /^stick$/) + Math.floor(left / 2) * 4 >= 2); // el escudo no lleva palos
  } },
  fundir: { label: "cargar hornos para fundir hierro y cocinar", can: canSmelt },
  antorchas: { label: "fabricar antorchas para iluminar la mina", can: b => countIn(b, /^torch$/) < 16
    && countIn(b, /^(coal|charcoal)$/) > 0 && (countIn(b, /^stick$/) > 0 || woodOf(b) >= 2) },
  recoger_horno: { label: "recoger lo que quedó listo en los hornos", can: b => (b.health > LOW_HP || needsRecoveryFood(b))
    && !furnaceCooling(b) && !nearestHostile(b, 8) && (urgentFurnaces(b).length > 0 || readyFurnaces(b.nyraMemory?.furnaces, b.entity.position).length > 0) },
  // mira su casa (captura + visión) cuando avanzó bastante desde la última vez, o al terminarla
  mirar: { label: "ir a mirar cómo va quedando su casa", can: b => {
    const h = b.nyraMemory?.house;
    return !!b.nyraCanLook?.() && !!h && !isNight(b.time.timeOfDay) && (h.blocks || 0) >= 10
      && ((h.blocks || 0) - (h.lookedBlocks ?? 0) >= 15 || (h.done && !h.lookedDone));
  } },
  armadura: { label: "fabricarse armadura de hierro", can: b => { const reserve = hasItem(b, /^(iron|diamond)_pickaxe$/) ? 0 : 3; const swordR = hasItem(b, /^(iron|diamond)_sword$/) ? 0 : 2, shieldR = hasItem(b, /^shield$/) ? 0 : 1; return !!nextArmor(b, countIn(b, /^iron_ingot$/) - reserve - swordR - shieldR); } }, // primero pico y espada de hierro: la armadura con lo que sobre
  minar: { label: "minar piedra y minerales visibles", can: b => !miningBlocked(b) && !!pickFor(b)
    && (countIn(b, /^(cobblestone|cobbled_deepslate)$/) < 24 || visibleMiningOres(b).length > 0) },
  refugio: { label: "ir a casa o armar un refugio para pasar la noche", can: b => returnBeforeDark(b) || nightShelterNeeded(b)
    || isNight(b.time.timeOfDay) && !underground(b) && bedReachable(b) },
  // cama suelta: la fabrica, la pone donde está y la usa (marca dónde reaparece aunque no tenga casa)
  cama: { label: "fabricarse una cama (3 lanas del mismo color, de cazar ovejas, + 3 tablas), ponerla y marcar ahí donde reaparece", can: b => {
    const bed = invNames(b).some(n => n.endsWith("_bed"));
    const wool = b.inventory.items().some(i => /_wool$/.test(i.name) && i.count >= 3);
    const far = !b.nyraMemory?.bed || Math.hypot(b.nyraMemory.bed[0] - b.entity.position.x, b.nyraMemory.bed[2] - b.entity.position.z) > 64;
    return far && (bed || wool && countIn(b, LOG_RE) * 4 + countIn(b, /_planks$/) >= 3);
  } },
  descansar: { label: "encerrarte a descansar y comer hasta curarte", can: b => b.health <= LOW_HP && !isNight(b.time?.timeOfDay ?? 0) && (b.food >= 18 || hasGoodFood(b)) }, // sin comida no se cura: primero cazar
  recuperar: { label: "volver a buscar lo que se te cayó al morir", can: b => !!b.nyraDeath && recoverySafe(b)
    && Date.now() - b.nyraDeath.at < 4.5 * 60000 && (b.health >= 16 || !isNight(b.time?.timeOfDay ?? 0))
    && b.nyraDeath.pos.distanceTo(b.entity.position) < 160 },
  profundo: { label: "bajar a minar en profundidad (hierro, carbón y diamantes)", can: b => Date.now() >= (b.nyraMemory?.mine?.retryAfter || 0) && (!isNight(b.time?.timeOfDay ?? 0) || underground(b)) && b.health >= 14 && miningLight(b) && toolNames(b).some(n => /^(stone|iron|diamond)_pickaxe$/.test(n)) }, // sin luz no baja; tampoco con poca vida o el pico casi roto
  casa: { label: "construir o mejorar su casa", can: b => { // si le falta material, lo junta ella
    const h = b.nyraMemory?.house;
    if (!h) return true;
    if (h.done) {
      if (!validHouse(h) || !b.blockAt || b.entity.position.distanceTo(new b.entity.position.constructor(h.x, h.y, h.z)) > 32) return false;
      // Sin material o después de un intento fallido, no entrar en casa↔explorar en loop.
      if (!b.inventory.items().some(i => /^(dirt|cobblestone|cobbled_deepslate)$|_planks$/.test(i.name))) return false;
      if (Date.now() - (h.repairFailAt || 0) < 10 * 60000) return false;
      for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) {
        const floor = b.blockAt(new b.entity.position.constructor(h.x + x, h.y - 1, h.z + z));
        if (floor && floor.boundingBox !== "block") return true;
      }
      return false;
    }
    const onlyBed = h.blocks >= HOUSE_BLOCKS - 2 && FURNITURE.every(f => f.item === "bed" || h.furniture?.includes(f.item));
    // solo le falta la cama: sin lana no hay nada que hacer en la casa (la lana sale de cazar ovejas)
    return !onlyBed || (invNames(b).some(n => n.endsWith("_bed")) || b.inventory.items().some(i => /_wool$/.test(i.name) && i.count >= 3));
  } },
};

function blockIds(bot, names) {
  return names.map(n => bot.registry.blocksByName[n]?.id).filter(id => id !== undefined);
}

function logIds(bot) {
  return Object.values(bot.registry.blocksByName).filter(b => LOG_RE.test(b.name)).map(b => b.id);
}
// Para ponerse a salvo no hace falta saber si se puede perseguir al atacante.
function nearbyThreat(b, radius) {
  const near = e => hostile(b, e) && e.isValid !== false
    && e.position?.distanceTo(b.entity.position) <= radius;
  return b.nearestEntity?.(near) || Object.values(b.entities || {}).find(near);
}

function caveThreat(b) {
  if (!(b.health > 0 && b.health <= 10)) return null;
  const mob = nearbyThreat(b, 16);
  return mob && underground(b) ? mob : null;
}

function nearestHostile(bot, dist) {
  return bot.nearestEntity(e => hostile(bot, e) && e.position.distanceTo(bot.entity.position) < dist
    && mobReachable(bot, e, true));
}

// La defensa admite bloqueos explícitos, pero no se bloquea por falta de progreso.
const actionCooling = (b, name) => !["respirar", "refugio"].includes(name)
  && Date.now() < (b.nyraActionBlockedUntil?.[name] || 0);
// Acciones posibles ahora mismo (orden del menú)
export const available = bot => Object.keys(ACTIONS).filter(k => { try {
  return !actionCooling(bot, k) && !(OUTDOOR_ACTIONS.test(k) && (houseExitCooling(bot) || pitExitCooling(bot))) && ACTIONS[k].can(bot);
} catch { return false; } });

// Qué tan bien le sale cada acción (prueba y error): (aciertos+1)/(intentos+2), arranca en 0.5
export const successRate = (stats = {}) => ((stats.ok || 0) + 1) / ((stats.ok || 0) + (stats.fail || 0) + 2);

// Objetivo final: vencer al Ender Dragon. Se parte en hitos en orden; el primero sin cumplir es el paso actual.
// done mira el inventario/mundo (si se muere y pierde el pico, vuelve a ese hito: tiene que reequiparse).
// step = acciones que la acercan, en orden de preferencia (la primera disponible); [] = todavía no sabe cómo.
const hasItem = (b, re) => b.inventory.items().some(i => re.test(i.name));
const hasGoodFood = b => b.inventory.items().some(i => i.count > 0 && b.registry?.foodsByName?.[i.name] && !BAD_FOOD.has(i.name));
const needsRecoveryFood = b => b.health > 0 && (b.health <= LOW_HP || b.nyraShelterRecovery && b.health < 16)
  && b.food < 18 && !hasGoodFood(b);
// Amanecer real (tick 0), no isDay ni la luz dentro del pozo. Un mob lejano bajo tierra no prorroga otra noche.
// Para salir a buscar comida con poca vida se conserva el margen de pleno día y 32 bloques.
const shelterExitSafe = (b, recovery = false) => Number.isFinite(b.time?.timeOfDay)
  && b.time.timeOfDay >= (recovery ? 2000 : 0) && b.time.timeOfDay < (recovery ? 12000 : 13000)
  && !b.nearestEntity(e => hostile(b, e) && e.isValid !== false
    && (recovery ? e.position.distanceTo(b.entity.position) < 32 : e.position.distanceTo(b.entity.position) <= 16));
const recoveryFoodAction = (b, all = available(b)) => {
  if (!needsRecoveryFood(b) || !shelterExitSafe(b, true)) return undefined;
  const p = b.entity.position, V = p.constructor;
  if (all.includes("granja") && (countIn(b, /^wheat$/) >= 3 || (b.nyraMemory?.farm?.plots || []).some(q =>
    p.distanceTo(new V(q.x, q.y, q.z)) <= 16 && cropMature(b.blockAt(new V(q.x, q.y + 1, q.z)))))) return "granja";
  if (all.includes("retirar") && chestPosition(b)?.distanceTo(p) <= 16 && reserveWithdrawal(b.inventory.items(),
    b.nyraMemory?.chest?.items || [], wornItems(b), b.food).some(e => kitFood(e.item.name))) return "retirar";
  if (all.includes("recoger_horno") && urgentFurnaces(b).length) return "recoger_horno";
  if (all.includes("recoger_horno") && readyFurnaces(b.nyraMemory?.furnaces, p).some(f => kitFood(f.out)
    && p.distanceTo(new V(f.pos.x, f.pos.y, f.pos.z)) <= 16)) return "recoger_horno";
  if (all.includes("fundir") && b.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0)
    && furnaceBlocks(b).some(f => f.position.distanceTo(p) <= 16)) return "fundir";
  if (all.includes("cazar") && b.nearestEntity(e => huntable(b, e) && mobReachable(b, e) && !b.nyraEscaped?.has(e.id)
    && e.position.distanceTo(p) < 16)) return "cazar";
  return undefined; // sin comida segura conocida, no gastar la poca vida explorando o juntando materiales
};
// Lista para seguir afuera de noche: arma, dos piezas puestas, vida y comida sana.
const nightReady = b => b.health >= 14 && hasGoodFood(b)
  && (hasItem(b, /^(iron|diamond|netherite)_sword$/) || hasItem(b, /^stone_sword$/) && hasItem(b, /^shield$/))
  && ARMOR.filter(p => ["iron", "diamond", "netherite"].some(t => wearing(b, { ...p, item: p.item.replace("iron", t) }))).length >= 2;
const nightShelterNeeded = b => isNight(b.time?.timeOfDay ?? 0) && !nightReady(b)
  && (!underground(b) || Date.now() - (b.nyraMemory?.shelterFailedAt ?? -Infinity) < 10 * 60000);
const homePosition = b => {
  const h = b.nyraMemory?.house;
  return validHouse(h) ? new b.entity.position.constructor(h.x + 1, h.y, h.z + 2)
    : b.nyraMemory?.bed ? new b.entity.position.constructor(...b.nyraMemory.bed) : null;
};
const criticalHunger = b => b.food <= 8 && !b.inventory.items().some(i => i.count > 0
  && (kitFood(i.name) || b.registry?.foodsByName?.[i.name] && !BAD_FOOD.has(i.name)));
const cookedStock = b => countIn(b, /^(cooked_\w+|bread|baked_potato|golden_carrot|golden_apple)$/);
// Después de pasar hambre, comer una presa no habilita otra excursión sin provisiones.
const foodPreparation = (b, eating = false) => {
  const m = b.nyraMemory;
  if (!m) return b.food <= 10 && !hasGoodFood(b);
  if (cookedStock(b) >= 8 && !eating) delete m.foodPrep;
  else if (b.food <= 10 && !b.inventory.items().some(i => i.count > 0 && kitFood(i.name) && !RAW_FOOD.includes(i.name))) m.foodPrep = true;
  return m.foodPrep === true;
};
const huntRadius = b => !needsRecoveryFood(b) && criticalHunger(b) ? 32 : 16;
function foodSearchTarget(b) {
  const target = Object.values(b.entities || {}).filter(e => huntable(b, e)
    && mobReachable(b, e) && e.position.distanceTo(b.entity.position) <= 64
    && !b.nyraEscaped?.has(e.id) && Date.now() - (b.nyraMemory?.escaped?.[e.id] ?? -Infinity) >= 20 * 60000
    && Date.now() - (b.nyraMemory?.foodSearchFailed?.[e.id] ?? -Infinity) >= 60000)
    .sort((a, c) => a.position.distanceTo(b.entity.position) - c.position.distanceTo(b.entity.position))[0];
  if (target) {
    b.nyraPrey = { id: target.id, name: target.name, position: target.position.clone(), at: Date.now() };
    return target;
  }
  // Solo una pista de viaje. Para atacar se vuelve a validar la entidad viva y su manada.
  const last = b.nyraPrey;
  if (last && criticalHunger(b) && Date.now() - last.at < 15000 && (!b.entities?.[last.id] || b.entities[last.id].isValid === false)
    && !b.nyraEscaped?.has(last.id) && last.position.distanceTo(b.entity.position) <= 64
    && !needsRecoveryFood(b)) return last;
}
function canExplore(b) {
  return !(foodPreparation(b) && !underground(b) && !foodSearchTarget(b)
    && b.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0));
}
const homePlanIntent = (b, m) => {
  const main = planOrder(m?.plan).find(i => i.cat === "principal" && !i.skip && !planDone(b, m, i) && !recentlyFulfilled(b, m, i));
  return !!main && (main.actions.some(a => ["ir_casa", "retirar", "guardar", "descansar"].includes(a))
    || /(?:volver|regresar|ir|vuelta).*(?:casa|hogar)/i.test(main.text));
};
const homeFood = b => {
  const home = homePosition(b), m = b.nyraMemory;
  return !!home && (Date.now() >= (m.chest?.retryAfter || 0)
    && m.chest?.items?.some(i => i.count > 0 && (kitFood(i.name) || i.name === "chicken"))
    || readyFurnaces(m.furnaces, home).some(f => kitFood(f.out)));
};
const canReturnHome = b => {
  const home = homePosition(b), distance = home?.distanceTo(b.entity.position);
  return distance > 8 && distance <= 250 && b.health > 6 && !nearestHostile(b, 8)
    && Date.now() >= (b.nyraHomeRetryAfter || 0);
};
const returnBeforeDark = b => {
  const t = b.time?.timeOfDay ?? 0, home = homePosition(b);
  return t >= 11500 && t < 13000 && !nightReady(b) && !!home && home.distanceTo(b.entity.position) > 100;
};
const bedReachable = b => {
  if (b.nyraBedFailAt != null && Date.now() - b.nyraBedFailAt < 8 * 60000) return false; // no reintenta durante la misma noche
  const p = b.nyraMemory?.bed, q = b.entity.position;
  return !!p && !!shelterTravelBudget(Math.hypot(p[0] - q.x, p[1] - q.y, p[2] - q.z));
};
const woodOf = b => countIn(b, LOG_RE) * 4 + countIn(b, /_planks$/);
const wantsMiningLight = (b, m) => !miningLight(b) && (m.plan?.items?.some(i => !i.skip && !planDone(b, m, i)
  && (i.actions.includes("profundo") || /carb[oó]n|coal|charcoal|hierro|diamante/i.test(`${i.text} ${i.until?.item || ""}`)))
  || !m.plan?.items?.length && m.goals?.some(g => g.action === "profundo" || g.action === "dragon" && currentMilestone(b, m)?.step(b).includes("profundo")));
export const MILESTONES = [
  { key: "piedra", es: "hacerte pico y espada de piedra",
    done: b => hasItem(b, /^(stone|iron|diamond)_pickaxe$/) && hasItem(b, /^(stone|iron|diamond)_sword$/),
    step: b => [woodOf(b) < 4 ? "madera" : null, "herramientas", hasItem(b, /_pickaxe$/) ? "minar" : null, "madera"] },
  { key: "casa", es: "tener una cama donde reaparecer (o tu casa)", done: (b, m) => !!(m.house?.done || m.bed), step: () => ["cama", "casa"] }, // la cama ya da el respawn: la casa no frena el hierro
  { key: "hierro", es: "conseguir pico y espada de hierro",
    done: b => hasItem(b, /^(iron|diamond)_pickaxe$/) && hasItem(b, /^(iron|diamond)_sword$/),
    step: b => [hasItem(b, /^raw_iron$/) ? "fundir" : null, "herramientas", "profundo"] }, // con hierro crudo, primero fundirlo (si no, gastaba la piedra en otro pico de piedra)
  { key: "armadura", es: "ponerte la armadura de hierro completa", done: b => ARMOR.every(p => wearing(b, p) || hasItem(b, new RegExp(`^${p.item}$`))),
    step: b => [hasItem(b, /^raw_iron$/) ? "fundir" : null, "armadura", "profundo"] },
  { key: "diamante", es: "conseguir pico de diamante", done: b => hasItem(b, /^diamond_pickaxe$/), step: () => ["herramientas", "profundo"] },
  { key: "espada_diamante", es: "conseguir espada de diamante", done: b => hasItem(b, /^diamond_sword$/), step: () => ["herramientas", "profundo"] },
  { key: "obsidiana", es: "juntar 10 de obsidiana para el portal al Nether", done: b => countIn(b, /^obsidian$/) >= 10, step: () => [] },
  { key: "nether", es: "prender el portal y entrar al Nether", done: (b, m) => !!m.reached?.nether, step: () => [] },
  { key: "blaze", es: "conseguir 6 varas de blaze en una fortaleza del Nether", done: (b, m) => !!m.reached?.blaze, step: () => [] },
  { key: "perlas", es: "conseguir 12 perlas de ender matando endermans", done: (b, m) => !!m.reached?.perlas, step: () => [] },
  { key: "ojos", es: "fabricar los ojos de ender", done: (b, m) => !!m.reached?.ojos, step: () => [] },
  { key: "end", es: "encontrar la fortaleza y entrar al End", done: (b, m) => !!m.reached?.end, step: () => [] },
  { key: "dragon", es: "matar al Ender Dragon", done: (b, m) => !!m.reached?.dragon, step: () => [] },
];
export const currentMilestone = (b, m) => MILESTONES.find(s => !s.done(b, m)) || null;

// Su plan: subobjetivos que decide ella (IA) mirando cómo va. { text, cat, actions, until: {item,count} | {house:true} | null }
const CATS = ["principal", "necesario", "secundario"];
export const planOrder = plan => [...(plan?.items || [])].sort((x, y) => CATS.indexOf(x.cat) - CATS.indexOf(y.cat));
const countHave = (b, name) => countIn(b, new RegExp(`^${name}$`)) + ARMOR.filter(p => p.item === name && wearing(b, p)).length;
export const planDone = (b, m, it) => it.until?.house ? !!(b.nyraMemory?.house ?? m.house)?.done
  : it.until?.item ? countHave(b, it.until.item) >= (it.until.count || 1)
  : it.actions?.includes("cama") ? !!(b.nyraMemory?.bed ?? m.bed)
  : it.actions?.includes("descansar") && b.health >= 18 ? true // curarse: con la vida llena ya está (si no, exploraba para siempre)
  : it.actions?.includes("cazar") && b.inventory.items().filter(i => /^cooked_|^bread$/.test(i.name)).reduce((n, i) => n + i.count, 0) >= 5 ? true // comida: con 5 cocidas encima alcanza (si no, cazaba y exploraba sin parar)
  : (it.ok || 0) >= 2; // sin forma de medirlo: con dos veces que le salió lo último del subobjetivo alcanza (si no, cazaba para siempre)
const choreSatisfied = (b, a) => a === "retirar" ? Array.isArray(b.nyraMemory?.chest?.items)
  && !reserveWithdrawal(b.inventory.items(), b.nyraMemory.chest.items, wornItems(b), b.food).some(meaningfulWithdrawal)
  : a === "ir_casa" ? homePosition(b)?.distanceTo(b.entity.position) <= 8
  : a === "descansar" ? b.health >= 18
  : ["cazar", "fundir", "recoger_horno"].includes(a) ? cookedStock(b) >= 8 : false;
const recentlyFulfilled = (b, m, it) => !it.until && it.actions.length > 0 && it.actions.every(a => choreSatisfied(b, a)
  || a === "ir_casa" && it.actions.some(other => other !== "ir_casa" && choreSatisfied(b, other)))
  && it.actions.some(a => Date.now() - (m.lastSuccess?.[a] ?? -Infinity) < 5 * 60000);
const ironReady = (b, m) => currentMilestone(b, m)?.key === "hierro" && b.food >= 14 && b.health >= 16
  && !b.nyraMemory?.foodPrep && ACTIONS.profundo.can(b) && usableWeapon(b, /_sword$/)
  && !hasItem(b, /^raw_iron$/);
function prioritizePlan(b, m, plan) {
  plan.items = plan.items.filter(it => !recentlyFulfilled(b, m, it) && !planDone(b, m, it));
  if (ironReady(b, m)) {
    for (const it of plan.items) if (it.cat === "principal") it.cat = "secundario";
    plan.items.unshift({ text: "Bajar por la mina para conseguir hierro", cat: "principal", actions: ["profundo"], until: { item: "raw_iron", count: 8 }, fails: 0 });
    plan.items = plan.items.slice(0, 4);
  }
  if (!plan.items.length) plan.items.push({ text: "Explorar el entorno para seguir avanzando", cat: "principal", actions: ["explorar"], until: null, fails: 0 });
  if (!plan.items.some(it => it.cat === "principal")) plan.items[0].cat = "principal";
  return plan;
}
const PLAN_ACTIONS = () => Object.keys(ACTIONS).filter(a => !["refugio", "mirar", "recuperar", "respirar"].includes(a));
// Lee la respuesta de la IA: JSON con plan; deja solo lo válido (acciones que existen, ítems reales)
export function parsePlan(text, registry) {
  const m = String(text || "").match(/\{[\s\S]*\}/);
  if (!m) return null;
  let j;
  try { j = JSON.parse(m[0]); } catch { return null; }
  const items = (Array.isArray(j.plan) ? j.plan : []).slice(0, 4).map(p => {
    const actions = (Array.isArray(p.acciones) ? p.acciones : []).map(String).filter(a => PLAN_ACTIONS().includes(a));
    const h = p.hasta;
    const until = h?.casa ? { house: true }
      : h?.item && registry.itemsByName[String(h.item).replace(/^minecraft:/, "")] ? { item: String(h.item).replace(/^minecraft:/, ""), count: Math.max(1, Math.min(64, +h.cantidad || 1)) } : null;
    return { text: String(p.texto || "").slice(0, 120), cat: CATS.includes(p.categoria) ? p.categoria : "secundario", actions, until, fails: 0 };
  }).filter(p => p.text && p.actions.length);
  if (!items.length) return null;
  if (!items.some(p => p.cat === "principal")) items[0].cat = "principal";
  return { items, why: String(j.por_que || "").slice(0, 200), at: Date.now() };
}

// Objetivos que persisten (se guardan en memoria: sobreviven a morir, a comer, a la noche). done = ya está cumplido
export const GOALS = {
  dragon: { es: "vencer al Ender Dragon", done: (b, m) => !!m.reached?.dragon },
  casa: { es: "terminar tu casa", done: (b, m) => !!m.house?.done },
};
export const GOAL_GIVE_UP = 6; // fallos seguidos antes de dejarlo de lado
// Equipada para salir: pico, algo para pelear y comida encima
export const geared = b => {
  const n = b.inventory.items().map(i => i.name);
  return n.some(x => x.endsWith("_pickaxe")) && n.some(x => /_(sword|axe)$/.test(x))
    && b.inventory.items().some(i => b.registry.foodsByName?.[i.name] && i.count >= 2);
};
const HUNGRY = 12; // hambre (de 20) con la que sale a buscar comida antes de seguir con el objetivo

// Próxima acción sola. Primero lo urgente (comida), después el objetivo pendiente, y si no hay, lo que le sale bien
export function nextAuto(bot, recent, memory = { actions: {} }, rand = Math.random) {
  const preparingFood = foodPreparation(bot);
  const all = available(bot);
  if (all.includes("respirar")) return "respirar";
  // En un pozo bloqueado tampoco sirven los trabajos que requieren viajar a casa.
  // El refugio nocturno y el rescate de aire conservan su prioridad.
  if (pitExitCooling(bot)) return nightShelterNeeded(bot) ? "refugio" : undefined;
  if (needsRecoveryFood(bot) && !nightShelterNeeded(bot)) return recoveryFoodAction(bot, all);
  if (returnBeforeDark(bot)) return "refugio";
  if (nightShelterNeeded(bot)) return "refugio"; // fallar no habilita talar/explorar de noche sin equipo
  // Los retornos de hambre/plan también elegían explorar aunque la puerta acabara de fallar.
  if (houseExitCooling(bot)) return ["descansar", "retirar", "recoger_horno", "fundir", "herramientas", "antorchas", "armadura", "guardar", "cama", "casa"]
    .find(a => all.includes(a) && !recent.slice(-2).includes(a));
  if (all.includes("recoger_horno") && urgentFurnaces(bot).length) return "recoger_horno";
  if ((bot.food <= 14 || preparingFood) && all.includes("granja") && (countIn(bot, /^wheat$/) >= 3
    || (bot.nyraMemory?.farm?.plots || []).some(p => cropMature(bot.blockAt?.(new bot.entity.position.constructor(p.x, p.y + 1, p.z)))))) return "granja";
  if (all.includes("ir_casa") && canReturnHome(bot) && (!ironReady(bot, memory) && homePlanIntent(bot, memory) || criticalHunger(bot) && homeFood(bot))) return "ir_casa";
  if (bot.food <= 14) {
    if (all.includes("recoger_horno") && readyFurnaces(bot.nyraMemory?.furnaces, bot.entity.position).some(f => kitFood(f.out))) return "recoger_horno";
    const raw = bot.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0);
    if (raw && all.includes("fundir")) return "fundir";
    if (!raw && all.includes("retirar") && reserveWithdrawal(bot.inventory.items(), bot.nyraMemory?.chest?.items || [], wornItems(bot), bot.food)
      .some(e => kitFood(e.item.name) || e.item.name === "chicken")) return "retirar";
  }
  if (preparingFood) {
    if (all.includes("recoger_horno") && readyFurnaces(bot.nyraMemory?.furnaces, bot.entity.position).some(f => kitFood(f.out))) return "recoger_horno";
    const raw = bot.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0);
    if (raw && all.includes("fundir")) return "fundir";
    if (all.includes("retirar") && reserveWithdrawal(bot.inventory.items(), bot.nyraMemory?.chest?.items || [], wornItems(bot), bot.food).some(e => kitFood(e.item.name) || e.item.name === "chicken")) return "retirar";
    if (!furnaceCooling(bot) && pendingFurnaces(bot.nyraMemory?.furnaces).some(f => kitFood(f.out)
      && Math.hypot(f.pos.x - bot.entity.position.x, f.pos.y - bot.entity.position.y, f.pos.z - bot.entity.position.z) < 48)) return undefined; // espera el próximo chequeo, sin gastar hambre caminando
    if (raw && all.includes("madera") && !fuelOf(bot)) return "madera";
    if (!all.includes("cazar") && all.includes("criar") && !recent.slice(-2).includes("criar")) return "criar";
    if (all.includes("cazar") && (bot.nyraMemory?.huntFailures || 0) < 2) return "cazar";
    if (all.includes("granja") && !recent.slice(-2).includes("granja")) return "granja";
    return ["explorar", "madera", "cazar", "minar"].find(a => all.includes(a)); // respetar también el guard de comida y los reintentos
  }
  // Sin comida no vuelve al hierro ni consume semillas criando: resolver el hambre primero.
  if (criticalHunger(bot)) {
    const failed = (bot.nyraMemory?.huntFailures || 0) >= 2;
    if (all.includes("granja") && (!recent.slice(-2).includes("granja") || farmWork(bot)
      && (bot.nyraMemory?.farm?.plots || []).some(p => cropMature(bot.blockAt?.(new bot.entity.position.constructor(p.x, p.y + 1, p.z)))))) return "granja";
    if (!failed && all.includes("cazar")) return "cazar";
    // Pollo crudo sin combustible: conseguir madera en vez de postergar la cocina por el plan.
    if (bot.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0) && all.includes("madera")) return "madera";
    if (!all.includes("cazar") && all.includes("criar") && !recent.slice(-2).includes("criar")) return "criar";
    return ["explorar", "madera", "minar"].find(a => all.includes(a));
  }
  if (all.includes("retirar") && ((bot.nyraMemory?.restock || memory.restock) || !hasItem(bot, /_pickaxe$/)
    || storedTool(bot, nextTool(toolNames(bot), countIn(bot, /^cobblestone$/), countIn(bot, /^iron_ingot$/), countIn(bot, /^diamond$/))))) return "retirar";
  if (all.includes("recuperar")) return "recuperar"; // lo que se le cayó al morir desaparece en 5 min
  if (all.includes("descansar") && !recent.slice(-1).includes("descansar")) return "descansar"; // con 4 corazones o menos, primero curarse
  if (bot.health <= LOW_HP && !all.includes("descansar")) { if (all.includes("refugio")) return "refugio"; if (all.includes("cazar") && !recent.slice(-1).includes("cazar")) return "cazar"; if (all.includes("explorar")) return "explorar"; } // poca vida y sin comida: cazar, y si no hay animales cerca, ir a buscarlos
  if (all.includes("refugio")) return "refugio"; // cama cercana o falta de equipo/vida/comida: primero dormir o ponerse a salvo
  if (all.includes("retirar") && validHouse(bot.nyraMemory?.house) && !(bot.nyraMemory?.farm?.plots?.length)
    && reserveWithdrawal(bot.inventory.items(), bot.nyraMemory?.chest?.items || [], wornItems(bot))
      .some(e => /^(wheat_seeds|wheat|.*_hoe|water_bucket|bucket)$/.test(e.item.name))) return "retirar";
  // Fundar la huerta es parte del equipo de supervivencia, aunque ya haya carne para otra bajada.
  if (all.includes("granja") && validHouse(bot.nyraMemory?.house) && !(bot.nyraMemory?.farm?.plots?.length)
    && !recent.slice(-2).includes("granja")) return "granja";
  if (all.includes("criar") && !recent.slice(-2).includes("criar")) return "criar";
  if (all.includes("profundo") && ironReady(bot, memory)) return "profundo";
  if (bot.food <= HUNGRY && all.includes("cazar") && !recent.slice(-1).includes("cazar")) return "cazar"; // no dos veces seguidas: si no le salió, que intente otra cosa
  if (all.includes("recoger_horno")) return "recoger_horno"; // antes del plan, después de urgencias
  if (all.includes("guardar") && !recent.slice(-2).includes("guardar") && chestPosition(bot).distanceTo(bot.entity.position) <= 16) return "guardar";
  const foodStock = bot.inventory.items().filter(i => /^cooked_|^bread$|^baked_potato$/.test(i.name)).reduce((n, i) => n + i.count, 0);
  if (foodStock < 5 && (!all.includes("cazar") || bot.nyraMemory?.house?.done)) {
    const sustainable = ["granja", "criar"].find(a => all.includes(a) && !recent.slice(-2).includes(a));
    if (sustainable) return sustainable;
  }
  // equipo de piedra primero si puede fabricarlo: minar/explorar del principal no deben postergarlo para siempre
  if (all.includes("herramientas") && !MILESTONES[0].done(bot) && !(recent.length >= 2 && recent.slice(-2).every(a => a === "herramientas"))) return "herramientas";
  if (wantsMiningLight(bot, memory) && !!pickFor(bot)) {
    if (needsCarbon(bot)) {
      if (safeCoal(bot).length && all.includes("minar")) return "minar";
      if (bot.inventory.items().some(i => RAW_FOOD.includes(i.name) && i.count > 0) && all.includes("fundir")) return "fundir";
      if (smeltables(bot).some(i => SMELT[i.name] === "charcoal") && all.includes("fundir")) return "fundir";
      if (all.includes("madera")) return "madera"; // también necesita los primeros troncos para encender el horno
      return ["explorar", "cazar", "minar"].find(a => all.includes(a));
    }
    // Con carbón pero sin palos, reunir madera antes de intentar la bajada.
    if (all.includes("antorchas")) return "antorchas";
    if (countIn(bot, /^stick$/) < 2 && woodOf(bot) < 2) return ["madera", "explorar", "cazar", "minar"].find(a => all.includes(a));
  }
  const goal = memory.goals?.[0];
  // sabiendo la maña: después de morir se equipa antes de retomar (herramientas > madera para hacerlas > comida)
  if (goal?.prep && memory.lessons?.equiparse && !geared(bot)) {
    const prep = ["herramientas", "madera", "cazar"].find(a => all.includes(a) && !recent.slice(-1).includes(a));
    if (prep) return prep;
  }
  // su plan (lo decide ella con la IA): principal > necesario > secundario, la primera acción posible del primero sin
  // cumplir. Lo que recién falló descansa una vuelta (skip) sin frenar el resto del plan.
  for (const item of planOrder(memory.plan)) {
    if (item.skip > 0 || planDone(bot, memory, item) || recentlyFulfilled(bot, memory, item)) continue;
    let acts = item.actions.includes("cama") && !item.actions.includes("cazar") ? [...item.actions.filter(a => a !== "cama"), "cazar", "cama"] : item.actions; // la cama sale de la lana: cazar ovejas
    // hierro y diamante casi nunca están a la vista en la superficie: "minar" para eso es bajar en profundidad
    if (/hierro|diamante|iron|diamond/i.test(item.text) && acts.includes("minar") && !acts.includes("profundo")) acts = acts.map(a => a === "minar" ? "profundo" : a);
    if (/carb[oó]n|coal/i.test(`${item.text} ${item.until?.item || ""}`) && acts.includes("minar")
      && !visibleMiningOres(bot).some(p => /coal_ore$/.test(bot.blockAt(p)?.name || "")))
      acts = acts.map(a => a === "minar" ? all.includes("profundo") && bot.food > 6 ? "profundo" : "explorar" : a);
    if (!all.includes("minar")) {
      const fallback = acts.includes("profundo") && all.includes("profundo") ? "profundo" : "explorar";
      acts = acts.map(a => a === "minar" ? fallback : a);
    }
    if (acts.includes("fundir") && !all.includes("fundir") && smeltable(bot) && !fuelOf(bot) && all.includes("madera")) return "madera"; // tiene qué cocinar pero no con qué prender el horno (cazaba y cazaba)
    const pick = [...acts].reverse().find(a => all.includes(a)); // el paso más avanzado que ya se pueda (con madera no vuelve a talar: hace herramientas)
    if (pick && pick !== acts[acts.length - 1] && recent.length >= 3 && recent.slice(-3).every(a => a === pick)) continue; // un paso previo 3 veces seguidas sin poder llegar al último (minaba carbón sin fin para "cocinar"): sigue con otro subobjetivo
    if (pick) return pick;
  }
  // nada del plan se puede todavía (p. ej. herramientas sin madera): lo que sabe del camino, salvo que eso recién le falló
  if (memory.plan?.items?.length && !goal?.rest) {
    const fill = (currentMilestone(bot, { ...memory, house: bot.nyraMemory?.house ?? memory.house })?.step(bot) || []).find(a => a && all.includes(a));
    if (fill) return fill;
  }
  if (goal && !goal.rest) {
    if (goal.action === "dragon") { // sin plan (o nada posible): el camino que conoce, hito por hito
      const step = currentMilestone(bot, { ...memory, house: bot.nyraMemory?.house ?? memory.house })?.step(bot) || [];
      const pick = step.find(a => a && all.includes(a));
      if (pick) return pick;
    } else if (all.includes(goal.action)) return goal.action;
  }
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
const TIP_TOPIC = /(?<!\p{L})(?:pele\p{L}*|cueva\p{L}*|tal\p{L}+|caz\p{L}+|explor\p{L}*|com[eé]\p{L}*|comida|noche|zombi\p{L}*|creeper\p{L}*|esqueleto\p{L}*|ara[ñn]a\p{L}*|agua|lava|cama|casa|madera|pico|hacha|espada|min\p{L}+|antorcha\p{L}*|refugio|vida|carb[oó]n|horno|hierro|armadura|diamante\p{L}*|nether|portal|obsidiana|drag[oó]n|end|ender|granja|castillo|torre|base|barco|perla\p{L}*|blaze)(?!\p{L})/iu;
export const isGameTip = text => text.length <= 160 && TIP_VERB.test(text) && TIP_TOPIC.test(text);

export const nextReconnectDelay = (previous = 0) => Math.min(previous ? previous * 2 : 30000, 300000);

export class MinecraftGame {
  constructor({ host = "127.0.0.1", port = 25565, username = "NYRA", auth = "offline", viewerPort = 3007, camera = "", memoryFile = null, profilesFolder, onEvent = () => {}, onHud = () => {}, onLook = null, canLook = () => true, onPlan = null, log = console }) {
    Object.assign(this, { host, port, username, auth, viewerPort, camera, memoryFile, profilesFolder, onEvent, onHud, onLook, canLook, onPlan, log });
    this.bot = null;
    this.current = null; // { name, cancelled }
    this.recent = [];
    this._sincePlan = 0;
    this._lastEventAt = 0;
    this._stopped = false;
    this._connected = false;
    this._retryDelay = 0;
    this._offlineWarned = false;
    this.memory = { actions: {}, deaths: {}, tips: [], goals: [], lessons: {}, furnaces: [] };
    if (memoryFile) try { Object.assign(this.memory, JSON.parse(readFileSync(memoryFile, "utf8"))); } catch {}
    this.memory.furnaces = pendingFurnaces(this.memory.furnaces);
    // objetivo final de siempre: vencer al Ender Dragon (la casa y lo demás son pasos de ese camino)
    if (!this.memory.goals.some(g => g.action === "dragon")) {
      const old = this.memory.goals.find(g => g.action === "casa");
      this.memory.goals = [{ action: "dragon", since: Date.now(), fails: 0, deaths: old?.deaths || 0 }];
    }
  }

  ready() { return this._connected && !!this.bot?.entity && !this._stopped; }

  async start() {
    if (this._stopped) return;
    const [{ default: mineflayer }, { default: pf }, cb, pvp] = await Promise.all([
      import("mineflayer"), import("mineflayer-pathfinder"), import("mineflayer-collectblock"), import("mineflayer-pvp"),
    ]);
    if (this._stopped) return;
    this._libs = { pf };
    const bot = this.bot = mineflayer.createBot({
      host: this.host, port: this.port, username: this.username, auth: this.auth, profilesFolder: this.profilesFolder,
      logErrors: false, // our error handler logs short messages; Mineflayer otherwise logs the raw Error
      onMsaCode: d => this.log.log(`🟩 Minecraft: para que NYRA entre con tu cuenta abrí ${d.verification_uri} y poné el código ${d.user_code}`),
    });
    // Una autenticación/conexión pendiente puede terminar después de stop().
    bot._client?.on("connect", () => {
      if (this._stopped) { bot.quit(); bot._client.socket?.destroy(); }
    });
    let spawned = false, unreachable = false, disconnectReason = "";
    bot.once("spawn", () => {
      if (this._stopped || this.bot !== bot) return;
      spawned = this._connected = true;
      this._retryDelay = 0;
      this._offlineWarned = false;
      this.log.log("🟢 Minecraft: conectada");
    });
    bot.loadPlugin(pf.pathfinder);
    bot.loadPlugin((cb.plugin ?? cb.default.plugin));
    bot.loadPlugin((pvp.plugin ?? pvp.default.plugin));
    bot.nyraMemory = this.memory; // ACTIONS.can lo usa para saber si ya tiene casa
    this._installActivityBeat(bot);
    // Instalar después de entities/physics para reconciliar su estado tras cada paquete.
    bot.loadPlugin(() => this._installVehicleGuard(bot));
    bot.once("spawn", () => { const ld = this.memory.lastDeath; if (ld && Date.now() - ld.at < 5 * 60000) {
      bot.nyraDeath = { pos: new bot.entity.position.constructor(...ld.pos), at: ld.at, by: ld.by };
      bot.nyraLastHitBy = ld.by;
    } }); // el asesino también se recuerda al recargar el módulo
    bot.nyraCanLook = () => !!this.onLook && this.canLook(); // mirar gasta visión: solo cuando el server dice que conviene (en vivo)

    bot.once("spawn", async () => {
      if (!this.ready() || this.bot !== bot) return;
      // collectBlock.collect (también para drops) y pvp.attack instalan Movements propios.
      // Proteger ANTES de setMovements: esperar al primer dig deja un plan inválido en loop.
      const setMovements = bot.pathfinder.setMovements;
      bot.pathfinder.setMovements = function (movements) {
        protectHouseMovements(movements, bot, bot.nyraMemory);
        return setMovements.call(this, movements);
      };
      const mv = new pf.Movements(bot);
      mv.maxDropDown = 3; // en la prueba se lastimaba cayendo y se ahogaba explorando
      mv.liquidCost = 100; // agua profunda; _crossWater baja el costo sólo para un vado comprobado
      mv.canOpenDoors = true; // para entrar a su casa
      // nunca rompe su propia casa para pasar (se comía las paredes que acababa de poner)
      protectHouseMovements(mv, bot, this.memory);
      bot.pathfinder.setMovements(mv);
      // sin límite, buscar camino cavando hacia piedra enterrada llegó a 4 GB y tiró el proceso (que es el de NYRA)
      bot.pathfinder.searchRadius = 32;
      bot.pathfinder.thinkTimeout = 3000;
      // la vista web es opcional (viewerPort 0 = sin vista): prismarine-viewer necesita el módulo nativo canvas
      if (this.viewerPort) try {
        const pv = await import("prismarine-viewer");
        if (!this.ready() || this.bot !== bot) return;
        (pv.mineflayer ?? pv.default.mineflayer)(bot, { port: this.viewerPort, firstPerson: true });
        this.log.log(`🟩 Minecraft: vista para OBS en http://localhost:${this.viewerPort}`);
      } catch (e) { this.log.warn("⚠️ Minecraft: sin vista para OBS:", e.message.split("\n")[0]); }
      if (!this.ready() || this.bot !== bot) return;
      // HUD para OBS (public/minecraft.html): estado cada vez que cambia algo + latido cada 1 s, y cada golpe de brazo
      const push = () => { clearTimeout(this._hudT); this._hudT = setTimeout(() => this.onHud(this.hud()), 150); };
      bot.on("health", push);
      bot.on("heldItemChanged", push);
      bot.inventory.on("updateSlot", push);
      clearInterval(this._hudBeat);
      this._hudBeat = setInterval(() => this.ready() && this.onHud(this.hud()), 1000);
      this._hudBeat.unref?.();
      // la vista web no dibuja las grietas al picar: el HUD las pone sobre la mira con el tiempo y la distancia reales
      // el pathfinder planea "abrir puerta" y la activa aunque ya esté abierta (la cerraba: doble click y loop en la puerta)
      const activate = bot.activateBlock?.bind(bot);
      if (activate) bot.activateBlock = async (block, ...a) => {
        if (/_(door|fence_gate)$/.test(block?.name || "") && block.getProperties?.().open === true
          && /mineflayer-pathfinder/.test(new Error().stack || "")) return;
        return activate(block, ...a);
      };
      const dig = bot.dig.bind(bot);
      bot.dig = async (block, ...a) => {
        if (/_bed$/.test(block?.name || "") && !this._digBed) throw new Error("no rompe camas"); // picaba la suya aplanando; solo a propósito, para mudarla
        const repairingDoor = () => this._doorRepair?.bot === bot && this._doorRepair.job === this.current
          && this._doorRepair.house === this.memory.house && this._doorRepair.cells.some(p => p.equals(block?.position));
        if (/_door$/.test(block?.name || "") && !repairingDoor()) throw new Error("no rompe puertas");
        const protect = () => {
          const h = this.memory.house, p = block?.position;
          if (!houseProtected(h, p)) return;
          const door = houseDoor(h);
          // Sólo la construcción puede despejar el interior y el hueco de puerta.
          // Ni el pathfinder ni el rescate por asfixia pueden comerse el casco.
          const clearing = this.current?.name === "casa" && p.y >= h.y && p.y < h.y + 3
            && (p.x > h.x && p.x < h.x + 4 && p.z > h.z && p.z < h.z + 4
              || p.x === door.x && p.z === door.z && p.y < h.y + 2);
          if (clearing || repairingDoor() || this._digBed && /_bed$/.test(block.name)) return;
          // se reintenta en loop cerrado: anotar 1 vez cada 15 s (con quién lo pide) y cortar el trabajo si insiste
          const now = Date.now(), g = this._houseGuard ||= { at: 0, n: 0 };
          g.n = now - g.at < 15000 ? g.n + 1 : 1;
          // diagnóstico: si el pathfinder planea romperla, sus Movements perdieron la protección (p. ej. spawn sin setMovements): reponerla
          const pmv = bot.pathfinder?.movements, unprot = pmv && !pmv.nyraHouseProtected;
          if (unprot) protectHouseMovements(pmv, bot, this.memory);
          if (g.n === 1) { g.at = now; this._journal(`  casa: impidió romper ${block.name} en (${p}) durante ${this.current?.name || "reposo"}${unprot ? " [movements SIN protección: repuesta]" : ""} ← ${(new Error().stack || "").split("\n").slice(2, 5).map(l => l.trim().replace(/^at /, "")).join(" < ")}`); }
          if (g.n === 30) { this._journal(`  casa: insistía en romper la casa (${g.n} veces), corta ${this.current?.name || "reposo"}`); this._cancel(); }
          throw new Error("no rompe el piso, las paredes ni el techo de casa");
        };
        protect();
        const protectFloor = () => {
          if (["profundo", "minar"].includes(this.current?.name) && !safeMineFloorDig(bot, block.position))
            throw new Error(`no rompe piso sobre caída profunda en ${block.position}`);
        };
        protectFloor();
        // cada bloque con su herramienta (piedra con pico, madera con hacha, tierra con pala), venga de donde venga el dig
        const t = block && (block.harvestTools || /pickaxe/.test(block.material || "") ? pickFor(bot, block) : bot.pathfinder.bestHarvestTool(block));
        if (t && bot.heldItem?.type !== t.type) await bot.equip(t, "hand").catch(() => {});
        protect(); // equip puede ceder a otra acción o cambiar la casa recordada
        protectFloor();
        const d = bot.entity.position.offset(0, 1.62, 0).distanceTo(block.position.offset(0.5, 0.5, 0.5));
        this.onHud({ dig: { ms: bot.digTime(block), d } });
        try { return await dig(block, ...a); } finally { this.onHud({ dig: null }); }
      };
      const swing = bot.swingArm.bind(bot);
      bot.swingArm = (...a) => {
        if (Date.now() - (this._swungAt || 0) > 150) { this._swungAt = Date.now(); this.onHud({ swing: true }); }
        return swing(...a);
      };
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
    // reapareció de noche sin nada: primero a cubierto (si no, la volvían a matar al toque en el inicio)
    bot.on("spawn", () => {
      if (this.bot !== bot || !this.memory.spawnCamp) return;
      const { x, y, z } = bot.entity.position;
      this.memory.spawnCamp.pos = [x, y, z];
      if (this.current?.name !== "respirar" && this._spawnCampLocked()) {
        this._cancel();
        this._run("refugio");
      }
    });
    bot.on("spawn", () => setTimeout(() => { if (this.bot === bot && ACTIONS.refugio.can(bot) && !["refugio", "profundo", "respirar"].includes(this.current?.name)) { this._cancel(); this._run("refugio"); } }, 2000));
    // enterrada (grava o arena que le cae encima): pica lo que tiene en la cabeza en vez de asfixiarse (murió así explorando una cueva)
    bot.on("health", () => {
      if (this._unburying || !bot.entity?.position) return;
      const p = bot.entity.position, solid = [bot.blockAt(p.offset(0, 1.62, 0))].find(k => k?.boundingBox === "block" && k.diggable); // a la altura de los ojos, que es donde el juego mide la asfixia (en los pies picaría el escalón donde está parada)
      if (!solid) return;
      this._unburying = true;
      bot.dig(solid).catch(() => {}).finally(() => { this._unburying = false; });
    });
    bot.on("blockUpdate", (oldBlock, newBlock) => {
      if (this.bot === bot) this._houseBlockUpdate(oldBlock, newBlock);
    });
    bot.on("time", () => {
      const t = bot.time.timeOfDay;
      if (this._defendShelter()) return;
      if (!bot.entity?.position || !bot.blockAt(bot.entity.position.offset(0, 1.62, 0))) return; // al reconectar el chunk todavía no cargó: sin él no sabe si está bajo tierra (se iba al refugio desde la mina)
      if (criticalHunger(bot) && !underground(bot)) foodSearchTarget(bot);
      const repair = this._doorRepair;
      // Terminar la colocación ya preparada toma segundos. Conservar _timeOfDay para
      // volver a evaluar el anochecer al terminar o agotar esta ventana, sin postergarlo otra noche.
      if (repair?.bot === bot && repair.job === this.current && !this.current?.cancelled && repair.house === this.memory.house
        && Date.now() < repair.until && bot.health >= 14 && !needsRecoveryFood(bot) && !travelNeedsAir(bot)
        && !nearestHostile(bot, 8) && repair.cells.some(p => p.distanceTo(bot.entity.position) <= 4.5)) return;
      if (returnBeforeDark(bot) && !["pelear", "escapar", "refugio", "respirar"].includes(this.current?.name)) {
        this._cancel(); this._run("refugio");
      }
      if (nightStarted(this._timeOfDay ?? 0, t)) { // al reconectar de noche cuenta como recién anochecido (si no, se quedaba afuera)
        this._event("Se hizo de noche en Minecraft: empiezan a salir monstruos.");
        // de noche busca su cama o refugio si no está lista para seguir afuera (salvo que esté peleando o escapando)
        if (ACTIONS.refugio.can(bot) && !["pelear", "escapar", "refugio", "profundo", "respirar"].includes(this.current?.name)) { this._cancel(); this._run("refugio"); } // bajo tierra ya está a cubierto
      }
      this._timeOfDay = t;
    });
    bot.on("move", () => this._recordCaveTrail(bot));
    bot.on("death", () => {
      delete bot.nyraEnderman;
      bot.nyraCaveTrail = []; bot.nyraSurface = null;
      this._cancel();
      bot.nyraDeath = { pos: bot.entity.position.floored(), at: Date.now() }; // las cosas quedan tiradas ~5 min: va a buscarlas
      this.memory.lastDeath = { pos: [bot.nyraDeath.pos.x, bot.nyraDeath.pos.y, bot.nyraDeath.pos.z], at: bot.nyraDeath.at };
      recordLocalDeath(this.memory, bot.entity.position);
      this.memory.restock = true;
      const by = this._lastHitBy && Date.now() - this._lastHitAt < 10000 ? this._lastHitBy : null;
      bot.nyraDeath.by = this.memory.lastDeath.by = by;
      if (by) this.memory.deaths[by] = (this.memory.deaths[by] || 0) + 1;
      this._save();
      const n = by ? this.memory.deaths[by] : 0;
      const lesson = n === FEAR_AFTER ? ` Ya te mató ${plural(n, "vez")} un ${by}: aprendiste a escaparle cuando aparece.` : "";
      const goal = this.memory.goals[0];
      let keep = goal ? ` No te olvidás de tu objetivo: ${GOALS[goal.action].es}.` : "";
      if (goal) {
        goal.prep = true;
        goal.deaths = (goal.deaths || 0) + 1;
        // experiencia: murió dos veces yendo a cumplirlo sin equiparse → aprende a equiparse primero
        if (goal.deaths >= 2 && !this.memory.lessons.equiparse) this.learn("equiparse", `porque te moriste ${goal.deaths} veces yendo a ${GOALS[goal.action].es} sin equiparte`);
        if (this.memory.lessons.equiparse) keep += " Antes de volver, te vas a equipar.";
      }
      setTimeout(() => this._replan(`te moriste${by ? ` (te mató un ${by})` : ""} y perdiste lo que tenías encima`, true), 3000);
      this._event(`Te moriste en Minecraft${by ? ` (te mató un ${by})` : ""} y reapareciste ${this.memory.bed ? "en tu cama" : "en el inicio"}.${lesson}${keep}`, true);
      this._scheduleAuto(8000);
    });
    // "health" salta también cuando cambia el hambre
    // si se queda sin aire en el agua, nada para arriba (el pathfinder evita el agua pero huyendo o al reaparecer cae igual)
    // Mineflayer inyecta physics después de createBot, al negociar la versión.
    if (bot.lookAt) guardEndermanGaze(bot);
    else bot.loadPlugin(guardEndermanGaze);
    this._installAirGuard(bot);
    // trabada en el agua (flota en el lugar): nada sola a la orilla más cercana
    clearInterval(this._waterBeat);
    this._waterBeat = setInterval(() => {
      if (!this.ready() || this._toShore) return;
      const p = bot.entity.position;
      if (!bot.entity.isInWater || this.current?.endermanCover && !travelNeedsAir(bot)) { this._waterAt = null; return; }
      if (!this._waterAt) { this._waterAt = { t: Date.now(), p: p.clone() }; return; }
      const moved = Math.hypot(p.x - this._waterAt.p.x, p.z - this._waterAt.p.z);
      if (moved > 3) this._waterAt = { t: Date.now(), p: p.clone() };
      else if (Date.now() - this._waterAt.t > 6000) this._swimToShore().finally(() => { this._waterAt = null; });
    }, 2000);
    this._waterBeat.unref?.();
    let lastHealth = bot.health, lastSourceAt = -Infinity;
    bot.on("health", () => {
      const hurt = bot.health < lastHealth;
      lastHealth = bot.health;
      if (hurt) bot.nyraDamageAt = Date.now();
      if (!bot.entity?.position || bot.health <= 0) return;
      if (bot.health > 0 && bot.health <= 6 && Date.now() - (this._lowHpAt || 0) > 300000) { this._lowHpAt = Date.now(); this._event("Te queda muy poca vida en Minecraft."); }
      // El mismo golpe suele emitir entityHurt y luego health. Respetar la fuente conocida.
      if (hurt && Date.now() - lastSourceAt > 250) this._rememberEnderman();
      if (this._defendShelter() || this._reactToThreat(hurt)) return;
      if (!this.memory.spawnCamp && (!this.current || this.current.name === "explorar") && !this._mealUnsafe()) this._eat();
    });
    bot.on("physicsTick", () => {
      if (this.bot === bot && bot.entity?.position && bot.health > 0) this._reactToThreat(false);
    });
    // si algo la ataca: se defiende, o escapa si tiene poca vida o es un bicho que ya la mató varias veces
    bot.on("entityHurt", (e, source) => {
      if (this.bot !== bot || e !== bot.entity || bot.health <= 0) return;
      bot.nyraDamageAt = Date.now();
      if (source) lastSourceAt = bot.nyraDamageAt;
      this._rememberEnderman(source);
      this._reactToThreat(true);
    });
    const reasonText = r => (typeof r === "string" ? r : JSON.stringify(r) ?? "sin motivo informado").replace(/[\r\n]+/g, " ");
    bot.on("kicked", (r, loggedIn) => {
      disconnectReason = `kicked: ${reasonText(r)}`;
      this._journal(`  conexión: ${disconnectReason}; loggedIn=${loggedIn}`);
    });
    bot.on("error", e => {
      if (!spawned && ["ECONNREFUSED", "ETIMEDOUT", "ENOTFOUND"].includes(e.code)) {
        unreachable = true;
        if (!this._offlineWarned) this.log.warn("⚠️ Minecraft: el server no está prendido; reintento en segundo plano");
        this._offlineWarned = true;
      } else {
        disconnectReason = e.message.split("\n")[0];
      }
    });
    bot.on("end", reason => {
      const detail = `${disconnectReason ? `${disconnectReason}; ` : ""}end: ${reasonText(reason)}`;
      this._journal(`  conexión: ${detail}`);
      this._connected = false;
      this._cancel();
      clearTimeout(this._hudT);
      clearInterval(this._hudBeat);
      clearInterval(this._waterBeat);
      try { bot.viewer?.close(); } catch {}
      this.bot = null;
      if (this._stopped) return;
      const delay = unreachable ? (this._retryDelay = nextReconnectDelay(this._retryDelay)) : 30000;
      if (spawned || !unreachable) this.log.warn(`⚠️ Minecraft: se cortó la conexión (${detail}); reintento en 30 s`);
      this._offlineWarned = true;
      this._retryTimer = setTimeout(() => this.start().catch(e => this.log.warn("⚠️ Minecraft:", e.message.split("\n")[0])), delay);
      this._retryTimer.unref?.();
    });
  }

  _spawnCampLocked() {
    const b = this.bot, camp = this.memory.spawnCamp;
    if (!camp) return false;
    if (!camp.pending && !stillDark(b.time.timeOfDay) && shelterExitSafe(b)) { delete this.memory.spawnCamp; this._save(); return false; }
    return true;
  }

  async _spawnShelter() {
    const b = this.bot, job = this.current;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && !needsAir(b);
    b.pathfinder.setGoal(null); b.clearControlStates();
    let dug = false;
    while (alive()) {
      const d = this._discoverHouseDoor(), V = b.entity.position.constructor;
      const door = d && b.blockAt(new V(d.x, d.y, d.z));
      if (door?.position?.distanceTo(b.entity.position) <= 4.5 && /_door$/.test(door.name) && door.getProperties?.().open === true)
        await b.activateBlock(door).catch(() => {});
      if (!alive()) return null;
      const p = b.entity.position.floored();
      for (const [x, y, z] of [[1,0,0],[-1,0,0],[0,0,1],[0,0,-1],[1,1,0],[-1,1,0],[0,1,1],[0,1,-1],[0,2,0]]) {
        const q = p.offset(x,y,z);
        if (!alive()) return null;
        if (!houseProtected(this.memory.house, q) && b.blockAt(q)?.name === "air") await this._placeAt(q, "dirt").catch(() => {});
      }
      if (!alive()) return null;
      // Sin inventario al reaparecer, la propia tierra del pozo aporta la tapa.
      if (!dug && !this._inShelter() && !countIn(b, SHELTER_FILL) && safeShelterPit(b, p)
        && [1,2,3].every(y => /^(dirt|grass_block|podzol|mycelium)$/.test(b.blockAt(p.offset(0,-y,0))?.name))) {
        dug = true;
        for (const depth of [1,2,3]) {
          const q = p.offset(0, -depth, 0);
          if (!alive() || !b.entity.position.floored().equals(q.offset(0,1,0)) || fluidNear(t => b.blockAt(t), q)) break;
          await b.dig(b.blockAt(q)).catch(() => {});
          await b.waitForTicks(8);
        }
        if (!alive()) return null;
        if (b.entity.position.floored().equals(p.offset(0,-3,0))) {
          this.memory.shelterPit = { entrance: [p.x,p.y,p.z] };
          this._save();
          await this._capShelterRoof(p.offset(0,-1,0), alive);
          if (!alive()) return null;
        }
      }
      if (this.memory.spawnCamp) delete this.memory.spawnCamp.pending;
      await this._guardShelter(nearestHostile(b, 5));
      if (!alive()) return null;
      if (!this._spawnCampLocked() && !stillDark(b.time.timeOfDay)) return { ok: true, text: "Esperaste a salvo hasta el amanecer." };
      await new Promise(r => setTimeout(r, 650));
    }
    return null;
  }

  _rememberEnderman(source) {
    const b = this.bot;
    const near = e => e.name === "enderman" && e.isValid !== false && e.position?.distanceTo(b.entity.position) <= 4;
    const mob = source || b.nearestEntity?.(near) || Object.values(b.entities || {}).find(near);
    if (mob?.name !== "enderman" || mob.isValid === false) return;
    this._lastHitBy = b.nyraLastHitBy = mob.name;
    this._lastHitAt = Date.now();
    if (angryEnderman(b) !== mob) b.nyraEnderman = { mob };
    b.nyraEnderman.until = this._lastHitAt + 30000;
  }

  _reactToThreat(hurt) {
    const b = this.bot, action = this.current?.name;
    if (action === "respirar") return true;
    const enderman = angryEnderman(b);
    const route = this._mineRoute || this._doorRepairTask;
    const onRoute = route?.bot === b && route.job === this.current;
    if (hurt && onRoute && route.interrupt) {
      route.interrupt();
      b.stopDigging?.(); b.pathfinder.setGoal(null); b.clearControlStates();
    }
    if (action === "escapar" && (!enderman || this.current.endermanCover || !hurt)) return true;
    const danger = caveThreat(b);
    // Cada tick reconsidera el cuerpo a cuerpo, incluso tras descartar otro piso.
    const radius = hurt && b.food !== 0 ? (onRoute || underground(b) ? 17 : 8) : 3;
    if (enderman && enderman.position?.distanceTo(b.entity.position) <= 16 && this._shouldFlee(enderman)) {
      this._startThreatAction(hurt, "escapar", enderman);
      return true;
    }
    if (action === "escapar") return true;
    const mob = danger || (hurt && enderman?.position?.distanceTo(b.entity.position) <= 4 ? enderman : nearbyThreat(b, radius));
    if (!mob) return false;
    if (hurt) {
      this._lastHitBy = b.nyraLastHitBy = mob.name;
      this._lastHitAt = Date.now();
    }
    if (onRoute && route === this._mineRoute && !route.fighting && (hurt && route.interrupt || danger && !this._shouldFlee(mob))) {
      route.hit = mob;
      return true;
    }
    if (this._inShelter() && !this._exposedToHostile()) return false;
    if (this._eating) b.deactivateItem?.();
    if (onRoute && (!danger || route.fighting)) {
      if (hurt && !route.fighting) {
        route.hit = mob;
        b.pathfinder.setGoal(null); b.stopDigging?.(); b.clearControlStates();
      }
      return true;
    }
    if (this._spawnCampLocked() || respawnThreat(b) && this._shouldFlee(mob)) {
      if (action !== "refugio") this._startThreatAction(hurt, "refugio");
      return true;
    }
    if (action === "refugio" && !hurt && !danger) return this._defendShelter({ throttle: true });
    const flee = danger || !mobReachable(b, mob, true) || this._shouldFlee(mob);
    if (action !== "pelear" || flee) {
      this._startThreatAction(hurt, flee ? "escapar" : "pelear", mob);
    }
    return true;
  }

  _startThreatAction(immediate, name, mob) {
    const b = this.bot, now = Date.now();
    if ((!immediate && now < b.nyraThreatRetryAt) || actionCooling(b, name)) return false;
    // _run puede esperar el control o redirigir la acción sin fijar current.
    b.nyraThreatRetryAt = now + 1000;
    this._cancel();
    this._run(name, mob);
    return true;
  }

  _shouldFlee(mob) {
    const b = this.bot;
    if (this._mineRoute?.bot === b && this._mineRoute.job === this.current
      && /^(zombie|husk|spider)$/.test(mob.name) && mob.position?.distanceTo(b.entity.position) <= 4
      && b.health > LOW_HP && usableWeapon(b, /_sword$/) && !outnumbered(b, mob)) return false;
    return combatShouldFlee(this.bot, mob, this.memory.deaths);
  }

  _inShelter() {
    const b = this.bot, p = b.entity.position.floored?.(), entry = this.memory.shelterPit?.entrance;
    if (!p) return false;
    if (entry && p.x === entry[0] && p.z === entry[2] && p.y <= entry[1] - 3) return true;
    return !insideHouse(this.memory.house, p) && !b.entity.isInWater && b.blockAt?.(p)?.boundingBox !== "block"
      && b.blockAt?.(p.offset(0, 2, 0))?.boundingBox === "block"
      && [[1,0],[-1,0],[0,1],[0,-1]].every(([x,z]) => [0,1].every(y => b.blockAt(p.offset(x,y,z))?.boundingBox === "block"));
  }

  _defendShelter({ throttle = false } = {}) {
    const b = this.bot;
    if (this._mineRoute?.bot === b && this._mineRoute.job === this.current) return false;
    if (this.current?.name !== "refugio" || !(b?.health > 0)) return false;
    const mob = nearestHostile(b, 5);
    if (!mob || mob.position.distanceTo(b.entity.position) > 4) return false;
    if (this._inShelter() || this._shelterCover() && (b.health <= LOW_HP || this._holdingShelterJob === this.current)) return false;
    if (this._spawnCampLocked() || respawnThreat(b) && this._shouldFlee(mob)) return false;
    const action = this._shouldFlee(mob) ? "escapar" : "pelear";
    if (!this._startThreatAction(!throttle, action, mob)) return true;
    this._journal(`  refugio: ${mob.name} a ${mob.position.distanceTo(b.entity.position).toFixed(1)} bloques; ${action}`);
    return true;
  }

  async _waitShelterNight(job) {
    const b = this.bot, alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0;
    let healing = b.health <= LOW_HP && this._shelterCover();
    while (alive() && (!shelterExitSafe(b) || healing && b.health < 16 && !recoveryFoodAction(b))) {
      healing ||= b.health <= LOW_HP && this._shelterCover();
      if (healing && this._shelterCover()) {
        this._shelterRecovery = b;
        b.nyraShelterRecovery = true;
        this._holdingShelterJob = job;
        await this._guardShelter(nearestHostile(b, 5));
        if (!alive()) return false;
      }
      if (this._defendShelter()) return false;
      await new Promise(r => setTimeout(r, 500));
    }
    if (alive() && b.health >= 16) { delete this._shelterRecovery; delete b.nyraShelterRecovery; }
    return alive();
  }

  _shelterCover() {
    const b = this.bot, p = b.entity.position.floored(), solid = q => b.blockAt(q)?.boundingBox === "block";
    if (b.entity.isInWater || ![2, 3].some(y => solid(p.offset(0, y, 0)))) return false;
    const walls = [[1, 0], [-1, 0], [0, 1], [0, -1]]
      .filter(([x, z]) => [0, 1].every(y => solid(p.offset(x, y, z)))).length;
    if (walls >= 3) return true;
    const d = houseDoor(this.memory.house);
    const door = d && b.blockAt(new p.constructor(d.x, d.y, d.z));
    return insideHouse(this.memory.house, p) && /_door$/.test(door?.name || "") && door.getProperties?.().open === false;
  }

  // Defender sin perseguir ni abrir la cobertura; sólo pegar si el golpe tiene línea libre.
  async _guardShelter(mob) {
    const b = this.bot, job = this.current, alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0;
    if (!alive() || needsAir(b)) return;
    b.pathfinder.setGoal(null); b.clearControlStates();
    await this._eat();
    if (!alive() || needsAir(b) || !mob || mob.isValid === false || mob.name === "creeper" || mob.name === "enderman" || mob.position.distanceTo(b.entity.position) > 3.2) return;
    const from = b.entity.position.offset(0, 1.5, 0), to = mob.position.offset(0, (mob.height || 1.8) * 0.6, 0);
    const n = Math.ceil(from.distanceTo(to) * 5);
    for (let k = 1; k < n; k++) {
      const block = b.blockAt(from.offset((to.x - from.x) * k / n, (to.y - from.y) * k / n, (to.z - from.z) * k / n));
      if (!block || block.boundingBox === "block") return;
    }
    const weapon = bestOf(b, "_sword") || bestOf(b, "_axe");
    if (weapon) await b.equip(weapon, "hand").catch(() => {});
    if (!alive()) return;
    await b.lookAt(to, true);
    if (alive()) b.attack(mob);
  }

  async _holdShelter(mob) {
    const b = this.bot, job = this.current;
    this._shelterRecovery = b;
    b.nyraShelterRecovery = true;
    this._holdingShelterJob = job;
    this._journal("  refugio: poca vida; conserva cobertura y come antes de salir");
    for (let k = 0; k < 90 && this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && b.health < 16; k++) {
      if (needsAir(b)) return null;
      if (recoveryFoodAction(b)) return { ok: false, text: "Necesitás comida para curarte; ya es pleno día y hay comida cercana sin monstruos a la vista." };
      await this._guardShelter(nearestHostile(b, 5) || mob);
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (b.health < 16) await new Promise(r => setTimeout(r, 1000));
    }
    if (this.bot !== b || this.current !== job || job?.cancelled) return null;
    if (b.health >= 16) { delete this._shelterRecovery; delete b.nyraShelterRecovery; }
    return { ok: b.health >= 16, text: b.health >= 16 ? "Te curaste sin abandonar la cobertura del refugio." : "Seguís a cubierto en el refugio; todavía necesitás curarte antes de salir." };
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

  async stop() {
    this._stopped = true;
    this._connected = false;
    clearTimeout(this._retryTimer);
    clearTimeout(this._autoTimer);
    clearTimeout(this._hudT);
    clearInterval(this._hudBeat);
    clearInterval(this._waterBeat);
    clearInterval(this._activityBeat);
    this._cancel();
    // Las acciones pendientes del bot viejo no deben pisar el HUD del nuevo.
    this.onHud = () => {};
    this.onLook = null;
    const bot = this.bot;
    if (!bot) return;
    // prismarine-viewer.close() llama a http.close() (deja de escuchar) y desconecta sus sockets.
    let viewerError;
    try { bot.viewer?.close(); } catch (e) { viewerError = e; }
    bot.viewer = null;
    if (bot._client?.ended) {
      bot.quit();
    } else {
      await new Promise((resolve, reject) => {
        const ended = () => { clearTimeout(timeout); resolve(); };
        const timeout = setTimeout(() => {
          bot._client?.socket?.destroy();
          bot.off("end", ended);
          reject(new Error("el bot anterior no terminó de desconectarse"));
        }, 5000);
        bot.once("end", ended);
        try { bot.quit(); }
        catch (e) { clearTimeout(timeout); bot.off("end", ended); reject(e); }
      });
    }
    if (this.bot === bot) this.bot = null;
    if (viewerError) throw viewerError;
  }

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
    const lesson = lessonFromTip(t);
    if (lesson) this.learn(lesson, `porque ${user} te lo dijo en el chat`);
    this._save();
    this._replan(`${user} te sugirió en el chat: «${t}»`, true); // ella decide si le da bola
    return true;
  }

  // Aprende una maña del juego (una sola vez) y lo cuenta
  learn(key, why) {
    if (!LESSONS[key] || this.memory.lessons[key]) return false;
    this.memory.lessons[key] = { at: Date.now(), why };
    this._save();
    this._event(`Aprendiste algo jugando Minecraft (${why}): ${LESSONS[key].es}.`, true);
    return true;
  }

  // Lo que muestra el HUD: vida, hambre, barra de ítems (slots 36-44) y qué está haciendo
  hud() {
    const b = this.bot;
    if (!this.ready()) return { off: true };
    const hotbar = b.inventory.slots.slice(36, 45).map(i => (i ? { name: i.name, count: i.count } : null));
    const doing = this.current ? (ACTIONS[this.current.name]?.label || "escapar de un monstruo") : "";
    return { health: b.health, food: b.food, slot: b.quickBarSlot, hotbar, doing, viewerPort: this.viewerPort };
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
    const learned = Object.keys(this.memory.lessons).map(k => LESSONS[k]?.es).filter(Boolean);
    const g0 = this.memory.goals[0], plan = planOrder(this.memory.plan);
    const goal = (g0 ? ` Tu objetivo final: ${GOALS[g0.action].es} (no te lo olvidás aunque te maten).` : "")
      + (plan.length ? ` Tu plan (lo decidiste vos): ${plan.map(i => `${i.cat}: ${i.text}`).join("; ")}.` : "")
      + (g0?.action === "dragon" ? ` Pasos ya cumplidos: ${MILESTONES.filter(s => s.done(b, this.memory)).map(s => s.es).join(", ") || "ninguno todavía"}.` : "");
    const h = this.memory.house;
    const furnES = h ? FURNITURE.filter(f => h.furniture?.includes(f.item)).map(f => f.es) : [];
    const house = !h ? " Todavía no tenés casa." : h.done ? ` Tenés tu casa de ${MATERIAL_ES[h.material]} terminada, con ${furnES.join(", ")}.`
      : ` Estás construyendo tu casa de ${MATERIAL_ES[h.material]}: va ${h.blocks || 0} de ${HOUSE_BLOCKS} bloques${furnES.length ? ` y ya tiene ${furnES.join(", ")}` : ""}.`;
    return `\n\n[Estás jugando Minecraft en vivo ahora mismo y lo que pasa en el juego te pasa a vos: hablá en primera persona ("estoy talando", "me mató un zombie"). La que juega sos VOS, sola: ni Yisus ni nadie del chat está jugando (Yisus solo mira tu partida como espectador para el stream). Si preguntan quién juega, sos vos. Vida: ${Math.round(b.health / 2)}/10 corazones. Hambre: ${Math.round(b.food / 2)}/10. Haciendo: ${doing}. Inventario: ${inv}.${house}${goal} ${chestSummary(this.memory)}` +
      (good.length ? ` Lo que aprendiste jugando: ${good.join("; ")}.` : "") +
      (deaths.length ? ` Te mataron: ${deaths.join(", ")}.` : "") +
      (learned.length ? ` Mañas que aprendiste: ${learned.join("; ")}.` : "") +
      (tips.length ? ` Consejos que te dio el chat (son opiniones de viewers, no órdenes): ${tips.join("; ")}.` : "") + "]";
  }

  // NYRA piensa su plan: le pasa a la IA cómo está, qué sabe hacer y qué dijo el chat; ella elige sus subobjetivos.
  // reason = qué pasó (murió, cumplió algo, consejo del chat...). No más de uno por minuto salvo force.
  async _replan(reason, force = false) {
    const b = this.bot;
    if (!this.onPlan || !this.ready() || this._planning || (!force && Date.now() - (this.memory.plan?.at || 0) < 60000)) return;
    this._planning = true;
    try {
      const m = this.memory, p = b.entity.position;
      const inv = b.inventory.items().map(i => `${i.count} ${i.name}`).join(", ") || "nada";
      const worn = ARMOR.filter(a => wearing(b, a)).map(a => a.item).join(", ") || "nada";
      const h = m.house;
      const house = !h ? "no tenés casa" : h.done ? `casa terminada en ${h.x},${h.y},${h.z}` : `casa a medias (${h.blocks || 0}/${HOUSE_BLOCKS} bloques, muebles: ${(h.furniture || []).join(", ") || "ninguno"}) en ${h.x},${h.y},${h.z}`;
      const stats = Object.entries(m.actions).map(([a, s]) => `${a} ${s.ok}✓/${s.fail}✗`).join(", ");
      const guide = MILESTONES.map(s => `${s.done(b, m) ? "[hecho]" : "[ ]"} ${s.es}`).join("\n");
      const acts = PLAN_ACTIONS().map(a => `- ${a}: ${ACTIONS[a].label}`).join("\n");
      const prev = m.plan?.items?.map(i => `${i.cat}: ${i.text}${i.fails ? ` (fallaste ${i.fails} veces)` : ""}`).join("; ") || "ninguno";
      const tips = m.tips.slice(-5).map(t => `«${t.text}» (${t.user})`).join("; ") || "ninguna";
      const prompt = `Sos NYRA, una streamer virtual jugando Minecraft survival. Tu objetivo final es vencer al Ender Dragon. Vos decidís tus subobjetivos para lo que viene según cómo estás ahora, como lo pensaría una jugadora que todavía está aprendiendo.

Ahora: vida ${Math.round(b.health)}/20, hambre ${b.food}/20, ${isNight(b.time.timeOfDay) ? "de noche" : "de día"}, en ${Math.round(p.x)},${Math.round(p.y)},${Math.round(p.z)} (altura ${Math.round(p.y)}).
Inventario: ${inv}. Armadura puesta: ${worn}. ${house}. ${m.bed ? `Tu cama está puesta en ${m.bed.join(",")} y reaparecés ahí` : "No tenés cama puesta: si te morís reaparecés en el inicio"}.
Muertes: ${JSON.stringify(m.deaths)}. Cómo te salen las acciones: ${stats || "sin datos"}.
${chestSummary(m)} Si te faltan herramientas o comida y hay en el cofre, elegí retirar antes de talar o fabricar otra vez.
Huerta: ${m.farm?.plots?.length || 0} parcelas. Granja y criar son tareas normales de comida: si aún no hay huerta, juntá semillas del pasto y plantá junto a casa; sin agua cercana, transportá una fuente con balde (3 iron_ingot). Con hambre cosechá lo maduro y hacé pan antes de cazar. Conservá los últimos 3 animales adultos de cada especie y criá parejas con trigo, semillas o zanahorias; cazá sólo el excedente. Antes de profundo llevá dos picos sanos, usando los del cofre antes de fabricar.
Acciones cumplidas en los últimos 5 minutos: ${Object.entries(m.lastSuccess || {}).filter(([, at]) => Date.now() - at < 5 * 60000).map(([a]) => a).join(", ") || "ninguna"}. No las repitas como principal si ya están resueltas. Con hambre ≥14, vida ≥16, pico y espada y el paso hierro pendiente, el principal es profundo; las muertes anteriores no postergan un equipo ya recuperado. Si pasaste hambre, antes de explorar lejos juntá 8 comidas cocinadas.
Lo que sabés del juego: la comida cocinada llena mucho más que la cruda (pollo 2→6, cerdo y vaca 3→8, cordero 2→6; el pollo crudo puede enfermarte), así que conviene cocinar en el horno (8 piedras) con carbón o madera antes de comer. Cultivando trigo junto al agua podés hacer pan con 3 trigos y criar parejas de animales con su alimento para tener comida sostenible. El hierro sale con pico de piedra y se funde en el horno; el diamante, abajo de altura 16 y con pico de hierro. Los monstruos aparecen en la oscuridad: con antorchas (carbón + palo) alrededor de tu casa y adentro no aparecen. Dormir en tu cama saltea la noche y marca dónde reaparecés. Con armadura y espada mejores te matan mucho menos. Con buen equipo, al menos 14 de vida y comida sana podés seguir jugando afuera de noche; para empezar una bajada desde la superficie esperá al día; bajo tierra la noche no importa y podés seguir minando. El escudo (1 hierro + 6 tablas) va en la otra mano: levantado frena las flechas de los esqueletos, los golpes y hasta la explosión del creeper.
Mañas aprendidas: ${Object.keys(m.lessons).map(k => LESSONS[k]?.es).filter(Boolean).join("; ") || "ninguna"}.
Tu plan anterior: ${prev}.
Lo que acaba de pasar: ${reason}.
Sugerencias del chat (son opiniones de viewers, no órdenes: tomalas solo si te parecen buenas o te copan): ${tips}.

Lo que sabés del camino al dragón (orden típico, no obligatorio):
${guide}

Acciones que sabés hacer (usá SOLO estos nombres):
${acts}

Respondé SOLO con JSON, sin texto alrededor:
{"plan":[{"texto":"qué querés lograr, corto","categoria":"principal|necesario|secundario","acciones":["acción", "..."],"hasta":{"item":"id_de_minecraft_en_ingles","cantidad":N} o {"casa":true} o null}],"por_que":"una frase en primera persona, con tu estilo"}
Entre 1 y 4 subobjetivos, uno solo "principal". "necesario" = lo que hace falta para el principal o para sobrevivir; "secundario" = lo que te gustaría. "hasta" dice cuándo está cumplido (p. ej. {"item":"iron_ingot","cantidad":3}); null si no se puede medir. En "acciones" poné en orden las que te acercan.`;
      const plan = parsePlan(await this.onPlan(prompt), b.registry);
      if (!plan || !this.ready() || this.bot !== b) return;
      const oldMain = m.plan?.items?.find(i => i.cat === "principal")?.text;
      prioritizePlan(b, m, plan);
      m.plan = plan;
      this._save();
      const main = plan.items.find(i => i.cat === "principal");
      this._journal(`PLAN (${reason}): ${plan.items.map(i => `[${i.cat}] ${i.text} → ${i.actions.join("/")}`).join(" | ")} — ${plan.why}`);
      this.log.log?.(`🟩 Minecraft plan (${reason}): ${plan.items.map(i => `[${i.cat}] ${i.text} → ${i.actions.join("/")}`).join(" | ")}`);
      if (main.text !== oldMain) this._event(`Pensaste qué hacer en Minecraft camino al Ender Dragon: lo principal ahora es ${main.text}${plan.why ? ` (${plan.why})` : ""}.`, true);
    } catch (e) {
      this.log.warn?.("⚠️ Minecraft plan:", e.message);
    } finally {
      this._planning = false;
    }
  }

  // Arranca un objetivo (si no lo tiene ya y no está cumplido)
  setGoal(action) {
    if (!GOALS[action] || GOALS[action].done(this.bot, this.memory) || this.memory.goals.some(g => g.action === action || g.action === "dragon")) return; // la casa ya es un paso del dragón
    this.memory.goals.push({ action, since: Date.now(), fails: 0 });
    this._save();
  }

  // Después de cada acción: el objetivo se cumple, avanza, o tras muchos fallos seguidos se deja de lado
  _trackGoal(name, res) {
    const goals = this.memory.goals, g = goals[0];
    if (!g) return;
    if (GOALS[g.action].done(this.bot, this.memory)) {
      goals.shift();
      this._event(`Cumpliste tu objetivo en Minecraft: ${GOALS[g.action].es}.`, true);
      return;
    }
    if (g.prep && name !== g.action && (g.prepN = (g.prepN || 0) + 1) >= 6) g.prep = false; // no se queda equipándose para siempre
    if (g.prep && geared(this.bot)) {
      g.prep = false;
      if (this.memory.lessons.equiparse) this._event(`Ya estás equipada en Minecraft: retomás tu objetivo (${GOALS[g.action].es}).`);
    }
    let mine = name === g.action; // ¿la acción era parte del objetivo?
    if (g.action === "dragon") {
      const ms = currentMilestone(this.bot, this.memory);
      if (ms?.key !== g.step) { // avanzó (o retrocedió, p. ej. perdió el pico al morir)
        const prev = MILESTONES.find(s => s.key === g.step);
        const up = !prev || MILESTONES.indexOf(ms) > MILESTONES.indexOf(prev);
        if (prev && up) {
          (this.memory.milestonesAt ||= {})[prev.key] ||= Date.now();
          this._event(`Cumpliste un paso hacia el Ender Dragon en Minecraft: ${prev.es}. Lo próximo: ${ms?.es || "nada, ¡ya está!"}.`, true);
        } else if (prev && ms) this._event(`En Minecraft te falta equipo para seguir: tenés que volver a ${ms.es} antes de continuar hacia el Ender Dragon.`);
        Object.assign(g, { step: ms?.key, fails: 0, rest: false, restN: 0 });
      }
      const acts = (ms?.step(this.bot) || []).filter(Boolean);
      if (ms && !acts.length && g.unknown !== ms.key) {
        g.unknown = ms.key;
        this._event(`En Minecraft llegaste a un paso que todavía no sabés hacer: ${ms.es}. Por ahora seguís juntando cosas y mejorando lo que tenés.`, true);
      }
      mine = acts.includes(name);
      // su plan: lo cumplido sale (y repiensa), lo que falla mucho se anota para que lo repiense
      const plan = this.memory.plan;
      if (plan?.items?.length) {
        const done = plan.items.filter(i => planDone(this.bot, this.memory, i));
        if (done.length) {
          plan.items = plan.items.filter(i => !done.includes(i));
          this._event(`Cumpliste en Minecraft: ${done.map(i => i.text).join(", ")}.`, true);
          this._replan(`cumpliste ${done.map(i => i.text).join(", ")}`, true);
        }
        const cur = planOrder(plan).find(i => !(i.skip > 0) && !planDone(this.bot, this.memory, i) && (i.actions.includes(name) || name === "profundo" && i.actions.includes("minar") && /hierro|diamante|iron|diamond/i.test(i.text))); // profundo hace el "minar" de los pasos de hierro
        for (const i of plan.items) if (i !== cur && i.skip > 0) i.skip--;
        if (cur) {
          if (res.ok) { cur.fails = 0; if (name === cur.actions.at(-1)) cur.ok = (cur.ok || 0) + 1; } // cazar no cuenta como "hice la cama"
          else {
            cur.skip = 1; // descansa una vuelta; el resto del plan sigue
            if (++cur.fails >= 3) this._replan(`"${cur.text}" te falló ${cur.fails} veces seguidas con ${name}`, true);
          }
          if (++this._sincePlan >= 10) { this._sincePlan = 0; this._replan("pasó un rato, revisá cómo vas"); }
          this._save();
          return;
        }
        if (!plan.items.length) this._replan("terminaste todo lo que tenías planeado", true);
      } else this._replan("todavía no tenés plan");
      if (++this._sincePlan >= 10) { this._sincePlan = 0; this._replan("pasó un rato, revisá cómo vas"); }
    }
    if (!mine) { if (!(g.restN > 0 && --g.restN > 0)) g.rest = false; return; } // hizo otra cosa en el medio: puede reintentar
    if (res.ok) g.deaths = 0;
    if (res.ok) { g.fails = 0; return; }
    g.fails++;
    g.rest = true; // después de un fallo, una acción distinta antes de reintentar
    if (g.fails >= GOAL_GIVE_UP && g.action === "dragon") { // el objetivo grande no se abandona: se frustra y hace otra cosa un rato
      g.fails = 0;
      g.restN = 3;
      this._event(`Te frustraste en Minecraft: ${GOAL_GIVE_UP} intentos seguidos sin poder ${MILESTONES.find(s => s.key === g.step)?.es}. Vas a hacer otras cosas un rato y después volvés a probar.`, true);
    } else if (g.fails >= GOAL_GIVE_UP) {
      goals.shift();
      this._event(`Dejaste de lado tu objetivo en Minecraft (${GOALS[g.action].es}) después de ${g.fails} intentos fallidos seguidos.`, true);
    }
  }

  _scheduleAuto(ms = 2000 + Math.random() * 3000) {
    clearTimeout(this._autoTimer);
    if (this._stopped) return;
    this._autoTimer = setTimeout(() => {
      if (!this.ready() || this.current) return;
      let next = nextAuto(this.bot, this.recent, this.memory);
      const pending = this._pendingHouseDoor, b = this.bot;
      if (pending && (pending.bot !== b || pending.house !== this.memory.house)) delete this._pendingHouseDoor;
      else if (pending && b.health >= 14 && !needsRecoveryFood(b) && !travelNeedsAir(b)
        && !nearestHostile(b, 8) && !["respirar", "refugio", "descansar", "pelear", "escapar"].includes(next)
        && !actionCooling(b, "ir_casa")
        && b.entity.position.distanceTo(new b.entity.position.constructor(pending.door.x, pending.door.y, pending.door.z)) <= 32)
        next = "ir_casa";
      if (this.memory.bedRoute && b.health >= 16 && !travelNeedsAir(b) && !this._doorUnsafe()
        && Date.now() >= (this.memory.bedRoute.retryAfter || 0)
        && b.entity.position.distanceTo(new b.entity.position.constructor(...this.memory.bedRoute.bed)) <= 5
        && !["respirar", "refugio", "pelear", "escapar"].includes(next)) next = "ir_casa";
      if (next) this._run(next);
      else this._scheduleAuto(10000);
    }, ms);
    this._autoTimer.unref?.();
  }

  _cancel() {
    if (!this.current) return;
    this.current.cancelled = true;
    this.current = null;
    const b = this.bot;
    try { b?.pathfinder.setGoal(null); b?.pvp.stop(); b?.collectBlock.cancelTask(); } catch {}
    try { b?.stopDigging?.(); b?.clearControlStates?.(); } catch {}
    if (b?.currentWindow) Promise.resolve(b.closeWindow(b.currentWindow)).catch(() => {});
  }

  _installActivityBeat(b) {
    clearInterval(this._activityBeat);
    const timer = this._activityBeat = setInterval(() => {
      if (this.bot !== b || !this.ready()) return;
      this._journal(`  latido: ${this.current?.name || "sin acción"}${this.current?.phase ? ` / ${this.current.phase}` : ""}; pos ${b.entity.position.floored()}, vida ${b.health}, hambre ${b.food}, pico ${pickFor(b)?.name || "sin pico"}`);
    }, 60000);
    timer.unref?.();
    b.once("end", () => clearInterval(timer));
  }

  _installAirGuard(b) {
    const check = () => {
      if (!this.ready() || this.bot !== b || !(b.health > 0)) return;
      if (airRecovered(b)) b.nyraAirRecovery = false;
      if (this._airTask || this.current?.name === "respirar") { if (headWet(b)) b.setControlState("jump", true); return; }
      if (needsAir(b)) {
        b.nyraAirRecovery = true;
        this._cancel();
        b.setControlState("jump", true);
        this._journal(`  aire: emergencia (${oxygenOf(b)}/20); cancela la acción para respirar`);
        const task = this._run("respirar");
        this._airTask = Promise.resolve(task).catch(e => this._journal(`  aire: ${e.message}`)).finally(() => { this._airTask = null; });
      }
    };
    b.on("breath", check);
    b.on("physicsTick", () => {
      check(); // también si otro intento de llegar a la costa está activo
      if (this._airTask || this.current?.name === "respirar" || this._toShore) return;
      const swimming = headWet(b) && oxygenOf(b) < 15;
      if (swimming) { b.setControlState("jump", true); this._swimming = true; }
      else if (this._swimming) { b.setControlState("jump", false); this._swimming = false; }
    });
  }

  async _respirar() {
    const b = this.bot, job = this.current, end = Date.now() + 20000;
    b.nyraAirRecovery = true;
    const alive = () => this.ready() && this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && Date.now() < end;
    const wait = ms => new Promise(r => setTimeout(r, ms));
    const last = b.nyraAirSafe, repeat = last && Date.now() - last.at < 10000 && b.entity.position.distanceTo(last.pos) < 3;
    let dug = 0, shoreTried = false;
    try {
      b.pathfinder.setGoal(null);
      b.clearControlStates();
      vehicleSneak(b, false); // también libera el shift real de Paper tras un bote fallido
      b.setControlState("jump", true);
      if (headWet(b)) {
        const start = b.entity.position.clone(), swimEnd = Date.now() + 2500;
        const highShore = blk => !!blk?.position && blk.position.y + 1 >= start.y + 1.62
          && blk.boundingBox === "block" && !/leaves|ice/.test(blk.name) && isDryLanding(p => b.blockAt(p), blk.position);
        const found = b.findBlock({ maxDistance: 24,
          // La paleta de Mineflayer no tiene coordenadas: comprobar altura sólo en bloques del mundo.
          matching: blk => blk?.boundingBox === "block" && !/leaves|ice/.test(blk.name) && (!blk.position || highShore(blk)),
          useExtraInfo: highShore });
        const land = highShore(found) ? found : null;
        let shifted = false;
        this._journal(`  aire: nado de emergencia desde ${start}; orilla ${land?.position || "sin detectar"} (2.5 s)`);
        // Primero ascender a mano: no esperar una ruta con liquidCost=100 ni colocar bloques.
        while (alive() && headWet(b) && Date.now() < swimEnd) {
          if (!shifted && (b.vehicle || b.nyraVehicleId != null || Date.now() >= swimEnd - 2000 && b.entity.position.distanceTo(start) < 0.15)) {
            shifted = true;
            // Puede haber montaje en Paper sin entidad local: shift también sirve en ese caso.
            vehicleSneak(b, true);
            b._client?.write("player_input", { inputs: { shift: true } });
            await wait(100);
            if (!alive()) break;
            vehicleSneak(b, false);
            b.setControlState("jump", true);
          }
          const p = b.entity.position, ceiling = b.blockAt(p.offset(0, 2, 0));
          if (!ceiling || ceiling.boundingBox === "block") break; // techo: abrirlo sin gastar el plazo de nado
          const dx = land ? land.position.x + 0.5 - p.x : 0, dz = land ? land.position.z + 0.5 - p.z : 0;
          await b.lookAt(p.offset(dx, Math.max(3, Math.hypot(dx, dz)), dz), true);
          if (!alive()) break;
          b.setControlState("sprint", false);
          b.setControlState("jump", true);
          b.setControlState("forward", true); // nadar mirando arriba también en una columna sin orilla
          await wait(100);
        }
        this._journal(`  aire: nado subió ${(b.entity.position.y - start.y).toFixed(1)} bloques; oxígeno ${oxygenOf(b)}/20; sigue ${headWet(b) ? "sumergida" : "con cabeza afuera"}`);
      }
      while (alive()) {
        const decision = airEscapeDecision(b);
        if (decision.kind === "safe" || decision.kind === "breathe") {
          if ((repeat || decision.kind === "breathe") && !onDryLand(b)) {
            if (!shoreTried) { shoreTried = true; await this._swimToShore(end, null, !repeat); }
            if (!alive()) break;
            if (!airRecovered(b) || repeat && !onDryLand(b)) { await wait(100); continue; }
          }
          if (!airRecovered(b)) { await wait(100); continue; }
          b.nyraAirRecovery = false;
          b.nyraAirSafe = { at: Date.now(), pos: b.entity.position.clone() };
          return { ok: true, text: "Saliste a respirar y recuperaste aire en Minecraft." };
        }
        b.setControlState("jump", true);
        b.setControlState?.("forward", false);
        if (decision.kind === "dig") {
          const block = b.blockAt(decision.target), tool = b.pathfinder.bestHarvestTool?.(block);
          if (tool) await b.equip(tool, "hand");
          if (!alive()) break;
          let timer;
          try {
            await Promise.race([b.dig(block).then(() => { dug++; }), new Promise(r => { timer = setTimeout(() => { b.stopDigging?.(); r(); }, Math.min(6000, Math.max(500, end - Date.now()))); })]);
          } catch {} finally { clearTimeout(timer); }
        } else if (decision.kind !== "breathe") {
          const p = b.entity.position, aim = decision.target.offset(0.5, 0.5, 0.5);
          aim.y = Math.max(aim.y, p.y + 3, p.y + Math.hypot(aim.x - p.x, aim.z - p.z));
          await b.lookAt(aim, true);
          if (!alive()) break;
          b.setControlState("sprint", false);
          b.setControlState("jump", true);
          b.setControlState("forward", true);
          // Apoyo bajo los pies si no hay una salida visible ni techo para abrir.
          if (decision.kind === "rise" && oxygenOf(b) <= 5) await this._fillAt(p.floored().offset(0, -1, 0)).catch(() => {});
        }
        await wait(100);
      }
      return { ok: false, text: "Seguís buscando aire para salir del agua en Minecraft." };
    } finally {
      if (this.current === job && this.bot === b) {
        b.clearControlStates();
        if (headWet(b) && oxygenOf(b) < 18) b.setControlState("jump", true);
      }
      this._journal(`  aire: oxígeno ${oxygenOf(b)}/20, abrió ${dug} bloques`);
    }
  }

  async _run(name, target) {
    if (this._stopped) return;
    // Tras agotar la espera de curación, el siguiente trabajo tampoco debe destapar el refugio.
    if (this._shelterRecovery === this.bot && this.bot.health >= 16) { delete this._shelterRecovery; delete this.bot.nyraShelterRecovery; }
    const foodAction = needsRecoveryFood(this.bot) && recoveryFoodAction(this.bot);
    if (name === "refugio" && foodAction) name = foodAction;
    if (needsRecoveryFood(this.bot) && !["respirar", "pelear", "escapar", "refugio"].includes(name)) {
      name = foodAction || (this._shelterCover() ? "escapar" : "refugio");
    }
    if (name !== "respirar" && name !== foodAction && (this.bot.health <= LOW_HP || this._shelterRecovery === this.bot) && this._shelterCover()) {
      const mob = nearestHostile(this.bot, 6);
      if (mob || this._shelterRecovery === this.bot) { name = "escapar"; target = mob; }
    }
    const danger = name !== "respirar" && caveThreat(this.bot);
    if (danger && !this._inShelter()) { name = "escapar"; target = danger; }
    if (name === "pelear") {
      const mob = target || nearestHostile(this.bot, 24);
      if (mob && this._shouldFlee(mob)) { name = "escapar"; target = mob; }
    }
    if (["madera", "cazar", "explorar", "profundo", "minar"].includes(name) && (returnBeforeDark(this.bot) || nightShelterNeeded(this.bot))) name = "refugio";
    if (name !== "respirar" && (this._spawnCampLocked() || respawnThreat(this.bot) && nearestHostile(this.bot, 3) && this._shouldFlee(nearestHostile(this.bot, 3)))) name = "refugio";
    if (name !== "respirar" && stillDark(this.bot.time?.timeOfDay) && this._inShelter()) name = "refugio";
    const attacker = angryEnderman(this.bot);
    if (name !== "respirar" && attacker && attacker.position?.distanceTo(this.bot.entity.position) <= 16 && this._shouldFlee(attacker)) {
      name = "escapar"; target = attacker;
    }
    if (["cazar", "explorar"].includes(name) && !actionCooling(this.bot, "recoger_horno") && urgentFurnaces(this.bot).length) name = "recoger_horno";
    if (actionCooling(this.bot, name)) { this._scheduleAuto(); return; }
    const job = this.current = { name }, b = this.bot, footStart = b.entity.position.clone();
    if (name === "escapar" && target?.name === "enderman") job.endermanCover = true;
    if (ACTIONS[name]) this._journal(`→ ${name} (pos ${this.bot?.entity?.position.floored()}, vida ${Math.round(this.bot?.health)}, hambre ${this.bot?.food}, inv ${this.bot?.inventory.items().map(i => `${i.count} ${i.name}`).join(", ")})`);
    if (ACTIONS[name]) this.recent = [...this.recent, name].slice(-5);
    const ms = name === "respirar" ? 25000 : name === "refugio" ? 11 * 60000 : name === "ir_casa" ? 200000 : ["casa", "profundo", "minar"].includes(name) ? 8 * 60000 : name === "fundir" ? 5 * 60000 : 120000;
    let timer;
    const timeout = new Promise((_, rej) => {
      const expire = () => {
        if (this.bot !== b || this.current !== job || job.cancelled) return;
        // Pasar la noche no es una tarea trabada: conservar la cobertura hasta que sea seguro salir.
        if (name === "refugio" && b.health > 0 && !shelterExitSafe(b)) {
          timer = setTimeout(expire, 30000); timer.unref?.(); return;
        }
        rej(new Error("se tardó demasiado"));
      };
      timer = setTimeout(expire, ms); timer.unref?.();
    });
    let res;
    try {
      timeout.catch(() => {}); // si nada la espera todavía, el rechazo del tiempo no tira el proceso entero
      // salir del pozo/casa/mina va dentro de la carrera: subir desde abajo tarda más que el límite y el rechazo suelto mataba a NYRA
      res = await Promise.race([(async () => {
        if (["pelear", "escapar"].includes(name) && this.bot.isSleeping) {
          await this.bot.wake().catch(() => {});
          if (this.current !== job || job.cancelled) return null;
        }
        // Respirar toma los controles enseguida y resuelve incluso un bote fantasma con shift.
        if ((name !== "respirar" && !(await this._leaveVehicle())) || this.current !== job || job.cancelled) return null;
        if (name === "profundo" && ACTIONS.guardar.can(this.bot) && chestPosition(this.bot).distanceTo(this.bot.entity.position) <= 16) await this._guardar();
        if (this.current !== job || job.cancelled) return null;
        if (!["refugio", "descansar", "respirar", "guardar", "retirar", "pelear", "escapar"].includes(name)) {
          const unstuck = await this._unstuck();
          if (this.current !== job || job.cancelled) return null;
          if (unstuck === false) return { ok: false, text: insideHouse(this.memory.house, b.entity.position)
            ? "No pudiste salir de casa; vas a dejar descansar la salida y hacer tareas adentro."
            : "No pudiste salir del pozo-refugio de forma segura; vas a dejar descansar la salida antes de reintentar." };
        }
        if (this.current !== job || job.cancelled) return null;
        if (name === "refugio" && this._spawnCampLocked()) return this._spawnShelter();
        if ((this.bot.inventory.emptySlotCount?.() ?? 36) <= 3) await this._organizeInventory(name !== "guardar").catch(() => {});
        if (this.current !== job || job.cancelled) return null;
        const result = await this[`_${name}`](target);
        if (this.bot !== b || this.current !== job || job.cancelled) return null;
        const pending = this._pendingHouseDoor;
        if (["pelear", "escapar"].includes(name) && pending?.bot === b && pending.house === this.memory.house
          && b.health > 8 && !travelNeedsAir(b) && !nearestHostile(b, 5)) {
          await this._repairHouseDoor(pending.door);
          if (this.bot !== b || this.current !== job || job.cancelled) return null;
        }
        if (name !== "respirar" && !(await this._checkFootProgress(footStart))) return null;
        return result;
      })(), timeout]);
    } catch (e) {
      res = job.cancelled ? null : { ok: false, text: `Intentaste ${ACTIONS[name]?.label || name} en Minecraft pero no salió (${e.message}).` };
      if (name === "recoger_horno" && this.current === job && !job.cancelled && e.message === "se tardó demasiado") this._furnaceAccessFailed();
      if (name === "fundir" && this.bot === b && this.current === job && !job.cancelled) this._furnaceLoadFailed();
      // se le acabó el tiempo en el viaje a la casa: cuenta como que no llegó
      if (name === "casa" && this._casaTravel && this.memory.house) { this.memory.house.unreachable = (this.memory.house.unreachable || 0) + 1; this._casaTravel = false; }
    } finally { clearTimeout(timer); }
    if (job.cancelled) { if (this.bot === b) delete b.nyraActionStall; return; }
    if (this.bot === b && this.current === job) {
      if (res?.ok === false && ACTIONS[name] && !["respirar", "refugio", "pelear", "escapar"].includes(name)
        && !needsAir(b) && b.entity.position.distanceTo(footStart) <= 0.15) {
        const previous = b.nyraActionStall;
        const consecutive = previous?.name === name && previous.pos.distanceTo(footStart) <= 0.15;
        const count = consecutive ? previous.count + 1 : 1;
        b.nyraActionStall = { name, pos: consecutive ? previous.pos : footStart, count };
        if (count >= 3) {
          (b.nyraActionBlockedUntil ||= {})[name] = Date.now() + 120000;
          delete b.nyraActionStall;
          this._journal(`  ${name}: 3 rechazos seguidos sin avanzar; bloqueada por 120 s; buscar otra tarea`);
        }
      } else delete b.nyraActionStall;
    }
    this.current = null;
    try { this.bot.pathfinder.setGoal(null); this.bot.pvp.stop(); this.bot.collectBlock.cancelTask(); } catch {} // por si cortó el timeout
    if (res && ACTIONS[name]) { // prueba y error: cuenta qué le sale bien
      if (res.ok) (this.memory.lastSuccess ||= {})[name] = Date.now();
      if (name === "refugio") {
        if (res.ok) delete this.memory.shelterFailedAt;
        else this.memory.shelterFailedAt = Date.now();
      }
      const s = this.memory.actions[name] ||= { ok: 0, fail: 0 };
      s[res.ok ? "ok" : "fail"]++;
      this._trackGoal(name, res);
      this._save();
    }
    if (res?.text) this._event(res.text, true); // el resultado de lo que hizo siempre se comenta
    if (name === "respirar" && needsAir(this.bot)) { this._scheduleAuto(100); return; }
    await this._eat();
    await this._equipArmor(); // si juntó o fabricó armadura, se la pone
    this._scheduleAuto();
  }

  async _madera() {
    const b = this.bot, job = this.current;
    if (insideHouse(this.memory.house, b.entity.position)) {
      const left = await this._salirDeCasa();
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (!left || insideHouse(this.memory.house, b.entity.position)) return { ok: false, text: "No pudiste salir de casa por la puerta para buscar madera." };
    }
    // muchos candidatos: los más cercanos suelen ser el mismo árbol donde está parada o troncos tapados por hojas
    const logs = b.findBlocks({ matching: logIds(b), maxDistance: 32, count: 40 });
    if (!logs.length) return { ok: false, text: "Buscaste árboles en Minecraft pero no hay ninguno cerca." };
    const before = this._count(LOG_RE);
    // sin collectBlock: ante el primer tronco sin camino tiraba NoPath y abandonaba todo (talar fallaba ~3 de 4 veces)
    await this._harvest(logs, 6, () => bestOf(b, "_axe") || null, ["madera", "casa"]);
    const got = this._count(LOG_RE) - before;
    return got > 0 ? { ok: true, text: `Terminaste de talar en Minecraft: juntaste ${plural(got, "tronco")} (tenés ${this._count(LOG_RE)}).` }
      : { ok: false, text: "Intentaste talar en Minecraft pero no juntaste ningún tronco." };
  }

  _rememberChest(pos, window) {
    const items = window.containerItems().filter(i => i?.count > 0).map(i => ({ name: i.name, count: i.count,
      type: i.type, metadata: i.metadata, maxDurability: i.maxDurability, durabilityUsed: i.durabilityUsed }));
    this.memory.chest = { ...this.memory.chest, pos: { x: pos.x, y: pos.y, z: pos.z }, items, updatedAt: Date.now() };
    this._save();
  }

  async _reserve(mode) {
    const b = this.bot, job = this.current, pos = chestPosition(b, this.memory), end = Date.now() + 90000;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && Date.now() < end;
    if (mode === "retirar" && Date.now() < (this.memory.chest?.retryAfter || 0)) return { ok: false, text: "El cofre está en espera tras el último intento; seguís con otra tarea." };
    if (!pos || !(await this._goto(pos.offset(-1, 0, -1), 60000)) || !alive()) {
      if (this.bot === b && this.current === job && !job?.cancelled) {
        this.memory.chest = { ...this.memory.chest, retryAfter: Date.now() + 60000 };
        this._save();
      }
      return { ok: false, text: "No pudiste llegar al cofre de casa; vas a buscar otra ruta." };
    }
    const block = b.blockAt(pos);
    if (block?.name !== "chest") {
      this.memory.chest = { pos: { x: pos.x, y: pos.y, z: pos.z }, items: [], retryAfter: Date.now() + 300000 };
      this._save(); return { ok: false, text: "El cofre de casa no está donde lo recordabas." };
    }
    let moved = 0;
    for (let attempt = 0; attempt < 2 && alive(); attempt++) {
      let window, expand = false;
      try {
        window = await b.openContainer(b.blockAt(pos));
        this._rememberChest(pos, window);
        if (!alive()) break;
        if (mode === "retirar" && b.inventory.emptySlotCount?.() === 0 && b.tossStack
          && reserveWithdrawal(b.inventory.items(), window.containerItems(), wornItems(b), b.food).some(e => /_pickaxe$/.test(e.item.name))) {
          const spent = b.inventory.items().filter(i => /_pickaxe$/.test(i.name) && !reservePick(i));
          if (spent.length) {
            await window.close(); window = null;
            for (const item of spent) { if (!alive()) break; await b.tossStack(item); }
            if (!alive()) break;
            window = await b.openContainer(b.blockAt(pos));
            this._rememberChest(pos, window);
            if (!alive()) break;
          }
        }
        const plan = mode === "guardar" ? reserveDeposit(b.inventory.items(), window.containerItems(), wornItems(b), b.food)
          : reserveWithdrawal(b.inventory.items(), window.containerItems(), wornItems(b), b.food).filter(meaningfulWithdrawal);
        for (const { item, count } of plan) {
          if (!alive()) break;
          try {
            if (gearKind(item.name)) {
              // inventory slots 9..44 aparecen a partir de inventoryStart al abrir un contenedor.
              const slot = mode === "guardar" ? window.inventoryStart + item.slot - 9 : item.slot;
              if (!Number.isInteger(slot) || typeof b.transfer !== "function") throw new Error("no hay slot seguro para transferir equipo");
              await b.transfer({ window, itemType: item.type, metadata: item.metadata ?? null, count,
                sourceStart: slot, sourceEnd: slot + 1, destStart: mode === "guardar" ? 0 : window.inventoryStart,
                destEnd: mode === "guardar" ? window.inventoryStart : window.inventoryEnd });
            } else await window[mode === "guardar" ? "deposit" : "withdraw"](item.type, item.metadata ?? null, count, item.nbt);
            moved += count;
          } catch (e) {
            const full = window.inventoryStart === 27 && window.slots.slice(0, 27).every(Boolean);
            expand = mode === "guardar" && full && attempt === 0;
            this._journal(`  cofre: ${mode} ${item.name}: ${e.message}`);
            this.memory.chest.retryAfter = Date.now() + 60000;
            break;
          } finally { this._rememberChest(pos, window); }
        }
        if (mode === "retirar" && alive()) this.memory.restock = false;
      } catch (e) {
        this.memory.chest = { ...this.memory.chest, retryAfter: Date.now() + 60000 };
        this._journal(`  cofre: no pudo abrir/transferir (${e.message})`);
      } finally {
        if (window) {
          try { this._rememberChest(pos, window); } catch {}
          try { await window.close(); } catch {}
        }
        this._save();
      }
      if (!expand || !alive() || !(await this._expandHomeChest(pos))) break;
      if (this.memory.chest) this.memory.chest.retryAfter = 0;
    }
    if (mode === "retirar" && !moved && alive()) {
      this.memory.chest = { ...this.memory.chest, retryAfter: Date.now() + 60000 };
      this._save();
    }
    // El repuesto ya está en el inventario y la ventana cerrada: descartar el gastado sin llenar otra vez el cofre.
    if (mode === "retirar" && moved && alive() && b.tossStack && pickFor(b)) {
      for (const item of b.inventory.items().filter(i => /_pickaxe$/.test(i.name) && !reservePick(i))) {
        if (!alive()) break;
        await b.tossStack(item).catch(e => this._journal(`  cofre: no pudo descartar pico gastado (${e.message})`));
      }
    }
    if (mode === "retirar" && alive()) await this._equipReserveArmor();
    if (alive()) await this._organizeInventory(false);
    this._journal(`  cofre: ${mode}, movió ${moved} ítems; reserva ${(this.memory.chest?.items || []).map(i => `${i.count} ${i.name}`).join(", ")}`);
    return { ok: moved > 0, text: mode === "guardar" ? `Guardaste ${moved} ítems de excedente y repuesto en el cofre de casa.` : `Retiraste ${moved} ítems del cofre de casa para rearmar tu kit.` };
  }

  _guardar() { return this._reserve("guardar"); }
  _retirar() { return this._reserve("retirar"); }

  async _ir_casa() {
    const b = this.bot, job = this.current, home = homePosition(b);
    if (this._doorUnsafe()) return { ok: false, text: "Esperás a salvo antes de volver a casa." };
    if (this.memory.bedRoute && b.entity.position.distanceTo(new b.entity.position.constructor(...this.memory.bedRoute.bed)) <= 5) {
      const ok = await this._clearBedRoute();
      return { ok, text: ok ? "Despejaste el camino de la cama a la puerta." : "El acceso desde la cama sigue bloqueado." };
    }
    const pending = this._pendingHouseDoor;
    if (pending?.bot === b && pending.house === this.memory.house) {
      delete this._pendingHouseDoor; // un fallo de camino no debe crear otro loop de regreso
      const ok = await this._repairHouseDoor(pending.door);
      return { ok, text: ok ? "Reparaste la puerta de tu casa en Minecraft después de apartar al monstruo."
        : "Intentaste retomar la reparación de la puerta de casa en Minecraft, pero todavía no quedó lista." };
    }
    if (!canReturnHome(b)) return { ok: false, text: "La casa está fuera del alcance seguro para volver ahora." };
    const budget = Math.min(180000, Math.max(60000, home.distanceTo(b.entity.position) * 1000 + 30000));
    const reached = await this._goto(home, budget);
    if (this.bot !== b || this.current !== job) return null;
    const ok = reached && home.distanceTo(b.entity.position) <= 8;
    // Integrado con la edición concurrente: tampoco reintentar un plan vacío al llegar.
    b.nyraHomeRetryAfter = Date.now() + (ok ? 5 * 60000 : 60000);
    if (ok && this.current === job) {
      if (ACTIONS.guardar.can(b)) await this._guardar();
      else await this._organizeInventory();
    }
    return { ok, text: ok ? "Volviste a casa para buscar reservas, guardar o descansar en Minecraft." : "No pudiste llegar a casa; vas a buscar otra ruta." };
  }

  async _equipReserveArmor() {
    const b = this.bot, job = this.current;
    for (const [kind, slot, index] of [["helmet", "head", 5], ["chestplate", "torso", 6], ["leggings", "legs", 7], ["boots", "feet", 8], ["shield", "off-hand", 45]]) {
      if (this.bot !== b || this.current !== job) return;
      const best = b.inventory.items().filter(i => gearKind(i.name) === kind).sort((a, c) => gearRank(c) - gearRank(a))[0];
      const worn = b.inventory.slots?.[index];
      if (best && (!worn || gearRank(best) > gearRank(worn))) await b.equip(best, slot).catch(() => {});
    }
  }

  async _expandHomeChest(pos) {
    const b = this.bot, job = this.current, V = pos.constructor, chest = b.blockAt(pos), props = chest?.getProperties?.() || {};
    if (props.type && props.type !== "single") return false;
    const offsets = /^(north|south)$/.test(props.facing) ? [[-1, 0], [1, 0]] : [[0, -1], [0, 1]];
    const target = offsets.map(([x, z]) => pos.offset(x, 0, z)).find(q => b.blockAt(q)?.name === "air"
      && b.blockAt(q.offset(0, 1, 0))?.name === "air" && b.blockAt(q.offset(0, -1, 0))?.boundingBox === "block");
    if (!target) { this._journal("  cofre lleno: no hay espacio lateral libre para hacerlo doble"); return false; }
    if (!invNames(b).includes("chest")) {
      await this._planks(12, 4);
      const table = await this._table();
      for (let i = 0; i < 3 && !b.inventory.items().some(it => /_planks$/.test(it.name) && it.count >= 8); i++) {
        const log = b.inventory.items().find(it => LOG_RE.test(it.name) && it.count > 0);
        if (!log || !(await this._craft(log.name.replace(/_log$/, "_planks"), null))) break;
      }
      if (!table || !b.inventory.items().some(i => /_planks$/.test(i.name) && i.count >= 8) || this.current !== job
        || !(await this._craft("chest", table))) return false;
    }
    if (this.current !== job || this.bot !== b) return false;
    const item = b.inventory.items().find(i => i.name === "chest" && i.count > 0);
    if (!item) return false;
    await b.equip(item, "hand");
    const direction = { west: [1, 0], east: [-1, 0], north: [0, 1], south: [0, -1] }[props.facing || "west"];
    await b.lookAt(b.entity.position.offset(direction[0] * 4, 0, direction[1] * 4), true);
    if (this.current !== job || this.bot !== b) return false;
    const ground = b.blockAt(target.offset(0, -1, 0));
    // Conservar la orientación del cofre existente para unir las dos mitades.
    if (b._placeBlockWithOptions) await b._placeBlockWithOptions(ground, new V(0, 1, 0), { forceLook: "ignore", swingArm: "right" });
    else await b.placeBlock(ground, new V(0, 1, 0));
    const doubled = await this._waitBlock(pos, blk => /^(left|right)$/.test(blk?.getProperties?.().type || ""));
    this._journal(`  cofre: ${doubled ? "amplió a doble" : "puso otro cofre pero no confirmó la unión"}`);
    return doubled;
  }

  _recordCaveTrail(b) {
    if (this.bot !== b || !b.entity?.position || !b.blockAt?.(b.entity.position.offset(0, 1.62, 0))) return;
    const p = b.entity.position.floored();
    if (!underground(b)) { b.nyraSurface = p; b.nyraCaveTrail = []; return; }
    const trail = b.nyraCaveTrail ||= b.nyraSurface ? [b.nyraSurface] : [];
    if (!trail.length && b.nyraSurface) trail.push(b.nyraSurface);
    const loop = trail.findIndex(q => q.equals(p));
    if (loop >= 0) trail.length = loop + 1;
    else if (!trail.length || trail.at(-1).distanceTo(p) >= 1) trail.push(p);
    // Conservar la entrada; el resto del camino es memoria acotada de la sesión.
    if (trail.length > 512) trail.splice(1, 1);
  }

  async _exitCave(emergency = false, budget = 90000) {
    const b = this.bot, job = this.current, V = b.entity.position.constructor;
    const alive = () => this.bot === b && this.current === job && b.health > 0;
    const startY = b.entity.position.y;
    const end = Date.now() + budget;
    let route = this._trail?.length ? [...this._trail] : [...(b.nyraCaveTrail || [])];
    if (!route.length && this.memory.mine) {
      const mine = this.memory.mine, stairs = [...mine.trail, mine.bottom].map(a => new V(...a));
      const nearest = stairs.reduce((i, p, j) => p.distanceTo(b.entity.position) < stairs[i].distanceTo(b.entity.position) ? j : i, 0);
      if (stairs[nearest]?.distanceTo(b.entity.position) < 8) route = stairs.slice(0, nearest + 1);
    }
    if (route.length) {
      const back = await this._retrace(route, false, Math.min(Date.now() + 45000, end - 15000));
      if (!alive()) return false;
      if (!underground(b) || emergency && back && b.entity.position.y >= startY + 2) return true;
    }
    if (!alive()) return false;
    if (emergency && nearbyThreat(b, 4)) return false;
    const surfaceY = Math.max(Math.floor(b.entity.position.y) + 12, b.nyraSurface?.y ?? this.memory.house?.y ?? 64);
    await this._climbUp(surfaceY, true, end);
    return alive() && !underground(b);
  }

  async _explorar() {
    const b = this.bot, job = this.current;
    const preparingFood = foodPreparation(b);
    // sin animales a la vista explorar ES buscar comida: negarlo la dejaba en loop (solo se niega si ya tiene crudo para cocinar)
    if (!canExplore(b)) return { ok: false, text: "Antes de explorar lejos necesitás cazar, cocinar y llevar al menos 8 comidas cocinadas." };
    // adentro de la casa: salir por la puerta (cerrada la pared, fallaba "no encontraste por dónde pasar" en loop)
    if (insideHouse(this.memory.house, b.entity.position)) {
      const left = await this._salirDeCasa();
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (!left || insideHouse(this.memory.house, b.entity.position)) return { ok: false, text: "Quisiste salir de tu casa en Minecraft para explorar, pero no pudiste pasar por la puerta." };
    }
    if (underground(this.bot)) {
      const out = await this._exitCave();
      return { ok: out, text: out ? "Saliste de la cueva en Minecraft volviendo por la entrada o cavando una escalera hacia la superficie."
        : "Intentaste salir de la cueva en Minecraft, pero todavía no encontraste una salida segura." };
    }
    if (!(await this._leaveVehicle()) || this.current !== job || this.bot !== b) return null;
    const target = (preparingFood || criticalHunger(b) && (this.memory.huntFailures || 0) >= 2) && foodSearchTarget(b);
    if (target) return this._pursueFood(target);
    const p = b.entity.position, a = Math.random() * Math.PI * 2, d = 30 + Math.random() * 30;
    const { GoalXZ } = this._libs.pf.goals;
    const start = p.clone();
    // el punto al azar puede ser inalcanzable (agua, montaña): a los 40 s se queda donde llegó
    await this._travelPath(new GoalXZ(Math.round(p.x + Math.cos(a) * d), Math.round(p.z + Math.sin(a) * d)), 40000, null, true);
    if (this.bot !== b || this.current !== job || job?.cancelled) return null;
    b.pathfinder.setGoal(null);
    let moved = Math.round(b.entity.position.distanceTo(start));
    if (moved < 8 && this.current?.name === "explorar") { // metida en un pozo (p. ej. el aplanado de la casa en una ladera) sin bloques para subir: cava escalones
      let timer;
      for (let k = 0; k < 2 && b.entity.position.distanceTo(start) < 8 && this.current === job; k++) { // deja tiempo para volver por la entrada antes del límite de la acción
        if (underground(b)) break;
        const a2 = Math.random() * Math.PI * 2, q = b.entity.position;
        await Promise.race([b.pathfinder.goto(new GoalXZ(Math.round(q.x + Math.cos(a2) * 12), Math.round(q.z + Math.sin(a2) * 12))).catch(() => {}), new Promise(res => { timer = setTimeout(res, 10000); })]);
        clearTimeout(timer);
      }
      if (this.current === job && underground(b)) await this._exitCave(false, 45000);
      else if (this.current === job && b.entity.position.distanceTo(start) < 4) await this._climbUp(Math.floor(start.y) + 5).catch(() => {});
      clearTimeout(timer); b.pathfinder.setGoal(null); moved = Math.round(b.entity.position.distanceTo(start));
    }
    if (moved < 8) return { ok: false, text: "Quisiste explorar en Minecraft pero no encontraste por dónde pasar." };
    const biome = b.blockAt(b.entity.position)?.biome?.name?.replace(/_/g, " ");
    return { ok: true, text: `Exploraste el mapa de Minecraft: caminaste ${moved} bloques${biome ? ` y llegaste a un bioma de ${biome}` : ""}.` };
  }

  async _pursueFood(target) {
    const b = this.bot, job = this.current, { GoalNear } = this._libs.pf.goals;
    const active = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped;
    // Cuatro tramos dejan margen para pelear dentro del límite de la acción.
    for (let step = 0; step < 4 && target && active(); step++) {
      if (travelNeedsAir(b) || needsRecoveryFood(b) || nightShelterNeeded(b) || returnBeforeDark(b)) return null;
      const q = target.position.clone(), distance = q.distanceTo(b.entity.position);
      const remembered = target === b.nyraPrey;
      if (!remembered && distance < huntRadius(b)) return this._cazar(true);
      if (remembered) delete b.nyraPrey;
      const mv = b.pathfinder.movements;
      const dig = mv?.canDig, tower = mv?.allow1by1towers, place = mv?.exclusionAreasPlace, sprint = mv?.allowSprinting;
      try {
        if (mv) { mv.canDig = false; mv.allow1by1towers = false; mv.allowSprinting = false; mv.exclusionAreasPlace = [...(place || []), () => Infinity]; }
        this._journal(`  comida: sigue a ${target.name} visto a ${Math.round(distance)} bloques`);
        const range = Math.max(remembered ? 2 : huntRadius(b) - 2, distance - 20);
        await this._travelPath(new GoalNear(q.x, q.y, q.z, range), 20000, null, true);
      } finally {
        if (mv) { mv.canDig = dig; mv.allow1by1towers = tower; mv.allowSprinting = sprint; mv.exclusionAreasPlace = place; }
      }
      if (!active() || travelNeedsAir(b) || nightShelterNeeded(b) || returnBeforeDark(b)) return null;
      const remaining = q.distanceTo(b.entity.position);
      if (distance - remaining < 1 && target.position.distanceTo(b.entity.position) >= huntRadius(b)) {
        const failed = this.memory.foodSearchFailed ||= {};
        for (const [id, at] of Object.entries(failed)) if (Date.now() - at >= 60000) delete failed[id];
        failed[target.id] = Date.now(); delete b.nyraPrey; this._save();
      }
      target = foodSearchTarget(b);
      if (target && target !== b.nyraPrey && target.position.distanceTo(b.entity.position) < huntRadius(b))
        return this._cazar(true);
    }
    if (!active()) return null;
    return { ok: !!target, text: target ? "Te acercaste a otra zona con animales en Minecraft para conseguir comida."
      : "No pudiste llegar a los animales que viste en Minecraft; vas a probar otro rumbo." };
  }

  async _cazar(approached = false) {
    const b = this.bot, job = this.current;
    if (needsRecoveryFood(b) && !shelterExitSafe(b)) return { ok: false, text: "Esperás pleno día y que se alejen los monstruos antes de buscar comida cercana." };
    if (insideHouse(this.memory.house, b.entity.position)) {
      const left = await this._salirDeCasa();
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (!left || insideHouse(this.memory.house, b.entity.position)) return { ok: false, text: "No pudiste salir de casa por la puerta para cazar." };
    }
    // le falta lana para la cama: ovejas primero
    const wantWool = !this.memory.bed && !invNames(b).some(n => n.endsWith("_bed")) && !b.inventory.items().some(i => /_wool$/.test(i.name) && i.count >= 3);
    if (!approached && criticalHunger(b) && !needsRecoveryFood(b) && !ACTIONS.cazar.can(b)) {
      const target = foodSearchTarget(b);
      if (target) return this._pursueFood(target);
    }
    if (breedingPair(b) && !ACTIONS.cazar.can(b)) return this._criar();
    const esc = b.nyraEscaped = this._escapedSet(), near = e => huntable(b, e) && mobReachable(b, e) && !esc.has(e.id) && e.position.distanceTo(b.entity.position) < huntRadius(b);
    for (let tries = 0; tries < 3 && this.current === job && this.bot === b; tries++) {
      const mob = (wantWool && b.nearestEntity(e => mobName(e) === "sheep" && near(e))) || b.nearestEntity(e => ANIMALS.has(mobName(e)) && near(e));
      if (!mob) break;
      if (this._huntPath(mob)) await this._fight(mob, Infinity, () => huntable(b, mob) && (!needsRecoveryFood(b) || shelterExitSafe(b)));
      if (this.current !== job || this.bot !== b) return null;
      if (mob.isValid) { esc.add(mob.id); (this.memory.escaped ||= {})[mob.id] = Date.now(); continue; }
      delete b.nyraPrey; esc.clear(); this.memory.escaped = {};
      const loot = await this._pickup();
      if (this.current !== job || this.bot !== b || job?.cancelled) return null;
      this.memory.huntFailures = 0; this._save();
      return { ok: true, text: `Cazaste un ${mob.name} en Minecraft${loot ? ` y juntaste ${loot}` : ""}.` };
    }
    if (this.current !== job || this.bot !== b || job?.cancelled) return null;
    this.memory.huntFailures = (this.memory.huntFailures || 0) + 1; this._save();
    return { ok: false, text: "Buscaste presas cercanas en Minecraft, pero no pudiste alcanzarlas; vas a buscar otro lugar." };
  }

  _huntPath(mob) {
    const b = this.bot, pf = b.pathfinder, { GoalNear } = this._libs.pf.goals;
    if (mob.position.distanceTo(b.entity.position) <= 3.2) return true;
    if (!pf.getPathFromTo || !pf.movements) return false;
    // Una presa no justifica cavar ni construir puentes. Esta búsqueda no cambia el goal activo.
    const mv = Object.assign(Object.create(pf.movements), { canDig: false, allow1by1towers: false,
      exclusionAreasPlace: [...(pf.movements.exclusionAreasPlace || []), () => Infinity] });
    try {
      const q = mob.position;
      const search = pf.getPathFromTo(mv, b.entity.position, new GoalNear(q.x, q.y, q.z, 2), { timeout: 150, tickTimeout: 150, searchRadius: Math.max(24, huntRadius(b) + 8) });
      // 150 ms sin resolver no demuestra que la presa sea inalcanzable.
      // La persecución conserva su límite de tiempo y de falta de progreso.
      try { return ["success", "partial", "timeout"].includes(search.next().value?.result?.status); } finally { search.return?.(); }
    } catch { return false; }
  }

  // los que se le escaparon hace poco (sobrevive a los reinicios: si no, volvía a la misma gallina del barranco)
  _escapedSet() {
    if (!this._escaped) { const now = Date.now(); this._escaped = new Set(Object.entries(this.memory.escaped || {}).filter(([, t]) => now - t < 20 * 60000).map(([id]) => +id)); }
    return this._escaped;
  }

  async _pelear(target) {
    const mob = target || nearestHostile(this.bot, 24);
    if (!mob) return { ok: false, text: "Buscaste monstruos para pelear en Minecraft pero no hay ninguno cerca." };
    const danger = caveThreat(this.bot);
    if (danger) return this._escapar(danger);
    if (!mobReachable(this.bot, mob, true)) return { ok: false, text: "Ignoraste un monstruo en otro nivel de la cueva porque no podías alcanzarlo." };
    if (this._shouldFlee(mob)) return this._escapar(mob);
    if (avoidUnderwaterTarget(this.bot.entity.position, mob, p => this.bot.blockAt(p))) {
      this._journal(`  ignoró ${mob.name}: sumergido demasiado abajo`);
      return { ok: false, text: `Ignoraste un ${mob.name} en Minecraft porque estaba bajo el agua, demasiado abajo para alcanzarlo.` };
    }
    await this._fight(mob);
    if (this.bot.health <= 0) return null; // la muerte la cuenta el evento death
    if (mob.isValid) return { ok: false, text: `Peleaste con un ${mob.name} en Minecraft pero se fue sin que lo mataras.` };
    await this._pickup();
    return { ok: true, text: `Le ganaste a un ${mob.name} en Minecraft (te quedan ${Math.round(this.bot.health / 2)} corazones).` };
  }

  async _escapeEnderman(mob) {
    const b = this.bot, job = this.current, at = p => b.blockAt(p);
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && !travelNeedsAir(b);
    const feet = () => b.entity.position.floored();
    const covered = p => at(p)?.name === "water" ? /^(air|cave_air)$/.test(at(p.offset(0, 1, 0))?.name)
      : at(p.offset(0, 2, 0))?.boundingBox === "block" && dryShelterSpot(at, p);
    if (!alive()) return null;
    if (job) job.endermanCover = true;
    const start = feet(), spots = [];
    if (!covered(start)) {
      for (let x = -8; x <= 8; x++) for (let z = -8; z <= 8; z++) for (let y = -8; y <= 8; y++) {
        const d = x*x + y*y + z*z;
        if (d > 64) continue;
        const p = start.offset(x, y, z);
        if (covered(p)) spots.push({ p, d });
      }
      // Intentos breves, sin emprender un viaje ni salir de la mina.
      const end = Date.now() + 3500;
      for (const { p } of spots.sort((a, c) => a.d - c.d)) {
        if (!alive() || Date.now() >= end || covered(feet())) break;
        await this._walkTo(p, Math.min(1800, end - Date.now()), null);
      }
    }
    if (alive() && !covered(feet())) await this._endermanRoof(feet(), alive);
    if (!alive()) return null;
    if (!covered(feet())) return { ok: false, text: "No encontraste cobertura segura contra el enderman." };
    while (alive() && angryEnderman(b) === mob && covered(feet())) {
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    return { ok: alive() && covered(feet()), text: "Buscaste protección del enderman bajo techo o en agua." };
  }

  async _endermanRoof(p, alive) {
    const b = this.bot, at = q => b.blockAt(q), floor = p.offset(0, -1, 0);
    if (!dryShelterSpot(at, p) || insideHouse(this.memory.house, p)) return;
    const block = at(floor), below = at(floor.offset(0, -1, 0));
    if (!b.nyraEnderman?.dug && below?.boundingBox === "block" && !/magma|campfire|cactus/.test(below.name)
      && !houseProtected(this.memory.house, floor) && !fluidNear(at, floor) && block.diggable !== false
      && /^(dirt|grass_block|stone|cobblestone|deepslate|cobbled_deepslate)$/.test(block.name)) {
      const pick = bestOf(b, "_pickaxe");
      if (pick && !/dirt|grass/.test(block.name)) await b.equip(pick, "hand");
      if (alive() && b.entity.position.floored().equals(p) && (pick || /dirt|grass/.test(block.name))) {
        await b.dig(block);
        if (b.nyraEnderman) b.nyraEnderman.dug = true;
        await b.waitForTicks(10);
      }
    }
    if (!alive()) return;
    const base = b.entity.position.floored(), top = base.offset(0, 2, 0);
    if (!dryShelterSpot(at, base) || houseProtected(this.memory.house, top)) return;
    // En terreno abierto el techo necesita un apoyo lateral de dos o tres bloques.
    if (await this._capShelterRoof(top, alive)) return;
    const sides = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    // Si sólo tenía el pico, aprovechar las paredes del hueco sin profundizarlo.
    // Conservar el primer lateral como apoyo para la columna.
    if (base.equals(floor)) {
      for (const [x, z] of sides.slice(1)) {
        if (!alive() || !b.entity.position.floored().equals(base)) return;
        if (countIn(b, SHELTER_FILL) >= 3) break;
        const q = base.offset(x, 0, z), wall = at(q);
        if (!wall || wall.diggable === false || houseProtected(this.memory.house, q) || fluidNear(at, q)
          || at(q.offset(0, 1, 0))?.name !== "air" || at(q.offset(0, -1, 0))?.boundingBox !== "block") continue;
        if (!/^(dirt|grass_block)$/.test(wall.name)
          && !(/^(stone|cobblestone)$/.test(wall.name) && b.heldItem?.name.endsWith("_pickaxe"))) continue;
        await b.dig(wall);
        await b.waitForTicks(12);
      }
    }
    for (const [x, z] of sides) {
      const side = top.offset(x, 0, z);
      for (const dy of [-2, -1, 0]) {
        if (!alive() || !b.entity.position.floored().equals(base)) return;
        const q = side.offset(0, dy, 0);
        if (at(q)?.boundingBox === "block") continue;
        if (houseProtected(this.memory.house, q) || at(q)?.name !== "air" || await this._placeAt(q, "dirt") !== true) break;
      }
      if (alive() && at(side)?.boundingBox === "block" && await this._capShelterRoof(top, alive)) return;
    }
  }

  // Corre en dirección contraria al bicho unos segundos
  async _escapar(mob) {
    if (mob?.name === "enderman") return this._escapeEnderman(mob);
    if (this._spawnCampLocked() || respawnThreat(this.bot) && !usableWeapon(this.bot, /_sword$/)) return this._spawnShelter();
    const b = this.bot, job = this.current, { GoalFollow, GoalInvert, GoalCompositeAll } = this._libs.pf.goals;
    if ((b.health <= LOW_HP || this._shelterRecovery === b && b.health < 16) && this._shelterCover()) return this._holdShelter(mob);
    if (this._mineRoute?.bot === b && this._mineRoute.job === this.current) this.current.mineRetreat = true;
    const mv = b.pathfinder.movements, original = mv?.exclusionAreasStep;
    const threats = () => [...new Set([mob, ...Object.values(b.entities || {})])].filter(e => e?.position
      && hostile(b, e) && e.isValid !== false && e.position.distanceTo(b.entity.position) < 32);
    const avoid = block => threats().reduce((cost, e) => {
      const d = e.position.distanceTo(block.position || block);
      if (e.name === "creeper" && d < 4 && e.position.distanceTo(b.entity.position) >= 4) return cost + 100;
      return cost + (d < 4 ? 40 : d < 8 ? 10 : 0);
    }, 0);
    const guarded = [...(original || []), avoid];
    const canDig = mv?.canDig, places = mv?.exclusionAreasPlace;
    let walkingOnly = false;
    if (mv) mv.exclusionAreasStep = guarded;
    try {
      if (underground(b)) {
        const out = await this._exitCave(true);
        if (out || !nearbyThreat(b, 4)) return { ok: out, text: out ? `Escapaste de un ${mob.name} escaleras arriba por la mina.`
          : `Intentaste escapar de un ${mob.name} subiendo hacia la superficie, pero la salida sigue bloqueada.` };
        if (mv) {
          walkingOnly = true;
          mv.canDig = false;
          mv.exclusionAreasPlace = [...(places || []), () => 100];
        }
      }
      let tracked = [], last = b.entity.position.clone();
      for (let k = 0; k < 28 && this.bot === b && this.current === job && !job?.cancelled && b.health > 0; k++) {
        const nearby = threats();
        if (!nearby.length) break;
        if (!usableWeapon(b, /_sword$/) && this._inShelter()) {
          b.pathfinder.setGoal(null);
          return { ok: true, text: "Te pusiste a cubierto sin perseguir al monstruo." };
        }
        if (k && k % 4 === 0) {
          // Un GoalInvert sin camino no empuja al atacante. Defender sólo al quedar arrinconada.
          if (last.distanceTo(b.entity.position) < 0.35 && !usableWeapon(b, /_sword$/)
            && nearby.some(e => e.position.distanceTo(b.entity.position) <= 3.2)) {
            await this._guardShelter(nearestHostile(b, 3.3));
            if (this.bot !== b || this.current !== job || job?.cancelled || b.health <= 0) return null;
            tracked = [];
          }
          last = b.entity.position.clone();
        }
        if (nearby.length !== tracked.length || nearby.some(e => !tracked.includes(e))) {
          tracked = nearby;
          const goals = tracked.map(e => new GoalInvert(new GoalFollow(e, e.name === "creeper" ? 12 : 20)));
          b.pathfinder.setGoal(goals.length > 1 ? new GoalCompositeAll(goals) : goals[0], true);
        }
        await new Promise(r => setTimeout(r, 250));
      }
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      b.pathfinder.setGoal(null);
      const why = b.health <= LOW_HP ? "porque tenías poca vida" : !usableWeapon(b, /_sword$/) ? "porque no tenías espada" : "porque ya te mató varias veces";
      return { ok: true, text: `Te escapaste de un ${mob.name} en Minecraft ${why}.` };
    } finally {
      if (walkingOnly) { mv.canDig = canDig; mv.exclusionAreasPlace = places; }
      if (mv?.exclusionAreasStep === guarded) mv.exclusionAreasStep = original;
    }
  }

  // Mesa → palitos → la herramienta que le falta (madera primero; piedra si tiene adoquines)
  async _herramientas() {
    const b = this.bot, job = this.current;
    const needed = () => nextTool(toolNames(b), countIn(b, /^cobblestone$/), countIn(b, /^iron_ingot$/), countIn(b, /^diamond$/));
    let tool = needed();
    // Leer el cofre real antes de rehacer el kit: la memoria puede ser anterior a la reserva.
    if (tool && !strandedNoPick(b, tool) && chestAccessible(b) && (storedTool(b, tool) || /^(wooden|stone)_(pickaxe|axe|shovel|sword)$/.test(tool))) {
      const withdrawn = await this._retirar();
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (withdrawn?.ok && toolNames(b).some(n => gearKind(n) === gearKind(tool)
        && Math.floor(gearRank({ name: n }) / 100000) >= Math.floor(gearRank({ name: tool }) / 100000))) return withdrawn;
      tool = needed();
    }
    if (storedTool(b, tool) && !strandedNoPick(b, tool)) return { ok: false, text: "Ya hay una herramienta igual o mejor en el cofre de casa; podés retirarla." };
    if (!tool) return { ok: false, text: "Quisiste fabricar herramientas en Minecraft pero ya tenés todas las que podés hacer." };
    await this._planks(9);
    const table = await this._table();
    if (!table) return { ok: false, text: "Quisiste fabricar herramientas en Minecraft pero no pudiste poner la mesa de crafteo." };
    if (countIn(b, /^stick$/) < 2) await this._craft("stick", null);
    const ok = await this._craft(tool, table);
    if (ok && tool === "shield") await this._equipArmor();
    // se lleva la mesa (como cualquiera): si no, en cada lugar nuevo gasta 4 tablas en otra
    const placed = b.findBlock({ matching: b.registry.blocksByName.crafting_table.id, maxDistance: 5 });
    const h = this.memory.house, V = b.entity.position.constructor;
    if (placed && !(h && placed.position.distanceTo(new V(h.x, h.y, h.z)) < 8)) { // la de su casa queda donde está
      try { await b.dig(placed); await this._pickup(); } catch {}
    }
    return ok ? { ok: true, text: `Fabricaste ${ES[tool]} en Minecraft.` } : { ok: false, text: `Intentaste fabricar ${ES[tool]} en Minecraft pero te faltaron materiales.` };
  }

  // Carga hasta tres hornos y sigue jugando; la cocción se recoge en otra acción.
  async _fundir() {
    const b = this.bot, job = this.current, alive = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped;
    if (furnaceLoadCooling(b)) return { ok: false, text: null };
    let blocks = furnaceBlocks(b);
    const h = this.memory.house;
    if (!blocks.length && h?.furniture?.includes("furnace")) {
      const V = b.entity.position.constructor;
      await this._goto(new V(h.x + 2, h.y, h.z + 2), 90000);
      if (!alive()) return null;
      blocks = furnaceBlocks(b);
    }
    const slots = [];
    for (const block of blocks) {
      let f;
      try {
        if (!(await this._approachFurnace(block.position)) || !alive()) continue;
        f = await b.openFurnace(b.blockAt(block.position));
        if (!alive()) return null;
        // Sacar salidas viejas deja el slot libre para otra receta.
        if (f.outputItem()) await f.takeOutput();
        const input = f.inputItem();
        slots.push({ block, input: input && { name: input.name, count: input.count }, output: f.outputItem() });
        const key = furnaceKey(block.position);
        if (!input) {
          this.memory.furnaces = pendingFurnaces(this.memory.furnaces).filter(e => furnaceKey(e.pos) !== key);
          this._save();
        } else if (SMELT[input.name] && !pendingFurnaces(this.memory.furnaces).some(e => furnaceKey(e.pos) === key)) {
          this.memory.furnaces = registerFurnace(this.memory.furnaces, { pos: block.position, input: input.name, out: SMELT[input.name], n: input.count, at: Date.now() });
          this._save();
        }
      } catch (e) { this.log.warn("⚠️ Minecraft: horno:", e.message); }
      finally { try { await f?.close(); } catch {} }
      if (!alive()) return null;
    }
    let loaded = 0;
    // Una tanda por receta permite cocinar comida y fundir metal en paralelo.
    const inputs = smeltables(b).map(i => i.name).slice(0, MAX_FURNACES);
    for (const [index, name] of inputs.entries()) {
      if (!alive()) break;
      let chosen = selectFurnace(slots, name);
      if (!chosen && blocks.length < MAX_FURNACES) {
        if (!invNames(b).includes("furnace")) {
          if (countIn(b, /^cobblestone$/) < 8) continue;
          const table = await this._table();
          if (!alive()) break;
          if (!table || !(await this._craft("furnace", table))) continue;
        }
        if (!alive()) break;
        // reuse=false: no devolver el horno que ya está ocupado.
        const block = await this._placeNear("furnace", false, blocks[0]?.position);
        if (block) { blocks.push(block); chosen = { block, input: null, output: null }; slots.push(chosen); }
      }
      if (!chosen || !alive()) continue;
      let f, fuel;
      try {
        if (!(await this._approachFurnace(chosen.block.position)) || !alive()) continue;
        f = await b.openFurnace(b.blockAt(chosen.block.position));
        if (!alive()) break;
        if (f.outputItem()) await f.takeOutput();
        const existing = f.inputItem();
        if (!selectFurnace([{ input: existing, output: f.outputItem() }], name)) continue;
        const input = smeltables(b).find(i => i.name === name);
        fuel = fuelOf(b, undefined, name);
        if (!input || !fuel) continue;
        const inFuel = f.fuelItem(), oldN = existing?.count || 0;
        // Usar el combustible que ya hay sin mezclar stacks de distinto tipo.
        if (inFuel && inFuel.name !== fuel.name) fuel = undefined;
        const reserve = (FUEL[inFuel?.name] || 0) * (inFuel?.count || 0);
        // Dejar al menos una unidad de cocción para las otras recetas de esta tanda.
        const keep = fuel ? (inputs.length - index - 1) * Math.ceil(1 / FUEL[fuel.name]) : 0;
        const available = reserve + (fuel ? FUEL[fuel.name] * Math.min(Math.max(0, fuel.count - keep), 64 - (inFuel?.count || 0)) : 0);
        let n = Math.min(input.count, SMELT[name] === "charcoal" ? 4 : 64 - oldN, 64 - oldN, Math.max(0, Math.floor(available) - oldN));
        // Si quema troncos del mismo stack, descontarlos antes de transferir el input.
        while (n > 0 && fuel?.name === name && n + Math.ceil(Math.max(0, oldN + n - reserve) / FUEL[fuel.name]) > input.count) n--;
        if (n < 1) continue;
        const fuelN = Math.ceil(Math.max(0, oldN + n - reserve) / (FUEL[fuel?.name] || 1));
        if (fuelN) await f.putFuel(fuel.type, null, fuelN);
        if (!alive()) break;
        await f.putInput(input.type, null, n);
        // Guardar inmediatamente, incluso si después se cancela la acción o muere.
        this.memory.furnaces = registerFurnace(this.memory.furnaces, { pos: chosen.block.position, input: name, out: SMELT[name], n: oldN + n, at: Date.now() });
        this._save();
        chosen.input = { name, count: oldN + n }; loaded += n;
      } catch (e) { this.log.warn("⚠️ Minecraft: horno:", e.message); }
      finally { try { await f?.close(); } catch {} }
      if (fuel && WOOD_FUEL.test(fuel.name) && countIn(b, /_planks$/) + 4 * countIn(b, LOG_RE) < 8)
        this.learn("combustible", "porque quemaste tu madera en el horno y te quedaste casi sin");
    }
    if (!alive()) return null;
    if (!loaded) this._furnaceLoadFailed();
    else { delete this.memory.furnaceLoadFailure; this._save(); }
    return { ok: loaded > 0, text: loaded > 0
      ? `Dejaste ${loaded} ítems cocinándose en los hornos de Minecraft y seguiste jugando; después volvés a recogerlos.`
      : "No pudiste cargar los hornos en Minecraft: faltaba espacio, material o combustible." };
  }

  async _recoger_horno() {
    const b = this.bot, job = this.current, V = b.entity.position.constructor;
    if (furnaceCooling(b)) return { ok: false, text: null };
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped;
    let got = 0;
    const urgent = urgentFurnaces(b);
    for (const entry of urgent.length ? urgent : readyFurnaces(this.memory.furnaces, b.entity.position)) {
      if (!alive()) break;
      const p = new V(entry.pos.x, entry.pos.y, entry.pos.z), key = furnaceKey(p);
      let f;
      // Posponer fallos de camino/ventana evita reintentar en cada decisión.
      let next = entry.probe ? null : { ...entry, at: Date.now() };
      let meal = false, inspected = false;
      try {
        const reached = await this._approachFurnace(p);
        if (!alive()) break;
        if (!reached) { this._furnaceAccessFailed(); if (furnaceCooling(b)) break; continue; }
        const block = b.blockAt(p);
        if (!block) continue; // chunk sin cargar: conservar la entrada
        if (block.name !== "furnace") { next = null; continue; }
        f = await b.openFurnace(block);
        if (!alive()) break;
        delete this.memory.furnaceAccessFailures; delete this.memory.furnaceRetryAfter;
        const output = f.outputItem();
        if (output) {
          const count = output.count;
          await f.takeOutput(); got += count;
          meal = kitFood(output.name);
        }
        const input = f.inputItem();
        next = input && SMELT[input.name] ? { pos: entry.pos, input: input.name, out: SMELT[input.name], n: input.count, at: Date.now() } : null;
        inspected = true;
        // Un chunk descargado no avanza la cocción. Reponer combustible sin esperar.
        const fuel = fuelOf(b), stored = f.fuelItem();
        if (next && fuel && (!stored || stored.name === fuel.name) && alive()) {
          const needed = Math.max(0, next.n - (stored?.count || 0) * FUEL[fuel.name]);
          const n = Math.min(fuel.count, 64 - (stored?.count || 0), Math.ceil(needed / FUEL[fuel.name]));
          if (n > 0) await f.putFuel(fuel.type, null, n);
          if (n > 0 && WOOD_FUEL.test(fuel.name) && countIn(b, /_planks$/) + 4 * countIn(b, LOG_RE) < 8)
            this.learn("combustible", "porque quemaste tu madera en el horno y te quedaste casi sin");
        }
      } catch (e) { this.log.warn("⚠️ Minecraft: recoger horno:", e.message); }
      finally {
        try { await f?.close(); } catch {}
        this.memory.furnaces = pendingFurnaces(this.memory.furnaces).filter(e => furnaceKey(e.pos) !== key);
        if (next) this.memory.furnaces = registerFurnace(this.memory.furnaces, next);
        if (urgent.length && inspected) (b.nyraOvenCheck ||= {})[key] = Date.now();
        this._save();
      }
      if (meal && b.food <= 6 && alive()) { await this._eat(); break; }
    }
    return { ok: got > 0, text: got ? `Recogiste ${got} ítems cocinados de los hornos en Minecraft.` : null };
  }

  async _approachFurnace(pos) {
    const b = this.bot, job = this.current;
    if (b.entity.position.distanceTo(pos) <= 3) return true;
    const minY = surfaceTravelFloor(b, pos);
    const fromHouse = insideHouse(this.memory.house, b.entity.position), toHouse = insideHouse(this.memory.house, pos);
    if (fromHouse !== toHouse && !(await (toHouse ? this._entrarACasa(minY) : this._salirDeCasa(minY)))) return false;
    if (this.current !== job || this.bot !== b || job?.cancelled) return false;
    // Un horno cercano ya está en el radio local: los rodeos de superficie repetían el mismo circuito.
    if (b.entity.position.distanceTo(pos) > 48 && !(await this._travel(pos, minY))) return false;
    if (this.current !== job || this.bot !== b || job?.cancelled) return false;
    const { GoalNear } = this._libs.pf.goals;
    this._journal(`  horno: acceso directo a ${pos}`);
    return await this._travelPath(new GoalNear(pos.x, pos.y, pos.z, 2), 20000, minY)
      && b.entity.position.distanceTo(pos) <= 3;
  }

  _furnaceAccessFailed() {
    if ((this.memory.furnaceAccessFailures = (this.memory.furnaceAccessFailures || 0) + 1) >= 2) {
      this.memory.furnaceRetryAfter = Date.now() + 5 * 60000;
      this.memory.furnaceAccessFailures = 0;
      this._journal("  horno: dos intentos sin acceso; pospone la recogida por 5 minutos");
    }
    this._save();
  }

  _furnaceLoadFailed() {
    this.memory.furnaceLoadFailure = { at: Date.now(), inventory: furnaceInventory(this.bot) };
    this._journal("  horno: carga fallida; espera cambios de inventario o 5 minutos antes de reintentar");
    this._save();
  }

  // Se para afuera de la casa, frente a la puerta, la mira y "saca la foto" (la visión la comenta en el server)
  async _mirar() {
    const b = this.bot, h = this.memory.house, V = b.entity.position.constructor;
    if (!h) return { ok: false, text: "Quisiste mirar tu casa en Minecraft pero todavía no tenés." };
    const O = new V(h.x, h.y, h.z);
    const { GoalNear } = this._libs.pf.goals;
    // la puerta está al oeste (x=0, z=2): unos 6 bloques afuera para que entre toda la casa en la vista
    if (!(await this._travel(O.offset(-6, 0, 2)))) return { ok: false, text: "Quisiste ir a mirar tu casa en Minecraft pero no pudiste llegar." };
    let t;
    await Promise.race([b.pathfinder.goto(new GoalNear(h.x - 6, h.y, h.z + 2, 1)).catch(() => {}), new Promise(r => { t = setTimeout(r, 20000); })]);
    clearTimeout(t);
    b.pathfinder.setGoal(null);
    await b.lookAt(O.offset(2.5, 1.5, 2.5), true);
    await new Promise(r => setTimeout(r, 1500)); // que la cámara de espectador termine de acomodarse
    const furn = FURNITURE.filter(f => h.furniture?.includes(f.item)).map(f => f.es);
    const about = `casa de ${MATERIAL_ES[h.material]}, ${h.blocks || 0} de ${HOUSE_BLOCKS} bloques${furn.length ? `, con ${furn.join(", ")}` : ""}${h.done ? ", terminada" : ""}`;
    const ok = await this.onLook?.(about).catch(() => false);
    if (ok) { // solo cuenta como mirada si la vio de verdad
      h.lookedBlocks = h.blocks || 0;
      if (h.done) h.lookedDone = true;
      this._save();
    }
    // el comentario lo hace la visión; acá no hay texto para no repetirlo
    return { ok: !!ok, text: ok ? null : "Fuiste a mirar tu casa en Minecraft." };
  }

  // Armadura de hierro: fabrica las piezas que le alcanzan y se las pone
  async _armadura() {
    const b = this.bot;
    const table = await this._table();
    if (!table) return { ok: false, text: "Quisiste hacerte armadura en Minecraft pero no pudiste poner la mesa de crafteo." };
    const made = [];
    for (let p; (p = nextArmor(b, countIn(b, /^iron_ingot$/))); ) {
      if (!(await this._craft(p.item, table))) break;
      made.push(p.es);
    }
    await this._equipArmor();
    return made.length ? { ok: true, text: `Te fabricaste ${made.join(", ")} en Minecraft y te la pusiste.` }
      : { ok: false, text: "Quisiste hacerte armadura en Minecraft pero no te alcanzó el hierro." };
  }

  // Se pone la armadura que tenga en el inventario
  async _equipArmor() {
    const b = this.bot, job = this.current;
    for (const p of ARMOR) {
      if (this.bot !== b || this.current !== job || job?.name === "respirar") return;
      const it = b.inventory.items().find(i => i.name === p.item);
      const current = b.inventory.slots[ARMOR_SLOT[p.slot]];
      if (it && (!current || gearRank(it) > gearRank(current))) await b.equip(it, p.slot).catch(() => {});
    }
    const shield = b.inventory.items().find(i => i.name === "shield");
    if (shield && b.inventory.slots[45]?.name !== "shield") await b.equip(shield, "off-hand").catch(() => {}); // el escudo va en la mano izquierda
  }

  // Tablas a partir de troncos hasta tener al menos n (cada tronco da 4)
  async _planks(n, maxLogs = 4) {
    const b = this.bot;
    for (let i = 0; i < maxLogs && countIn(b, /_planks$/) < n; i++) {
      const log = b.inventory.items().find(it => LOG_RE.test(it.name) && b.registry.itemsByName[it.name.replace(/_log$/, "_planks")]);
      if (!log || !(await this._craft(log.name.replace(/_log$/, "_planks"), null))) return;
    }
  }

  async _craft(name, table) {
    const b = this.bot, item = b.registry.itemsByName[name];
    const recipe = item && b.recipesFor(item.id, null, 1, table)[0];
    if (!recipe) { this._journal(`  craft ${name}: sin receta posible (mesa ${table ? "sí" : "no"}; inv ${b.inventory.items().map(i => `${i.count} ${i.name}`).join(", ")})`); return false; }
    // shortcut: bot.craft en Paper 1.21.4 fabrica en el server pero deja el inventario del bot desincronizado
    // (los ítems "desaparecen"). La receta se valida igual (materiales + mesa) y el server descuenta y entrega por
    // comando (NYRA es op). Volver a bot.craft si una versión nueva de mineflayer lo arregla.
    const me = b.username, name_ = id => b.registry.items[id].name;
    for (const d of recipe.delta) {
      if (d.count < 0) b.chat(`/clear ${me} ${name_(d.id)} ${-d.count}`);
    }
    for (const d of recipe.delta) {
      if (d.count > 0) b.chat(`/give ${me} ${name_(d.id)} ${d.count}`);
    }
    await new Promise(r => setTimeout(r, 700)); // que llegue el inventario nuevo
    return invNames(b).includes(name);
  }

  async _antorchas() {
    const job = this.current;
    const n = await this._stockTorches(() => this.current === job);
    return { ok: n > 0, text: n > 0 ? `Fabricaste ${n} antorchas para iluminar la mina en Minecraft.` : "No pudiste fabricar antorchas: faltó carbón o palos." };
  }

  async _stockTorches(canContinue = () => true) {
    const b = this.bot, stock = () => countIn(b, /^torch$/);
    const before = stock();
    if (stock() < 16 && canContinue() && countIn(b, /^(coal|charcoal)$/) > 0 && countIn(b, /^stick$/) < Math.ceil((16 - stock()) / 4) && woodOf(b) >= 2) {
      await this._planks(2);
      if (canContinue() && countIn(b, /_planks$/) >= 2) await this._craft("stick", null);
    }
    for (let i = 0; i < 4 && canContinue() && torchCraftsNeeded(stock(), countIn(b, /^(coal|charcoal)$/), countIn(b, /^stick$/)) > 0; i++) {
      const n = stock();
      if (!(await this._craft("torch", null)) || stock() <= n) break;
    }
    return stock() - before;
  }

  // Primero el suelo; si no sostiene una antorcha, probar una pared a los pies o a la cabeza.
  async _placeTorch(canContinue = () => true) {
    const b = this.bot, job = this.current, p = b.entity.position.floored(), V = p.constructor;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && canContinue();
    const torch = b.inventory.items().find(i => i.name === "torch" && i.count > 0);
    if (!torch) return false;
    for (const q of [p, p.offset(0, 1, 0)]) {
      if (!alive()) return false;
      if (!/^(air|cave_air)$/.test(b.blockAt(q)?.name || "")) continue;
      for (const [x, y, z] of [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]) {
        const ref = b.blockAt(q.offset(x, y, z));
        if (ref?.boundingBox !== "block") continue;
        try {
          await b.equip(torch, "hand");
          if (!alive()) return false;
          await b.placeBlock(ref, new V(-x, -y, -z)); return alive();
        } catch {}
      }
    }
    return false;
  }

  // Una mesa de crafteo cerca: la que ya hay, o fabrica y pone una al lado
  async _table() {
    const b = this.bot;
    if (!b.findBlock({ matching: b.registry.blocksByName.crafting_table.id, maxDistance: 5 })
      && !invNames(b).includes("crafting_table") && !(await this._craft("crafting_table", null))) return null;
    return this._placeNear("crafting_table");
  }

  // El bloque `name` a mano (≤5): el que ya hay, o pone el del inventario en un lugar libre al lado
  async _placeNear(name, reuse = true, origin = this.bot.entity.position) {
    const b = this.bot, job = this.current, id = b.registry.blocksByName[name].id;
    const near = reuse && b.findBlock({ matching: id, maxDistance: 5 });
    if (near) return !/_bed$/.test(name) || completeBed(b, near) ? near : null;
    if (!invNames(b).includes(name)) return null;
    if (origin && origin.distanceTo(b.entity.position) > 4) await this._goto(origin, 20000); // poner al lado de un horno lejano: el server ignoraba la colocación fuera de alcance
    if (this.bot !== b || this.current !== job || job?.cancelled) return null;
    if (origin && origin.distanceTo(b.entity.position) > 4) origin = b.entity.position; // no llegó: lo pone al lado suyo
    const V = b.entity.position.constructor, up = new V(0, 1, 0), p = (origin || b.entity.position).floored();
    // cualquier piso firme con aire arriba, hasta 2 bloques alrededor y un escalón arriba o abajo
    const spots = [];
    for (let dx = -2; dx <= 2; dx++) for (let dz = -2; dz <= 2; dz++) for (const dy of [0, -1, 1]) if (dx || dz) spots.push([dx, dy, dz]);
    spots.sort((a, c) => Math.abs(a[0]) + Math.abs(a[2]) + Math.abs(a[1]) - (Math.abs(c[0]) + Math.abs(c[2]) + Math.abs(c[1])));
    for (const [dx, dy, dz] of spots) {
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      const ground = b.blockAt(p.offset(dx, dy - 1, dz)), above = b.blockAt(p.offset(dx, dy, dz));
      // pasto, flores, nieve fina y agua se reemplazan al poner el bloque (en la montaña casi todo tiene algo encima; nadando no encontraba lugar para la mesa)
      if (ground?.boundingBox !== "block" || wetBlock(ground) || wetBlock(above)
        || /crafting_table|furnace|chest|_bed|_door/.test(ground.name)
        || !(above?.name === "air" || above?.name === "cave_air" || /^(short_grass|tall_grass|fern|large_fern|snow|dead_bush|.*_flower|dandelion|poppy)$/.test(above?.name || ""))) continue;
      if (/_bed$/.test(name)) {
        const bed = await this._placeBed(above.position, name);
        if (this.bot !== b || this.current !== job || job?.cancelled) return null;
        if (bed) return bed;
        if (/_bed$/.test(b.blockAt(above.position)?.name || "")) return null; // no duplicar una colocación incompleta
        continue;
      }
      try {
        await b.equip(b.inventory.items().find(i => i.name === name), "hand");
        await b.placeBlock(ground, up);
        if (await this._waitBlock(above.position, blk => blk?.name === name)) return b.blockAt(above.position);
      } catch (e) { this.log.warn(`⚠️ Minecraft: no pude poner ${name}:`, e.message); this._journal(`  no pudo poner ${name} en ${ground.position}: ${e.message}`); }
    }
    // encerrada (hueco 1x1, sin pico): abre un lugar al lado rompiendo ese bloque aunque sea a mano, y lo pone ahí
    if (!/_bed$/.test(name) && !this._placeDigTried && b.entity.position.distanceTo(p.offset(0.5, 0, 0.5)) < 1.5) for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const q = p.offset(dx, 0, dz), blk = b.blockAt(q), ground = b.blockAt(q.offset(0, -1, 0));
      if (blk?.boundingBox !== "block" || blk.diggable === false || ground?.boundingBox !== "block" || wetBlock(ground)
        || houseProtected(this.memory.house, q) || /_(bed|door)$|chest|furnace|crafting_table|bedrock/.test(blk.name)
        || fluidNear((r) => b.blockAt(r), q)) continue;
      try {
        const tool = b.pathfinder.bestHarvestTool?.(blk); if (tool) await b.equip(tool, "hand");
        await b.dig(blk);
        this._journal(`  abrió lugar para ${name} rompiendo ${blk.name} en ${q}`);
        this._placeDigTried = true;
        try { return await this._placeNear(name, reuse, origin); } finally { this._placeDigTried = false; }
      } catch (e) { this._journal(`  no pudo abrir lugar en ${q}: ${e.message}`); }
    }
    this._journal(`  no encontró lugar para poner ${name} cerca de ${p}`);
    return null;
  }

  // La cabecera crece según el yaw, no según la cara clicada: reservar las dos celdas y conservar la mirada.
  async _placeBed(pos, name, directions = BED_DIRS, inHouse = false) {
    const b = this.bot, job = this.current, at = p => b.blockAt(p), V = pos.constructor;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && !travelNeedsAir(b);
    const mine = this.memory.mine, pit = this.memory.shelterPit?.entrance;
    const route = [mine?.top, mine?.bottom, ...(mine?.trail || []), ...(this._trail || [])].filter(Boolean);
    const clear = p => {
      const floor = at(p.offset(0, -1, 0)), feet = b.entity.position;
      return /^(air|cave_air|void_air)$/.test(at(p)?.name || "")
        && /^(air|cave_air|void_air)$/.test(at(p.offset(0, 1, 0))?.name || "")
        && floor?.boundingBox === "block" && !wetBlock(floor)
        && !/crafting_table|furnace|chest|_bed|_door|magma|cactus|campfire/.test(floor.name)
        && (inHouse || !houseProtected(this.memory.house, p))
        && !(feet.x + 0.3 > p.x && feet.x - 0.3 < p.x + 1 && feet.z + 0.3 > p.z && feet.z - 0.3 < p.z + 1
          && feet.y < p.y + 0.5625 && feet.y + 1.8 > p.y)
        && !route.some(q => { const [x, y, z] = Array.isArray(q) ? q : [q.x, q.y, q.z]; return p.x === Math.floor(x) && p.z === Math.floor(z) && Math.abs(p.y - y) <= 1; })
        && !(Array.isArray(pit) && p.x === pit[0] && p.z === pit[2] && p.y <= pit[1] && p.y >= pit[1] - 4);
    };
    for (const [dx, dz] of directions) {
      const head = pos.offset(dx, 0, dz), safe = () => alive() && clear(pos) && clear(head)
        && pos.offset(0.5, 0.5, 0.5).distanceTo(b.entity.position.offset(0, 1.62, 0)) <= 4.5;
      if (!safe()) continue;
      const item = b.inventory.items().find(i => i.name === name && i.count > 0);
      if (!item || !b._placeBlockWithOptions) return null;
      b.pathfinder.setGoal(null); b.clearControlStates();
      try {
        await b.equip(item, "hand");
        if (!safe()) return null;
        await b.lookAt(b.entity.position.offset(dx * 4, -2, dz * 4), true);
        if (!safe()) return null;
        await b.waitForTicks(1);
        if (!safe()) return null;
        await b._placeBlockWithOptions(at(pos.offset(0, -1, 0)), new V(0, 1, 0), { forceLook: "ignore", swingArm: "right" });
      } catch (e) { this._journal(`  cama: no pudo poner ${name} en ${pos}: ${e.message}`); }
      if (!alive()) return null;
      const confirmed = () => at(pos)?.name === name && at(pos)?.getProperties?.().part === "foot"
        && bedMate(at(pos))?.equals(head) && completeBed(b, at(pos));
      if (await this._waitBlock(pos, confirmed)) return alive() ? at(pos) : null;
      this._journal(`  cama: no confirmó pie y cabecera en ${pos} y ${head}`);
      if (/_bed$/.test(at(pos)?.name || "")) return null;
    }
    return null;
  }

  // Minerales visibles primero y una tanda útil de piedra; toda la acción comparte presupuesto.
  async _minar() {
    const b = this.bot, job = this.current, end = Date.now() + 8 * 60000;
    if (insideHouse(this.memory.house, b.entity.position)) {
      const left = await this._salirDeCasa();
      if (this.bot !== b || this.current !== job || job?.cancelled) return null;
      if (!left || insideHouse(this.memory.house, b.entity.position)) return { ok: false, text: "No pudiste salir de casa por la puerta para minar; conservaste el piso." };
    }
    const alive = () => this.current === job && ["minar", "casa"].includes(job?.name);
    const canContinue = () => alive() && Date.now() < end - 10000 && b.health > 8 && b.food > 6 && !!pickFor(b);
    const blockAt = p => b.blockAt(p);
    const near = names => b.findBlocks({ matching: blockIds(b, names), maxDistance: 24, count: 160 }).filter(p => exposed(blockAt, p));
    const coalPrep = wantsMiningLight(b, this.memory) && needsCarbon(b);
    const oresNear = () => coalPrep ? safeCoal(b) : visibleMiningOres(b);
    const before = new Map();
    for (const i of b.inventory.items()) before.set(i.name, (before.get(i.name) || 0) + i.count);
    const cob0 = countIn(b, /^cobblestone$|^cobbled_deepslate$/), dug = () => countIn(b, /^cobblestone$|^cobbled_deepslate$/) - cob0;
    const stoneGoal = !coalPrep && (cob0 < 24 || job?.name === "casa") ? 24 : 0;
    const stats = { blocks: 0, ores: {}, opened: [] }, options = { canContinue, stats,
      allowed: coalPrep ? block => coalLit(b, block.position) : null };
    let n = 0, n2 = 0;
    const gatherOres = async () => {
      const opened = stats.opened.splice(0);
      n += await this._harvest(oresNear(), Math.max(0, 36 - n), target => pickFor(b, target), ["minar", "casa"], () => {},
        { ...options, opened, refresh: oresNear });
    };
    await gatherOres();
    if (canContinue() && dug() < stoneGoal) n2 += await this._harvest(near(STONE), stoneGoal - dug(), target => pickFor(b, target), ["minar", "casa"], (tool, target) => {
      if (tool && tool.name !== "wooden_pickaxe" && !invNames(b).includes(tool.name))
        this.learn("ahorrar_pico", `porque se te rompió ${ES[tool.name] || tool.name.replace(/_/g, " ")} picando ${target.name}`);
    }, { ...options, refresh: () => near(STONE) });
    // Ladera inalcanzable o nada al aire: la propia escalera aporta piedra.
    const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    for (let i = 0, d = Math.floor(Math.random() * 4), blocked = 0; i < 40 && canContinue() && dug() < stoneGoal && blocked < 4; i++) {
      if (await this._step(dirs[d][0], -1, dirs[d][1], options)) blocked = 0;
      else { d = (d + 1) % 4; blocked++; }
      await this._pickup();
      await gatherOres();
    }
    // La piedra también puede destapar una veta al terminar la tanda.
    if (canContinue()) await gatherOres();
    const previousEmpty = this.memory.miningEmpty;
    this.memory.miningEmpty = { count: stats.blocks || n || n2 ? 0 : (previousEmpty?.count || 0) + 1,
      pos: { x: b.entity.position.x, y: b.entity.position.y, z: b.entity.position.z } };
    this._save();
    this._journal(`  minar: rompió ${stats.blocks} bloques (${n} minerales + ${n2} piedra directa), minerales ${JSON.stringify(stats.ores)}, piedra +${dug()}, ramales 0 (pos ${b.entity.position.floored()})`);
    const got = b.inventory.items().reduce((m, i) => m.set(i.name, (m.get(i.name) || 0) + i.count), new Map());
    const gained = [...got].map(([name, count]) => [name, count - (before.get(name) || 0)]).filter(([name, count]) => count > 0 && !/dirt|gravel/.test(name));
    return gained.length ? { ok: true, text: `Minaste en Minecraft y conseguiste ${gained.map(([name, count]) => `${count} ${name.replace(/_/g, " ")}`).join(", ")}.` }
      : { ok: false, text: "Intentaste minar en Minecraft pero no sacaste nada." };
  }

  // Un bloque por vez, con nueve segundos de camino. Cada veta crece tras romper
  // un bloque, por 26 vecinos del mismo mineral, hasta doce (sin picar caras ocultas).
  async _harvest(positions, want, toolFor, actions, after = () => {}, options = {}) {
    const b = this.bot, job = this.current, { GoalLookAtBlock } = this._libs.pf.goals, blockAt = p => b.blockAt(p);
    const canContinue = () => actions.includes(this.current?.name) && (!options.canContinue || options.canContinue());
    const queue = [], queued = new Set(), groups = new Map(), known = new Map();
    const key = p => [p.x, p.y, p.z].join(",");
    const add = (p, group) => {
      if (houseProtected(this.memory.house, p)) return;
      const k = key(p);
      if (group && !groups.has(k)) groups.set(k, group);
      if (!queued.has(k)) { queued.add(k); known.set(k, { pos: p, name: blockAt(p)?.name }); queue.push(p); }
    };
    // Varias caras visibles pueden pertenecer a la misma veta. Unir solo posiciones
    // ya descubiertas evita dar doce bloques extra por cada semilla de la búsqueda.
    const groupFor = (p, name) => {
      const todo = [p], component = new Set(), merged = new Set();
      while (todo.length) {
        const q = todo.pop(), k = key(q);
        if (component.has(k)) continue;
        component.add(k);
        if (groups.has(k)) merged.add(groups.get(k));
        for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
          if (!x && !y && !z) continue;
          const next = known.get(key(q.offset(x, y, z)));
          if (next?.name === name && !component.has(key(next.pos))) todo.push(next.pos);
        }
      }
      const group = { count: [...merged].reduce((n, g) => n + g.count, 0) };
      // Un grupo puede incluir una cara descubierta antes de la última expansión.
      for (const [k, previous] of groups) if (merged.has(previous)) groups.set(k, group);
      for (const k of component) groups.set(k, group);
      return group;
    };
    positions.forEach(p => add(p));
    for (const { pos, name } of options.opened || []) {
      const group = { count: 1 };
      known.set(key(pos), { pos, name }); groups.set(key(pos), group);
      veinNeighbours(blockAt, pos, name).forEach(p => add(p, group));
    }
    let done = 0, tries = 0;
    const why = { gone: 0, noPath: 0, noTool: 0, digFail: 0, unsafe: 0 };
    while (done < want && tries < want * 4 && canContinue()) {
      if (options.refresh) options.refresh().forEach(p => add(p));
      queue.sort((p, q) => p.distanceTo(b.entity.position) - q.distanceTo(b.entity.position));
      const index = queue.findIndex(p => {
        if (houseProtected(this.memory.house, p)) return false;
        const target = blockAt(p);
        if (options.allowed && (!target || !options.allowed(target))) return false;
        return !ORES.includes(target?.name) || seenOres(blockAt, [p], b.entity.position).length && groupFor(p, target.name).count < 12;
      });
      if (index < 0) break; // diagonales aún tapadas esperan a que otra cara se abra
      const pos = queue.splice(index, 1)[0], target = blockAt(pos);
      tries++;
      if (!target || target.boundingBox !== "block") { why.gone++; continue; }
      if (fluidNear(blockAt, pos)) { why.unsafe++; continue; }
      const safeTarget = () => pos.y >= Math.floor(b.entity.position.y) - 3
        && safeMineSupport(blockAt, pos.y < b.entity.position.y ? pos.offset(0, 1, 0) : pos, [pos])
        && safeMineFloorDig(b, pos);
      if (!safeTarget()) { why.unsafe++; continue; }
      let tool = toolFor(target);
      if (tool === undefined) { why.noTool++; continue; }
      let t;
      const close = pos.offset(0.5, 0.5, 0.5).distanceTo(b.entity.position.offset(0, 1.6, 0)) <= 4.3;
      const reached = close || await Promise.race([
        b.pathfinder.goto(new GoalLookAtBlock(pos, b.world)).then(() => true, () => false),
        new Promise(r => { t = setTimeout(() => r(false), 9000); }),
      ]);
      clearTimeout(t);
      b.pathfinder.setGoal(null);
      if (!reached) { why.noPath++; continue; }
      if (!canContinue()) break;
      if (!safeTarget()) { why.unsafe++; continue; }
      const current = blockAt(pos);
      if (houseProtected(this.memory.house, pos) || current?.name !== target.name || fluidNear(blockAt, pos)) { why.gone++; continue; }
      if (options.allowed && !options.allowed(current)) { why.unsafe++; continue; }
      if (ORES.includes(current.name) && !seenOres(blockAt, [pos], b.entity.position).length) { why.unsafe++; continue; }
      tool = toolFor(current); // el camino pudo gastar/romper el pico
      if (tool === undefined) { why.noTool++; continue; }
      try {
        if (tool) await b.equip(tool, "hand"); else await b.unequip("hand").catch(() => {});
        if (!canContinue() || !safeTarget()) { why.unsafe++; continue; }
        await b.dig(current);
      } catch { why.digFail++; continue; }
      await new Promise(r => setTimeout(r, 250));
      this._notePickBreak(tool, b, job);
      if (blockAt(pos)?.name === target.name) { why.desync = (why.desync || 0) + 1; continue; }
      done++;
      if (options.stats) options.stats.blocks++;
      if (ORES.includes(target.name)) {
        const group = groups.get(key(pos)) || { count: 0 };
        group.count++;
        if (options.stats) options.stats.ores[target.name] = (options.stats.ores[target.name] || 0) + 1;
        veinNeighbours(blockAt, pos, target.name).forEach(p => add(p, group));
      }
      after(tool, target);
      if (canContinue()) {
        await this._pickup();
        if (canContinue() && options.afterPickup) await options.afterPickup(target);
      }
    }
    if (done < want && positions.length) this._journal(`  juntar: ${positions.length} a la vista, rompió ${done}; salteados ${JSON.stringify(why)}`);
    return done;
  }

  // Baja en escalera a la capa buena (hierro ~16, diamante ~-54 si ya tiene pico de hierro), hace túneles juntando
  // minerales que ve y vuelve a subir por donde bajó. El pathfinder cava (y esquiva lava).
  async _profundo() {
    const b = this.bot, { GoalNear } = this._libs.pf.goals, V = b.entity.position.constructor;
    if (Date.now() < (this.memory.mine?.retryAfter || 0)) {
      this._journal("  profundo: termina antes de bajar; motivo: espera por escalera bloqueada");
      return { ok: false, text: "La bajada por tu mina quedó bloqueada; vas a esperar un minuto antes de reintentar por la misma escalera." };
    }
    const job = this.current, alive = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0;
    const readyPicks = () => b.inventory.items().filter(i => /^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name) && reservePick(i)).length;
    let preparedPicks = false;
    if (readyPicks() < 2 && chestAccessible(b) && (!Array.isArray(this.memory.chest?.items)
      || reserveWithdrawal(b.inventory.items(), this.memory.chest.items, wornItems(b)).some(e => /_pickaxe$/.test(e.item.name)))) {
      await this._retirar();
      preparedPicks = true;
      if (!alive()) return null;
    }
    // El de madera no es un repuesto de minería. Releer el inventario tras cada craft.
    if (readyPicks() < 2 && countIn(b, /^cobblestone$/) >= 3 && (countIn(b, /^stick$/) >= 2 || woodOf(b) >= 2)) {
      preparedPicks = true;
      const table = await this._table();
      if (!alive()) return null;
      if (table && countIn(b, /^stick$/) < 2) {
        await this._planks(2);
        if (!alive()) return null;
        if (countIn(b, /_planks$/) >= 2) await this._craft("stick", table);
      }
      if (!alive()) return null;
      for (let i = 0; table && i < 2 && readyPicks() < 2 && countIn(b, /^cobblestone$/) >= 3 && countIn(b, /^stick$/) >= 2; i++) {
        const had = readyPicks();
        await this._craft("stone_pickaxe", table);
        if (!alive()) return null;
        if (readyPicks() <= had) break;
      }
    }
    this._journal(`  profundo: equipo antes de bajar: ${readyPicks()} picos de reserva sanos; ${b.inventory.items()
      .filter(i => /_pickaxe$/.test(i.name) && i.count > 0)
      .map(i => `${i.name} ${i.maxDurability ? i.maxDurability - (i.durabilityUsed || 0) : "?"} usos`).join(", ")}`);
    if (preparedPicks && readyPicks() < 2) return { ok: false, text: "Antes de bajar necesitás dos picos sanos: falta retirar o fabricar el repuesto." };
    if (insideHouse(this.memory.house, b.entity.position)) {
      const left = await this._salirDeCasa();
      if (this.bot !== b || !alive() || job?.cancelled) return null;
      if (!left || insideHouse(this.memory.house, b.entity.position)) return { ok: false, text: "No pudiste salir de casa por la puerta para bajar a la mina; conservaste el piso." };
    }
    const diamondTime = hasItem(b, /^(iron|diamond|netherite)_pickaxe$/);
    const targetY = diamondTime ? -54 : 16;
    const toV = a => new V(a[0], a[1], a[2]);
    const A = p => [p.x, p.y, p.z], blockAt = p => b.blockAt(p);
    const dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    const t0 = Date.now(), left = () => 7 * 60000 - (Date.now() - t0);
    const pickLeft = () => b.inventory.items().filter(i => /^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name))
      .reduce((n, i) => n + Math.max(0, (i.maxDurability || 0) - (i.durabilityUsed || 0)), 0);
    const worn = () => !b.inventory.items().some(i => /^(stone|iron|diamond|netherite)_pickaxe$/.test(i.name) && soundPick(i));
    let wearWarned = false;
    const warnWear = () => {
      if (!wearWarned && alive() && worn()) {
        wearWarned = true;
        this._event("Tu pico de minería tiene menos del 15% de durabilidad o ya no sirve: volvés antes de que se rompa para buscar un repuesto.", true);
        this._journal(`  profundo: regreso por durabilidad del pico (${pickLeft()} usos restantes)`);
      }
    };
    const canContinue = () => alive() && !job?.mineRetreat && left() > 2 * 60000 && !worn() && b.food > 6 && b.health >= 12 && !mineDanger(b)
      && (countIn(b, /^torch$/) > 0 || countIn(b, /^(coal|charcoal)$/) > 0 && countIn(b, /^stick$/) > 0);
    let endedBy = "tanda de ramales completada";
    const stopReason = () => !alive() ? "acción cancelada o conexión perdida" : job?.mineRetreat ? "retirada por peligro"
      : b.health < 12 ? `vida ${b.health}` : b.food <= 6 ? `hambre ${b.food}` : worn() ? `pico sin durabilidad segura (${pickLeft()} usos)`
      : mineDanger(b) ? "peligro en la mina" : !miningLight(b) && !countIn(b, /^torch$/) ? "sin luz para continuar"
      : left() <= 3 * 60000 ? "presupuesto de tiempo: reserva para regresar" : endedBy;
    const stats = { blocks: 0, ores: {}, opened: [] }, options = { canContinue, stats };
    const before = new Map();
    for (const i of b.inventory.items()) before.set(i.name, (before.get(i.name) || 0) + i.count);
    let branches = 0, turns = 0, down = 0, d = Math.floor(Math.random() * 4), reused = false;
    let lightSteps = 0, torchesPlaced = 0;
    const lit = new Set();
    const light = async (force = false) => {
      if (!canContinue() || !force && lightSteps < 8) return;
      const p = b.entity.position.floored(), key = A(p).join(",");
      if (lit.has(key) || [0, 1].some(y => /^(torch|wall_torch)$/.test(blockAt(p.offset(0, y, 0))?.name || ""))) { lightSteps = 0; return; }
      await this._stockTorches(canContinue);
      if (canContinue() && await this._placeTorch()) { torchesPlaced++; lightSteps = 0; lit.add(key); }
    };
    const replenish = async () => {
      const had = countIn(b, /^torch$/);
      const made = await this._stockTorches(canContinue);
      if (!had && made > 0) await light(true); // primer carbón: iluminar ahora mismo
    };
    options.afterPickup = async target => { if (/coal_ore$/.test(target.name)) await replenish(); };
    const walkKnown = async (route, junctionEvery = 0) => {
      for (let i = 1; i < route.length; i++) {
        if (!canContinue()) {
          this._journal(`  profundo: recorrido interrumpido en ${b.entity.position}; vida ${b.health}, hambre ${b.food}, pico ${pickLeft()}, luz ${countIn(b, /^torch$/)}, tiempo ${Math.round(left() / 1000)}s, peligro ${mineDanger(b)}, acción vigente ${alive()}`);
          return false;
        }
        this._trail.push(route[i - 1]);
        const from = b.entity.position.floored(), next = route[i];
        if (Math.max(Math.abs(next.x - from.x), Math.abs(next.y - from.y), Math.abs(next.z - from.z)) > 1) {
          // Planos viejos guardaron el final de una veta como si fuera el peldaño siguiente.
          this._journal(`  profundo: ruta discontinua entre ${from} y ${next}; continúa la escalera desde el último paso alcanzado`);
          return true;
        }
        if (!(await this._retrace([route[i]], true))) return false;
        lightSteps++;
        await light(junctionEvery > 0 && i % junctionEvery === 0);
      }
      return true;
    };
    const oresNear = () => visibleMiningOres(b);
    const gatherOres = async () => {
      if (job) job.phase = "recoger vetas expuestas";
      const anchor = b.entity.position.floored(), opened = stats.opened.splice(0), walked = this._trackMineWalk();
      try {
        if (opened.length && canContinue()) { await this._pickup(); await replenish(); }
        await this._harvest(oresNear(), 36, target => pickFor(b, target), ["profundo"], () => {}, { ...options, opened, refresh: oresNear });
        // Recoger una veta puede moverla: cada paso del plano sale de su celda original.
        const back = alive() && (b.entity.position.floored().equals(anchor) || await this._goto(anchor, Math.min(9000, Math.max(1, left()))));
        if (back) await light();
        else if (canContinue()) {
          this._trail.push(anchor, ...walked.points);
          this._journal(`  profundo: no pudo retomar el punto exacto ${anchor}; continúa cavando desde ${b.entity.position.floored()}`);
          return true;
        }
        return back;
      } finally { walked.stop(); }
    };
    if (worn()) {
      this._journal(`  profundo: termina antes de bajar; motivo: ${stopReason()}`);
      warnWear();
      if (underground(b)) await this._exitCave();
      return { ok: false, text: "Tu pico no tiene durabilidad segura para bajar: necesitás un repuesto antes de seguir minando." };
    }
    await this._stockTorches(canContinue);
    if (!alive() || countIn(b, /^torch$/) < 8) {
      this._journal(`  profundo: termina antes de bajar; motivo: ${!alive() ? "acción cancelada" : "luz insuficiente (menos de 8 antorchas)"}`);
      return { ok: false, text: "Antes de bajar a la mina necesitás al menos 8 antorchas; primero buscá carbón con luz o hacé carbón vegetal en el horno." };
    }
    // en el agua no se puede cavar hacia abajo: primero a tierra firme
    if (b.entity.isInWater || [-1, 0, 1].some(y => /water/.test(blockAt(b.entity.position.offset(0, y, 0))?.name || ""))) {
      if (!(await this._leaveMiningWater(canContinue))) {
        this._journal(`  profundo: salida del agua sin piso seco tras buscar y probar plataforma, antorchas ${torchesPlaced}`);
        return { ok: false, text: "Intentaste salir del agua en Minecraft buscando tierra y haciendo una plataforma, pero no pudiste conseguir piso seco seguro." };
      }
    }
    let top = b.entity.position.floored();
    // su mina: si hay una cerca, baja por la escalera que ya cavó y sigue desde el fondo (para el diamante hay que ir hondo)
    const mine = isNight(b.time?.timeOfDay ?? 0) && underground(b) ? null : this.memory.mine; // evitar la entrada de superficie de noche
    this._trail = [];
    const race = (p, ms) => { let t; return Promise.race([p.then(() => true, () => false), new Promise(r => { t = setTimeout(() => r(false), ms); })]).finally(() => { clearTimeout(t); b.pathfinder.setGoal(null); }); };
    let depth;
    const recordStairFailure = () => {
      if (!canContinue() || !mine) return;
      mine.failures = (mine.failures || 0) + 1;
      if (mine.failures >= 2) {
        this.memory.mine = null;
        this._journal("  profundo: olvidó la escalera tras dos fallos consecutivos; cavará una nueva");
      } else mine.retryAfter = Date.now() + 60000;
      this._save();
    };
    const failedStairs = () => {
      endedBy = "paso bloqueado en la escalera conocida";
      // Integración del corte de reintentos: conserva el plano ante un fallo de movimiento.
      // Hambre, peligro o cancelación no significan que la escalera esté bloqueada.
      recordStairFailure();
      return { ok: false, text: "Intentaste bajar por tu mina en Minecraft, pero tuviste que volver antes de llegar al fondo." };
    };
    try {
      const stairs = mine ? [...mine.trail.map(toV), toV(mine.bottom)] : [];
      // Un reinicio a mitad de la escalera no obliga a subir a la boca para bajar otra vez.
      const nearest = stairs.reduce((best, p, i) => best < 0 || p.distanceTo(b.entity.position) < stairs[best].distanceTo(b.entity.position) ? i : best, -1);
      const join = nearest >= 0 && stairs[nearest].distanceTo(b.entity.position) <= 1.75 ? nearest : -1;
      if (mine && (join >= 0 || toV(mine.top).distanceTo(b.entity.position) < 96 && (await this._approachMine(toV(mine.top), canContinue)))) {
        if (!alive()) return null;
        top = toV(mine.top);
        await light(true);
        const start = Math.max(0, join);
        this._trail = stairs.slice(0, start);
        this._journal(`  profundo: retoma escalera en ${stairs[start]} (paso ${start + 1}/${stairs.length}) desde ${b.entity.position}`);
        if (!b.entity.position.floored().equals(stairs[start]) && !(await this._retrace([stairs[start]], true)))
          return failedStairs();
        if (!(await walkKnown(stairs.slice(start)))) return failedStairs();
        delete mine.retryAfter;
        delete mine.failures;
        reused = true;
      } else {
        if (!canContinue()) return null;
        if (mine) {
          recordStairFailure();
          this._journal(`  profundo: entrada inaccesible; empieza otra escalera desde ${b.entity.position}`);
        }
        top = b.entity.position.floored();
        await light(true);
      }
      while (canContinue() && b.entity.position.y > targetY + 1 && turns < 4 && left() > 3 * 60000) {
        if (job) job.phase = "cavar escalera hacia la meta";
        if (await this._step(dirs[d][0], -1, dirs[d][1], options)) { turns = 0; lightSteps++; if (!(await gatherOres())) break; continue; }
        d = (d + 1) % 4; turns++; // lava, bedrock o agua adelante: prueba otra dirección
        if (turns === 4 && down++ < 40) { // en una cueva (aire alrededor) la escalera no tiene dónde apoyarse: cava derecho para abajo
          const f = b.entity.position.floored(), under = b.blockAt(f.offset(0, -1, 0)), under2 = b.blockAt(f.offset(0, -2, 0));
          const tool = under && pickFor(b, under);
          if (tool && under?.boundingBox === "block" && !houseProtected(this.memory.house, under.position) && under.name !== "bedrock" && !fluidNear(blockAt, under.position) && under2 && !/lava|water/.test(under2.name) && (under2.boundingBox === "block" || b.blockAt(f.offset(0, -3, 0))?.boundingBox === "block")) {
            try { await b.equip(tool, "hand"); await b.dig(under); } catch { continue; }
            await new Promise(r => setTimeout(r, 600));
            this._notePickBreak(tool, b, job);
            if (blockAt(under.position)?.name !== under.name) {
              stats.blocks++;
              if (ORES.includes(under.name)) { stats.ores[under.name] = (stats.ores[under.name] || 0) + 1; stats.opened.push({ pos: under.position, name: under.name }); }
              if (!b.entity.position.floored().equals(f)) this._trail.push(f);
              turns = 0;
              lightSteps++;
              if (!(await gatherOres())) break;
            }
          }
        }
      }
      depth = Math.round(b.entity.position.y);
      if (depth > targetY + 1 && turns >= 4) endedBy = "paso bloqueado en las cuatro direcciones";
      // guarda la escalera (solo la bajada) para reusarla la próxima vez
      const bottom = b.entity.position.floored();
      const tunnel = reused && mine.tunnel && toV(mine.tunnel.origin).equals(bottom) ? mine.tunnel
        : { origin: A(bottom), dir: d, main: 0, side: 0, length: 0, dug: 0 };
      if (this._trail.length > 2 || bottom.y <= targetY + 1) {
        // Nunca persistir saltos de varias celdas: conservar la entrada y su tramo contiguo.
        const route = [...this._trail, bottom];
        const gap = route.findIndex((p, i) => i > 0 && Math.max(...A(p).map((n, j) => Math.abs(n - A(route[i - 1])[j]))) > 1);
        const connected = gap < 0 ? route : route.slice(0, gap);
        this.memory.mine = { top: A(top), trail: connected.slice(0, -1).map(A), bottom: A(connected.at(-1)), tunnel: gap < 0 ? tunnel : null };
        this._save();
      }
      // El plano usa una dirección fija; los bloqueos terminan el ramal, no giran al azar.
      const [mx, mz] = dirs[tunnel.dir], origin = toV(tunnel.origin);
      const mainAt = i => origin.offset(mx * i, 0, mz * i);
      if (bottom.y <= targetY + 1) await light(true); // entrada del túnel
      if (bottom.y <= targetY + 1 && await walkKnown(Array.from({ length: tunnel.main + 1 }, (_, i) => mainAt(i)), 3)) {
        // Cota de iteraciones adicional al reloj, sin limitar el túnel a una tanda diminuta.
        for (let i = 0; i < 160 && canContinue(); i++) {
          if (!(await gatherOres()) || !canContinue()) break;
          const junction = mainAt(tunnel.main);
          if (tunnel.main > 0 && tunnel.main % 3 === 0 && tunnel.side < 2) {
            await light(true);
            const [sx, sz] = dirs[(tunnel.dir + (tunnel.side === 0 ? 3 : 1)) % 4];
            const branchAt = j => junction.offset(sx * j, 0, sz * j);
            const trailStart = this._trail.length;
            if (!(await walkKnown(Array.from({ length: tunnel.length + 1 }, (_, j) => branchAt(j))))) break;
            let blocked = false;
            while (tunnel.length < 20 && canContinue()) {
              if (!(await this._step(sx, 0, sz, options))) { blocked = canContinue(); endedBy = "paso bloqueado en el ramal"; break; }
              tunnel.length++; tunnel.dug++; lightSteps++;
              this._save();
              await light();
              if (!(await gatherOres())) break;
            }
            if (tunnel.length < 20 && !blocked) break; // deja la longitud para la próxima visita
            if (!alive() || !(await this._retrace(this._trail.slice(trailStart)))) { endedBy = "no pudo regresar desde el ramal"; break; }
            this._trail.length = trailStart;
            if (tunnel.length) branches++;
            tunnel.side++; tunnel.length = 0;
            this._save();
            continue;
          }
          if (!(await this._step(mx, 0, mz, options))) { endedBy = "paso bloqueado en el túnel principal"; break; }
          tunnel.main++; tunnel.side = 0; tunnel.dug++; lightSteps++;
          this._save();
          await light(tunnel.main % 3 === 0);
        }
      }
      this._journal(`  profundo: de ${top.y} a ${depth} (meta ${targetY}), rompió ${stats.blocks} bloques, minerales ${JSON.stringify(stats.ores)}, ramales ${branches}, principal ${tunnel.main}, ramal pendiente ${tunnel.side}:${tunnel.length}, pico ${pickLeft()} usos, antorchas ${torchesPlaced}`);
    } catch (e) {
      endedBy = `error: ${e.message || e}`;
      throw e;
    } finally {
      this._journal(`  profundo: termina en ${b.entity.position} antes de regresar; meta ${targetY}; motivo: ${stopReason()}; vida ${b.health}, hambre ${b.food}, pico ${pickLeft()}, luz ${countIn(b, /^torch$/)}, tiempo ${Math.round(left() / 1000)}s`);
      if (job) job.phase = "regreso por escalera";
      warnWear();
      this._journal(`  iluminación de mina: ${torchesPlaced} antorchas colocadas`);
      // volver arriba por su escalera
      let trail = this._trail; this._trail = null;
      // La huida puede haber subido por parte de la escalera: no volver al fondo para retomarla.
      if (job?.mineRetreat && trail?.length) {
        const nearest = trail.reduce((best, p, i) => p.distanceTo(b.entity.position) < trail[best].distanceTo(b.entity.position) ? i : best, 0);
        trail = trail.slice(0, nearest + 1);
      }
      if (alive() && !(job?.mineRetreat && b.entity.position.y >= top.y - 1)) {
        const back = await this._retrace(trail);
        if (this.current === job && !back) {
          if (job) job.phase = "buscar ruta de regreso a la boca";
          await race(b.pathfinder.goto(new GoalNear(top.x, top.y, top.z, 2)), 60000);
        }
      }
      if (alive() && b.entity.position.y < top.y - 3) {
        if (job) job.phase = "cavar salida de emergencia hacia la superficie";
        await this._climbUp(top.y);
      } // última opción: escalera para arriba cavando
    }
    const counts = b.inventory.items().reduce((m, i) => m.set(i.name, (m.get(i.name) || 0) + i.count), new Map());
    const got = [...counts].map(([n, c]) => [n, c - (before.get(n) || 0)]).filter(([n, c]) => c > 0 && /raw_|diamond|coal|emerald|redstone|lapis/.test(n));
    if (got.some(([n]) => n === "diamond")) this.memory.reached = { ...this.memory.reached, diamante: Date.now() };
    const where = b.entity.position.y < top.y - 3 ? " (te quedaste abajo, no pudiste volver a subir)" : "";
    return got.length || Object.keys(stats.ores).length ? { ok: true, text: `Bajaste a minar a la altura ${depth} en Minecraft y ${got.length ? `sacaste ${got.map(([n, c]) => `${c} ${n.replace(/_/g, " ")}`).join(", ")}` : "encontraste minerales"}${where}.` }
      : { ok: false, text: `Bajaste a minar a la altura ${depth} en Minecraft pero no encontraste minerales${where}.` };
  }

  // Cama suelta: fabrica (3 lanas iguales + 3 tablas), la pone al lado y la usa: ahí reaparece si se muere
  async _cama() {
    const b = this.bot;
    if (!invNames(b).some(n => n.endsWith("_bed"))) {
      const wool = b.inventory.items().find(i => /_wool$/.test(i.name) && i.count >= 3);
      if (!wool) return { ok: false, text: "Quisiste hacerte una cama en Minecraft pero te faltan 3 lanas del mismo color." };
      await this._planks(3, 1);
      const table = await this._table();
      if (!table || !(await this._craft(wool.name.replace(/_wool$/, "_bed"), table))) return { ok: false, text: "Quisiste fabricarte una cama en Minecraft pero no te salió." };
    }
    const item = b.inventory.items().find(i => i.name.endsWith("_bed"));
    const bed = await this._placeNear(item.name);
    if (!bed) return { ok: false, text: "Fabricaste una cama en Minecraft pero no encontraste dónde ponerla." };
    try { await b.activateBlock(bed); } catch {} // de día igual marca el punto de reaparición
    if (isNight(b.time.timeOfDay)) try { await b.sleep(bed); } catch {}
    this.memory.bed = [bed.position.x, bed.position.y, bed.position.z];
    this._save();
    return { ok: true, text: "Te pusiste una cama en Minecraft: si te matan, ahora reaparecés ahí y no en el inicio." };
  }

  // Un paso cavando: adelante (dy 0, túnel 1x2) o adelante-abajo (dy -1, escalera). Nunca rompe algo pegado a lava;
  // si no hay piso lo tapa con un bloque. true si avanzó.
  async _step(dx, dy, dz, options = {}) {
    const b = this.bot, job = this.current, { GoalBlock } = this._libs.pf.goals, wait = ms => new Promise(r => setTimeout(r, ms));
    const alive = () => this.bot === b && this.current === job && (!options.canContinue || options.canContinue());
    const p = b.entity.position.floored(), n = p.offset(dx, dy, dz);
    const clearing = dy < 0 ? [n, n.offset(0, 1, 0), n.offset(0, 2, 0)] : [n, n.offset(0, 1, 0)];
    if (clearing.some(q => houseProtected(this.memory.house, q))) return false;
    const supported = () => safeMineSupport(q => b.blockAt(q), n, clearing)
      && clearing.every(q => safeMineFloorDig(b, q));
    if (!supported()) { this._journal(`  mina: no cava paso ${n}; caída profunda o piso sin confirmar`); return false; }
    const clear = async q => {
      for (let k = 0; k < 8; k++) { // grava/arena que cae: repetir
        if (!alive() || !supported() || houseProtected(this.memory.house, q)) return false;
        const blk = b.blockAt(q);
        if (!blk) return false;
        if (/water|lava/.test(blk.name)) return false;
        if (blk.boundingBox !== "block") return true;
        if (blk.name === "bedrock" || fluidNear(p => b.blockAt(p), q)) return false;
        // pico para lo de pico (piedra, deepslate, minerales); pala para tierra/grava/arena; si no, a mano
        const needsPick = /pickaxe/.test(blk.material || "") || blk.harvestTools;
        const tool = needsPick ? pickFor(b, blk)
          : /shovel/.test(blk.material || "") ? bestOf(b, "_shovel") : null;
        if (needsPick && !tool) return false;
        try { if (tool) await b.equip(tool, "hand"); if (!alive() || !supported()) return false; await b.dig(blk); } catch { return false; }
        await wait(120);
        this._notePickBreak(tool, b, job);
        if (b.blockAt(q)?.name !== blk.name && options.stats) {
          options.stats.blocks++;
          if (ORES.includes(blk.name)) {
            options.stats.ores[blk.name] = (options.stats.ores[blk.name] || 0) + 1;
            options.stats.opened.push({ pos: q, name: blk.name });
          }
        }
      }
      return false;
    };
    for (const q of clearing) if (!(await clear(q))) return false;
    const floor = b.blockAt(n.offset(0, -1, 0));
    if (!floor || /lava/.test(floor.name)) return false;
    if (floor.boundingBox !== "block") { // hueco: lo tapa (con lo que tenga de bloque común)
      const fill = b.inventory.items().find(i => /^(cobblestone|cobbled_deepslate|dirt|stone|andesite|diorite|granite|netherrack)$/.test(i.name));
      const ref = b.blockAt(n.offset(0, -2, 0));
      if (!fill || ref?.boundingBox !== "block") return false;
      try { await b.equip(fill, "hand"); await b.placeBlock(ref, new (p.constructor)(0, 1, 0)); } catch { return false; }
    }
    // caminar directo al centro del escalón (el pathfinder pensaba segundos por cada paso)
    const center = n.offset(0.5, 0, 0.5);
    await b.lookAt(center.offset(0, 1.6, 0), true);
    if (!alive() || !supported() || b.blockAt(n.offset(0, -1, 0))?.boundingBox !== "block") return false;
    b.setControlState("forward", true);
    for (let i = 0; i < 30 && alive() && Math.hypot(b.entity.position.x - center.x, b.entity.position.z - center.z) > 0.35; i++) await wait(50);
    if (!alive()) return false;
    b.setControlState("forward", false);
    await wait(dy < 0 ? 250 : 50); // que termine de caer al escalón
    if (!alive()) return false;
    const finish = async () => {
      this._trail?.push(p);
      await this._sealMineRoute([p, n, n.offset(dx, dy, dz)], alive);
      return alive();
    };
    if (b.entity.position.floored().equals(n)) return finish();
    // no llegó derecho (borde raro): prueba con el pathfinder
    let t;
    const ok = await Promise.race([b.pathfinder.goto(new GoalBlock(n.x, n.y, n.z)).then(() => true, () => false), new Promise(r => { t = setTimeout(() => r(false), 4000); })]);
    clearTimeout(t);
    b.pathfinder.setGoal(null);
    if (ok && b.entity.position.floored().equals(n)) return finish();
    return false;
  }

  // Escalera hacia arriba cavando (si se perdió abajo): despeja arriba de la cabeza, adelante y adelante-arriba, y salta
  async _climbUp(topY, toSurface = false, deadline = Infinity) {
    const b = this.bot, job = this.current, wait = ms => new Promise(r => setTimeout(r, ms)), dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    const alive = () => this.ready() && this.bot === b && this.current === job && Date.now() < deadline;
    const dig = async q => { if (!alive()) return false; const blk = b.blockAt(q); if (!blk || /water|lava/.test(blk.name) || blk.name === "bedrock" || houseProtected(this.memory.house, q)) return false; if (blk.boundingBox !== "block") return true;
      try { const tool = blk.harvestTools || /pickaxe/.test(blk.material || "") ? bestOf(b, "_pickaxe") : bestOf(b, "_shovel"); if (tool) await b.equip(tool, "hand"); await b.dig(blk); } catch { return false; } return true; };
    for (let i = 0, d = 0, fails = 0; i < 120 && alive() && (toSurface ? underground(b) : b.entity.position.y < topY - 1) && fails < 4; i++) {
      const p = b.entity.position.floored(), [dx, dz] = dirs[d], n = p.offset(dx, 1, dz);
      const ok = (await dig(p.offset(0, 2, 0))) && (await dig(n)) && (await dig(n.offset(0, 1, 0))) && (await this._fillAt(p.offset(dx, 0, dz)));
      if (!ok) { d = (d + 1) % 4; fails++; continue; }
      await b.lookAt(n.offset(0.5, 1.6, 0.5), true);
      if (!alive()) return false;
      b.setControlState("jump", true); b.setControlState("forward", true);
      await wait(450);
      if (!alive()) return false;
      b.setControlState("jump", false); b.setControlState("forward", false);
      await wait(200);
      if (b.entity.position.floored().y > p.y) fails = 0; else { d = (d + 1) % 4; fails++; }
    }
    return toSurface ? !underground(b) : b.entity.position.y >= topY - 1;
  }

  // Pone un bloque común en q si está vacío (para tener dónde pisar); true si quedó sólido
  async _fillAt(q, material = null, canContinue = () => true) {
    const b = this.bot, V = q.constructor;
    if (!canContinue()) return false;
    if (b.blockAt(q)?.boundingBox === "block") return true;
    const fill = b.inventory.items().find(i => (material || /^(cobblestone|cobbled_deepslate|dirt|andesite|diorite|granite|netherrack)$/).test(i.name) && i.count > 0);
    const ref = [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]].map(([x, y, z]) => [b.blockAt(q.offset(x, y, z)), new V(-x, -y, -z)]).find(([r]) => r?.boundingBox === "block");
    if (!fill || !ref) return false;
    try {
      await b.equip(fill, "hand");
      if (this.bot !== b || !canContinue()) return false;
      await b.placeBlock(ref[0], ref[1]);
    } catch {}
    return b.blockAt(q)?.boundingBox === "block";
  }

  // El inventario actualizado tras cavar distingue una rotura de una muerte o un traslado al cofre.
  _notePickBreak(tool, b, job) {
    if (!tool?.name?.endsWith("_pickaxe") || !tool.maxDurability || tool.maxDurability - (tool.durabilityUsed || 0) > 2
      || this.bot !== b || this.current !== job || job?.cancelled || b.health <= 0 || b.currentWindow) return;
    if (b.inventory.items().some(i => i === tool || Number.isInteger(tool.slot) && i.slot === tool.slot && i.name === tool.name)) return;
    this._event(`Se rompió ${ES[tool.name] || "tu pico"} en Minecraft; necesitás un repuesto para seguir minando.`, true);
  }

  _trackMineWalk() {
    const b = this.bot, job = this.current, points = [];
    const record = () => {
      if (this.bot !== b || this.current !== job || b.entity.onGround === false || points.length >= 512) return;
      const p = b.entity.position;
      if (Math.abs(p.y - Math.round(p.y)) > 0.05) return; // no guardar posiciones a mitad de un salto
      const q = p.floored();
      if (!points.length || !q.equals(points.at(-1))) points.push(q);
    };
    b.on?.("physicsTick", record);
    return { points, stop: () => b.removeListener?.("physicsTick", record) };
  }

  async _repairMineStep(pos, deadline, canContinue) {
    const b = this.bot, job = this.current, from = b.entity.position.floored(), at = p => b.blockAt(p);
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && canContinue()
      && Date.now() < deadline && b.health >= 12 && b.food > 6 && !needsAir(b) && !mineDanger(b) && !nearbyThreat(b, 4);
    if (b.nyraBlockedAirStep?.pos.equals(pos) && Date.now() < b.nyraBlockedAirStep.until) return false;
    if (!safe() || Math.max(Math.abs(pos.x - from.x), Math.abs(pos.y - from.y), Math.abs(pos.z - from.z)) > 1) return false;
    const floor = pos.offset(0, -1, 0), block = at(floor);
    this._journal(`  recorrido: repara paso ${pos} desde ${b.entity.position}; piso ${block?.name}, pies ${at(pos)?.name}, cabeza ${at(pos.offset(0, 1, 0))?.name}`);
    if (!block || houseProtected(this.memory.house, floor) || /magma|cactus|campfire/.test(block.name) || fluidNear(at, floor)) return false;
    if (floor.x === from.x && floor.z === from.z && floor.y >= from.y) return false;
    if (block.boundingBox !== "block" && !(await this._fillAt(floor, null, safe))) return false;
    return safe() && at(floor)?.boundingBox === "block" && this._clearMineStep(pos, deadline, safe);
  }

  // Reabre sólo el siguiente peldaño conocido, nunca el piso ni un atajo por la casa.
  async _clearMineStep(pos, deadline, canContinue = () => true) {
    const b = this.bot, job = this.current, from = b.entity.position.floored();
    const floor = pos.offset(0, -1, 0);
    if (/^(air|cave_air|void_air)$/.test(b.blockAt(floor)?.name)) {
      if (!canContinue() || nearbyThreat(b, 4)) return false;
      if (b.nyraBlockedAirStep?.pos.equals(pos) && Date.now() < b.nyraBlockedAirStep.until) return false;
      const repaired = await this._repairMineStep(pos, deadline, canContinue);
      if (!repaired && canContinue() && !nearbyThreat(b, 4)) b.nyraBlockedAirStep = { pos: pos.clone(), until: Date.now() + 120000 };
      return repaired;
    }
    const cells = Array.from({ length: pos.y < from.y ? 3 : 2 }, (_, y) => pos.offset(0, y, 0)).reverse();
    if (pos.y > from.y) cells.unshift(from.offset(0, 2, 0)); // espacio para saltar desde el peldaño inferior
    const at = p => b.blockAt(p);
    const obstacle = block => block?.boundingBox === "block" || /_bed$/.test(block?.name || "");
    if (at(pos.offset(0, -1, 0))?.boundingBox === "block" && cells.every(q => safeMineFloorDig(b, q))
      && cells.every(p => { const blk = at(p); return blk && !obstacle(blk) && !/water|lava/.test(blk.name); })) return true;
    const safe = () => this.ready() && this.bot === b && this.current === job && !job?.cancelled
      && Date.now() < deadline && canContinue() && !nearbyThreat(b, 4) && b.food > 6 && b.health >= 12 && !needsAir(b) && !mineDanger(b)
      && Math.abs(pos.x - from.x) <= 1 && Math.abs(pos.z - from.z) <= 1 && Math.abs(pos.y - from.y) <= 1
      && at(pos.offset(0, -1, 0))?.boundingBox === "block"
      && cells.every(q => safeMineFloorDig(b, q))
      && !/water|lava|magma|cactus|campfire/.test(at(pos.offset(0, -1, 0))?.name || "")
      && cells.every(p => {
        const blk = at(p);
        return blk && !houseProtected(this.memory.house, p) && !fluidNear(at, p)
          && (!obstacle(blk) || blk.diggable !== false && !/^(bedrock)$|_door$/.test(blk.name))
          && (!/_bed$/.test(blk.name) || bedMate(blk) && !houseProtected(this.memory.house, bedMate(blk)) && safeMineFloorDig(b, bedMate(blk)));
      });
    if (!safe()) { // diagnóstico: qué condición frena despejar el paso
      const below = at(pos.offset(0, -1, 0));
      const why = [b.food > 6 || `hambre ${b.food}`, b.health >= 12 || `vida ${b.health}`, !needsAir(b) || "aire", !mineDanger(b) || "peligro",
        Math.abs(pos.x - from.x) <= 1 && Math.abs(pos.z - from.z) <= 1 && Math.abs(pos.y - from.y) <= 1 || `lejos desde ${from}`,
        below?.boundingBox === "block" && !/water|lava|magma|cactus|campfire/.test(below?.name || "") || `piso ${below?.name}`,
        ...cells.map(q => !fluidNear(at, q) || `líquido junto a ${q}`),
        ...cells.filter(q => /_bed$/.test(at(q)?.name || "")).map(q => `cama protegida o sin orientación en ${q}`)].filter(x => x !== true);
      this._journal(`  recorrido: no despeja ${pos}: ${why.join(", ") || "otra condición"}`);
    }
    for (const p of cells) {
      for (let tries = 0; tries < 8; tries++) {
        if (!safe()) return false;
        const blk = at(p);
        if (!obstacle(blk)) break;
        const needsPick = /pickaxe/.test(blk.material || "") || blk.harvestTools;
        const tool = needsPick ? pickFor(b, blk) : b.pathfinder.bestHarvestTool?.(blk)
          || (/shovel/.test(blk.material || "") ? bestOf(b, "_shovel") : null);
        if (needsPick && !tool) return false;
        try {
          if (tool) await b.equip(tool, "hand");
          if (!safe()) return false; // equip puede ceder a respirar, reconectar o cambiar la casa
          if (at(p)?.name !== blk.name) continue;
          const wasDigBed = this._digBed;
          try { if (/_bed$/.test(blk.name)) this._digBed = true; await b.dig(blk); }
          finally { this._digBed = wasDigBed; }
        } catch (e) { this._journal(`  recorrido: no pudo despejar ${blk.name} en ${p}: ${e?.message || e}`); return false; }
        this._journal(`  recorrido: despejó ${blk.name} en ${p}`);
        await new Promise(r => setTimeout(r, 120)); // esperar arena/grava que vuelva a caer
        if (!safe()) return false;
        const bd = this.memory.bed, mate = bedMate(blk);
        if (bd && mate && [blk.position, mate].some(q => q.x === bd[0] && q.y === bd[1] && q.z === bd[2])
          && !/_bed$/.test(at(new pos.constructor(...bd))?.name || "")) {
          this.memory.bed = null; this._save();
          this._journal(`  recorrido: levantó la cama que bloqueaba el paso en ${p}; conserva el objeto para reubicarla`);
        }
        this._notePickBreak(tool, b, job);
      }
      if (!safe() || obstacle(at(p))) return false;
    }
    return safe() && cells.every(p => !obstacle(at(p)));
  }

  async _lightMineRoute(safe) {
    const b = this.bot, job = this.current, p = b.entity.position.floored();
    if (!safe() || !underground(b)) return;
    if ([0, 1].some(y => {
      const blk = b.blockAt(p.offset(0, y, 0));
      return Math.max(blk?.light || 0, blk?.skyLight || 0) > 0;
    })) return;
    if (job?.mineLight && p.distanceTo(job.mineLight) < 6) return;
    if ([0, 1].some(y => /^(torch|wall_torch)$/.test(b.blockAt(p.offset(0, y, 0))?.name || ""))) return;
    await this._stockTorches(safe);
    if (safe() && await this._placeTorch(safe)) {
      if (job) job.mineLight = p;
      this._journal(`  recorrido: iluminó el tramo oscuro en ${p}`);
    }
  }

  // Sólo paredes laterales: conservar el recorrido completo, giros y bocas de ramales conocidos.
  async _sealMineRoute(trail, canContinue, deadline = Infinity, nextStep = null) {
    const b = this.bot, job = this.current, p = b.entity.position.floored(), V = p.constructor;
    const end = Math.min(deadline, Date.now() + 1500), at = q => b.blockAt(q);
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !job?.mineRetreat
      && b.health >= 12 && b.food > 6 && !needsAir(b) && !nearestHostile(b, 8)
      && Date.now() < end && canContinue();
    if (!b.inventory.items().some(i => /^(cobblestone|cobbled_deepslate)$/.test(i.name) && i.count > 0)
      || !underground(b) || !safe()) return;
    const passage = new Set();
    const keep = q => { if (q) for (let y = -1; y <= 2; y++) passage.add(q.offset(0, y, 0).toString()); };
    const mine = this.memory.mine;
    const known = [...(trail || []), ...(this._trail || []), ...(mine?.trail || []).map(a => new V(...a))];
    if (mine?.top) known.push(new V(...mine.top));
    if (mine?.bottom) known.push(new V(...mine.bottom));
    const tunnel = mine?.tunnel, dirs = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    if (tunnel?.origin && dirs[tunnel.dir]) {
      const origin = new V(...tunnel.origin), [dx, dz] = dirs[tunnel.dir];
      // Sondear sólo las bocas cercanas, sin recorrer todo el historial de túneles.
      const along = Math.round((p.x - origin.x) * dx + (p.z - origin.z) * dz);
      for (let i = Math.max(0, along - 2); i <= Math.min(tunnel.main, along + 2); i++) {
        const q = origin.offset(dx * i, 0, dz * i); known.push(q);
        if (i > 0 && i % 3 === 0) for (let side = 0; side < 2; side++) {
          const length = i < tunnel.main || side < tunnel.side ? 20 : i === tunnel.main && side === tunnel.side ? tunnel.length : 0;
          const [sx, sz] = dirs[(tunnel.dir + (side === 0 ? 3 : 1)) % 4];
          for (let j = 1; j <= length; j++) known.push(q.offset(sx * j, 0, sz * j));
        }
      }
    }
    known.forEach(keep); keep(p); keep(nextStep);
    if (nextStep) {
      // También la primera celda hacia un waypoint no adyacente y las esquinas del giro.
      const dx = Math.sign(nextStep.x - p.x), dz = Math.sign(nextStep.z - p.z);
      keep(p.offset(dx, 0, dz));
      if (dx && dz) { keep(p.offset(dx, 0, 0)); keep(p.offset(0, 0, dz)); }
    }
    const neighbors = known.filter(q => Math.abs(q.x - p.x) <= 1 && Math.abs(q.y - p.y) <= 1
      && Math.abs(q.z - p.z) <= 1 && (q.x !== p.x || q.z !== p.z));
    if (!neighbors.length) return; // sin dirección comprobada, no improvisar una pared
    for (const q of neighbors) if (q.x !== p.x && q.z !== p.z) {
      keep(p.offset(Math.sign(q.x - p.x), 0, 0)); keep(p.offset(0, 0, Math.sign(q.z - p.z)));
    }
    // En un tramo recto, también dejar abierta la continuación aún no registrada.
    const axes = new Set(neighbors.map(q => `${Math.sign(q.x - p.x)},${Math.sign(q.z - p.z)}`));
    if (axes.size === 1) {
      const q = neighbors[0]; keep(p.offset(-Math.sign(q.x - p.x), 0, -Math.sign(q.z - p.z)));
      if (q.x !== p.x && q.z !== p.z) {
        keep(p.offset(-Math.sign(q.x - p.x), 0, 0)); keep(p.offset(0, 0, -Math.sign(q.z - p.z)));
      }
    }
    let sealed = 0;
    for (const [dx, dz] of dirs) for (const y of [-1, 0, 1]) {
      const q = p.offset(dx, y, dz), block = at(q);
      if (passage.has(q.toString()) || houseProtected(this.memory.house, q)
        || !/^(air|cave_air|void_air)$/.test(block?.name || "")) continue;
      if (!safe()) return;
      if (await this._fillAt(q, /^(cobblestone|cobbled_deepslate)$/, safe)) sealed++;
    }
    if (sealed) this._journal(`  recorrido: selló ${sealed} huecos laterales con adoquín en ${p}`);
  }

  // Vuelve por donde vino (escalera y túnel al revés): conserva la tarea durante la defensa.
  async _retrace(trail, forward = false, deadline = Infinity) {
    const b = this.bot, job = this.current, wait = ms => new Promise(r => setTimeout(r, ms));
    const alive = () => this.ready() && this.current === job && this.bot === b && !job?.cancelled && b.health > 0;
    const previous = this._mineRoute;
    const route = previous?.bot === b && previous.job === job ? previous : { bot: b, job, fighting: false, hit: null };
    this._mineRoute = route;
    const threat = () => {
      if (route.fighting || job?.name === "escapar") return null; // la huida usa _exitCave → _retrace: nunca recurse a otra pelea
      if (route.hit?.isValid !== false && route.hit?.position?.distanceTo(b.entity.position) <= 16) return route.hit;
      const mob = nearestHostile(b, 5);
      return mob && mob.position.distanceTo(b.entity.position) <= 4 ? mob : null;
    };
    const stop = () => { b.clearControlStates(); b.pathfinder.setGoal(null); };
    const defend = async () => {
      if (!alive() || Date.now() >= deadline) return false;
      const mob = threat();
      if (!mob) return true;
      stop(); route.hit = null; route.fighting = true;
      const flee = this._shouldFlee(mob);
      this._journal(`  recorrido: ${mob.name} a ${mob.position.distanceTo(b.entity.position).toFixed(1)} bloques; ${flee ? "escapar" : "pelear"}`);
      try {
        if (flee) await this._escapar(mob);
        else await this._fight(mob, deadline);
      } finally {
        route.fighting = false;
        if (alive()) stop();
      }
      return alive() && !job?.mineRetreat && Date.now() < deadline
        && !(mob.isValid !== false && mob.position.distanceTo(b.entity.position) <= 4);
    };
    // Un equip o placeBlock pendiente puede terminar después del golpe. Invalidar su permiso
    // antes de devolver el control a la defensa, incluso durante una retirada anidada.
    const work = async task => {
      let active = true;
      const interrupted = new Promise(resolve => {
        route.interrupt = () => { active = false; resolve(false); };
      });
      try {
        return await Promise.race([task(() => active && alive() && !threat() && !nearbyThreat(b, 4)), interrupted]);
      } finally { active = false; delete route.interrupt; }
    };
    const prepare = async (passage, nextStep) => {
      if (!(await defend())) return false;
      if (route.fighting || job?.name === "escapar") return alive();
      // Regenerar antes de emprender el regreso (11 de hambre y 12 de vida no alcanzan).
      for (let i = 0; i < 8 && alive() && Date.now() < deadline && b.food < 18 && !nearestHostile(b, 8); i++) {
        const food = b.food; stop(); await this._eat();
        if (!alive() || b.food <= food) break;
      }
      if (!alive() || !(await defend())) return false;
      await work(safe => this._sealMineRoute(passage, safe, deadline, nextStep));
      if (!(await defend())) return false;
      await this._lightMineRoute(() => alive() && Date.now() < deadline && !needsAir(b) && !threat());
      return alive() && await defend();
    };
    const n = trail?.length || 0;
    try {
      for (let j = 0; j < n && alive(); j++) {
        if (job) job.phase = forward ? "bajada por escalera" : "regreso por escalera";
        const k = forward ? j : n - 1 - j;
        const arrived = () => b.entity.position.floored().equals(trail[k])
          && Math.abs(b.entity.position.y - trail[k].y) < 0.15 && b.entity.onGround !== false;
        if (Date.now() >= deadline || !(await prepare(trail, trail[k]))) return false;
        if (arrived()) continue;
        if (forward || trail[k].y > Math.floor(b.entity.position.y)) {
          const floor = trail[k].offset(0, -1, 0);
          const clear = () => work(safe => this._clearMineStep(trail[k], deadline, safe));
          let cleared = await clear();
          if (!cleared && alive() && threat()) {
            if (!(await defend())) return false;
            cleared = await clear();
          }
          if (!cleared) {
            if (alive() && threat()) { await defend(); return false; }
            if (alive() && b.blockAt(floor)?.boundingBox === "empty") this._journal(`  recorrido: hueco sin piso en ${trail[k]}`);
            else if (alive()) this._journal(`  recorrido: paso obstruido en ${trail[k]}; pies ${b.blockAt(trail[k])?.name || "sin chunk"}, cabeza ${b.blockAt(trail[k].offset(0, 1, 0))?.name || "sin chunk"}; sentido ${forward ? "bajada" : "regreso"}`);
            return false;
          }
        }
        if (!alive() || !(await defend())) return false;
        const supported = () => b.entity.position.y - trail[k].y <= 3
          && safeMineSupport(q => b.blockAt(q), trail[k]);
        if (!supported()) { this._journal(`  recorrido: no avanza a ${trail[k]}; caída profunda o piso sin confirmar`); return false; }
        const c = trail[k].offset(0.5, 0, 0.5);
        await b.lookAt(c.offset(0, 1.6, 0), true);
        if (!alive() || !supported()) return false;
        b.setControlState("forward", true);
        b.setControlState("jump", c.y > Math.floor(b.entity.position.y));
        // Frenar en el centro horizontal ANTES de esperar la caída: con igualdad de celda
        // seguía avanzando y se pasaba del peldaño antes de alcanzar su altura.
        for (let i = 0; i < 40 && alive() && Date.now() < deadline
          && Math.hypot(b.entity.position.x - c.x, b.entity.position.z - c.z) > 0.25; i++) {
          if (threat()) {
            if (!(await defend())) return false;
            await b.lookAt(c.offset(0, 1.6, 0), true);
            if (!alive()) return false;
            b.setControlState("forward", true); b.setControlState("jump", c.y > Math.floor(b.entity.position.y));
          }
          await wait(50);
        }
        if (!alive()) return false;
        b.clearControlStates();
        for (let i = 0; i < 20 && alive() && Date.now() < deadline && !arrived(); i++) {
          if (!(await defend())) return false;
          await wait(50);
        }
        if (!alive()) return false;
        if (!arrived() && Date.now() < deadline) {
          const mv = b.pathfinder.movements, dig = mv?.canDig, tower = mv?.allow1by1towers;
          try {
            if (mv) { mv.canDig = false; mv.allow1by1towers = false; }
            for (let attempt = 0; attempt < 3 && alive() && Date.now() < deadline; attempt++) {
              let done = false, failure;
              const walk = this._walkTo(trail[k], Math.min(4000, deadline - Date.now()))
                .then(() => { done = true; }, error => { done = true; failure = error; });
              while (!done && alive() && Date.now() < deadline && !threat()) await wait(50);
              const interrupted = threat();
              if (interrupted && alive()) { route.hit = interrupted; stop(); }
              await walk;
              if (failure) throw failure;
              if (!(await defend())) return false;
              if (arrived()) break;
              if (!interrupted && attempt === 1 && alive()) {
                await work(safe => this._repairMineStep(trail[k], deadline, safe));
                if (!(await defend())) return false;
              }
            }
          } finally { if (mv) { mv.canDig = dig; mv.allow1by1towers = tower; } }
        }
        if (!alive() || !(await defend())) return false;
        if (!arrived()) {
          this._journal(`  recorrido: no llegó a ${trail[k]} desde ${b.entity.position}; sentido ${forward ? "bajada" : "regreso"}`);
          return false;
        }
        if (!route.fighting && job?.name !== "escapar") {
          await work(safe => this._sealMineRoute(trail, safe, deadline));
          if (!(await defend())) return false;
        }
      }
      return alive();
    } finally {
      if (this._mineRoute === route) this._mineRoute = previous?.bot === this.bot && previous.job === this.current ? previous : undefined;
      if (alive()) b.clearControlStates();
    }
  }

  // Construye la casa por tandas: paredes → muebles → techo. Elige el material según lo que tiene y recuerda dónde está.
  async _casa() {
    const b = this.bot, V = b.entity.position.constructor;
    let h = this.memory.house, nuevo = false;
    const alreadyFinished = !!(h?.done || h?.announcedDone);
    const job = this.current, alive = () => this.current === job; // si se cortó por tiempo, la vuelta vieja no sigue en paralelo
    this.setGoal("casa"); // queda como objetivo hasta terminarla, aunque se muera o salga a comer
    // experiencia: no llegó varias veces a una casa lejísimos → aprende y arranca una nueva acá cerca
    if (h && !h.done && h.unreachable >= 3 && b.entity.position.distanceTo(new V(h.x, h.y, h.z)) > 60) { // terminada no: esa la vuelve a buscar
      this.learn("casa_cerca", `porque tu casa quedaba a ${Math.round(b.entity.position.distanceTo(new V(h.x, h.y, h.z)))} bloques y no llegabas`);
      this.memory.oldHouses = [...(this.memory.oldHouses || []), { x: h.x, y: h.y, z: h.z, material: h.material }].slice(-3);
      this._event("Te rendiste con tu casa vieja en Minecraft porque quedaba lejísimos: vas a hacerte una nueva más cerca.", true);
      h = this.memory.house = null;
    }
    if (!h) {
      const site = this._findSite();
      if (!site) this._journal(`  casa: sin lugar ni aplanando (en ${b.entity.position.floored()})`);
      if (!site) return { ok: false, text: "Buscaste un lugar plano para hacerte una casa en Minecraft pero no encontraste." };
      const counts = materialCounts(b);
      // con lo que tiene; si no tiene casi nada, de lo que hay a mano (árboles > piedra con pico > tierra)
      const material = Object.values(counts).some(n => n >= 30) ? chooseMaterial(counts)
        : ACTIONS.madera.can(b) ? "planks" : ACTIONS.minar.can(b) ? "cobblestone" : "dirt";
      h = this.memory.house = { x: site.x, y: site.y, z: site.z, material, blocks: 0, furniture: [] };
      this._save();
      nuevo = true;
      this._event(`Elegiste un lugar y empezaste a construir tu casa de ${MATERIAL_ES[h.material]} en Minecraft.`, true);
      await this._prepSite(site, h.material);
    }
    const O = new V(h.x, h.y, h.z), at = c => O.offset(...c);
    // su cama quedó donde va una pared o el techo: la levanta (los muebles la vuelven a poner en su lugar)
    const bd = this.memory.bed, bedSpot = at(FURNITURE.find(f => f.item === "bed").at);
    if (bd && bd[0] >= h.x && bd[0] <= h.x + 4 && bd[2] >= h.z && bd[2] <= h.z + 4 && bd[1] >= h.y && bd[1] <= h.y + 3 && !(bd[1] === bedSpot.y && bd[2] === bedSpot.z && (bd[0] === bedSpot.x || bd[0] === bedSpot.x + 1))) await this._mudarCama(); // la cama ocupa 2 bloques
    let repairedFloor = await this._repairHouseFloor();
    this._casaTravel = true;
    const arrived = await this._goto(at([2, 0, 2]), 45000);
    this._casaTravel = false;
    if (!arrived) {
      h.unreachable = (h.unreachable || 0) + 1;
      this._save();
      return { ok: false, text: "Quisiste ir a construir tu casa en Minecraft pero no pudiste llegar." };
    }
    if (h.unreachable) { h.unreachable = 0; this._save(); }
    repairedFloor += await this._repairHouseFloor(); // desde adentro alcanza también el borde opuesto
    const { walls, roof } = housePlan();
    // primero aplanar: adentro no puede quedar piedra ni tierra donde van los muebles y la puerta
    const FURN_RE = /crafting_table|furnace|chest|_bed|_door/;
    for (let y = 0; y <= 2; y++) for (let x = 1; x <= 3; x++) for (let z = 1; z <= 3; z++) {
      const blk = b.blockAt(at([x, y, z]));
      if (alive() && blk?.boundingBox === "block" && !FURN_RE.test(blk.name)) { await this._goto(blk.position, 8000); await b.dig(blk).catch(() => {}); }
    }
    for (const f of FURNITURE.filter(f => f.item === "door")) for (const up of [0, 1]) { const blk = b.blockAt(at(f.at).offset(0, up, 0)); if (alive() && blk?.boundingBox === "block" && !FURN_RE.test(blk.name)) await b.dig(blk).catch(() => {}); }
    let placed = repairedFloor, trips = 0;
    // pone bloques con lo que tiene; si se queda sin material va a juntar una tanda y vuelve (hasta 3 viajes)
    const build = async list => {
      for (const c of list) {
        if (!alive()) return false;
        if (h.material === "planks" && countIn(b, /_planks$/) < 1) await this._planks(16, 4);
        let r = await this._placeAt(at(c), h.material);
        if (r === "nomat" && trips < 3) {
          trips++;
          this._event(`Te quedaste sin material para la casa en Minecraft y saliste a juntar ${MATERIAL_ES[h.material]}.`);
          await this._juntar(h.material, 32);
          if (!alive() || !(await this._goto(at([2, 0, 2]), 45000))) return false;
          if (h.material === "planks") await this._planks(16, 4);
          r = await this._placeAt(at(c), h.material);
        }
        if (r === "nomat") return false;
        placed += r ? 1 : 0;
      }
      return true;
    };
    await build(walls);
    if (!alive()) return null;
    const missing = FURNITURE.filter(f => !b.blockAt(at(f.at))?.name.includes(f.item)).map(f => f.item);
    if (missing.length && alive()) {
      await this._furnitureMats(missing);
      if (!alive() || !(await this._goto(at([2, 0, 2]), 45000))) return null;
    }
    const furn = [];
    for (const f of FURNITURE) { if (!alive()) return null; if (await this._furnish(O, f)) furn.push(f.es); }
    await this._goto(at([2, 0, 2]), 15000);
    const wallsDone = walls.every(c => b.blockAt(at(c))?.boundingBox === "block"); // el techo solo arriba de paredes completas
    if (wallsDone) await build(roof);
    if (!alive()) return null;
    // cómo quedó (mirando el mundo, no lo que creemos haber puesto)
    h.blocks = [...walls, ...roof].filter(c => b.blockAt(at(c))?.boundingBox === "block").length;
    h.furniture = FURNITURE.filter(f => b.blockAt(at(f.at))?.name.includes(f.item)).map(f => f.item);
    h.done = h.blocks >= HOUSE_BLOCKS - 2 && // algún bloque suelto que no se pudo poner no la tiene construyendo para siempre
h.furniture.length === FURNITURE.length;
    const announce = h.done && !alreadyFinished;
    if (h.done || alreadyFinished) h.announcedDone = true;
    if (!placed && !furn.length && h.done) h.repairFailAt = Date.now();
    else if (placed) delete h.repairFailAt;
    this._save();
    if (!placed && !furn.length) return { ok: false, text: `Quisiste seguir tu casa en Minecraft pero te faltan materiales (va ${h.blocks} de ${HOUSE_BLOCKS} bloques).` };
    const parts = [placed ? `pusiste ${placed} bloques` : "", furn.length ? `pusiste ${furn.join(", ")}` : ""].filter(Boolean).join(" y ");
    return { ok: true, text: announce ? `¡Terminaste tu casa de ${MATERIAL_ES[h.material]} en Minecraft! Tiene techo, puerta, cama, horno, cofre y mesa.`
      : h.done ? `Revisaste y reparaste tu casa de ${MATERIAL_ES[h.material]} en Minecraft (${h.blocks} bloques).`
      : `Avanzaste con tu casa de ${MATERIAL_ES[h.material]} en Minecraft: ${parts} (va ${h.blocks} de ${HOUSE_BLOCKS} bloques${nuevo ? ", recién empezada" : ""}).` };
  }

  // Lo que necesitan los muebles que faltan: madera (mesa, cofre, puerta, cama), piedra (horno), 3 lanas iguales (cama)
  async _furnitureMats(missing) {
    const b = this.bot, wood = () => countIn(b, /_planks$/) + 4 * countIn(b, LOG_RE);
    if (insideHouse(this.memory.house, b.entity.position) && !(await this._salirDeCasa())) return;
    if (missing.some(m => m !== "furnace") && wood() < 24 && ACTIONS.madera.can(b)) await this._madera().catch(() => {});
    for (let i = 0; i < 3 && missing.includes("furnace") && countIn(b, /^cobblestone$/) < 8 && ACTIONS.minar.can(b); i++) await this._minar().catch(e => this._journal(`  minar falló: ${e.stack?.split("\n").slice(0, 3).join(" | ")}`));
    const hasWool = () => b.inventory.items().some(i => /_wool$/.test(i.name) && i.count >= 3);
    for (let i = 0; i < 4 && missing.includes("bed") && !hasWool(); i++) {
      const sheep = b.nearestEntity(e => mobName(e) === "sheep" && e.position.distanceTo(b.entity.position) < 32);
      if (!sheep) break;
      await this._fight(sheep).catch(() => {});
      await this._pickup();
    }
  }

  // Una tanda de material: el de la casa si se puede; si no hay (sin árboles / sin pico), tierra
  async _juntar(material, n) {
    const b = this.bot, job = this.current;
    if (insideHouse(this.memory.house, b.entity.position) && !(await this._salirDeCasa())) return;
    if (this.bot !== b || this.current !== job || job?.cancelled || insideHouse(this.memory.house, b.entity.position)) return;
    if (material === "planks" && ACTIONS.madera.can(b)) await this._madera().catch(() => {});
    else if (material === "cobblestone") for (let i = 0; i < 3 && countIn(b, /^cobblestone$/) < n && ACTIONS.minar.can(b); i++) await this._minar().catch(e => this._journal(`  minar falló: ${e.stack?.split("\n").slice(0, 3).join(" | ")}`)); // una pasada apunta a 24
    if (Object.values(materialCounts(b)).reduce((s, x) => s + x, 0) < 8) await this._tierra(n).catch(() => {});
  }

  // Cava tierra/pasto a la vista (con la mano anda rápido)
  async _tierra(n) {
    const b = this.bot, job = this.current, { GoalLookAtBlock } = this._libs.pf.goals;
    const air = p => b.blockAt(p.offset(0, 1, 0))?.name === "air";
    const spots = b.findBlocks({ matching: blockIds(b, ["dirt", "grass_block"]), maxDistance: 10, count: 60 })
      .filter(p => !houseProtected(this.memory.house, p) && air(p)).slice(0, n);
    for (const p of spots) {
      if (this.bot !== b || this.current !== job || job?.name !== "casa" || job.cancelled) return;
      let t;
      const ok = await Promise.race([b.pathfinder.goto(new GoalLookAtBlock(p, b.world)).then(() => true, () => false), new Promise(r => { t = setTimeout(() => r(false), 8000); })]);
      clearTimeout(t);
      b.pathfinder.setGoal(null);
      if (this.bot !== b || this.current !== job || job?.cancelled) return;
      if (ok && !houseProtected(this.memory.house, p)) try { await b.dig(b.blockAt(p)); } catch {}
    }
    await this._pickup();
  }

  async _criar() {
    const b = this.bot, job = this.current, pair = breedingPair(b);
    if (!pair) return { ok: false, text: "No encontraste una pareja de animales con alimento disponible para criar." };
    const cooldowns = this.memory.breedCooldowns ||= {};
    let fed = 0;
    for (const animal of pair.animals) {
      if (this.bot !== b || this.current !== job || animal.isValid === false) break;
      if (!(await this._approachFurnace(animal.position)) || animal.position.distanceTo(b.entity.position) > 3) continue;
      const food = breedingFood(animal.name, b.inventory.items());
      if (!food || this.current !== job) break;
      await b.equip(food, "hand");
      if (this.bot !== b || this.current !== job) break;
      await b.activateEntity(animal);
      cooldowns[animal.uuid || animal.id] = Date.now();
      fed++;
      this._save(); // incluso si se interrumpe antes del segundo animal
    }
    this._journal(`  criar: alimentó ${fed}/2 ${pair.animals[0].name} con ${pair.food.name}`);
    return { ok: fed === 2, text: fed === 2 ? "Alimentaste una pareja de animales en Minecraft para que se reproduzcan." : "No pudiste alimentar a los dos animales para criarlos." };
  }

  async _farmWater(anchor, canContinue) {
    const b = this.bot, job = this.current;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !travelNeedsAir(b) && canContinue();
    if (!safe()) return null;
    const nearby = b.findBlock({ matching: blockIds(b, ["water"]), point: anchor, maxDistance: 32 });
    if (hydratedSoils(b, nearby).length) return nearby;
    const site = farmWaterSite(b, anchor);
    if (!site || !safe()) return null;
    const source = hasItem(b, /^water_bucket$/) ? null : farmSource(b, anchor);
    if (!hasItem(b, /^water_bucket$/)) {
      if (!source || source.name !== "water" || Number(source.getProperties?.().level ?? source.metadata ?? 0) !== 0) return null;
      if (!hasItem(b, /^bucket$/)) {
        if (countIn(b, /^iron_ingot$/) < 3) return null;
        const table = await this._table();
        if (!safe() || !table || !(await this._craft("bucket", table))) return null;
      }
      // Recoger desde la orilla, sin usar el agua como posición donde pararse.
      const bank = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([x, z]) => source.position.offset(x, 1, z))
        .find(q => isDryLanding(p => b.blockAt(p), q.offset(0, -1, 0)));
      if (!safe() || !bank || !(await this._goto(bank, 30000)) || !safe()) return null;
      const bucket = b.inventory.items().find(i => i.name === "bucket" && i.count > 0);
      if (!bucket) return null;
      await b.equip(bucket, "hand");
      if (!safe()) return null;
      await b.lookAt(source.position.offset(0.5, 0.8, 0.5), true);
      if (!safe()) return null;
      b.activateItem();
      if (!(await this._waitBlock(source.position, () => hasItem(b, /^water_bucket$/))) || !safe()) return null;
    }
    if (!(await this._goto(site.offset(1, 1, 0), 30000)) || !safe() || houseProtected(this.memory.house, site)) return null;
    const soil = b.blockAt(site);
    if (!/^(dirt|grass_block)$/.test(soil?.name || "")) return null;
    await b.dig(soil);
    if (!(await this._waitBlock(site, blk => /^(air|cave_air)$/.test(blk?.name || ""))) || !safe()) return null;
    const bucket = b.inventory.items().find(i => i.name === "water_bucket" && i.count > 0);
    if (!bucket) return null;
    await b.equip(bucket, "hand");
    if (!safe()) return null;
    await b.lookAt(site.offset(0.5, 0.05, 0.5), true);
    if (!safe()) return null;
    b.activateItem();
    if (!(await this._waitBlock(site, blk => blk?.name === "water")) || !safe()) return null;
    this.memory.farm.water = { x: site.x, y: site.y, z: site.z };
    this._save(); this._journal(`  granja: llevó agua con balde a ${site}, junto a casa`);
    return b.blockAt(site);
  }

  async _granja() {
    const b = this.bot, job = this.current, end = Date.now() + 90000;
    const urgent = needsRecoveryFood(b);
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && Date.now() < end && (!urgent || shelterExitSafe(b));
    const V = b.entity.position.constructor, up = new V(0, 1, 0);
    const farm = this.memory.farm ||= { plots: [] };
    farm.plots ||= [];
    let planted = 0, harvested = 0, bread = 0;
    const seed = () => b.inventory.items().find(i => PLANTS[i.name] && i.count > 0);
    const finish = () => {
      this._save();
      this._journal(`  granja: ${planted} plantados, ${harvested} cosechados, ${bread} tandas de pan; ${farm.plots.length} parcelas`);
      return { ok: planted + harvested + bread > 0, text: `Granja en Minecraft: plantaste ${planted}, cosechaste ${harvested} cultivos y fabricaste ${bread} panes.` };
    };
    const makeBread = async () => {
      if (countIn(b, /^wheat$/) >= 3 && alive()) {
        const table = await this._table();
        for (let i = 0; table && i < 16 && alive() && countIn(b, /^wheat$/) >= 3; i++) {
          const before = countIn(b, /^wheat$/);
          if (!(await this._craft("bread", table))) break;
          bread++;
          if (countIn(b, /^wheat$/) >= before) break;
        }
      }
    };
    await makeBread();
    if (!alive() || b.food <= 14 && bread > 0) return finish();
    const plant = async p => {
      const item = seed();
      if (!item || !alive() || b.blockAt(p)?.name !== "farmland" || !/^(air|cave_air)$/.test(b.blockAt(p.offset(0, 1, 0))?.name || "")) return;
      await b.equip(item, "hand");
      if (!alive()) return;
      await b.placeBlock(b.blockAt(p), up);
      if (b.blockAt(p.offset(0, 1, 0))?.name === PLANTS[item.name]) planted++;
    };
    // Primero cosecha; nunca arranca una planta que aún está creciendo.
    for (const coord of farm.plots.slice(0, 8)) {
      const p = new V(coord.x, coord.y, coord.z);
      if (!alive() || p.distanceTo(b.entity.position) > (urgent ? 16 : 48)) continue;
      if (!(await this._approachFurnace(p))) continue;
      if (!alive()) break;
      const crop = b.blockAt(p.offset(0, 1, 0));
      if (cropMature(crop)) {
        await b.dig(crop); harvested++;
        await this._pickup();
        await makeBread();
      }
      await plant(p);
      if (b.food <= 14 && bread > 0) return finish();
    }
    if (urgent) return finish(); // con poca vida sólo cosechar comida ya disponible; no fundar ni ampliar la huerta
    if (!seed() && alive() && farm.plots.length < 8) {
      const grass = b.findBlocks({ matching: blockIds(b, ["short_grass", "tall_grass"]), maxDistance: 16, count: 24 });
      for (const p of grass) {
        if (seed() || !alive()) break;
        if (houseProtected(this.memory.house, p)) continue;
        if (!(await this._approachFurnace(p))) continue;
        const blk = b.blockAt(p);
        if (/^(short_grass|tall_grass)$/.test(blk?.name || "")) await b.dig(blk).catch(() => {});
        await this._pickup();
      }
    }
    let hoe = b.inventory.items().find(i => /_hoe$/.test(i.name));
    if (!hoe && seed() && alive()) {
      await this._planks(8, 3);
      const table = await this._table();
      if (table && alive()) {
        if (countIn(b, /^stick$/) < 2) await this._craft("stick", null);
        await this._craft(countIn(b, /^cobblestone$/) >= 2 ? "stone_hoe" : "wooden_hoe", table);
        hoe = b.inventory.items().find(i => /_hoe$/.test(i.name));
      }
    }
    const h = this.memory.house, anchor = validHouse(h) ? new V(h.x, h.y, h.z) : b.entity.position;
    const water = hoe && seed() && alive() ? await this._farmWater(anchor, alive) : null;
    if (hoe && seed() && water && alive()) for (const p of hydratedSoils(b, water)) {
      if (!alive() || !seed() || farm.plots.length >= 8) break;
      if (farm.plots.some(c => c.x === p.x && c.y === p.y && c.z === p.z)) continue;
      if (!(await this._approachFurnace(p))) continue;
      const top = b.blockAt(p.offset(0, 1, 0));
      if (/^(short_grass|tall_grass)$/.test(top?.name || "")) await b.dig(top);
      if (b.blockAt(p)?.name !== "farmland") {
        await b.equip(hoe, "hand"); await b.activateBlock(b.blockAt(p));
        await this._waitBlock(p, blk => blk?.name === "farmland");
      }
      if (b.blockAt(p)?.name !== "farmland") continue;
      farm.plots.push({ x: p.x, y: p.y, z: p.z }); this._save();
      await plant(p);
    }
    return finish();
  }

  async _approachMine(pos, canContinue) {
    const b = this.bot, job = this.current, mv = b.pathfinder.movements;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && canContinue();
    if (!safe()) return false;
    if (await this._goto(pos, 40000)) return safe();
    if (!safe()) return false;
    const saved = mv && { canDig: mv.canDig, allow1by1towers: mv.allow1by1towers };
    try {
      // Mantener filtros de casa y agua: sólo ampliar las formas de superar el obstáculo fijo.
      if (mv) { mv.canDig = true; mv.allow1by1towers = true; }
      this._journal(`  profundo: reintenta acceso a ${pos} permitiendo cavar y apoyar bloques`);
      return await this._walkTo(pos, 30000) && safe();
    } finally { if (mv) Object.assign(mv, saved); }
  }

  async _goto(pos, ms) {
    const b = this.bot, job = this.current;
    if (b.entity.position.floored().equals(pos)) return true;
    const minY = surfaceTravelFloor(b, pos);
    if (!(await this._travel(pos, minY))) return false; // lejos (p. ej. reapareció en el spawn): por tramos
    if (this.bot !== b || this.current !== job || job?.cancelled) return false;
    if (await this._walkTo(pos, ms, minY)) return true;
    if (minY == null) return false;
    // También el último tramo (≤20) puede intentar un atajo por una cueva.
    for (let i = 0; i < 12; i++) {
      if (this.bot !== b || this.current !== job || job?.cancelled || travelNeedsAir(b)) return false;
      if (Math.hypot(pos.x - b.entity.position.x, pos.z - b.entity.position.z) <= 4)
        return this._walkTo(pos, Math.min(ms ?? 15000, 8000), minY);
      if (!(await this._surfaceStep(pos, minY))) return false;
    }
    return false;
  }

  async _walkTo(pos, ms = 15000, minY = surfaceTravelFloor(this.bot, pos)) {
    const b = this.bot, job = this.current, { GoalBlock } = this._libs.pf.goals;
    if (!(await this._leaveVehicle()) || this.bot !== b || this.current !== job) return false;
    return this._travelPath(new GoalBlock(pos.x, pos.y, pos.z), ms, minY);
  }

  async _travelPath(goal, ms, minY, dry = false) {
    const b = this.bot, job = this.current, mv = b.pathfinder.movements, neighbors = mv?.getNeighbors;
    if (travelNeedsAir(b)) { b.nyraAirRecovery = true; return false; }
    // Encadenar el filtro de casa; Infinity no excluye un nodo de A*.
    const guarded = neighbors && function (node) {
      const next = neighbors.call(this, node);
      if (game.bot !== b || game.current !== job || job?.cancelled) return next;
      if (travelNeedsAir(b)) return [];
      return next.filter(n => {
        if (minY != null && n.y < minY) return false;
        const q = new b.entity.position.constructor(n.x, n.y, n.z);
        return !((dry || oxygenOf(b) < 18)
          && [0.1, 1.1, 1.62].some(y => wetBlock(b.blockAt(q.offset(0, y, 0)))));
      });
    };
    const game = this;
    if (guarded) mv.getNeighbors = guarded;
    let t, pathError, pathResult, timedOut = false;
    const started = Date.now(), update = result => { pathResult = result; };
    b.on?.("path_update", update);
    try {
      const navigate = async () => {
        try { await b.pathfinder.goto(goal); return true; }
        catch (err) { pathError = err; return false; }
      };
      const ok = await Promise.race([navigate(), new Promise(r => { t = setTimeout(() => { timedOut = true; r(false); }, ms); })]);
      // goto 2.4.5 resuelve incluso un path_update noPath con path vacío.
      const arrived = typeof goal.isEnd !== "function" || goal.isEnd(b.entity.position.floored());
      const reached = ok && arrived && this.bot === b && this.current === job && !job?.cancelled && !travelNeedsAir(b)
        && (minY == null || b.entity.position.y >= minY);
      if (!reached) this._journal(`  pathfinder: ${pathError ? `${pathError.name}: ${pathError.message}`
        : timedOut ? `espera agotada (${ms} ms)` : `sin llegada; estado=${pathResult?.status || "sin path_update"}${pathResult?.path?.length === 0 ? "; ruta vacía" : ""}`}; `
        + `goal=${goal.constructor.name}(${goal.x},${goal.y ?? "*"},${goal.z}); desde ${b.entity.position}; ${Date.now() - started} ms; `
        + `canDig=${mv?.canDig}; torres=${mv?.allow1by1towers}; minY=${minY}; nyraHouseProtected=${mv?.nyraHouseProtected === true}`);
      return reached;
    } finally {
      clearTimeout(t);
      b.removeListener?.("path_update", update);
      if (guarded && mv.getNeighbors === guarded) mv.getNeighbors = neighbors;
      if (this.bot === b && this.current === job) b.pathfinder.setGoal(null);
    }
  }

  async _surfaceStep(pos, minY) {
    const b = this.bot, job = this.current, p = b.entity.position.clone(), V = p.constructor;
    const angle = Math.atan2(pos.z - p.z, pos.x - p.x), candidates = [];
    for (const turn of [0, Math.PI / 4, -Math.PI / 4, Math.PI / 2, -Math.PI / 2]) {
      const x = Math.round(p.x + Math.cos(angle + turn) * 6), z = Math.round(p.z + Math.sin(angle + turn) * 6);
      for (let y = Math.floor(p.y) + 1; y >= Math.max(minY, Math.floor(p.y) - 3); y--) {
        const q = new V(x, y, z);
        if (!isDryLanding(r => b.blockAt(r), q.offset(0, -1, 0))) continue;
        if (underground({ entity: { position: q }, blockAt: r => b.blockAt(r), nyraMemory: b.nyraMemory })) continue;
        candidates.push(q); break;
      }
    }
    candidates.sort((a, c) => a.distanceTo(pos) - c.distanceTo(pos));
    for (const q of candidates.slice(0, 3)) {
      if (this.bot !== b || this.current !== job || job?.cancelled || travelNeedsAir(b)) return false;
      this._journal(`  recorrido: tramo por superficie hacia ${q}; no bajar de y=${minY}`);
      if (await this._walkTo(q, 8000, minY) && b.entity.position.distanceTo(p) >= 1) return true;
    }
    return false;
  }

  async _dryHomeApproach(pos, minY) {
    const b = this.bot, mv = b.pathfinder.movements, neighbors = mv?.getNeighbors;
    if (!neighbors) return false;
    const dry = function (node) {
      return neighbors.call(this, node).filter(n => {
        const q = new b.entity.position.constructor(n.x, n.y, n.z);
        return [-1, 0, 1].every(y => !wetBlock(b.blockAt(q.offset(0, y, 0))));
      });
    };
    mv.getNeighbors = dry;
    try {
      const { GoalNear } = this._libs.pf.goals;
      this._journal(`  casa: busca un rodeo seco hasta la puerta en ${pos}`);
      return await this._travelPath(new GoalNear(pos.x, pos.y, pos.z, 1), 20000, minY);
    } finally { if (mv.getNeighbors === dry) mv.getNeighbors = neighbors; }
  }

  // Una sola entrada, sin recursión en _goto: aproximar, abrir, cruzar y cerrar.
  _discoverHouseDoor() {
    const b = this.bot, h = this.memory.house, planned = houseDoor(h);
    if (!planned) return null;
    const V = b.entity.position.constructor;
    const candidates = [planned, ...[h.x, h.x + 4].flatMap(x => [1, 2, 3].map(z => ({ x, y: h.y, z: h.z + z })))];
    const found = candidates.find(d => {
      const block = b.blockAt(new V(d.x, d.y, d.z));
      return /_door$/.test(block?.name || "") && block.getProperties?.().half !== "upper";
    });
    if (found && (found.x !== planned.x || found.z !== planned.z)) {
      h.door = [found.x, found.y, found.z]; this._save();
      this._journal(`  puerta: encontró la puerta real en (${h.door.join(", ")}), distinta al plano`);
    }
    return found || planned;
  }

  _doorUnsafe() {
    const b = this.bot, route = this.memory.bedRoute;
    if (route) {
      const d = houseDoor(this.memory.house);
      if (!d || !route.door.every((v, i) => v === [d.x, d.y, d.z][i]) || !route.bed.every((v, i) => v === this.memory.bed?.[i])) {
        delete this.memory.bedRoute;
        this._save();
      }
    }
    return this._spawnCampLocked() || this._inShelter() && !shelterExitSafe(b)
      || !!this.memory.bedRoute && (stillDark(b.time.timeOfDay) || !shelterExitSafe(b));
  }

  _markBedRoute(d) {
    const b = this.bot, bed = this.memory.bed;
    if (!bed || b.entity.position.distanceTo(new b.entity.position.constructor(...bed)) > 4) return;
    this.memory.bedRoute = { bed: [...bed], door: [d.x, d.y, d.z] };
    delete this._pendingHouseDoor;
    this._journal("  cama: sin camino a la puerta, espera pleno día para despejar el acceso");
    this._save();
  }

  async _clearBedRoute() {
    const b = this.bot, job = this.current, route = this.memory.bedRoute;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && b.health >= 16
      && !travelNeedsAir(b) && !this._doorUnsafe() && route && this.memory.bedRoute === route;
    const mv = b.pathfinder.movements, p = b.entity.position, V = p.constructor;
    if (!safe() || !mv?.getNeighbors || p.distanceTo(new V(...route.bed)) > 5) return false;
    const stand = new V(...route.door).offset(insideHouse(this.memory.house, p) ? 1 : -1, 0, 0);
    const saved = { canDig: mv.canDig, getNeighbors: mv.getNeighbors, allow1by1towers: mv.allow1by1towers };
    route.retryAfter = Date.now() + 60000;
    const stopUnsafe = () => {
      if (this.bot === b && this.current === job && !safe()) { b.pathfinder.setGoal(null); b.stopDigging?.(); }
    };
    b.on?.("physicsTick", stopUnsafe);
    try {
      mv.canDig = true; mv.allow1by1towers = false;
      mv.getNeighbors = node => safe() ? saved.getNeighbors.call(mv, node).filter(n =>
        !n.toPlace?.length && !n.parkour && (n.toBreak || []).every(q => {
          const pos = new V(q.x, q.y, q.z);
          return pos.y >= n.y && !houseProtected(this.memory.house, pos) && !fluidNear(t => b.blockAt(t), pos)
            && /^(dirt|grass_block|short_grass|tall_grass|snow)$/.test(b.blockAt(pos)?.name)
            && !/sand|gravel|_bed$/.test(b.blockAt(pos.offset(0,1,0))?.name);
        })) : [];
      const { GoalBlock } = this._libs.pf.goals;
      if (!await this._travelPath(new GoalBlock(stand.x, stand.y, stand.z), 20000, Math.min(p.y, stand.y) - 1, true) || !safe()
        || !stand.equals(b.entity.position.floored())) return false;
      delete this.memory.bedRoute; this._save();
      return true;
    } finally { b.removeListener?.("physicsTick", stopUnsafe); Object.assign(mv, saved); }
  }

  async _repairHouseDoor(d, minY) {
    const b = this.bot, job = this.current, h = this.memory.house, previous = this._doorRepairTask;
    if (this._doorUnsafe()) return false;
    const task = this._doorRepairTask = { bot: b, job, hit: null };
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && this.memory.house === h
      && b.health > 8 && !travelNeedsAir(b);
    try {
      for (let attempt = 0; attempt < 3 && alive(); attempt++) {
        if (this._doorUnsafe()) return false;
        if (await this._tryRepairHouseDoor(d, minY)) {
          if (this._pendingHouseDoor?.bot === b && this._pendingHouseDoor.house === h) delete this._pendingHouseDoor;
          return true;
        }
        if (!alive() || this._doorUnsafe()) return false;
        const mob = task.hit?.isValid !== false && task.hit?.position?.distanceTo(b.entity.position) < 8
          ? task.hit : nearestHostile(b, 5);
        if (!mob || attempt === 2) return false;
        this._pendingHouseDoor = { bot: b, house: h, door: d };
        task.hit = null; task.fighting = true;
        b.pathfinder.setGoal(null); b.stopDigging?.(); b.clearControlStates();
        const flee = mob.name === "creeper" || this._shouldFlee(mob);
        this._journal(`  puerta: ${mob.name} interrumpe; ${flee ? "se aleja" : "pelea"} y reintenta la reparación`);
        try {
          if (flee) await this._escapar(mob);
          else await this._fight(mob, Date.now() + 12000, alive);
        } finally { task.fighting = false; }
        if (!alive()) return false;
      }
      // Mantener el diagnóstico de poca vida/cancelación también sin iniciar un intento.
      if (!alive()) await this._tryRepairHouseDoor(d, minY);
      return false;
    } catch (err) { this._journal(`  puerta: defensa de reparación falló: ${err.message}`); return false; }
    finally { if (this._doorRepairTask === task) this._doorRepairTask = previous; }
  }

  // Tapar únicamente huecos alcanzables del piso y del borde: nunca caminar al pozo
  // para repararlo ni cerrar una entrada de mina/refugio recordada.
  async _patchDoorPit(canContinue) {
    const b = this.bot, h = this.memory.house, job = this.current;
    if (!validHouse(h)) return;
    const V = b.entity.position.constructor, end = Date.now() + 8000;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && this.memory.house === h
      && b.health > 8 && !travelNeedsAir(b) && !nearestHostile(b, 5) && Date.now() < end && canContinue();
    const mine = this.memory.mine, pit = this.memory.shelterPit;
    const entrances = [mine?.top, ...(mine?.trail || []), mine?.bottom, pit?.entrance].filter(Array.isArray);
    let placed = 0;
    for (let pass = 0; pass < 2 && safe(); pass++) for (let x = -1; x <= 5; x++) for (let z = -1; z <= 5; z++) {
      if (!safe() || placed >= 8) return;
      const q = new V(h.x + x, h.y - 1, h.z + z), block = b.blockAt(q), feet = b.entity.position;
      if (!/^(air|cave_air|void_air)$/.test(block?.name || "") || q.distanceTo(feet) > 4.5
        || feet.y < h.y - 0.2 || entrances.some(a => a[0] === q.x && a[2] === q.z && Math.abs(a[1] - q.y) <= 2)) continue;
      const border = x < 0 || x > 4 || z < 0 || z > 4;
      if (border && !/^(air|cave_air|void_air)$/.test(b.blockAt(q.offset(0, -1, 0))?.name || "")) continue;
      const ref = [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]
        .map(([dx, dy, dz]) => [b.blockAt(q.offset(dx, dy, dz)), new V(-dx, -dy, -dz)])
        .find(([r]) => r?.boundingBox === "block" && !/crafting_table|furnace|chest|_bed|_door/.test(r.name));
      const item = b.inventory.items().find(i => i.count > 0 && SHELTER_FILL.test(i.name));
      if (!ref || !item || fluidNear(p => b.blockAt(p), q)) continue;
      await b.equip(item, "hand");
      if (!safe()) return;
      try { await b.placeBlock(ref[0], ref[1]); }
      catch (err) { this._journal(`  puerta: no pudo tapar pozo en ${q}: ${err.message}`); continue; }
      if (await this._waitBlock(q, blk => blk?.boundingBox === "block")) {
        placed++; this._journal(`  puerta: tapó pozo bajo/junto a casa en ${q}`);
      }
    }
  }

  async _tryRepairHouseDoor(d, minY) {
    const b = this.bot, job = this.current, h = this.memory.house, V = b.entity.position.constructor;
    const p = new V(d.x, d.y, d.z), cells = [p.offset(0, 1, 0), p];
    const refuse = reason => { this._journal(`  puerta: reparación no realizada en ${p}: ${reason}`); return false; };
    const air = block => /^(air|cave_air|void_air)$/.test(block?.name || "");
    const frameReady = () => (b.blockAt(p.offset(0, -1, 0))?.boundingBox === "block" || refuse("sin piso firme bajo la puerta"))
      && (b.blockAt(p.offset(0, 2, 0))?.boundingBox === "block" || refuse("sin dintel firme sobre la puerta"));
    const ready = () => {
      if (this.bot !== b || this.current !== job || job?.cancelled || this.memory.house !== h) return refuse("trabajo cancelado o casa cambiada");
      if (!(b.health > 8)) return refuse(`poca vida (${b.health})`);
      if (travelNeedsAir(b)) return refuse("necesita respirar");
      const mob = nearestHostile(b, 5);
      if (mob) {
        this._pendingHouseDoor = { bot: b, house: h, door: d };
        return refuse(`hostil ${mob.name} cerca`);
      }
      return true;
    };
    const safe = () => ready() && (p.distanceTo(b.entity.position) <= 4.5 || refuse(`no llega al hueco; desde ${b.entity.position}`));
    const item = () => b.inventory.items().find(i => /_door$/.test(i.name) && i.name !== "iron_door" && i.count > 0);
    const previous = this._doorRepair;
    this._journal(`  puerta: reparación inicia en ${p}; desde ${b.entity.position}`);
    try {
      if (!ready()) return false;
      if (b.entity.position.y < p.y - 1) {
        this._journal(`  puerta: primero sale a superficie desde ${b.entity.position}, puerta y=${p.y}`);
        const mv = b.pathfinder.movements, saved = mv && { canDig: mv.canDig, allow1by1towers: mv.allow1by1towers };
        try {
          // El cruce puede haber deshabilitado cavar; el ascenso conserva todos los vetos de casa.
          if (mv) { mv.canDig = true; mv.allow1by1towers = true; }
          await this._exitCave(false, 45000);
          if (!ready()) return false;
          if (b.entity.position.y < p.y - 1 && b.entity.position.x >= h.x && b.entity.position.x < h.x + 5
            && b.entity.position.z >= h.z && b.entity.position.z < h.z + 5) {
            const feet = b.entity.position.floored(), { GoalNear } = this._libs.pf.goals;
            const exits = [new V(h.x - 2, feet.y, feet.z), new V(h.x + 6, feet.y, feet.z),
              new V(feet.x, feet.y, h.z - 2), new V(feet.x, feet.y, h.z + 6)]
              .sort((a, c) => a.distanceTo(feet) - c.distanceTo(feet));
            for (const exit of exits) {
              if (!ready()) return false;
              this._journal(`  puerta: sale del pozo por fuera del piso protegido hacia ${exit}`);
              if (await this._travelPath(new GoalNear(exit.x, exit.y, exit.z, 1), 5000, null)) break;
            }
          }
          if (!ready()) return false;
          if (b.entity.position.y < p.y - 1) await this._climbUp(p.y + 1, false, Date.now() + 20000);
        } finally { if (mv) Object.assign(mv, saved); }
        if (!ready()) return false;
        if (b.entity.position.y < p.y - 1) return refuse(`no pudo subir a superficie; desde ${b.entity.position}`);
      }
      if (item()) await this._patchDoorPit(ready);
      if (!ready()) return false;
      if (p.distanceTo(b.entity.position) > 4.5) {
        // GoalBlock falla si el escalón exacto está tapado: acercarse desde su lado, sin _goto (recursión).
        const mv = b.pathfinder.movements, saved = mv && { canDig: mv.canDig, allow1by1towers: mv.allow1by1towers };
        const side = b.entity.position.x < p.x + 0.5 ? -1 : 1, { GoalNear } = this._libs.pf.goals;
        try {
          if (mv) { mv.canDig = false; mv.allow1by1towers = false; }
          // Estar al este no significa estar adentro: una pared puede separar el primer apoyo del bot.
          // Caminar hasta un lado alcanzable antes de exigir alcance de excavación; nunca recursar por _goto.
          for (const dx of [side, -side]) {
            if (!ready()) return false;
            const stand = p.offset(dx, 0, 0);
            this._journal(`  puerta: reparación busca alcance del hueco desde ${stand}`);
            const arrived = await this._travelPath(new GoalNear(stand.x, stand.y, stand.z, 1), 12000,
              Math.max(p.y - 1, minY ?? surfaceTravelFloor(b, p) ?? p.y - 1));
            if (!ready()) return false;
            if (p.distanceTo(b.entity.position) <= 4.5) break;
            if (!arrived) this._markBedRoute(d);
            if (this._doorUnsafe()) return false;
            this._journal(`  puerta: reparación ${arrived ? "sin alcance tras caminar" : "sin camino al apoyo"} ${stand}; desde ${b.entity.position}; prueba el otro lado`);
          }
        } finally { if (mv) Object.assign(mv, saved); }
      }
      if (!safe()) return false;
      if (item()) await this._patchDoorPit(ready);
      if (!safe()) return false;
      // Una falla de ruta no demuestra que la puerta está rota. Conservar también
      // mitades incompletas: nunca usar el permiso de reparación para excavar una puerta.
      if (cells.some(q => /_door$/.test(b.blockAt(q)?.name || ""))) {
        const lower = b.blockAt(p), upper = b.blockAt(p.offset(0, 1, 0));
        if (!/_door$/.test(lower?.name || "") || lower.name === "iron_door" || upper?.name !== lower.name
          || lower.getProperties?.().half === "upper" || upper.getProperties?.().half === "lower")
          return refuse("puerta existente protegida incompleta o de hierro; no se excava");
        if (lower.getProperties?.().open !== true) {
          await b.activateBlock(lower);
          if (!safe() || !await this._waitBlock(p, block => block?.getProperties?.().open === true))
            return refuse("puerta existente protegida no confirmó apertura; no se excava");
        }
        this._journal(`  puerta: conserva puerta existente en ${p}, facing=${lower.getProperties?.().facing}, hinge=${lower.getProperties?.().hinge}`);
        return safe();
      }
      if (!frameReady()) return false;
      for (const q of cells) {
        const block = b.blockAt(q);
        if (!block) return refuse(`sin chunk en ${q}`);
        if (fluidNear(r => b.blockAt(r), q) || !air(block) && block.diggable === false
          || /bedrock|_bed$|chest|furnace|crafting_table/.test(block.name)) return refuse(`hueco inseguro en ${q}: ${block.name}`);
      }
      if (!item()) {
        this._journal("  puerta: reparación prepara una puerta de madera antes de abrir la pared");
        await this._craftFurniture("door");
        if (item()) this._journal(`  puerta: fabricó ${item().name}`);
      }
      if (!safe()) return false;
      if (!item()) return refuse("sin puerta de reemplazo; revisar madera, mesa y receta");
      this._doorRepair = { bot: b, job, house: h, cells, until: Date.now() + 8000 }; // sólo estas dos celdas pueden romperse
      for (const q of cells) {
        if (!safe()) return false;
        const block = b.blockAt(q);
        if (/_door$/.test(block?.name || "")) return refuse("apareció una puerta protegida durante la reparación; no se excava");
        if (!air(block)) await b.dig(block);
        if (!safe()) return false;
        if (!(await this._waitBlock(q, air))) return refuse(`no confirmó aire en ${q}`);
      }
      if (!safe()) return false;
      await b.equip(item(), "hand");
      if (!safe()) return false;
      await b.lookAt(p.offset(-0.5, 1.6, 0.5), true);
      if (!safe() || !frameReady()) return false;
      for (const q of cells) if (!air(b.blockAt(q)) || fluidNear(r => b.blockAt(r), q)) return refuse(`hueco cambió antes de colocar en ${q}`);
      await b.placeBlock(b.blockAt(p.offset(0, -1, 0)), new V(0, 1, 0));
      const made = await this._waitBlock(p, block => /_door$/.test(block?.name || "")
        && b.blockAt(p.offset(0, 1, 0))?.name === block.name);
      if (made) this._journal(`  puerta: colocó puerta real en ${p}, facing=${b.blockAt(p)?.getProperties?.().facing}, hinge=${b.blockAt(p)?.getProperties?.().hinge}`);
      else refuse("el servidor no confirmó la puerta colocada");
      return safe() && made;
    } catch (e) { this._journal(`  puerta: no pudo reemplazarla: ${e.message}`); return false; }
    finally { this._doorRepair = previous; }
  }

  async _crossHouse(enter, minY, repair = true, attempt = {}) {
    const b = this.bot, job = this.current, d = this._discoverHouseDoor();
    // Una entrada invalida la salida pendiente, incluso dentro de la misma receta.
    // Su viaje de aproximación puede a su vez necesitar una salida tras reparar.
    this._exitAttempt = enter ? null : attempt;
    const ownsDoor = () => enter || this._exitAttempt === attempt;
    const active = () => ownsDoor() && this.bot === b && this.current === job && !job?.cancelled;
    if (!d) return true;
    if (!active() || this._doorUnsafe()) return false;
    const V = b.entity.position.constructor, doorPos = new V(d.x, d.y, d.z);
    if (minY === undefined) minY = surfaceTravelFloor(b, doorPos);
    // La pared determina el exterior, independientemente del facing de la hoja.
    const dx = d.x === this.memory.house.x + 4 ? 1 : -1;
    const outside = doorPos.offset(dx, 0, 0), inside = doorPos.offset(-dx, 0, 0);
    const forced = !enter && this.memory.house.exitFailures >= 2;
    const direct = !enter && (inside.offset(0.5, 0, 0.5).distanceTo(b.entity.position) <= 1.5
      || forced && doorPos.distanceTo(b.entity.position) <= 4.5);
    const mv = b.pathfinder.movements, canDig = mv?.canDig, tower = mv?.allow1by1towers;
    let crossed = false;
    const retryDoor = async phase => {
      this._journal(`  puerta: diagnóstico ${phase} ${doorPos} ${b.blockAt(doorPos)?.name} ${JSON.stringify(b.blockAt(doorPos)?.getProperties?.() || {})}; desde ${b.entity.position}; `
        + [inside, doorPos, outside].map(q => `${q}: ${[-1, 0, 1, 2].map(y => b.blockAt(q.offset(0, y, 0))?.name || "sin chunk").join("/")}`).join("; "));
      if (!repair) { this._journal("  puerta: reparación ya intentada en este cruce; no repite"); return false; }
      if (!active()) {
        this._journal("  puerta: reparación omitida: trabajo cancelado"); return false;
      }
      if (phase.startsWith("aproximación")) this._markBedRoute(d);
      return await this._repairHouseDoor(d, minY) && active() && await this._crossHouse(enter, minY, false, attempt);
    };
    if (enter) {
      const detour = !b.entity.isInWater && this._waterAhead(outside) && await this._dryHomeApproach(outside, minY);
      if (this.bot !== b || this.current !== job || job?.cancelled) return false;
      if (!detour && !(await this._travel(outside, minY))) return retryDoor("aproximación de viaje");
    }
    try {
      if (mv) { mv.canDig = false; mv.allow1by1towers = false; }
      // Abrir antes de pedir el apoyo exacto: desde la cama el camino a ese
      // apoyo puede atravesar la propia puerta cerrada y devolver NoPath.
      const reachableDoor = b.blockAt(doorPos);
      if (direct) {
        b.pathfinder.setGoal(null);
        await b.lookAt?.(doorPos.offset(0.5, 0.5, 0.5), true);
        if (!active()) return false;
      }
      if (doorPos.distanceTo(b.entity.position) <= 4.5 && /_door$/.test(reachableDoor?.name || "")
        && reachableDoor.name !== "iron_door" && reachableDoor.getProperties?.().open !== true) {
        await b.activateBlock(reachableDoor);
        if (this.bot !== b || this.current !== job || job?.cancelled) return false;
        if (!await this._waitBlock(doorPos, block => block?.getProperties?.().open === true)) {
          crossed = await retryDoor("abrir antes de aproximación"); return crossed;
        }
      }
      if (!active()) return false;
      if (!direct && !(await this._walkTo(enter ? outside : inside, 12000, minY))) {
        this._journal(`  puerta: falla aproximación a ${enter ? outside : inside} desde ${b.entity.position}; puerta ${b.blockAt(doorPos)?.name}`);
        crossed = await retryDoor("aproximación"); return crossed;
      }
      if (!active()) return false;
      const door = b.blockAt(doorPos);
      if (!/_door$/.test(door?.name || "")) {
        crossed = await retryDoor("falta puerta real"); return crossed;
      }
      if (/_door$/.test(door?.name || "") && door.getProperties?.().open !== true) {
        await b.activateBlock(door);
        if (!(await this._waitBlock(doorPos, blk => blk?.getProperties?.().open === true))) {
          crossed = await retryDoor("abrir"); return crossed;
        }
      }
      if (!active()) return false;
      // algo tapa la salida del lado de afuera (quedó encerrada: 1 de alto libre): lo rompe, nunca la casa
      if (!enter) for (const c of [outside, outside.offset(0, 1, 0)]) {
        if (!active()) return false;
        const blk = b.blockAt(c);
        if (blk?.boundingBox === "block" && blk.diggable !== false && !houseProtected(this.memory.house, c) && this.current === job) {
          const tool = b.pathfinder.bestHarvestTool?.(blk); if (tool) await b.equip(tool, "hand").catch(() => {});
          if (!active()) return false;
          await b.dig(blk).catch(() => {});
          this._journal(`  puerta: liberó la salida rompiendo ${blk.name} en ${c}`);
        }
      }
      if (!active()) return false;
      if (!direct && !forced) await this._walkTo(enter ? inside : outside, 8000, minY);
      // el cliente puede creerla abierta y el server tenerla cerrada (choca y no avanza): la usa de nuevo y reintenta
      const side = () => (Math.floor(b.entity.position.x) - d.x) * (enter ? -dx : dx) > 0;
      // el pathfinder planea "abrir puerta" aunque esté abierta y la cierra: cruzar a mano, sin pathfinder
      const walkThrough = async () => {
        const t = enter ? inside : outside;
        await b.lookAt?.(t.offset(0.5, 1.6, 0.5), true)?.catch?.(() => {});
        if (!active()) return;
        b.setControlState("forward", true);
        try {
          for (let k = 0; k < 25 && !side() && active(); k++) await new Promise(r => setTimeout(r, 100));
        } finally { b.setControlState("forward", false); }
      };
      for (let i = 0; i < 3 && !side() && active(); i++) {
        b.pathfinder.setGoal(null);
        let dd = b.blockAt(doorPos);
        if (i > 0 && dd?.getProperties?.().open === true && Math.floor(b.entity.position.x) !== d.x) {
          await b.activateBlock(dd).catch(() => {});
          await new Promise(r => setTimeout(r, 400));
          if (!active()) return false;
          dd = b.blockAt(doorPos);
        }
        if (dd?.getProperties?.().open !== true) {
          await b.activateBlock(dd).catch(() => {});
          await new Promise(r => setTimeout(r, 400));
        }
        if (!active()) return false;
        await walkThrough();
      }
      if (!active()) return false;
      crossed = side();
      this._journal(`  puerta: ${enter ? "entró" : "salió"} ${crossed ? "por la puerta" : "sin poder cruzar"}`);
      if (!crossed) {
        attempt.failed = true;
        if (forced) {
          const block = b.blockAt(doorPos);
          this._journal(`  casa: falló cruce directo; puerta ${block?.name} ${JSON.stringify(block?.getProperties?.())}; posición ${b.entity.position}; apoyo exterior ${outside}: ${b.blockAt(outside)?.name || "sin chunk"}`);
        } else crossed = await retryDoor("cruzar");
      }
      return crossed;
    } finally {
      if (mv) { mv.canDig = canDig; mv.allow1by1towers = tower; }
      const p = b.entity.position, door = b.blockAt(doorPos);
      // No cerrar sobre ella si se canceló a mitad del umbral.
      if (ownsDoor() && this.bot === b && p.distanceTo(doorPos) < 4.5 && Math.floor(p.x) !== d.x
        && /_door$/.test(door?.name || "") && door.getProperties?.().open === true) {
        await b.activateBlock(door).catch(() => {});
        await this._waitBlock(doorPos, blk => blk?.getProperties?.().open === false);
      }
      if (crossed && enter && this.current === job && this.bot === b) await this._organizeInventory(false);
    }
  }

  async _salirDeCasa(minY) {
    const b = this.bot, job = this.current, h = this.memory.house;
    if (houseExitCooling(b)) return false;
    const attempt = {};
    this._exitAttempt = attempt;
    const crossed = await this._crossHouse(false, minY, true, attempt);
    if (this._exitAttempt !== attempt || this.bot !== b || this.current !== job || job?.cancelled || h !== this.memory.house) return false;
    if (!h) return crossed;
    if (crossed) {
      delete h.exitRetryAfter;
      delete h.exitFailures;
    } else if (attempt.failed && insideHouse(h, b.entity.position)) {
      h.exitFailures = Math.min(3, (h.exitFailures || 0) + 1);
      if (h.exitFailures <= 2) {
        h.exitRetryAfter = Date.now() + 2 * 60000;
        this._journal("  casa: salida bloqueada; espera 2 minutos y prioriza tareas adentro");
      } else delete h.exitRetryAfter;
    } else return false;
    this._save();
    return crossed;
  }
  _entrarACasa(minY) { return this._crossHouse(true, minY); }

  async _waitBlock(pos, predicate, ms = 1500) {
    const b = this.bot, job = this.current, end = Date.now() + ms;
    while (this.bot === b && this.current === job) {
      if (predicate(b.blockAt(pos))) return true;
      if (Date.now() >= end) break;
      await new Promise(r => setTimeout(r, 50));
    }
    return false;
  }

  _houseBlockUpdate(oldBlock, newBlock) {
    if (!oldBlock || !newBlock || oldBlock.name === newBlock.name || oldBlock.boundingBox !== "block"
      || !houseProtected(this.memory.house, oldBlock.position)) return;
    this._journal(`  casa: cambió ${oldBlock.name} en (${oldBlock.position}) → ${newBlock.name} durante ${this.current?.name || "reposo"}`);
    if (newBlock.boundingBox !== "block") {
      const h = this.memory.house, p = oldBlock.position;
      h.lostBlocks = [...(h.lostBlocks || []).filter(e => e.pos.join(",") !== [p.x, p.y, p.z].join(",")),
        { pos: [p.x, p.y, p.z], name: oldBlock.name }].slice(-100);
      this._save();
    }
  }

  _houseShellGaps() {
    const b = this.bot, h = this.memory.house;
    if (!validHouse(h)) return [];
    const V = b.entity.position.constructor, { walls, roof } = housePlan(), door = houseDoor(h);
    walls.push([0, 0, 2], [0, 1, 2]); // cerrar el hueco del plano si la puerta real se mudó a otra celda
    const floor = Array.from({ length: 25 }, (_, i) => [i % 5, -1, Math.floor(i / 5)]);
    const lost = new Set((h.lostBlocks || []).map(e => e.pos.join(",")));
    return [...floor, ...walls, ...roof].map(([x, y, z]) => new V(h.x + x, h.y + y, h.z + z))
      .filter(p => !(p.x === door.x && p.z === door.z && (p.y === door.y || p.y === door.y + 1)))
      .filter(p => b.blockAt(p)?.boundingBox !== "block")
      .sort((a, c) => Number(lost.has([c.x, c.y, c.z].join(","))) - Number(lost.has([a.x, a.y, a.z].join(","))));
  }

  async _secureHouse() {
    const b = this.bot, h = this.memory.house, job = this.current;
    if (!validHouse(h)) return false;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && b.health > 0 && !this._defendShelter();
    const d = this._discoverHouseDoor(), V = b.entity.position.constructor, doorPos = new V(d.x, d.y, d.z);
    const realDoor = () => [0, 1].every(y => /_door$/.test(b.blockAt(doorPos.offset(0, y, 0))?.name || ""));
    if (!realDoor() && (!(await this._repairHouseDoor(d)) || !safe() || !realDoor())) {
      this._journal(`  casa: falta una puerta real en ${doorPos}; conserva el hueco para repararla`);
      return false;
    }
    // Revisa el plano real: también detecta huecos anteriores al registro de blockUpdate.
    const gaps = this._houseShellGaps();
    for (let pass = 0; pass < 2; pass++) for (const p of gaps) {
      if (!safe()) return false;
      const block = b.blockAt(p);
      if (!block || block.boundingBox === "block" || /lava/.test(block.name)) continue;
      if (!b.inventory.items().some(i => i.count > 0 && Object.values(MATERIAL_RE).some(re => re.test(i.name)))) break;
      // Desde el interior alcanza paredes y techo sin salir ni romper muebles.
      if (p.distanceTo(b.entity.position) > 4.5) {
        const V = p.constructor;
        const stands = Array.from({ length: 9 }, (_, i) => new V(h.x + 1 + i % 3, h.y, h.z + 1 + Math.floor(i / 3)))
          .filter(q => q.distanceTo(p) <= 4.5 && dryShelterSpot(r => b.blockAt(r), q))
          .sort((a, c) => a.distanceTo(p) - c.distanceTo(p));
        let reached = false;
        for (const stand of stands.slice(0, 3)) {
          if (!safe()) return false;
          if (await this._walkTo(stand, 4000) && p.distanceTo(b.entity.position) <= 4.5) { reached = true; break; }
        }
        if (!reached) continue;
      }
      if (!safe()) return false;
      if (await this._placeAt(p, h.material || "dirt") === true) this._journal(`  casa: cerró hueco en (${p}), antes ${block.name}`);
    }
    if (!safe()) return false;
    h.lostBlocks = (h.lostBlocks || []).filter(e => {
      const V = b.entity.position.constructor;
      return b.blockAt(new V(...e.pos))?.boundingBox !== "block";
    });
    const remaining = this._houseShellGaps();
    this._save();
    if (remaining.length) this._journal(`  casa: no es segura para dormir; ${remaining.length} huecos o bloques sin cargar, primero ${remaining[0]}`);
    return remaining.length === 0 && realDoor();
  }

  async _repairHouseFloor() {
    const b = this.bot, h = this.memory.house, job = this.current;
    if (!validHouse(h)) return 0;
    const V = b.entity.position.constructor, O = new V(h.x, h.y, h.z);
    let repaired = 0;
    if (b.entity.position.distanceTo(O) > 12 && !(await this._goto(O.offset(-1, 0, 2), 20000))) return 0;
    const holes = [];
    for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) {
      const q = O.offset(x, -1, z), blk = b.blockAt(q);
      if (blk && blk.boundingBox !== "block" && !/lava/.test(blk.name)) holes.push(q);
    }
    if (!holes.length) return 0;
    if (h.material === "planks") await this._planks(holes.length, 4);
    if (this.current?.name === "casa" && !b.inventory.items().some(i => MATERIAL_RE[h.material]?.test(i.name) && i.count > 0))
      await this._juntar(h.material, holes.length);
    // Dos pasadas: cada hueco puede apoyarse en el bloque reparado al lado.
    for (let pass = 0; pass < 2; pass++) for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) {
      if (this.current !== job || this.bot !== b) return repaired;
      const q = O.offset(x, -1, z), blk = b.blockAt(q);
      if (!blk || blk.boundingBox === "block" || /lava/.test(blk.name)) continue;
      if (h.material === "planks") await this._planks(8, 2);
      if (b.entity.position.distanceTo(q) > 4.5 && !(await this._walkTo(O.offset(-1, 0, z), 6000))) continue;
      if (b.entity.position.distanceTo(q) <= 4.5 && await this._placeAt(q, h.material, true) === true) {
        repaired++; this._journal(`  casa: piso reparado en (${q}), antes ${blk.name}`);
      }
    }
    if (repaired) this._journal(`  casa: reparó ${repaired} huecos del piso con ${h.material}`);
    return repaired;
  }

  // Una escalera inundada también cuenta como agua: buscar suelo seco sobre cualquier
  // bloque sólido, incluso por encima; sin salida, levantar peldaños de adoquines.
  async _leaveMiningWater(canContinue = () => true) {
    const b = this.bot, blockAt = p => b.blockAt(p), dry = () => isDryLanding(blockAt, b.entity.position.floored().offset(0, -1, 0));
    if (dry()) return true;
    if (!canContinue()) return false;
    const land = b.findBlocks({ matching: blk => !!blk?.position && isDryLanding(blockAt, blk.position),
      useExtraInfo: true, maxDistance: 48, count: 12 }).sort((a, c) => a.distanceTo(b.entity.position) - c.distanceTo(b.entity.position));
    for (const p of land.slice(0, 4)) {
      if (!canContinue()) return false;
      if (await this._goto(p.offset(0, 1, 0), 6000) && dry()) return true;
    }
    const cobble = /^(cobblestone|cobbled_deepslate)$/;
    for (let i = 0; i < 12 && canContinue() && countIn(b, cobble) > 0; i++) {
      const p = b.entity.position.floored();
      if (dry()) return true;
      // Apoyo bajo los pies cuando haya una pared o fondo al que fijarlo.
      const under = p.offset(0, -1, 0);
      if (!/lava/.test(blockAt(under)?.name || "")) await this._fillAt(under, cobble);
      let climbed = false;
      for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        if (!canContinue()) return false;
        const q = p.offset(x, 0, z);
        if ([-1, 0, 1, 2].some(y => /lava/.test(blockAt(q.offset(0, y, 0))?.name || ""))) continue;
        if (![1, 2].every(y => { const blk = blockAt(q.offset(0, y, 0)); return blk && blk.boundingBox !== "block"; })) continue;
        // En agua profunda el siguiente peldaño necesita su propia base, pegada al anterior.
        if (blockAt(q)?.boundingBox !== "block") await this._fillAt(q.offset(0, -1, 0), cobble);
        if (!(await this._fillAt(q, cobble))) continue;
        if (await this._goto(q.offset(0, 1, 0), 4000)) { climbed = true; break; }
      }
      if (!climbed) break;
    }
    const escaped = dry();
    this._journal(`  agua en mina: plataforma de adoquines, ${escaped ? "salió a piso seco" : "sin salida seca alcanzable"}`);
    return escaped;
  }

  // Nada hacia la tierra firme más cercana (bloque sólido con aire arriba), a mano: el pathfinder en agua honda se traba
  async _swimToShore(end = Date.now() + 30000, crossing = null, stopOnAir = false) {
    const b = this.bot, job = this.current;
    const highEnough = p => job?.name !== "respirar" || p.y >= b.entity.position.y + (headWet(b) ? 1.62 : 0);
    const shores = crossing ? [crossing.start, crossing.end].filter(p => p && highEnough(p) && isDryLanding(q => b.blockAt(q), p.offset(0, -1, 0))) : [];
    shores.sort((a, c) => a.offset(0.5, 0, 0.5).distanceTo(b.entity.position) - c.offset(0.5, 0, 0.5).distanceTo(b.entity.position)
      || c.distanceTo(crossing.start) - a.distanceTo(crossing.start));
    const land = shores.length ? b.blockAt(shores[0].offset(0, -1, 0)) : b.findBlock({ maxDistance: 48, useExtraInfo: true, matching: blk => !!blk?.position
      && highEnough(blk.position.offset(0, 1, 0)) && !/leaves|ice/.test(blk.name) && isDryLanding(p => b.blockAt(p), blk.position) });
    if (!land || !highEnough(land.position.offset(0, 1, 0))) return;
    this._toShore = true;
    try { b.pathfinder.setGoal(null); } catch {}
    const target = land.position.offset(0.5, 1, 0.5);
    try {
      const canSwim = () => (!needsAir(b) || job?.name === "respirar") && !(stopOnAir && airRecovered(b));
      while (Date.now() < end && this.ready() && this.current === job && !job?.cancelled && this.bot === b && canSwim() && !onDryLand(b)) {
        const aim = target.offset(0, 0.5, 0);
        if (job?.name === "respirar") aim.y = Math.max(aim.y, b.entity.position.y + 3,
          b.entity.position.y + Math.hypot(aim.x - b.entity.position.x, aim.z - b.entity.position.z));
        await b.lookAt(aim, true);
        if (this.current !== job || this.bot !== b || job?.cancelled || !canSwim()) break;
        b.setControlState?.("forward", true);
        b.setControlState("sprint", job?.name !== "respirar");
        b.setControlState("jump", true);
        await new Promise(r => setTimeout(r, 400));
        if (onDryLand(b) && b.entity.onGround) break;
      }
    } finally {
      if (this.current === job && this.bot === b && !needsAir(b)) b.clearControlStates();
      this._toShore = false;
    }
  }

  // Asomar con shift permite mirar la cara lateral sin que el propio bloque la tape.
  async _bridgeEdge(support, face, canContinue) {
    const b = this.bot, job = this.current, center = support.offset(0.5, 1, 0.5);
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !needsAir(b) && canContinue();
    const along = () => (b.entity.position.x - center.x) * face.x + (b.entity.position.z - center.z) * face.z;
    if (!safe()) return false;
    try {
      vehicleSneak(b, true);
      await b.lookAt(center.offset(face.x, 1.62, face.z), true);
      for (let i = 0; i < 25 && safe() && !b.entity.isInWater; i++) {
        if (along() >= 0.6) return along() < 0.85;
        b.setControlState("sprint", false); b.setControlState("jump", false);
        b.setControlState("forward", true);
        await new Promise(r => setTimeout(r, 100));
      }
      return false;
    } finally {
      if (this.bot === b && this.current === job && !job?.cancelled && !needsAir(b)) b.setControlState("forward", false);
    }
  }

  async _crossWater(crossing) {
    const b = this.bot, job = this.current, mv = b.pathfinder.movements, end = Date.now() + 60000;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped && !needsAir(b) && Date.now() < end;
    const stock = () => countIn(b, SHELTER_FILL);
    if (!safe() || crossing.blocks.some(q => houseProtected(this.memory.house, q))
      || !crossing.shallow && stock() < crossing.blocks.length) {
      this._journal("  agua: no inicia puente sin bloques suficientes para llegar a la otra orilla");
      return false;
    }
    const saved = mv && { liquidCost: mv.liquidCost, canDig: mv.canDig, getNeighbors: mv.getNeighbors,
      allow1by1towers: mv.allow1by1towers, scafoldingBlocks: mv.scafoldingBlocks };
    const wasToShore = this._toShore;
    this._toShore = true; // el latido de agua no debe desviar un cruce activo
    const recover = async () => {
      if (!safe()) return false;
      vehicleSneak(b, false);
      await this._swimToShore(Math.min(end, Date.now() + 15000), crossing);
      return safe() && onDryLand(b) && b.entity.position.distanceTo(crossing.end.offset(0.5, 0, 0.5)) < 2;
    };
    try {
      b.pathfinder.setGoal(null);
      if (mv) Object.assign(mv, { liquidCost: crossing.shallow ? 1 : mv.liquidCost,
        canDig: false, allow1by1towers: false, scafoldingBlocks: [] });
      if (crossing.shallow) {
        if (mv?.getNeighbors) mv.getNeighbors = function (node) {
          // Conservar el filtro de casa y no convertir el costo bajo del vado en un atajo hondo.
          return saved.getNeighbors.call(this, node).filter(next => {
            const q = new b.entity.position.constructor(next.x, next.y, next.z);
            if (!wetBlock(b.blockAt(q))) return !wetBlock(b.blockAt(q.offset(0, 1, 0)));
            const floor = b.blockAt(q.offset(0, -1, 0));
            return floor?.boundingBox === "block" && !wetBlock(floor) && !/lava|magma|cactus|campfire/.test(floor.name)
              && !wetBlock(b.blockAt(q.offset(0, 1, 0)));
          });
        };
        this._journal(`  agua: vadea ${crossing.blocks.length} bloques con fondo a un bloque`);
        const walked = await this._walkTo(crossing.end, Math.min(25000, crossing.blocks.length * 1500 + 5000));
        if (!safe()) return false;
        return !!(walked && onDryLand(b) || b.entity.isInWater && await recover());
      }
      if (b.entity.isInWater) return await recover();
      if (!(await this._walkTo(crossing.start, 10000)) || !safe()) return !!b.entity.isInWater && await recover();
      let support = crossing.start.offset(0, -1, 0);
      this._journal(`  agua: puente de ${crossing.blocks.length} bloques, reserva ${stock()}`);
      for (const q of crossing.blocks) {
        if (!safe() || houseProtected(this.memory.house, q) || houseProtected(this.memory.house, support)) return false;
        if (b.entity.isInWater) return await recover();
        const ref = b.blockAt(support), face = new q.constructor(q.x - support.x, q.y - support.y, q.z - support.z), current = b.blockAt(q);
        if (ref?.boundingBox !== "block" || wetBlock(ref) || !current
          || Math.abs(face.x) + Math.abs(face.z) !== 1 || face.y !== 0
          || b.entity.position.distanceTo(support.offset(0.5, 1, 0.5)) > 1.3) return false;
        vehicleSneak(b, true);
        if (current.boundingBox !== "block") {
          const item = b.inventory.items().find(i => i.count > 0 && SHELTER_FILL.test(i.name));
          if (!item || !wetBlock(current)) return false;
          if (!(await this._bridgeEdge(support, face, safe)) || !safe()) return !!b.entity.isInWater && await recover();
          await b.equip(item, "hand");
          if (!safe() || houseProtected(this.memory.house, q)) return false;
          await b.lookAt(support.offset(0.5 + face.x * 0.5, 0.5, 0.5 + face.z * 0.5), true);
          if (!safe() || houseProtected(this.memory.house, q) || houseProtected(this.memory.house, support)) return false;
          if (b.entity.isInWater) return await recover();
          // El stack equipado puede agotarse o Paper puede cambiar la mano durante lookAt.
          const fresh = b.inventory.items().find(i => i.count > 0 && SHELTER_FILL.test(i.name));
          if (!fresh) return false;
          await b.equip(fresh, "hand");
          if (!safe() || b.entity.isInWater || !b.heldItem?.count || !SHELTER_FILL.test(b.heldItem.name)) return false;
          await b.placeBlock(ref, face);
          if (!(await this._waitBlock(q, blk => blk?.boundingBox === "block" && !wetBlock(blk)))) return false;
        }
        if (!safe()) return false;
        if (!(await this._walkTo(q.offset(0, 1, 0), 5000)) || !safe()) return !!b.entity.isInWater && await recover();
        if (b.entity.isInWater) return await recover();
        support = q;
      }
      vehicleSneak(b, false);
      const arrived = await this._walkTo(crossing.end, 5000);
      return safe() && (b.entity.isInWater ? await recover() : arrived && onDryLand(b));
    } catch (e) {
      this._journal(`  agua: cruce interrumpido (${e.message})`);
      return safe() && b.entity.isInWater ? await recover() : false;
    } finally {
      if (mv) Object.assign(mv, saved);
      if (this.bot === b && this.current === job && !needsAir(b)) { vehicleSneak(b, false); b.clearControlStates(); }
      this._toShore = wasToShore;
    }
  }

  // Viaje largo por tramos de ~20 bloques (el pathfinder solo busca 32 alrededor). true si quedó a ≤20 del destino
  async _travel(pos, minY = surfaceTravelFloor(this.bot, pos)) {
    const b = this.bot, job = this.current, { GoalNearXZ } = this._libs.pf.goals;
    if (this._spawnCampLocked() || this._inShelter() && !shelterExitSafe(b) && pos.distanceTo(b.entity.position) > 4) return false;
    if (travelNeedsAir(b)) { b.nyraAirRecovery = true; return false; }
    if (this._recoverVehicle() && !(await this._rowTo(pos))) {
      if (!(await this._leaveVehicle()) || this.bot !== b || this.current !== job) return false;
    }
    const fromHouse = insideHouse(this.memory.house, b.entity.position), toHouse = insideHouse(this.memory.house, pos);
    if (fromHouse !== toHouse && !(await (toHouse ? this._entrarACasa(minY) : this._salirDeCasa(minY)))) return false;
    if (this.bot !== b || this.current !== job) return false;
    const dist = () => Math.hypot(pos.x - b.entity.position.x, pos.z - b.entity.position.z);
    let stuck = 0, boatTries = 0; // un intento de bote por viaje: si no embarca, sigue a pie (repetía cada 3 s)
    for (let i = 0; i < 60; i++) {
      if (this.current !== job || !this.current || this.bot !== b || job.cancelled || travelNeedsAir(b)) return false;
      const crossing = waterCrossing(p => b.blockAt(p), b.entity.position, pos);
      const d = dist(), water = this._waterAhead(pos);
      if (!crossing && !b.entity.isInWater && (d <= 4 || d <= 20 && !water)) return true;
      const prefer = failed => Date.now() >= (b.nyraBoatRetryAfter || 0) && shouldBoat({ distance: d, waterRatio: this._waterRatio(pos),
        swimming: b.entity.isInWater, failed, hasBoat: boatResources(b) }) && Date.now() >= (b.nyraBoatBlockedUntil || 0) && boatTries++ < 1;
      // Antes de que el pathfinder gaste bloques intentando cruzar el agua.
      if (!crossing?.shallow && water && prefer(false) && await this._rowTo(pos).catch(e => { this._journal(`  bote: ${e.message}`); return false; })) {
        stuck = 0; continue;
      }
      if (this.current !== job || this.bot !== b) return false;
      if (crossing && await this._crossWater(crossing)) { stuck = 0; continue; }
      if (this.current !== job || this.bot !== b) return false;
      if (b.entity.isInWater && await this._swimAcross(pos)) { stuck = 0; continue; }
      if (this.current !== job || this.bot !== b || needsAir(b)) return false;
      const k = Math.min(1, 20 / dist()), p = b.entity.position;
      const x = Math.round(p.x + (pos.x - p.x) * k), z = Math.round(p.z + (pos.z - p.z) * k);
      let ok;
      const mv = b.pathfinder.movements, scaffolding = mv?.scafoldingBlocks;
      try {
        if (water && mv) mv.scafoldingBlocks = []; // sin plan completo, sólo rodear: nunca dejar medio puente
        ok = await this._travelPath(new GoalNearXZ(x, z, 3), 25000, minY);
      } finally { if (mv) mv.scafoldingBlocks = scaffolding; }
      if (this.current !== job || this.bot !== b) return false;
      b.pathfinder.setGoal(null);
      if (travelNeedsAir(b) || minY != null && b.entity.position.y < minY) return false;
      if (d - dist() >= 4) { stuck = 0; continue; }
      if (minY != null && await this._surfaceStep(pos, minY)) { stuck = 0; continue; }
      if (this.current !== job || this.bot !== b || job?.cancelled || travelNeedsAir(b)) return false;
      if (!crossing?.shallow && this._waterAhead(pos) && prefer(!ok) && await this._rowTo(pos).catch(() => false)) { stuck = 0; continue; }
      if (++stuck >= 3) return false;
    }
    return dist() <= 20;
  }

  _waterRatio(pos) {
    const b = this.bot, p = b.entity.position;
    const d = Math.hypot(pos.x - p.x, pos.z - p.z) || 1;
    let water = 0, known = 0;
    for (let step = 1; step <= Math.min(16, d); step++) {
      let wet = false, loaded = false;
      for (let y = 0; y >= -3; y--) {
        const blk = b.blockAt(p.offset((pos.x - p.x) * step / d, y, (pos.z - p.z) * step / d).floored());
        loaded ||= !!blk;
        wet ||= blk?.name === "water" && !/water/.test(b.blockAt(blk.position.offset(0, 1, 0))?.name || "");
      }
      if (loaded) known++;
      if (wet) water++;
    }
    return known ? water / known : 0;
  }

  _waterAhead(pos) { return this.bot.entity.isInWater || this._waterRatio(pos) > 0; }

  // Un barco: el que tiene o lo fabrica (5 tablas del mismo árbol + mesa)
  async _boat() {
    const b = this.bot, job = this.current, have = () => b.inventory.items().find(i => BOAT_RE.test(i.name) && i.count > 0);
    if (have()) return have();
    await this._planks(9, 3); // reserva también las cuatro tablas de una mesa si hace falta
    if (this.bot !== b || this.current !== job || job?.cancelled) return null;
    if (have()) return have();
    // El total de tablas mezcladas no basta: cinco tienen que ser de la misma madera.
    const suitable = () => b.inventory.items().find(i => /_planks$/.test(i.name) && i.count >= 5
      && b.registry.itemsByName[i.name.replace(/_planks$/, "_boat")]);
    for (let i = 0; i < 3 && !suitable() && this.current === job; i++) {
      const log = b.inventory.items().find(it => LOG_RE.test(it.name) && it.count > 0
        && b.registry.itemsByName[it.name.replace(/_log$/, "_boat")]);
      if (!log || !(await this._craft(log.name.replace(/_log$/, "_planks"), null))) break;
    }
    const table = suitable() && (await this._table());
    if (this.bot !== b || this.current !== job || job?.cancelled) return null;
    if (have()) return have();
    // La mesa puede gastar cuatro tablas de la madera elegida: recalcular después.
    const pl = suitable();
    if (!table || !pl || !(await this._craft(pl.name.replace(/_planks$/, "_boat"), table))) return null;
    this._journal(`  bote: fabricó ${pl.name.replace(/_planks$/, "_boat")} en mesa`);
    this._event("Te fabricaste un barco en Minecraft para cruzar el agua.");
    return have();
  }

  _installVehicleGuard(b) {
    b.nyraDetachedBoats = new Set();
    // 4.39 pierde el montaje si set_passengers llega antes del spawn del vehículo;
    // tampoco limpia bot.vehicle cuando Paper manda la lista de pasajeros vacía.
    b._client.on("set_passengers", ({ entityId, passengers }) => {
      if (this.bot !== b || !b.entity) return;
      if (passengers.includes(b.entity.id)) {
        b.nyraVehicleId = entityId;
        b.nyraDetachedBoats.delete(entityId);
        this._recoverVehicle();
      } else if (b.nyraVehicleId === entityId || b.vehicle?.id === entityId) {
        const old = b.vehicle;
        b.nyraVehicleId = null;
        b.nyraDetachedBoats.add(entityId);
        if (old?.passengers) old.passengers = old.passengers.filter(e => e.id !== b.entity.id);
        b.vehicle = null; b.entity.vehicle = null;
        if (old) b.emit("dismount", old);
      }
    });
    b.on("entitySpawn", () => this.bot === b && this._recoverVehicle());
    b.on("entityGone", e => {
      if (e.id === b.nyraVehicleId) b.nyraVehicleId = null;
      b.nyraDetachedBoats.delete(e.id);
    });
    let mark;
    b.on("spawn", () => { mark = null; if (this.bot === b) this._recoverVehicle(); });
    const check = () => {
      if (!this.ready() || this.bot !== b || this._toShore || this._vehicleEscapeTask || b.health <= 0) return;
      const moving = b.pathfinder.isMoving?.() || ["forward", "back", "left", "right"].some(k => b.getControlState?.(k));
      if (!moving) { mark = null; return; }
      const p = b.entity.position;
      if (!mark || p.distanceTo(mark.pos) > 0.15) { mark = { pos: p.clone(), at: Date.now() }; return; }
      if (Date.now() - mark.at < 1500 || !this._recoverVehicle(true)) return;
      mark = null;
      // El goal puede estar esperando para siempre mientras el servidor la tiene sentada.
      this._vehicleEscapeTask = this._leaveVehicle().catch(e => this._journal(`  bote: salida: ${e.message}`))
        .finally(() => { this._vehicleEscapeTask = null; });
    };
    b.on("physicsTick", check);
    // mount suspende los physicsTick en Mineflayer, incluso si perdió la entidad.
    const heartbeat = setInterval(check, 500);
    heartbeat.unref?.();
    b.on("end", () => clearInterval(heartbeat));
  }

  _recoverVehicle(stalled = false) {
    const b = this.bot;
    if (!b?.entity) return null;
    if (b.vehicle) return b.vehicle;
    let vehicle = b.nyraVehicleId != null ? b.entities?.[b.nyraVehicleId] : null;
    if (!vehicle && stalled && b.nyraVehicleId == null) {
      vehicle = Object.values(b.entities || {}).find(e => BOAT_RE.test(e.name || "") && e.isValid !== false
        && e.position?.distanceTo(b.entity.position) <= 1 && !b.nyraDetachedBoats?.has(e.id)
        && !e.passengers?.some(p => (typeof p === "number" ? p : p.id) !== b.entity.id));
      if (vehicle) this._journal(`  bote: recuperó montaje no informado en ${vehicle.position}`);
    }
    if (!vehicle || vehicle.isValid === false) return null;
    b.nyraVehicleId = vehicle.id;
    b.vehicle = vehicle; b.entity.vehicle = vehicle;
    vehicle.passengers ||= [];
    if (!vehicle.passengers.some(p => (typeof p === "number" ? p : p.id) === b.entity.id)) vehicle.passengers.push(b.entity);
    b.emit?.("mount"); // entities no pudo avisar con una entidad válida; suspender la física a pie.
    return vehicle;
  }

  async _checkFootProgress(start) {
    const b = this.bot, p = b.entity.position;
    // También cubre acciones cortas (retirar cada 5 s) sin controles de movimiento activos.
    const near = Object.values(b.entities || {}).some(e => BOAT_RE.test(e.name || "") && e.isValid !== false
      && e.position?.distanceTo(p) <= 1 && !b.nyraDetachedBoats?.has(e.id)
      && !e.passengers?.some(passenger => (typeof passenger === "number" ? passenger : passenger.id) !== b.entity.id));
    if (needsAir(b) || p.distanceTo(start) > 0.15 || !near) { delete b.nyraFootStall; return true; }
    const previous = b.nyraFootStall;
    const count = previous && previous.pos.distanceTo(start) <= 0.15 ? previous.count + 1 : 1;
    b.nyraFootStall = { pos: p.clone(), count };
    if (count < 3) return true;
    delete b.nyraFootStall;
    return !this._recoverVehicle(true) || this._leaveVehicle();
  }

  async _leaveVehicle() {
    const b = this.bot, job = this.current;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped;
    if (!safe()) return false;
    const vehicle = this._recoverVehicle(!!this._rowing);
    if (!vehicle && !this._rowing) return true;
    b.pathfinder.setGoal(null); b.clearControlStates();
    try {
      vehicleSneak(b, true);
      for (let i = 0; i < 10 && safe(); i++) {
        // El dismount de Mineflayer 4.39 manda jump: Paper 1.21.4 necesita shift.
        b._client?.write("player_input", { inputs: { shift: true } });
        await new Promise(r => setTimeout(r, 100));
        // !vehicle no prueba desembarque: pudo perderse otra vez antes del ACK de Paper.
        // set_passengers vacío marca el bote separado y evita inferirlo otra vez.
        if (safe() && !this._recoverVehicle(true) && (vehicle || i >= 2)) return true;
      }
      return false;
    } finally {
      if (safe() || this.bot === b && !this.current && !this._stopped) {
        vehicleSneak(b, false); b._client?.write("player_input", { inputs: {} });
      }
    }
  }

  // Pone el barco en el agua, se sube y rema en línea recta hacia pos hasta tocar tierra; se baja y se lo guarda.
  // El barco lo mueve el cliente (el server confía en vehicle_move) y mineflayer no lo simula: lo movemos a mano.
  async _rowTo(pos) {
    const b = this.bot, job = this.current, V = b.entity.position.constructor;
    const wait = ms => new Promise(r => setTimeout(r, ms)), end = Date.now() + 90000;
    const alive = () => this.ready() && this.bot === b && this.current === job && !job?.cancelled && Date.now() < end;
    // un bote que dejó antes al lado: subirse a ese en vez de fabricar otro (fabricaba uno por intento)
    const mounted = this._recoverVehicle();
    if (mounted && !BOAT_RE.test(mounted.name || "")) return false;
    if (!mounted && Date.now() < (b.nyraBoatRetryAfter || 0)) return false;
    b.nyraBoatRetryAfter = Date.now() + 90000;
    const near = mounted || b.nearestEntity(e => BOAT_RE.test(e.name || "") && e.isValid !== false && !e.passengers?.length && e.position.distanceTo(b.entity.position) <= 16);
    const item = near ? null : await this._boat();
    if (!near && !item || !alive()) return false;
    const launchSafe = position => {
      const block = b.blockAt(position), surface = position.offset(0.5, 8 / 9, 0.5);
      const eyes = b.entity.position.offset(0, b.entity.eyeHeight || 1.62, 0), distance = eyes.distanceTo(surface);
      if (block?.name !== "water" || Number(block.getProperties?.().level ?? block.metadata ?? 0) !== 0
        || !/^(air|cave_air)$/.test(b.blockAt(position.offset(0, 1, 0))?.name || "")
        || distance >= 4.5 || eyes.y <= surface.y
        || ![[1, 0], [-1, 0], [0, 1], [0, -1]].every(([x, z]) => b.blockAt(position.offset(x, 0, z))?.name === "water")) return false;
      const n = Math.ceil(distance * 5);
      for (let k = 1; k < n; k++) {
        const along = b.blockAt(eyes.offset((surface.x - eyes.x) * k / n, (surface.y - eyes.y) * k / n, (surface.z - eyes.z) * k / n));
        if (!along || along.boundingBox === "block" || along.name === "lava") return false;
      }
      return true;
    };
    const water = near ? { position: near.position.floored() } : b.findBlock({ maxDistance: 5, matching: blk => blk.name === "water", useExtraInfo: blk =>
      launchSafe(blk.position) });
    if (!water || !near && !launchSafe(water.position)) { this._journal("  bote: sin superficie de agua real, visible y a menos de 4.5 bloques; sigue a pie"); return false; }
    this._toShore = true;
    const launchCount = item ? countIn(b, new RegExp(`^${item.name}$`)) : 0;
    let boat, spawnListener, spawnTimer, onCorrection, start, x, y, z, sailed = false, reason = "sin poder embarcar";
    try {
      b.pathfinder.setGoal(null); b.clearControlStates();
      if (near) boat = near;
      else {
      if (water.position.distanceTo(b.entity.position) > 3
        && !(await this._approachBoat({ position: water.position.offset(0, 1, 0) }))) {
        reason = "no llegó al agua para colocar"; return false;
      }
      if (!alive() || !launchSafe(water.position)) return false;
      await b.equip(item, "hand");
      if (!alive() || !launchSafe(water.position)) return false;
      await b.lookAt(water.position.offset(0.5, 8 / 9, 0.5), true);
      await b.waitForTicks(1); // dejar que Paper reciba la rotación antes de usar el bote
      if (!alive() || !launchSafe(water.position)) return false;
      const spawned = new Promise(resolve => {
        spawnListener = e => {
          if (BOAT_RE.test(e.name || "") && e.isValid !== false && !e.passengers?.length
            && e.position.distanceTo(water.position) < 4) { boat = e; resolve(e); }
        };
        b.on("entitySpawn", spawnListener);
        spawnTimer = setTimeout(() => resolve(null), 8000);
      });
      // placeEntity 4.39 manda use_item sin rotación y espera "boat", no "birch_boat".
      // activateItem incluye la rotación actual; usar el ítem mirando dentro de la fuente.
      // activateBlock vuelve a mirar al centro y no es la interacción de uso de un bote.
      const target = b.blockAt(water.position);
      this._journal(`  bote: objetivo ${target.name} en ${target.position}; superficie ${water.position.offset(0.5, 8 / 9, 0.5)}; activateItem ${item.name}`);
      b.activateItem();
      boat ||= await spawned;
      // Algunos servidores registran la entidad antes de entregar entitySpawn al consumidor.
      boat ||= Object.values(b.entities || {}).find(e => BOAT_RE.test(e.name || "") && e.isValid !== false
        && !e.passengers?.length && e.position.distanceTo(water.position) < 4);
      clearTimeout(spawnTimer); b.off("entitySpawn", spawnListener);
      }
      if (!boat || !alive()) { reason = boat ? "acción interrumpida" : "sin entidad tras colocar (8 s)"; return false; }
      if (!(await this._mountBoat(boat)) || !alive()) { reason = `montaje rechazado (distancia ${boat.position.distanceTo(b.entity.position).toFixed(1)})`; return false; }
      this._journal(`  bote: embarcó en ${water.position}, rumbo a ${pos}`);
      start = boat.position.clone();
      ({ x, y, z } = boat.position);
      // Mineflayer 4.39 envía las teclas, pero no simula la física del bote.
      // Conservar vehicle_move (como el código anterior) y respetar correcciones de Paper.
      onCorrection = p => { x = p.x; y = p.y; z = p.z; };
      b._client.on("vehicle_move", onCorrection);
      let mark = { x, z, at: Date.now() }, steeringAt = 0;
      reason = "timeout";
      while (alive() && b.vehicle === boat) {
        const distance = Math.hypot(pos.x - x, pos.z - z);
        if (distance < 4) { reason = "cerca del destino"; break; }
        const ux = (pos.x - x) / distance, uz = (pos.z - z) / distance;
        const ahead = b.blockAt(new V(x + ux * 1.5, y, z + uz * 1.5).floored());
        if (!ahead) { reason = "chunk sin cargar"; break; }
        if (ahead.boundingBox === "block" || ahead.name !== "water" && b.blockAt(ahead.position.offset(0, -1, 0))?.name !== "water") {
          reason = "costa";
          // bote encallado en la orilla: se subía, cortaba al instante y quedaba sentada en loop. 10 min sin bote
          if (start && Math.hypot(x - start.x, z - start.z) < 2) b.nyraBoatBlockedUntil = Date.now() + 10 * 60000;
          break;
        }
        if (Math.hypot(x - mark.x, z - mark.z) >= 1) mark = { x, z, at: Date.now() };
        else if (Date.now() - mark.at > 5000) { reason = "atascado por 5 segundos"; break; }
        if (Date.now() - steeringAt >= 200) {
          await b.lookAt(new V(pos.x, y + 1, pos.z), true);
          b.moveVehicle(0, 1);
          steeringAt = Date.now();
        }
        x += ux * 0.3; z += uz * 0.3;
        b._client.write("vehicle_move", { x, y, z, yaw: Math.atan2(-ux, uz) * 180 / Math.PI, pitch: 0, onGround: false });
        boat.position.set(x, y, z);
        await wait(50);
      }
      sailed = Math.hypot(x - start.x, z - start.z) > 4;
    } finally {
      clearTimeout(spawnTimer);
      if (spawnListener) b.off("entitySpawn", spawnListener);
      if (onCorrection) b._client.off("vehicle_move", onCorrection);
      try {
        let dismounted = false;
        if (this.bot === b && this.current === job && !job?.cancelled && boat) {
          if (b.vehicle === boat) b.moveVehicle(0, 0);
          // Confirmar SIEMPRE, incluso si Mineflayer ya no informa vehicle.
          this._rowing = true;
          try { dismounted = await this._leaveVehicle(); } finally { this._rowing = false; }
        }
        if (!dismounted) { sailed = false; if (boat) reason += "; desembarque sin confirmar"; }
        if (dismounted && alive() && !b.vehicle && boat) await this._recoverBoat(boat);
      } finally {
        this._toShore = false;
        // Persiste entre llamadas: el viaje al cofre tampoco vuelve a fabricar cada 3 s.
        if (this.bot === b) b.nyraBoatRetryAfter = Date.now() + 90000;
        if (this.bot === b && this.current === job) b.clearControlStates();
        const state = boat?.isValid === false ? "rompió el bote e intentó recogerlo" : boat ? "bote conservado en el mundo"
          : item && countIn(b, new RegExp(`^${item.name}$`)) >= launchCount ? "ítem todavía en el inventario"
          : "sin entidad confirmada e ítem gastado o ausente del inventario";
        this._journal(`  bote: ${reason}; ${state}`);
      }
    }
    return sailed;
  }

  async _approachBoat(boat) {
    const b = this.bot, job = this.current, { GoalNear } = this._libs.pf.goals;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped && !needsAir(b);
    if (!safe() || boat.isValid === false || b.vehicle) return false;
    if (boat.position.distanceTo(b.entity.position) <= 3) return true;
    const mv = b.pathfinder.movements, dig = mv?.canDig, tower = mv?.allow1by1towers;
    let timer;
    try {
      if (mv) { mv.canDig = false; mv.allow1by1towers = false; }
      const p = boat.position;
      await Promise.race([b.pathfinder.goto(new GoalNear(p.x, p.y, p.z, 2)).catch(() => {}),
        new Promise(r => { timer = setTimeout(r, 6000); })]);
      return safe() && boat.isValid !== false && boat.position.distanceTo(b.entity.position) <= 3;
    } finally {
      clearTimeout(timer);
      if (mv) { mv.canDig = dig; mv.allow1by1towers = tower; }
      if (safe()) b.pathfinder.setGoal(null);
    }
  }

  async _mountBoat(boat) {
    const b = this.bot, job = this.current, wait = ms => new Promise(r => setTimeout(r, ms));
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped && !needsAir(b);
    if (this._recoverVehicle() === boat) return safe();
    for (let attempt = 0; attempt < 2 && safe(); attempt++) {
      if (!(await this._approachBoat(boat)) || !safe()) break;
      b.clearControlStates();
      const start = b.entity.position.clone();
      try { b.mount(boat); } catch (e) { this._journal(`  bote: mount: ${e.message}`); }
      // Integrado con la corrección concurrente: esperar 4 s y soltar una montura no reconocida.
      for (let i = 0; i < 40 && safe() && !b.vehicle; i++) await wait(100);
      if (!safe()) return false;
      if (!b.vehicle && b.entity.position.distanceTo(start) <= 0.15) this._recoverVehicle(true);
      if (b.vehicle === boat) return true;
      if (b.vehicle) return false;
      vehicleSneak(b, true); await wait(1000);
      if (!safe()) return false;
      vehicleSneak(b, false);
    }
    return false;
  }

  async _recoverBoat(boat) {
    const b = this.bot, job = this.current, wait = ms => new Promise(r => setTimeout(r, ms));
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped && !needsAir(b) && !b.vehicle;
    for (let i = 0; i < 12 && safe() && boat.isValid !== false; i++) {
      if (!(await this._approachBoat(boat)) || !safe()) break;
      await b.attack(boat); await wait(250);
    }
    if (safe() && boat.isValid === false) { await this._pickup().catch(() => {}); return true; }
    return false;
  }

  // Fallback corto en superficie. El pathfinder puede rodear/puentear durante el cooldown del bote.
  async _swimAcross(pos) {
    const b = this.bot, job = this.current, start = b.entity.position.clone(), end = Date.now() + 12000;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped && !needsAir(b);
    const wasToShore = this._toShore;
    this._toShore = true;
    try {
      b.pathfinder.setGoal(null);
      while (safe() && b.entity.isInWater && Date.now() < end && pos.distanceTo(b.entity.position) > 4) {
        const p = b.entity.position;
        await b.lookAt(p.offset(pos.x - p.x, 0, pos.z - p.z), true);
        if (!safe()) break;
        b.setControlState?.("forward", true); b.setControlState("jump", true);
        await new Promise(r => setTimeout(r, 200));
      }
      return safe() && b.entity.position.distanceTo(start) >= 4;
    } finally { if (safe()) b.clearControlStates(); this._toShore = wasToShore; }
  }

  // Un lugar casi plano de 5x5 cerca: pocos huecos en el piso y pocos bloques que estorben (los saca/rellena después).
  // Devuelve la esquina con las listas de qué cavar y qué rellenar.
  _findSite(maxDig = 10, maxFill = 6) {
    const b = this.bot, p = b.entity.position.floored();
    const offs = [];
    for (let dx = -10; dx <= 10; dx++) for (let dz = -10; dz <= 10; dz++) for (const dy of [0, -1, 1, -2, 2]) offs.push([dx, dy, dz]);
    offs.sort((a, c) => Math.hypot(a[0], a[2]) + Math.abs(a[1]) * 3 - Math.hypot(c[0], c[2]) - Math.abs(c[1]) * 3);
    for (const [dx, dy, dz] of offs) {
      const o = p.offset(dx - 2, dy, dz - 2), dig = [], fill = [];
      let hard = 0; // hojas y plantas se rompen al toque: no cuentan
      let ok = true;
      for (let x = 0; x < 5 && ok; x++) for (let z = 0; z < 5 && ok; z++) {
        const fl = b.blockAt(o.offset(x, -1, z));
        if (!fl || /water|lava/.test(fl.name)) ok = false;
        else if (fl.boundingBox !== "block") fill.push(o.offset(x, -1, z));
        for (let y = 0; y < 4 && ok; y++) {
          const c = b.blockAt(o.offset(x, y, z));
          if (!c || /water|lava|bedrock/.test(c.name)) ok = false;
          else if (c.boundingBox === "block") { dig.push(c.position); if (!/leaves/.test(c.name)) hard++; }
        }
      }
      if (ok && fill.length <= maxFill && hard <= maxDig) return Object.assign(o, { dig, fill });
    }
    return maxDig < 99 ? this._findSite(99, 25) : null; // nada plano cerca: aplana lo que haga falta (solo agua/lava la frenan)
  }

  // Deja el terreno listo: saca lo que estorba y rellena el piso
  async _prepSite(site, material) {
    const b = this.bot;
    const { GoalNear } = this._libs.pf.goals;
    const near = async pos => {
      if (b.entity.position.distanceTo(pos.offset(0.5, 0.5, 0.5)) < 4) return;
      let t;
      await Promise.race([b.pathfinder.goto(new GoalNear(pos.x, pos.y, pos.z, 3)).catch(() => {}), new Promise(r => { t = setTimeout(r, 10000); })]);
      clearTimeout(t);
      b.pathfinder.setGoal(null);
    };
    for (const pos of [...site.dig].sort((a, c) => c.y - a.y)) { // de arriba hacia abajo, que no caiga nada
      if (this.current?.name !== "casa") return;
      const blk = b.blockAt(pos);
      if (blk?.boundingBox !== "block") continue;
      await near(pos);
      try { await b.dig(blk); } catch {}
    }
    for (const pos of site.fill) { await near(pos); await this._placeAt(pos, material); }
  }

  // Pone un bloque de construcción en pos (apoyado abajo o en un costado). true / false / "nomat"
  async _placeAt(pos, material, strict = false) {
    const b = this.bot, V = pos.constructor, cur = b.blockAt(pos);
    if (!cur || cur.boundingBox === "block") return false;
    const order = strict ? [material] : [material, ...Object.keys(MATERIAL_RE).filter(m => m !== material)]; // si se le acaba, sigue con otro
    const item = order.map(m => b.inventory.items().find(i => MATERIAL_RE[m].test(i.name))).find(Boolean);
    if (!item) return "nomat";
    for (const [dx, dy, dz] of [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]]) {
      const ref = b.blockAt(pos.offset(dx, dy, dz));
      if (ref?.boundingBox !== "block" || /crafting_table|furnace|chest|_bed|_door/.test(ref.name)) continue;
      try {
        await b.equip(item, "hand"); await b.placeBlock(ref, new V(-dx, -dy, -dz));
        if (await this._waitBlock(pos, blk => blk?.boundingBox === "block")) return true;
      } catch {}
    }
    return false;
  }

  // Rompe su cama de afuera a propósito y la junta para ponerla en otro lado (queda en el inventario)
  async _mudarCama() {
    const b = this.bot, P = new (b.entity.position.constructor)(...this.memory.bed), bed = b.blockAt(P);
    if (!/_bed$/.test(bed?.name || "") || !(await this._goto(P, 30000))) return;
    this._digBed = true;
    try { await b.dig(bed); this.memory.bed = null; this._save(); await this._pickup(); } catch {} finally { this._digBed = false; }
    if (invNames(b).some(n => n.endsWith("_bed"))) this._event("Levantaste tu cama en Minecraft para llevarla a tu casa: la tenés en el inventario.");
  }

  // moveSlotItem devuelve al origen el sobrante o el objeto desplazado; nunca deja el cursor ocupado.
  async _organizeInventory(allowDeposit = true) {
    const b = this.bot, job = this.current;
    const safe = () => this.bot === b && this.current === job && !job?.cancelled && !this._stopped
      && !["respirar", "pelear", "cazar", "escapar"].includes(job?.name) && !this._eating
      && !b.currentWindow && !b.inventory?.selectedItem && !needsAir(b) && !nearestHostile(b, 8);
    if (this._organizing || !b?.moveSlotItem || !b.inventory?.slots || !safe()) return;
    this._organizing = true;
    try {
      const pressure = (b.inventory.emptySlotCount?.() ?? 36) <= 3;
      const slots = () => b.inventory.items().filter(i => i.slot >= 9 && i.slot <= 44 && i.count > 0);
      if (pressure && allowDeposit && chestAccessible(b) && chestPosition(b).distanceTo(b.entity.position) <= 8) {
        await this._guardar();
        if (!safe()) return;
      }
      // Sólo stacks de la misma variante y NBT. Volver a leer slots después de cada transferencia.
      for (let dest = 9; dest <= 44 && safe(); dest++) {
        let target = b.inventory.slots[dest];
        if (!target || !(target.stackSize > 1)) continue;
        for (let src = dest + 1; src <= 44 && safe(); src++) {
          target = b.inventory.slots[dest]; const item = b.inventory.slots[src];
          if (!item || !target || target.count >= target.stackSize || target.type !== item.type
            || target.metadata !== item.metadata || !isDeepStrictEqual(target.nbt, item.nbt)
            || !isDeepStrictEqual(target.components, item.components) || !isDeepStrictEqual(target.removedComponents, item.removedComponents)) continue;
          await b.moveSlotItem(src, dest);
        }
      }
      if (!safe()) return;
      if (pressure) {
        const tools = new Map();
        for (const i of slots().filter(i => /_(pickaxe|sword|axe|shovel|hoe)$/.test(i.name))) {
          const kind = gearKind(i.name); if (!tools.has(kind)) tools.set(kind, []); tools.get(kind).push(i);
        }
        const duplicates = new Set();
        for (const [kind, list] of tools) {
          list.sort((a, c) => (kind === "pickaxe" ? Number(reservePick(c)) - Number(reservePick(a)) : 0) || gearRank(c) - gearRank(a));
          // Un repuesto de pico para minas largas; no tirar el mejor ni su reserva.
          for (const i of list.slice(kind === "pickaxe" ? 2 : 1)) duplicates.add(i);
        }
        let seeds = 0, stone = 0;
        for (const i of slots()) {
          if (!safe()) return;
          const seed = /(^wheat_seeds$|_seeds$)/.test(i.name);
          const extraSeeds = seed && seeds >= 16;
          if (seed) seeds += i.count;
          const extraStone = i.name === "cobblestone" && stone >= 128;
          if (i.name === "cobblestone") stone += i.count;
          const junk = /^(gravel|pointed_dripstone|rotten_flesh|poisonous_potato|spider_eye|diorite|granite|andesite|tuff|calcite|raw_copper|copper_ingot|.*_sapling|.*_tulip|dandelion|poppy)$/.test(i.name)
            || i.name === "arrow" && i.count <= 8 || extraSeeds || extraStone || duplicates.has(i);
          if (junk) await b.tossStack(i).catch(() => {});
          else if (seed && i.count > 16 && b.toss) await b.toss(i.type, i.metadata ?? null, i.count - 16).catch(() => {});
        }
      }
      const rules = [/_sword$/, /_pickaxe$/, /_axe$/, /_shovel$/, n => kitFood(n) || b.food <= 4 && n === "chicken", /^torch$/, /^(cobblestone|cobbled_deepslate|dirt|netherrack|.*_planks)$/];
      for (let k = 0; k < rules.length && safe(); k++) {
        const rule = rules[k], matches = n => typeof rule === "function" ? rule(n) : rule.test(n);
        const choices = slots().filter(i => matches(i.name)).sort((a, c) => gearKind(a.name) ? gearRank(c) - gearRank(a)
          : Number(/^cooked_|^bread$|^baked_potato$/.test(c.name)) - Number(/^cooked_|^bread$|^baked_potato$/.test(a.name)) || c.count - a.count);
        const item = choices[0], dest = 36 + k;
        if (item && item.slot !== dest) await b.moveSlotItem(item.slot, dest);
        if (!item && b.inventory.slots[dest]) {
          const empty = Array.from({ length: 27 }, (_, i) => i + 9).find(i => !b.inventory.slots[i]);
          if (empty !== undefined) await b.moveSlotItem(dest, empty);
        }
      }
      for (const src of [43, 44]) {
        if (!safe()) return;
        const dest = Array.from({ length: 27 }, (_, i) => i + 9).find(i => !b.inventory.slots[i]);
        if (b.inventory.slots[src] && dest !== undefined) await b.moveSlotItem(src, dest);
      }
    } finally { this._organizing = false; }
  }

  _tirarBasura() { return this._organizeInventory(); }

  // Fabrica (si hace falta) y pone un mueble en su lugar
  async _furnish(O, f) {
    const b = this.bot, job = this.current, V = O.constructor, pos = O.offset(...f.at);
    let cur = b.blockAt(pos);
    if (cur?.boundingBox === "block" && !/crafting_table|furnace|chest|_bed|_door|torch/.test(cur.name)) { await this._goto(pos, 8000); await b.dig(cur).catch(() => {}); cur = b.blockAt(pos); } // tierra que quedó (o que puso al moverse) en el lugar del mueble
    if (cur && f.item === "bed" && cur.name.endsWith("_bed") && completeBed(b, cur) && !this.memory.bed && (await this._goto(O.offset(...f.stand), 15000))) await this._setSpawn(cur); // cama puesta pero nunca usada
    if (!cur || cur.name.includes(f.item) || cur.boundingBox !== "empty") { if (cur && !cur.name.includes(f.item)) this._journal(`  mueble ${f.item}: el lugar tiene ${cur.name}`); return false; } // ya está u ocupado
    const find = () => b.inventory.items().find(i => (f.item === "bed" ? /_bed$/ : f.item === "door" ? /^(oak|spruce|birch|jungle|acacia|dark_oak|mangrove|cherry)_door$/ : new RegExp(`^${f.item}$`)).test(i.name));
    if (!find() && f.item === "bed" && this.memory.bed) await this._mudarCama(); // ya tiene una puesta afuera: la trae
    if (!find()) await this._craftFurniture(f.item);
    const item = find();
    if (!item) { this._journal(`  mueble ${f.item}: no lo tiene ni lo pudo fabricar`); return false; }
    if (!(await this._goto(O.offset(...f.stand), 15000))) { this._journal(`  mueble ${f.item}: no llegó a ${O.offset(...f.stand)}`); return false; }
    if (f.item === "bed") {
      if (this.bot !== b || this.current !== job || job?.cancelled) return false;
      for (const floor of [pos.offset(0, -1, 0), pos.offset(1, -1, 0)]) {
        if (b.blockAt(floor)?.boundingBox !== "block") await this._placeAt(floor, this.memory.house?.material || "dirt").catch(() => {});
        if (this.bot !== b || this.current !== job || job?.cancelled) return false;
      }
      const bed = await this._placeBed(pos, item.name, [[1, 0]], true);
      if (!bed) return false;
      await this._setSpawn(bed); return true;
    }
    // el server rechazaba ponerlo sobre el piso (agujero abajo o sin línea de vista): rellena el piso y prueba contra las paredes de al lado
    if (b.blockAt(pos.offset(0, -1, 0))?.boundingBox !== "block") await this._placeAt(pos.offset(0, -1, 0), this.memory.house?.material || "dirt").catch(() => {});
    let err;
    for (const [dx, dy, dz] of [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]) {
      const ref = b.blockAt(pos.offset(dx, dy, dz));
      if (ref?.boundingBox !== "block" || /crafting_table|furnace|chest|_bed|_door/.test(ref.name)) continue; // abrir un mueble en vez de apoyar
      try { await b.equip(item, "hand"); await b.placeBlock(ref, new V(-dx, -dy, -dz)); err = null; break; } catch (e) { err = e; }
      if (b.blockAt(pos)?.name.includes(f.item)) { err = null; break; }
    }
    if (err !== null) { this._journal(`  mueble ${f.item}: no lo pudo poner (${err?.message || "sin bloque donde apoyarlo"})`); return false; }
    if (f.item === "bed") { const bed = b.blockAt(pos); if (bed?.name.endsWith("_bed")) await this._setSpawn(bed); }
    return true;
  }

  // Usar la cama marca ahí dónde reaparece (de día no duerme pero igual lo marca)
  async _setSpawn(bed) {
    try { await this.bot.activateBlock(bed); } catch {}
    if (this.bot.isSleeping) await this.bot.wake().catch(() => {});
    this.memory.bed = [bed.position.x, bed.position.y, bed.position.z];
    this._save();
  }

  async _craftFurniture(item) {
    const b = this.bot, job = this.current;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled;
    if (item === "crafting_table") return this._craft("crafting_table", null);
    let table = b.findBlock({ matching: b.registry.blocksByName.crafting_table.id, maxDistance: 5 });
    if (item === "door" && !table) {
      // Reparar desde afuera también necesita mesa: reservar tablas para fabricarla y para la puerta.
      await this._planks(invNames(b).includes("crafting_table") ? 6 : 10);
      if (!alive()) return false;
      if (!invNames(b).includes("crafting_table") && countIn(b, /_planks$/) < 4) {
        this._journal("  puerta: reparación sin madera suficiente para fabricar la mesa y la puerta"); return false;
      }
      table = await this._table();
      if (!alive()) return false;
      if (!table) { this._journal("  puerta: reparación sin mesa: no pudo fabricarla o colocarla al alcance"); return false; }
    }
    if (!table) return false;
    if (item === "furnace") return this._craft("furnace", table);
    await this._planks(8);
    if (!alive()) return false;
    if (item === "door") {
      for (let k = 0; k < 2 && countIn(b, /^oak_planks$/) < 6; k++) {
        if (!countIn(b, /^oak_log$/) || !(await this._craft("oak_planks", null))) break;
      }
      if (countIn(b, /^oak_planks$/) >= 6) return this._craft("oak_door", table);
    }
    const wood = b.inventory.items().filter(i => /_planks$/.test(i.name)).sort((x, y) => y.count - x.count)[0]?.name.replace(/_planks$/, ""); // la madera de la que más tiene (la puerta pide 6 iguales)
    if (item === "chest") { // pide 8 tablas de la MISMA madera: con 1 de roble y 4 de abedul no salía
      const top = () => b.inventory.items().filter(i => /_planks$/.test(i.name)).sort((x, y) => y.count - x.count)[0];
      for (let i = 0; i < 4 && (top()?.count || 0) < 8; i++) {
        const t = top()?.name.replace(/_planks$/, ""), logs = b.inventory.items().filter(it => LOG_RE.test(it.name) && b.registry.itemsByName[it.name.replace(/_log$/, "_planks")]);
        const log = logs.find(l => l.name === `${t}_log`) || logs[0];
        if (!log || !(await this._craft(log.name.replace(/_log$/, "_planks"), null))) break;
      }
      return this._craft("chest", table);
    }
    if (item === "door") {
      if (!wood || countIn(b, new RegExp(`^${wood}_planks$`)) < 6) {
        this._journal("  puerta: reparación sin madera: necesita 6 tablas de la misma especie"); return false;
      }
      return this._craft(`${wood}_door`, table);
    }
    if (item === "bed") { // 3 lanas del mismo color (de cazar ovejas) + 3 tablas
      const wool = b.inventory.items().find(i => /_wool$/.test(i.name) && i.count >= 3);
      return wool ? this._craft(wool.name.replace(/_wool$/, "_bed"), table) : false;
    }
    return false;
  }

  // De noche: si tiene casa, va, se encierra y duerme en la cama (si tiene); si no, el pozo
  async _dormirEnCasa() {
    const b = this.bot, h = this.memory.house, job = this.current, V = b.entity.position.constructor;
    if (!validHouse(h)) return null;
    const O = new V(h.x, h.y, h.z);
    if (this._doorUnsafe()) return null;
    const budget = shelterTravelBudget(b.entity.position.distanceTo(O));
    if (!insideHouse(h, b.entity.position) && (!budget || !(await this._goto(O.offset(1, 0, 2), budget)))) return null;
    if (this.current !== job || this.bot !== b) return null;
    if (this._defendShelter()) return null;
    const d = this._discoverHouseDoor(), doorPos = d && new V(d.x, d.y, d.z), door = doorPos && b.blockAt(doorPos);
    if (/_door$/.test(door?.name || "") && door.getProperties?.().open === true) {
      await b.activateBlock(door).catch(() => {});
      if (this.current !== job || this.bot !== b || !(await this._waitBlock(doorPos, block => block?.getProperties?.().open === false))) return null;
    }
    if (!(await this._secureHouse()) || this.current !== job || this.bot !== b) return null;
    this._shelteredJob = job; // _goto entra usando _entrarACasa y cierra la puerta
    const bed = b.findBlock({ matching: blk => /_bed$/.test(blk.name), maxDistance: 6 });
    let slept = false;
    if (bed) try { await b.sleep(bed); slept = true; this.memory.bed = [bed.position.x, bed.position.y, bed.position.z]; this._save(); } catch {} // dormir marca la reaparición
    if (!(await this._waitShelterNight(job))) return null;
    slept ||= b.isSleeping; // b.sleep a veces rechaza aunque se haya acostado
    if (b.isSleeping) await b.wake().catch(() => {});
    return { ok: true, text: slept ? "Dormiste en la cama de tu casa y amaneció." : "Pasaste la noche encerrada en tu casa y ya es de día." };
  }

  // Su cama cerca: se acuesta y espera que amanezca. Con monstruos al lado no deja dormir: null y va al pozo
  async _dormirEnCama() {
    const b = this.bot, job = this.current, P = new (b.entity.position.constructor)(...this.memory.bed);
    const d = b.entity.position.distanceTo(P);
    if (this._inShelter() && !shelterExitSafe(b) || this._spawnCampLocked()) return null;
    const budget = shelterTravelBudget(d);
    if (!budget || d > 3 && !(await this._goto(P, budget)) && b.entity.position.distanceTo(P) > 3) {
      this._journal(`  cama: no llegó (a ${Math.round(d)} bloques de ${P})`); return null; }
    if (this.current !== job || this.bot !== b) return null;
    if (this._defendShelter()) return null;
    if (insideHouse(this.memory.house, P) && !(await this._secureHouse())) return null;
    if (this.current !== job || this.bot !== b) return null;
    const bed = b.blockAt(P);
    if (!/_bed$/.test(bed?.name || "")) { this._journal(`  cama: en ${P} hay ${bed?.name}`); if (bed) { this.memory.bed = null; this._save(); } return null; } // la rompieron: ya no reaparece ahí, hace otra
    try { await b.sleep(bed); } catch (e) { this._journal(`  cama: no pudo dormir (${e.message})`); return null; }
    if (!(await this._waitShelterNight(job))) return null;
    if (b.isSleeping) await b.wake().catch(() => {});
    return { ok: true, text: "Dormiste en tu cama y se hizo de día de un salto." };
  }

  // Vuelve adonde murió y junta lo que quedó tirado
  async _recuperar() {
    const b = this.bot, d = b.nyraDeath;
    if (!d || !recoverySafe(b, d.by || this.memory.lastDeath?.by || this._lastHitBy || b.nyraLastHitBy))
      return { ok: false, text: "Antes de volver donde moriste, necesitás equiparte para el monstruo que puede seguir ahí." };
    b.nyraDeath = null; delete this.memory.lastDeath;
    const arrived = await this._goto(d.pos, 60000);
    const got = await this._pickup();
    this._journal(`  recuperar: ${arrived ? "llegó" : "no llegó"} a ${d.pos}, juntó ${got || "nada"}`);
    return got ? { ok: true, text: `Volviste adonde moriste en Minecraft y recuperaste ${got}.` } : { ok: false, text: "Volviste a buscar lo que se te cayó al morir en Minecraft pero no lo encontraste." };
  }

  // Caja de bloques alrededor (pies, cabeza y techo): null si no le alcanzan los bloques
  async _caja() {
    const b = this.bot, job = this.current, f = b.entity.position.floored();
    const box = [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1], [0, 2, 0]].map(c => f.offset(...c));
    for (const q of box) if (this.current === job && (await this._placeAt(q, "dirt")) === "nomat") break;
    return box.every(q => b.blockAt(q)?.boundingBox === "block") ? box : null;
  }

  // Con poca vida de día: come, se encierra y espera a curarse (andaba talando con 1 corazón y la mataban)
  async _descansar() {
    const b = this.bot, job = this.current, start = b.health;
    await this._eat();
    const h = this.memory.house, V = b.entity.position.constructor;
    const atHome = validHouse(h) && h.done && b.entity.position.distanceTo(new V(h.x, h.y, h.z)) <= 32
      && await this._goto(new V(h.x + 1, h.y, h.z + 2), 20000);
    const box = atHome ? null : await this._caja();
    for (let t = 0; t < 30 && this.current === job && b.health < 16; t++) { if (b.food < 18) await this._eat(); await new Promise(r => setTimeout(r, 3000)); }
    if (box) for (const q of box.slice(0, 2)) await b.dig(b.blockAt(q)).catch(() => {});
    return b.health > start + 4 ? { ok: true, text: `Descansaste en Minecraft hasta curarte (de ${Math.round(start / 2)} a ${Math.round(b.health / 2)} corazones).` }
      : { ok: false, text: "Quisiste descansar para curarte en Minecraft pero no te subió la vida (te falta comida)." };
  }

  // Elegir primero un pozo viable; si no hay, al menos suelo seco para una caja.
  async _shelterGround(canContinue) {
    const b = this.bot, at = p => b.blockAt(p), current = b.entity.position.floored();
    if (safeShelterPit(b, current)) return current;
    const floors = b.findBlocks({ matching: blockIds(b, ["grass_block", "dirt", "stone", "andesite", "diorite", "granite", "coarse_dirt", "podzol", "sand", "gravel"]),
      maxDistance: 32, count: 64 });
    const spots = floors.map(p => p.offset(0, 1, 0)).filter(p => dryShelterSpot(at, p))
      .sort((a, c) => Number(safeShelterPit(b, c)) - Number(safeShelterPit(b, a)) || a.distanceTo(current) - c.distanceTo(current));
    for (const spot of spots.slice(0, 6)) {
      if (!canContinue()) return null;
      if (await this._goto(spot, 15000) && canContinue() && dryShelterSpot(at, b.entity.position.floored()))
        return b.entity.position.floored();
    }
    if (canContinue() && dryShelterSpot(at, current)) return current;
    if (canContinue() && b.entity.isInWater) await this._swimToShore().catch(() => {});
    return canContinue() && dryShelterSpot(at, b.entity.position.floored()) ? b.entity.position.floored() : null;
  }

  async _gatherShelterDirt(want, canContinue) {
    const b = this.bot, end = Date.now() + 30000;
    const spots = b.findBlocks({ matching: blockIds(b, ["dirt", "grass_block", "podzol", "mycelium"]), maxDistance: 6, count: 24 });
    for (const p of spots) {
      if (!canContinue() || Date.now() >= end || countIn(b, /^dirt$/) >= want) break;
      const feet = b.entity.position.floored(), block = b.blockAt(p);
      if (p.x === feet.x && p.z === feet.z || houseProtected(this.memory.house, p)
        || !/^(dirt|grass_block|podzol|mycelium)$/.test(block?.name || "") || block.diggable === false || fluidNear(q => b.blockAt(q), p)) continue;
      if (!(await this._approachFurnace(p)) || !canContinue()) continue;
      try { await b.dig(b.blockAt(p)); await this._pickup(); } catch {}
    }
    this._journal(`  refugio: juntó tierra, ahora tiene ${countIn(b, /^dirt$/)} para taparse`);
  }

  async _capShelterRoof(top, canContinue) {
    const b = this.bot, job = this.current, V = top.constructor;
    const alive = () => this.bot === b && this.current === job && !job?.cancelled && canContinue() && !travelNeedsAir(b);
    if (!alive()) return false;
    if (b.blockAt(top)?.boundingBox === "block") return true;
    if (houseProtected(this.memory.house, top) || top.y < b.entity.position.y + 1.8) {
      this._journal(`  refugio: no puede tapar ${top} sin bloquear el cuerpo o la casa`); return false;
    }
    let supports = 0;
    for (let pass = 0; pass < 2; pass++) for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      if (!alive()) return false;
      const ref = b.blockAt(top.offset(dx, 0, dz));
      if (ref?.boundingBox !== "block" || /_door$|_bed$|chest|furnace|crafting_table/.test(ref.name)) continue;
      supports++;
      const fill = b.inventory.items().find(i => i.count > 0 && SHELTER_FILL.test(i.name));
      if (!fill) { this._journal("  refugio: sin bloques para completar el techo; conserva el pozo sin seguir cavando"); return false; }
      try {
        await b.equip(fill, "hand");
        if (!alive()) return false;
        await b.lookAt(top.offset(dx * 0.5 + 0.5, 0.5, dz * 0.5 + 0.5), true);
        if (!alive()) return false;
        await b.placeBlock(ref, new V(-dx, 0, -dz));
        if (!alive()) return false;
        if (await this._waitBlock(top, block => block?.boundingBox === "block")) {
          this._journal(`  refugio: techo confirmado en ${top} con ${fill.name}`); return alive();
        }
        this._journal(`  refugio: techo sin confirmar en ${top}; reintenta otra cara`);
      } catch (e) { this._journal(`  refugio: no pudo tapar ${top} con ${fill.name}: ${e.message}`); }
    }
    if (!supports) this._journal(`  refugio: sin apoyo lateral para el techo en ${top}`);
    return false;
  }

  // Casa/cama a distancia caminable; sin ellas, tierra firme y techo comprobado.
  async _refugio() {
    if (this._spawnCampLocked() || respawnThreat(this.bot) && nearestHostile(this.bot, 3) && this._shouldFlee(nearestHostile(this.bot, 3))) return this._spawnShelter();
    const b = this.bot, job = this.current, at = p => b.blockAt(p), V = b.entity.position.constructor;
    const startedInWater = b.entity.isInWater;
    const alive = () => this.current === job && !job?.cancelled && this.bot === b && b.health > 0;
    // La cobertura real manda sobre la entrada recordada: no volver a cavar ni viajar para curarse.
    if ((b.health <= LOW_HP || this._shelterRecovery === b && b.health < 16) && this._shelterCover()
      && !recoveryFoodAction(b)) return this._holdShelter(nearestHostile(b, 5));
    const failed = text => { this.memory.shelterFailedAt = Date.now(); this._save(); return { ok: false, text }; };
    const exitPit = async entrance => {
      if (pitExitCooling(b)) return failed("La salida del pozo sigue bloqueada; esperás antes de reintentar.");
      await this._climbOut(entrance);
      if (!alive()) return null;
      if (b.entity.position.y < entrance.y - 0.5) {
        this._journal("  refugio: no pudo subir apilando bloques; cava una escalera para salir del pozo");
        await this._climbUp(entrance.y + 1);
      }
      if (!alive()) return null;
      if (b.entity.position.y < entrance.y - 0.5) {
        b.nyraPitExit = { position: b.entity.position.floored(), retryAfter: Date.now() + 2 * 60000 };
        return failed("No pudiste salir del pozo; conservás la entrada y esperás 2 minutos antes de reintentar.");
      }
      delete b.nyraPitExit;
      delete this.memory.shelterPit; this._save();
      return { ok: true, text: "Saliste del refugio a la superficie para seguir con tus tareas de día." };
    };
    const finishPit = async entrance => {
      if (shelterExitSafe(b) && (b.health > LOW_HP || recoveryFoodAction(b))) {
        this._journal("  refugio: ya es seguro salir de día; intenta subir sin volver a tapar el pozo");
        return exitPit(entrance);
      }
      const top = entrance.offset(0, -1, 0);
      if (!(await this._capShelterRoof(top, alive))) return alive()
        ? failed("Cavaste un refugio pero no pudiste taparlo; necesitás completar el techo antes de seguir cavando.") : null;
      if (!alive()) return null;
      this._shelteredJob = job;
      this._event("Te metiste en un pozo seco y lo tapaste para pasar la noche a salvo.", true);
      if (!(await this._waitShelterNight(job)) || !alive()) return null;
      const result = await exitPit(entrance);
      return result?.ok ? { ok: true, text: "Sobreviviste la noche en tu refugio y saliste a la mañana." } : result;
    };
    // Una huida que interrumpe el refugio tampoco habilita trabajar en la cueva de noche.
    if (isNight(b.time?.timeOfDay ?? 0) && !nightReady(b)) { this.memory.shelterFailedAt = Date.now(); this._save(); }
    if (this._defendShelter()) return null;
    if (!this._inShelter() && returnBeforeDark(b)) {
      if (underground(b)) await this._exitCave();
      if (!alive()) return null;
      const home = homePosition(b), distance = home.distanceTo(b.entity.position);
      const arrived = await this._goto(home, Math.min(240000, Math.max(60000, distance * 1000 + 30000)));
      if (!alive()) return null;
      if (!arrived) return failed("Empezaste a volver a casa antes del anochecer pero no pudiste completar el camino.");
      if (!isNight(b.time.timeOfDay)) return { ok: true, text: "Volviste a casa antes de que oscurezca para no quedar lejos sin equipo." };
    }
    await b.waitForChunksToLoad().catch(() => {});
    if (!alive()) return null;
    const pendingPit = this.memory.shelterPit;
    if (Array.isArray(pendingPit?.entrance) && pendingPit.entrance.length === 3 && pendingPit.entrance.every(Number.isFinite)) {
      const entrance = new V(...pendingPit.entrance), feet = b.entity.position.floored();
      if (feet.x === entrance.x && feet.z === entrance.z && feet.y <= entrance.y - 3) {
        this._journal(`  refugio: retoma techo pendiente en ${entrance.offset(0, -1, 0)} sin cavar más`);
        return finishPit(entrance);
      }
      delete this.memory.shelterPit; this._save(); // salió del pozo: no sellar una ubicación abandonada
    }
    // También reconocer un pozo anterior a este registro (o a una recarga), antes de profundizarlo.
    const feet = b.entity.position.floored?.(), cap = feet?.offset(0, 2, 0);
    if (feet && !insideHouse(this.memory.house, feet) && dryShelterSpot(at, feet) && !houseProtected(this.memory.house, cap)
      && !fluidNear(at, cap) && [[1, 0], [-1, 0], [0, 1], [0, -1]].every(([x, z]) =>
        [0, 1].every(y => at(feet.offset(x, y, z))?.boundingBox === "block"))) {
      const entrance = feet.offset(0, 3, 0);
      this.memory.shelterPit = { entrance: [entrance.x, entrance.y, entrance.z] }; this._save();
      this._journal(`  refugio: reconoce pozo existente; completa techo en ${cap} sin cavar más`);
      return finishPit(entrance);
    }
    if (nightReady(b)) {
      if (!bedReachable(b)) return null;
      const result = await this._dormirEnCama();
      if (!result && alive()) b.nyraBedFailAt = Date.now();
      return result;
    }
    const h = this.memory.house;
    if (h?.done || validHouse(h)) {
      const result = await this._dormirEnCasa();
      if (!alive()) return null;
      if (result) return result;
    }
    if (this.memory.bed) {
      const result = await this._dormirEnCama();
      if (!alive()) return null;
      if (result) return result;
    }
    if (ACTIONS.cama.can(b)) {
      await this._cama().catch(() => {});
      if (!alive()) return null;
      if (this.memory.bed) { const result = await this._dormirEnCama(); if (!alive()) return null; if (result) return result; }
    }
    if (shelterExitSafe(b) && b.health > LOW_HP) return { ok: false, text: "Ya es de día y no hay monstruos cerca; seguís con tus tareas sin cavar otro refugio." };
    const ground = await this._shelterGround(alive);
    if (!alive()) return null;
    if (!ground) return failed("No encontraste tierra firme para refugiarte; vas a seguir buscando refugio sin salir a trabajar de noche.");
    if (!countIn(b, SHELTER_FILL) && (startedInWater || !safeShelterPit(b, ground))) await this._gatherShelterDirt(4, alive);
    if (!alive()) return null;
    // Recoger tierra puede haberla movido: regresar al piso que comprobó antes.
    if (!safeShelterPit(b, b.entity.position.floored()) && safeShelterPit(b, ground)
      || !dryShelterSpot(at, b.entity.position.floored())) await this._goto(ground, 15000);
    if (!alive()) return null;
    let p = b.entity.position.floored();
    if (!dryShelterSpot(at, p)) return failed("No pudiste salir del agua a tierra firme para armar el refugio.");
    if (!safeShelterPit(b, p)) {
      const nonDirt = countIn(b, /^cobblestone$|_planks$/);
      if (countIn(b, /^dirt$/) + nonDirt < 9) await this._gatherShelterDirt(Math.max(0, 9 - nonDirt), alive);
      if (!alive()) return null;
      if (!dryShelterSpot(at, b.entity.position.floored())) await this._goto(ground, 15000);
      if (!alive() || !dryShelterSpot(at, b.entity.position.floored())) return alive() ? failed("Seguís buscando un piso seco para refugiarte.") : null;
      const box = await this._caja();
      if (!alive()) return null;
      if (!box) return failed("Todavía no pudiste cerrar el refugio con bloques; vas a reintentarlo antes de salir a trabajar.");
      this._shelteredJob = job;
      this._event("Te encerraste en una caja de bloques para pasar la noche a salvo de los monstruos.", true);
      if (!(await this._waitShelterNight(job))) return null;
      if (!alive()) return null;
      for (const q of box.slice(0, 2)) await b.dig(at(q)).catch(() => {});
      return { ok: true, text: "Sobreviviste la noche encerrada en tu refugio y saliste a la mañana." };
    }
    p = b.entity.position.floored();
    // Tierra excavada aporta su propia tapa; la piedra necesita un bloque ya reservado.
    const dirtDrops = [1, 2, 3].some(d => /^(dirt|grass_block|podzol|mycelium)$/.test(at(p.offset(0, -d, 0))?.name || ""));
    if (!countIn(b, SHELTER_FILL) && !dirtDrops) {
      await this._gatherShelterDirt(1, alive);
      if (!alive()) return null;
      if (!countIn(b, SHELTER_FILL)) return failed("No tenés bloques para el techo; necesitás conseguirlos antes de cavar el refugio.");
      const returned = b.entity.position.floored().equals(p) || await this._goto(p, 15000);
      if (!alive()) return null;
      if (!returned) return failed("No pudiste volver al piso del refugio con los bloques para el techo.");
      if (!safeShelterPit(b, p)) return failed("El piso cambió mientras juntabas bloques para el techo.");
    }
    for (const d of [1, 2, 3]) {
      if (!alive()) return null;
      const block = at(p.offset(0, -d, 0));
      if (!block || fluidNear(at, block.position)) return failed("El piso cambió y no era seguro seguir cavando el refugio.");
      await b.dig(block);
      await new Promise(r => setTimeout(r, 400));
    }
    await this._pickup();
    if (!alive()) return null;
    this.memory.shelterPit = { entrance: [p.x, p.y, p.z] }; this._save();
    return finishPit(p);
  }

  // Tapa el hueco arriba de la cabeza (pozo destapado: le pegaban desde arriba)
  async _roof() {
    const b = this.bot, V = b.entity.position.constructor, top = b.entity.position.floored().offset(0, 2, 0);
    if (b.blockAt(top)?.boundingBox === "block") return;
    const block = b.inventory.items().find(i => /^(dirt|cobblestone|cobbled_deepslate|andesite|diorite|granite)$/.test(i.name));
    const side = [[1, 0], [-1, 0], [0, 1], [0, -1]].find(([dx, dz]) => b.blockAt(top.offset(dx, 0, dz))?.boundingBox === "block");
    if (!block || !side) return;
    await b.equip(block, "hand");
    await b.placeBlock(b.blockAt(top.offset(side[0], 0, side[1])), new V(-side[0], 0, -side[1]));
  }

  // Si quedó adentro de un pozo tapado (p. ej. se reinició NYRA de noche en el refugio), sale antes de hacer otra cosa
  async _unstuck() {
    if (["profundo", "minar"].includes(this.current?.name) && isNight(this.bot.time?.timeOfDay ?? 0) && underground(this.bot)) return;
    const b = this.bot, job = this.current, f = b.entity.position.floored(), solid = p => b.blockAt(p)?.boundingBox === "block";
    const h = this.memory.house;
    if (insideHouse(h, b.entity.position)) {
      // solo sale para trabajos de afuera; cofre, horno, mesa o cama se hacen adentro (antes salía y fallaba en cada uno)
      const outdoor = OUTDOOR_ACTIONS.test(this.current?.name || "");
      if (outdoor && !(await this._salirDeCasa())) {
        this._journal("  casa: no pudo salir por la puerta; conserva puerta y piso");
        return false;
      }
      return;
    }
    if (pitExitCooling(b)) return false;
    const walled = [[1, 0], [-1, 0], [0, 1], [0, -1]].every(([dx, dz]) => solid(f.offset(dx, 0, dz)) && solid(f.offset(dx, 1, dz)));
    if (walled && solid(f.offset(0, 2, 0))) {
      const pause = () => {
        const position = b.entity.position.floored();
        b.nyraPitExit = { position, retryAfter: Date.now() + 2 * 60000 };
        this._journal(`  refugio: salida del pozo bloqueada en ${position}; espera 2 minutos antes de reintentar`);
        return false;
      };
      if (!shelterExitSafe(b) || b.health <= LOW_HP && !recoveryFoodAction(b)) return pause();
      const top = f.offset(0, 3, 0);
      await this._climbOut(top);
      if (this.current !== job || this.bot !== b || job?.cancelled) return;
      if (b.entity.position.y < top.y - 0.5) {
        this._journal("  refugio: no pudo subir apilando bloques; cava una escalera para salir del pozo");
        await this._climbUp(top.y + 1);
      }
      if (this.current !== job || this.bot !== b || job?.cancelled) return;
      if (b.entity.position.y < top.y - 0.5) return pause();
      delete b.nyraPitExit;
      const entrance = this.memory.shelterPit?.entrance;
      if (Array.isArray(entrance) && entrance[0] === f.x && entrance[2] === f.z) {
        delete this.memory.shelterPit; this._save();
      }
    }
    if (this.current !== job || this.bot !== b) return;
    // quedó en lo hondo (un reinicio a mitad de la mina, o se perdió): para hacer cosas de afuera, primero sube cavando
    if (!["profundo", "herramientas", "minar", "recoger_horno", "explorar"].includes(this.current?.name) && f.y < 45) await this._climbUp(h?.y ?? 63); // explorar usa su ruta de entrada antes de cavar
  }

  // Sale del pozo: rompe el techo y sube apilando bloques debajo suyo (salta y pone uno)
  async _climbOut(top) {
    const b = this.bot, job = this.current, V = top.constructor, wait = ms => new Promise(r => setTimeout(r, ms));
    const alive = () => this.bot === b && this.current === job;
    const roof = b.blockAt(top.offset(0, -1, 0));
    if (roof?.boundingBox === "block") await b.dig(roof).catch(() => {});
    for (let i = 0; i < 4 && alive() && b.entity.position.y < top.y - 0.5; i++) {
      const blk = b.inventory.items().find(x => /^(dirt|cobblestone)$/.test(x.name));
      if (!blk) break;
      await b.equip(blk, "hand").catch(() => {});
      if (!alive()) return;
      const feet = b.entity.position.floored(), startY = b.entity.position.y;
      b.setControlState("jump", true);
      for (let t = 0; t < 12 && alive() && b.entity.position.y < startY + 1; t++) await wait(50);
      if (!alive()) return;
      b.setControlState("jump", false);
      try { await b.placeBlock(b.blockAt(feet.offset(0, -1, 0)), new V(0, 1, 0)); } catch {}
      await wait(300);
    }
    if (!alive()) return;
    const { GoalNear } = this._libs.pf.goals;
    await Promise.race([b.pathfinder.goto(new GoalNear(top.x + 2, top.y, top.z, 1)).catch(() => {}), wait(15000)]);
    b.pathfinder.setGoal(null);
  }

  // pvp.attack no devuelve promesa: espera a que el mob muera o se pierda. Pelea con la mejor espada que tenga
  async _fight(mob, deadline = Infinity, canAttack = () => true) {
    // persecución propia: el plugin pvp después de la primera presa "atacaba" sin pegar nunca (45 s y se escapaba)
    const b = this.bot, job = this.current, { GoalNear } = this._libs.pf.goals, wait = ms => new Promise(r => setTimeout(r, ms));
    const allowed = () => canAttack() && (mob.name !== "enderman" || hostile(b, mob));
    if (!allowed() || !mobReachable(b, mob, hostile(b, mob))) return;
    if (hostile(b, mob) && this._shouldFlee(mob)) { await this._escapar(mob); return; }
    if (avoidUnderwaterTarget(b.entity.position, mob, p => b.blockAt?.(p))) {
      this._journal(`  ignoró ${mob.name}: sumergido demasiado abajo`);
      return;
    }
    const sword = bestOf(b, "_sword") || bestOf(b, "_axe");
    if (sword) await b.equip(sword, "hand").catch(() => {});
    await this._equipArmor(); // escudo a la mano izquierda si lo tiene
    if (this.current !== job || this.bot !== b) return;
    const shield = () => b.inventory.slots[45]?.name === "shield", ranged = /skeleton|stray|pillager|bogged/.test(mob.name);
    let up = false; const guard = on => { if (on === up || (on && !shield())) return; up = on; if (on) b.activateItem(true); else b.deactivateItem(); };
    const hunting = ANIMALS.has(mob.name);
    const end = Math.min(Date.now() + 40000, deadline), t0 = Date.now(), d0 = mob.position.distanceTo(b.entity.position); let hits = 0, best = d0, blocks = 0;
    let progressAt = t0, progressDistance = d0, hitAt = -Infinity, chaseAt = -Infinity;
    try {
      while (mob.isValid && Date.now() < end && this.current === job && this.ready()) {
        if (!allowed()) break;
        if (hostile(b, mob) && this._shouldFlee(mob)) { guard(false); await this._escapar(mob); break; }
        if (underground(b) && !mobReachable(b, mob, hostile(b, mob))) break; // en la superficie una loma no corta la persecución; la paciencia limita el intento sin avance
        if (avoidUnderwaterTarget(b.entity.position, mob, p => b.blockAt?.(p))) break;
        const d = mob.position.distanceTo(b.entity.position);
        if (hunting) {
          if (d < progressDistance - 1 || d <= 3.2) { progressAt = Date.now(); progressDistance = d; }
          const patience = hits > 0 || d <= 6 ? 20000 : 6000;
          if (d >= (criticalHunger(b) ? 40 : 24) || d > 3.2 && Date.now() - hitAt >= patience && Date.now() - progressAt >= patience) break;
        }
        if (d > 48) break; // se fue lejos (elige presas a menos de 40)
        best = Math.min(best, d);
        if (!hunting && d > 5 && Date.now() - hitAt > 6000 && Date.now() - t0 > 12000 && best > d0 - 3 && !hits) break;
        if (d > 3.2 && Date.now() - chaseAt > 900) { chaseAt = Date.now(); const q = mob.position; b.pathfinder.setGoal(new GoalNear(q.x, q.y, q.z, 2)); } // re-apunta a donde está ahora
        if (d <= 3.2) {
          // El objetivo anterior seguía picando y reequipaba el pico aun con el zombie pegado.
          b.pathfinder.setGoal(null); b.stopDigging?.(); b.clearControlStates();
          if (sword && b.heldItem?.name !== sword.name) await b.equip(sword, "hand").catch(() => {});
          guard(false); await b.lookAt(mob.position.offset(0, mob.height * 0.6, 0), true);
          if (this.bot !== b || this.current !== job || job?.cancelled || !allowed()) break;
          if (hostile(b, mob) && this._shouldFlee(mob)) { guard(false); await this._escapar(mob); break; }
          b.attack(mob); hits++; hitAt = Date.now();
          if (shield()) { await b.lookAt(mob.position.offset(0, mob.height * 0.6, 0), true); guard(true); blocks++; } // mientras recarga la espada, se cubre (golpe y escudo)
          await wait(650);
        } else if (ranged && d < 20 && shield()) { await b.lookAt(mob.position.offset(0, mob.height * 0.6, 0), true); guard(true); await wait(200); } // se acerca al esqueleto con el escudo arriba
        else { guard(false); await wait(200); }
      }
    } finally { if (this.current === job && this.bot === b) { guard(false); b.pathfinder.setGoal(null); } }
    if (mob.isValid) this._journal(`  pelea con ${mob.name}: ${hits} golpes en ${Math.round((Date.now() - t0) / 1000)}s, quedó a ${mob.position.distanceTo(b.entity.position).toFixed(1)} (ella en ${b.entity.position.floored()}, él en ${mob.position.floored()})`);
  }

  // Junta lo que quedó tirado cerca (carne, cuero...); devuelve "2 beef" o ""
  async _pickup() {
    const b = this.bot;
    await new Promise(r => setTimeout(r, 600)); // el ítem tarda un toque en aparecer
    const drops = Object.values(b.entities).filter(e => e.name === "item" && e.position.distanceTo(b.entity.position) < 10);
    if (!drops.length) return "";
    const before = new Map(b.inventory.items().map(i => [i.name, i.count]));
    let t;
    try { await Promise.race([b.collectBlock.collect(drops, { ignoreNoPath: true }), new Promise(r => { t = setTimeout(r, 15000); })]); } catch {}
    clearTimeout(t);
    try { b.collectBlock.cancelTask(); } catch {}
    const got = b.inventory.items().map(i => [i.name, i.count - (before.get(i.name) || 0)]).filter(([, n]) => n > 0);
    if ((b.inventory.emptySlotCount?.() ?? 36) <= 3) await this._organizeInventory().catch(() => {});
    return got.map(([n, c]) => `${c} ${n.replace(/_/g, " ")}`).join(", ");
  }

  _mealUnsafe() {
    const b = this.bot;
    if (b.food > 0 && Date.now() - b.nyraDamageAt < 3000) return true;
    const threat = caveThreat(b) || b.food > 0 && nearbyThreat(b, 8);
    return !!threat && !this._inShelter(); // _eat verifica también si entró al refugio
  }

  _exposedToHostile() {
    const b = this.bot;
    return Object.values(b.entities || {}).some(e => {
      if (!hostile(b, e) || e.isValid === false || e.position.distanceTo(b.entity.position) > 3) return false;
      const from = b.entity.position.offset(0, 1.5, 0), to = e.position.offset(0, (e.height || 1.8) * 0.6, 0);
      const n = Math.ceil(from.distanceTo(to) * 5);
      for (let k = 1; k < n; k++) {
        const block = b.blockAt(from.offset((to.x - from.x) * k / n, (to.y - from.y) * k / n, (to.z - from.z) * k / n));
        if (block?.boundingBox === "block") return false;
      }
      return true;
    });
  }

  // Come si tiene hambre y tiene algo comible (no come cosas que hacen mal)
  async _eat() {
    const b = this.bot;
    if (this.current?.name === "respirar") return;
    // la vida solo se regenera con el hambre en 18+: come también para curarse
    if (!b || this._eating || b.health <= 0 || b.food >= 18 || (b.food >= 15 && b.health >= 20)) return;
    if (this._mealUnsafe() || this._exposedToHostile()) return;
    const foods = b.registry.foodsByName || {};
    foodPreparation(b, true);
    const starving = b.food <= 4; // emergencia: no esperar un horno con sólo dos muslos
    const nearFurnace = b.health > LOW_HP && b.food > 6 && (b.findBlock?.({ matching: blockIds(b, ["furnace"]), maxDistance: 16 })?.name === "furnace"
      || pendingFurnaces(b.nyraMemory?.furnaces).some(f => Math.hypot(f.pos.x - b.entity.position.x, f.pos.y - b.entity.position.y, f.pos.z - b.entity.position.z) <= 16));
    const food = [...b.inventory.items()].filter(i => i.count > 0 && foods[i.name]
      && (!BAD_FOOD.has(i.name) || (starving && i.name === "chicken")) && !(nearFurnace && RAW_FOOD.includes(i.name)))
      .sort((a, c) => Number(RAW_FOOD.includes(a.name)) - Number(RAW_FOOD.includes(c.name)))[0];
    if (!food) return;
    this._eating = true;
    try {
      await b.equip(food, "hand");
      if (this.bot !== b || this._mealUnsafe() || this._exposedToHostile()) return;
      await b.consume();
      this._event(`Comiste ${food.name.replace(/_/g, " ")} en Minecraft porque tenías hambre.`);
    } catch {} finally { this._eating = false; }
  }

  _count(re) {
    return this.bot.inventory.items().filter(i => re.test(i.name)).reduce((n, i) => n + i.count, 0);
  }

  _save() {
    if (this._stopped || !this.memoryFile) return;
    try {
      writeFileSync(`${this.memoryFile}.tmp`, JSON.stringify(this.memory));
      renameSync(`${this.memoryFile}.tmp`, this.memoryFile);
    } catch (e) { this.log.warn("⚠️ Minecraft: no pude guardar lo aprendido:", e.message); }
  }

  _journal(text) {
    if (this.memoryFile) try { appendFileSync(this.memoryFile.replace(/\.json$/, "_log.txt"), `${new Date().toLocaleString("es-AR")} ${text}\n`); } catch {}
  }

  // Lo que le pasa en el juego va a NYRA; las cosas normales con 25 s de aire entre una y otra
  _event(text, important = false) {
    if (!this.ready()) return;
    // bitácora de todo lo que le pasa (para revisar cómo juega y qué corregir), al lado de su memoria
    if (this.memoryFile) try { appendFileSync(this.memoryFile.replace(/\.json$/, "_log.txt"), `${new Date().toLocaleString("es-AR")} ${text}\n`); } catch {}
    if (!important && Date.now() - this._lastEventAt < 25000) return;
    this._lastEventAt = Date.now();
    this.onEvent(text);
  }
}
