import { test } from "node:test";
import { EventEmitter } from "node:events";
import { createRequire } from "node:module";
import { performance } from "node:perf_hooks";
import assert from "node:assert/strict";
const mining = await import(process.env.MINECRAFT_TEST_MODULE || "../lib/minecraft.js");
const { available, nextAuto, nightStarted, successRate, isGameTip, nextTool, isNight, housePlan, FURNITURE, chooseMaterial, GOAL_GIVE_UP, nextArmor, SMELT, pickFor, fuelOf, lessonFromTip, parsePlan, MinecraftGame, nextReconnectDelay } = mining;
import { mkdtempSync, readFileSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";

test("followup live safety: stationary exploration retries and cleans its timer outside the loop", async t => {
  for (const caveAfterTravel of [false, true]) {
    const { g, put } = followupGame(), b = g.bot;
    g.current.name = "explorar";
    g._libs.pf.goals.GoalXZ = class { constructor(x, z) { Object.assign(this, { x, z }); } };
    g._leaveVehicle = async () => true;
    let retries = 0, climbed = 0, exited = 0;
    b.pathfinder.goto = async () => { retries++; };
    g._travelPath = async () => {
      if (caveAfterTravel) { put(mp(1, 65, 2), "air"); b.blockAt(mp(1, 65, 2)).skyLight = 0; put(mp(1, 67, 2), "stone"); }
    };
    g._climbUp = async () => { climbed++; };
    g._exitCave = async () => { exited++; };
    t.mock.method(globalThis, "setTimeout", () => ({}));
    assert.equal((await g._explorar()).ok, false);
    assert.equal(retries, caveAfterTravel ? 0 : 2);
    assert.equal(climbed, caveAfterTravel ? 0 : 1);
    assert.equal(exited, caveAfterTravel ? 1 : 0);
    t.mock.restoreAll();
  }
});

test("followup daylight pit: exits a pending or rediscovered shaft without sealing it again", async () => {
  for (const remembered of [true, false]) {
    const { g, put, events } = followupGame(), b = g.bot;
    g.current.name = "refugio"; b.entity.position = mp(1.5, 61, 2.5);
    b.waitForChunksToLoad = async () => {};
    if (remembered) g.memory.shelterPit = { entrance: [1, 64, 2] };
    put(mp(1, 60, 2), "stone");
    for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) for (const y of [0, 1]) put(mp(1 + x, 61 + y, 2 + z), "stone");
    g._capShelterRoof = async () => assert.fail("daylight exit must not seal the shaft");
    g._climbOut = async () => {}; // no blocks for a pillar
    g._climbUp = async y => { assert.equal(y, 65); b.entity.position = mp(3, 64, 2); };
    assert.equal((await g._refugio()).ok, true);
    assert.equal(g.memory.shelterPit, undefined);
    assert.equal(events.some(s => /Te metiste en un pozo/.test(s)), false);
  }
});

test("followup daylight pit: failed ascent keeps the entrance and pauses retries locally", async () => {
  const { g, events } = followupGame(), b = g.bot;
  g.current.name = "refugio"; b.entity.position = mp(1.5, 61, 2.5);
  b.waitForChunksToLoad = async () => {};
  g.memory.shelterPit = { entrance: [1, 64, 2] };
  g._capShelterRoof = async () => assert.fail("do not cap by day");
  let climbs = 0; g._climbOut = g._climbUp = async () => { climbs++; };
  assert.equal((await g._refugio()).ok, false);
  assert.deepEqual(g.memory.shelterPit.entrance, [1, 64, 2]);
  assert.ok(b.nyraPitExit.retryAfter > Date.now());
  assert.equal((await g._refugio()).ok, false);
  assert.equal(climbs, 2, "neither pillar nor stairs repeats during the pause");
  assert.equal(events.some(s => /Sobreviviste/.test(s)), false);
});

test("followup daylight pit: healthy daylight refuge never digs a fresh shaft", async () => {
  const { g } = followupGame(); g.current.name = "refugio";
  g.bot.waitForChunksToLoad = async () => {};
  g._shelterGround = async () => assert.fail("no new daytime pit");
  assert.equal((await g._refugio()).ok, false);
});

function followupBedGame(foot = mp(2, 64, 2), head = mp(3, 64, 2)) {
  const f = followupGame(), { g, put, at, items } = f, b = g.bot;
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  b.registry = require("minecraft-data")("1.21.4");
  require("./lib/plugins/generic_place.js")(b);
  b.supportFeature = name => name === "blockPlaceHasInsideBlock";
  b.swingArm = () => {};
  b.entity.position = foot.offset(-0.8, 0, 0.2);
  put(foot.offset(0, -1, 0), "stone"); put(head.offset(0, -1, 0), "stone");
  items.push({ name: "white_bed", count: 1 });
  const packets = []; let ticked = false;
  b.lookAt = async p => { b.entity.yaw = Math.atan2(b.entity.position.x - p.x, b.entity.position.z - p.z); ticked = false; };
  b.waitForTicks = async () => { ticked = true; };
  b._client = { write: (name, packet) => {
    assert.equal(name, "block_place"); packets.push(packet);
    const p = packet.location.offset(0, 1, 0);
    const dx = Math.round(-Math.sin(b.entity.yaw)), dz = Math.round(-Math.cos(b.entity.yaw));
    const q = p.offset(dx, 0, dz), facing = dx === 1 ? "east" : dx === -1 ? "west" : dz === 1 ? "south" : "north";
    assert.ok(ticked, "rotation must reach a physics tick before placement");
    assert.equal(at(q).name, "air", "head space must be checked before sending");
    assert.equal(at(q.offset(0, -1, 0)).boundingBox, "block", "head needs its own floor");
    put(p, "white_bed", { part: "foot", facing }); put(q, "white_bed", { part: "head", facing });
  } };
  b._placeBlockWithOptions = async (ref, face, options) => b._genericPlace(ref, face, options);
  b.placeBlock = async (ref, face) => b._genericPlace(ref, face, {});
  g._waitBlock = async (p, predicate) => predicate(at(p));
  return { ...f, b, foot, head, packets };
}

test("followup bed placement: checks both cells and preserves orientation through Mineflayer generic placement", async () => {
  for (const head of [mp(3, 64, 2), mp(1, 64, 2), mp(2, 64, 3), mp(2, 64, 1)]) {
    const { g, b, at, foot, packets } = followupBedGame(mp(2, 64, 2), head);
    b.entity.position = mp(0.5, 64, 0.5);
    const bed = await g._placeNear("white_bed", false, mp(1, 64, 2));
    assert.ok(bed); assert.equal(packets.length, 1);
    assert.equal(at(foot).name, "white_bed"); assert.equal(at(head).name, "white_bed");
  }
});

test("followup bed placement: rejects blocked heads, missing floor, water, body and recorded passages before sending", async () => {
  for (const reason of ["blocked", "floor", "water", "body", "route", "pit"]) {
    const { g, b, put, foot, head, packets } = followupBedGame();
    if (reason === "blocked") put(head, "stone");
    if (reason === "floor") put(head.offset(0, -1, 0), "air");
    if (reason === "water") put(head, "water");
    if (reason === "body") b.entity.position = head.offset(0.2, 0, 0.2);
    if (reason === "route") g.memory.mine = { trail: [[foot.x, foot.y, foot.z]] };
    if (reason === "pit") g.memory.shelterPit = { entrance: [foot.x, foot.y + 3, foot.z] };
    assert.equal(await g._placeNear("white_bed", false, mp(1, 64, 2)), null, reason);
    assert.equal(packets.length, 0, reason);
  }
});

test("followup bed placement: house furnishing confirms an east facing pair before saving spawn", async () => {
  const { g, b, at, foot, head, packets } = followupBedGame(mp(2, 64, 1), mp(3, 64, 1));
  g.current.name = "casa"; g.memory.house = { x: 0, y: 64, z: 0 };
  assert.equal(await g._furnish(mp(0, 64, 0), FURNITURE.find(f => f.item === "bed")), true);
  assert.equal(packets.length, 1); assert.equal(at(foot).getProperties().part, "foot");
  assert.equal(at(head).getProperties().part, "head"); assert.equal(at(head).getProperties().facing, "east");
  assert.deepEqual(g.memory.bed, [2, 64, 1]); assert.equal(b.heldItem.name, "white_bed");
});

test("followup bed placement: incomplete pairs and a rescue during aiming cannot register spawn", async () => {
  for (const reason of ["missing head", "wrong facing", "cancelled"]) {
    const { g, b, put, foot, head, packets } = followupBedGame(mp(2, 64, 1), mp(3, 64, 1));
    g.current.name = "casa"; g.memory.house = { x: 0, y: 64, z: 0 };
    if (reason === "cancelled") b.waitForTicks = async () => { g.current = { name: "respirar" }; };
    else {
      const write = b._client.write;
      b._client.write = (...args) => { write(...args); put(head, reason === "missing head" ? "air" : "white_bed", { part: "head", facing: "north" }); };
    }
    assert.equal(await g._furnish(mp(0, 64, 0), FURNITURE.find(f => f.item === "bed")), false, reason);
    assert.equal(g.memory.bed, undefined, reason);
    assert.equal(packets.length, reason === "cancelled" ? 0 : 1);
    assert.equal(b.blockAt(foot).name, reason === "cancelled" ? "air" : "white_bed");
  }
});

test("followup bed placement: furnishing repairs the floor under both halves before placing", async () => {
  const { g, b, put, at, foot, head, items, packets } = followupBedGame(mp(2, 64, 1), mp(3, 64, 1));
  g.current.name = "casa"; g.memory.house = { x: 0, y: 64, z: 0, material: "dirt" };
  put(foot.offset(0, -1, 0), "air"); put(head.offset(0, -1, 0), "air");
  put(mp(2, 63, 0), "stone"); items.push({ name: "dirt", count: 2 });
  b.placeBlock = async (ref, face) => { put(ref.position.offset(face.x, face.y, face.z), b.heldItem.name); b.heldItem.count--; };
  assert.equal(await g._furnish(mp(0, 64, 0), FURNITURE.find(f => f.item === "bed")), true);
  assert.equal(at(foot.offset(0, -1, 0)).name, "dirt"); assert.equal(at(head.offset(0, -1, 0)).name, "dirt");
  assert.equal(packets.length, 1); assert.equal(items.find(i => i.name === "dirt").count, 0);
});

test("followup bed placement: a rescue during the approach retains control in loose and house placement", async () => {
  for (const house of [false, true]) {
    const { g, b, packets } = followupBedGame(mp(2, 64, 1), mp(3, 64, 1));
    const rescue = { name: "respirar" };
    g.current.name = "casa";
    g._goto = async p => { b.entity.position = p; g.current = rescue; return true; };
    if (house) {
      g.memory.house = { x: 0, y: 64, z: 0 };
      assert.equal(await g._furnish(mp(0, 64, 0), FURNITURE.find(f => f.item === "bed")), false);
    } else {
      b.entity.position = mp(-10, 64, 1);
      assert.equal(await g._placeNear("white_bed", false, mp(1, 64, 1)), null);
    }
    assert.equal(packets.length, 0); assert.equal(g.current, rescue); assert.equal(g.memory.bed, undefined);
  }
});

test("followup bed placement: reuse requires complementary halves with matching facing", async () => {
  for (const part of ["head", "foot", "missing"]) {
    const { g, b, put, foot, head, packets } = followupBedGame();
    put(foot, "white_bed", { part: "foot", facing: "east" });
    if (part !== "missing") put(head, "white_bed", { part, facing: "east" });
    b.findBlock = () => b.blockAt(foot);
    assert.equal(await g._placeNear("white_bed"), part === "head" ? b.blockAt(foot) : null);
    assert.equal(packets.length, 0);
  }
});

test("followup bed placement: loose placement stops searching other spots after a rescue during aiming", async () => {
  const { g, b, packets } = followupBedGame(), rescue = { name: "respirar" };
  b.waitForTicks = async () => { g.current = rescue; };
  assert.equal(await g._placeNear("white_bed", false), null);
  assert.equal(packets.length, 0); assert.equal(g.current, rescue);
});

test("followup daylight pit: a failed exit after the sheltered wait also keeps the entrance", async t => {
  const { g } = pendingRoofGame(t);
  const bot = g.bot;
  bot.entity.position.y = 61; g.memory.shelterPit = { entrance: [1, 64, 2] };
  g._waitShelterNight = async () => { bot.time.timeOfDay = 0; return true; };
  g._climbOut = g._climbUp = async () => {};
  assert.equal((await g._refugio()).ok, false);
  assert.deepEqual(g.memory.shelterPit.entrance, [1, 64, 2]);
  assert.ok(bot.nyraPitExit);
});

test("followup bed route: clears an accidental bed, including partial collision boxes, and forgets the removed spawn", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const box of ["block", "empty"]) {
    const { g, put, at, items } = followupGame(), b = g.bot, foot = mp(2, 64, 2), head = mp(3, 64, 2);
    g.current.name = "profundo"; g.memory.bed = [3, 64, 2];
    put(foot.offset(0, -1, 0), "stone"); put(foot, "white_bed", { facing: "east", part: "foot" });
    put(head, "white_bed", { facing: "east", part: "head" }); at(foot).boundingBox = box;
    b.dig = async block => { assert.equal(block.name, "white_bed"); assert.equal(g._digBed, true); put(foot, "air"); put(head, "air"); items.push({ name: "white_bed", count: 1 }); };
    assert.equal(await g._clearMineStep(foot, Infinity), true);
    assert.equal(at(foot).name, "air"); assert.equal(g.memory.bed, null);
    assert.equal(items[0].name, "white_bed"); assert.ok(!g._digBed);
  }
});

test("followup bed route: preserves house beds and restores the intentional dig flag after a refusal", async () => {
  for (const protectedHalf of [false, true]) {
    const { g, put } = followupGame(), b = g.bot, foot = mp(2, 64, 2);
    g.current.name = "profundo"; g.memory.bed = [2, 64, 2];
    put(foot.offset(0, -1, 0), "stone"); put(foot, "white_bed", { facing: "east", part: "foot" });
    put(mp(3, 64, 2), "white_bed", { facing: "east", part: "head" });
    if (protectedHalf) g.memory.house = { x: 3, y: 64, z: 0 };
    let attempts = 0; b.dig = async () => { attempts++; throw Error("server refused bed dig"); };
    assert.equal(await g._clearMineStep(foot, Infinity), false);
    assert.equal(attempts, protectedHalf ? 0 : 1); assert.ok(!g._digBed);
    assert.deepEqual(g.memory.bed, [2, 64, 2]);
  }
});

test("live cap3 followup: raw food without fuel excludes exploration and selects wood even with no logs", async () => {
  const { g, items } = followupGame(), b = g.bot;
  b.food = 16; g.memory.foodPrep = true;
  g.memory.plan = { items: [{ cat: "principal", text: "Conseguir hierro", actions: ["profundo"] }] };
  items.push({ name: "beef", count: 1 }, { name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 });
  b.registry.blocksByName.oak_log = { name: "oak_log", id: 1 };
  b.findBlocks = ({ matching }) => matching.includes(1) ? [mp(5, 64, 2)] : [];
  assert.equal((await g._explorar()).ok, false);
  assert.equal(available(b).includes("explorar"), false);
  for (let i = 0; i < 5; i++) assert.equal(nextAuto(b, Array(i).fill("explorar"), g.memory), "madera");
  b.findBlocks = () => [];
  assert.notEqual(nextAuto(b, [], g.memory), "explorar", "no trees must not re-enable a rejected guard");
  items.splice(0, 1);
  assert.equal(available(b).includes("explorar"), true, "without raw food exploration can search for food");
});

test("live cap3 followup: exploration eligibility preserves visible prey and cave exits with raw food", () => {
  const { g, items, put } = followupGame(), b = g.bot;
  g.memory.foodPrep = true; items.push({ name: "beef", count: 1 });
  const cow = { id: 71, name: "cow", position: mp(25, 64, 2), isValid: true };
  b.entities[71] = cow; surplusHerd(b, cow);
  assert.equal(available(b).includes("explorar"), true);
  b.entities = {};
  assert.equal(available(b).includes("explorar"), false);
  put(mp(1, 65, 2), "air"); b.blockAt(mp(1, 65, 2)).skyLight = 0;
  put(mp(1, 67, 2), "stone");
  assert.equal(available(b).includes("explorar"), true, "leaving a cave remains possible");
  put(mp(1, 67, 2), "air");
  items.push({ name: "bread", count: 8 });
  assert.equal(available(b).includes("explorar"), true);
});

test("live cap3 followup: mining light preparation gathers the first logs before wandering for coal", () => {
  const { g, items } = followupGame(), b = g.bot;
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 });
  g.memory.plan = { items: [{ cat: "principal", text: "Conseguir hierro", actions: ["profundo"] }] };
  b.registry.blocksByName.oak_log = { name: "oak_log", id: 1 };
  b.findBlocks = ({ matching }) => matching.includes(1) ? [mp(5, 64, 2)] : [];
  assert.equal(nextAuto(b, [], g.memory), "madera");
});

function rejectedActionGame() {
  const f = followupGame(), { g } = f;
  g.current = null;
  g._leaveVehicle = async () => true; g._unstuck = async () => true;
  g._eat = g._equipArmor = async () => {}; g._scheduleAuto = () => {};
  g._explorar = g._mirar = async () => ({ ok: false, text: "guard rechazó" });
  g.memory.plan = { items: [{ cat: "principal", text: "Explorar", actions: ["explorar"] }] };
  return f;
}

test("live cap3 followup: three stationary failures block the action for two minutes and choose another", async t => {
  const { g, items, events } = rejectedActionGame(), b = g.bot;
  let now = 10000; t.mock.method(Date, "now", () => now);
  for (let i = 0; i < 2; i++) { await g._run("explorar"); assert.ok(available(b).includes("explorar")); }
  await g._run("explorar");
  assert.equal(available(b).includes("explorar"), false);
  items.push({ name: "stone_pickaxe", count: 1 });
  b.registry.blocksByName.oak_log = { name: "oak_log", id: 1 };
  b.findBlocks = ({ matching }) => matching.includes(1) ? [mp(5, 64, 2)] : [];
  assert.equal(nextAuto(b, [], g.memory), "madera");
  await g._run("explorar");
  assert.equal(g.memory.actions.explorar.fail, 3, "direct dispatch also respects the block");
  assert.ok(events.some(s => /explorar.*120/.test(s)), "diagnose the cooldown");
  now += 119999; assert.equal(available(b).includes("explorar"), false);
  now++; assert.equal(available(b).includes("explorar"), true);
});

test("live cap3 followup: progress, success, interruptions and another action reset consecutive rejections", async () => {
  for (const reset of ["movement", "success", "other action", "interrupted"]) {
    const { g } = rejectedActionGame(), b = g.bot;
    await g._run("explorar"); await g._run("explorar");
    if (reset === "movement") b.entity.position.x += 0.3;
    else if (reset === "other action") await g._run("mirar");
    else {
      g._explorar = async () => reset === "success" ? { ok: true } : null;
      await g._run("explorar");
      g._explorar = async () => ({ ok: false });
    }
    await g._run("explorar"); await g._run("explorar");
    assert.equal(available(b).includes("explorar"), true, reset);
    await g._run("explorar");
    assert.equal(available(b).includes("explorar"), false, reset);
  }
});

test("live cap3 followup: failed actions that travel do not accumulate stationary rejections", async () => {
  const { g } = rejectedActionGame(), b = g.bot;
  g._explorar = async () => { b.entity.position.x += 2; return { ok: false }; };
  for (let i = 0; i < 5; i++) await g._run("explorar");
  assert.equal(available(b).includes("explorar"), true);
});

test("live cap3 followup: action cooldown cannot delay oxygen rescue or night shelter", async t => {
  const { g, put } = rejectedActionGame(), b = g.bot;
  t.mock.method(Date, "now", () => 10000);
  g._respirar = g._refugio = async () => ({ ok: false });
  for (let i = 0; i < 3; i++) await g._run("respirar");
  b.entity.metadata = { 1: 60 }; put(mp(1, 64, 2), "water"); put(mp(1, 65, 2), "water");
  assert.equal(nextAuto(b, [], g.memory), "respirar");
  b.entity.metadata = { 1: 300 }; put(mp(1, 64, 2), "air"); put(mp(1, 65, 2), "air");
  b.time.timeOfDay = 14000;
  for (let i = 0; i < 3; i++) await g._run("refugio");
  assert.equal(nextAuto(b, [], g.memory), "refugio");
  assert.equal(g.memory.actions.refugio.fail, 3);
});

test("live cap3 followup: launch waits a physics tick after forced aim before using the boat", async t => {
  const { g, b, emitter, water } = launchBoatGame();
  const order = []; let uses = 0;
  b.lookAt = async (p, force) => { assert.equal(force, true); assert.deepEqual(p, water.offset(0.5, 8 / 9, 0.5)); order.push("look"); };
  b.waitForTicks = async n => { assert.equal(n, 1); order.push("tick"); };
  b.activateItem = () => {
    uses++; assert.deepEqual(order, ["look", "tick"]);
    emitter.emit("entitySpawn", { name: "birch_boat", position: water.offset(0.5, 1, 0.5), isValid: true });
  };
  g._mountBoat = async () => { g.current = { name: "respirar" }; return false; };
  t.mock.method(globalThis, "setTimeout", () => ({}));
  await g._rowTo(mp(60, 64, 2));
  assert.equal(uses, 1); assert.equal(emitter.listenerCount("entitySpawn"), 0);
});

test("live cap3 followup: launch rechecks cancellation and water safety after the physics tick", async () => {
  for (const change of ["cancel", "replace", "flow", "occlude", "out of reach"]) {
    const { g, b, put, water } = launchBoatGame();
    b.waitForTicks = async () => {
      if (change === "cancel") g.current.cancelled = true;
      if (change === "replace") g.current = { name: "respirar" };
      if (change === "flow") put(water, "water", { level: 4 });
      if (change === "occlude") put(mp(2, 64, 2), "stone");
      if (change === "out of reach") b.entity.position.x -= 10;
    };
    b.activateItem = () => assert.fail(`unsafe launch: ${change}`);
    assert.equal(await g._rowTo(mp(60, 64, 2)), false);
  }
});

test("live cap3 followup: carried boats and boats arriving during preparation prevent crafting duplicates", async () => {
  for (const arrival of ["already carried", "planks", "table"]) {
    const { g, items } = followupGame(), boat = { name: "oak_boat", count: 1 };
    items.push({ name: "oak_planks", count: 16 });
    g.bot.registry.itemsByName.oak_boat = { id: 1 };
    if (arrival === "already carried") items.push(boat);
    g._planks = async () => { if (arrival === "planks") items.push(boat); };
    g._table = async () => { if (arrival === "table") items.push(boat); return {}; };
    g._craft = async () => assert.fail(`duplicate boat: ${arrival}`);
    assert.equal(await g._boat(), boat);
  }
});

test("live cap3: air decisions prefer the water column overhead to lateral air", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.position = mp(59.7, 42.2, 76.3); b.entity.metadata = { 1: 60 };
  for (let y = 42; y <= 49; y++) put(mp(59, y, 76), "water");
  const decision = mining.airEscapeDecision(b);
  assert.equal(decision.kind, "surface");
  assert.deepEqual(decision.target, mp(59, 44, 76));
  assert.deepEqual(decision.air, mp(59, 50, 76));
  put(mp(59, 44, 76), "stone");
  assert.equal(mining.airEscapeDecision(b).kind, "dig", "open the overhead obstruction instead of chasing lateral air");
});

test("live cap3: dry standing eyes in swimming pose keep ascending", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.position = mp(59.7, 42.8, 76.3); b.entity.metadata = { 1: 60 };
  put(mp(59, 42, 76), "water"); put(mp(59, 43, 76), "water");
  assert.equal(mining.airEscapeDecision(b).kind, "rise");
});

test("live cap3: emergency swimming rejects a lower shore and keeps looking up beyond the initial phase", async t => {
  const { g, put } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.entity.position = mp(59.7, 42.2, 76.3); b.entity.metadata = { 1: 60 };
  b.blockAt = p => ({ position: p.floored(), name: p.y < 60 ? "water" : "air", boundingBox: "empty" });
  const shore = { position: mp(63, 35, 71), name: "stone", boundingBox: "block" };
  const at = b.blockAt;
  b.blockAt = p => p.floored().equals(shore.position) ? shore
    : p.x >= 63 && p.z < 72 && p.y >= 36 ? { position: p.floored(), name: "air", boundingBox: "empty" } : at(p);
  b.findBlock = ({ matching }) => {
    assert.equal(matching({ position: null, name: "stone", boundingBox: "block" }), true,
      "Mineflayer checks palette blocks without coordinates before scanning the section");
    assert.equal(matching(shore), false); return null;
  };
  const controls = new Map(), looked = [];
  b.setControlState = (n, v) => controls.set(n, v); b.clearControlStates = () => controls.clear();
  b.lookAt = async p => { looked.push(p); assert.ok(p.y >= b.entity.position.y + 3, "sustained upward pitch"); };
  b.pathfinder.goto = () => assert.fail("no pathfinding during oxygen rescue");
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    now += ms; assert.equal(controls.get("jump"), true);
    if (now >= 4500) b.entity.metadata[1] = 300;
    queueMicrotask(fn); return {};
  });
  assert.equal((await g._respirar()).ok, true);
  assert.ok(now >= 4500); assert.ok(looked.length > 20);
});

test("live cap3: mining refuses to remove the last floor over a deep shaft", async () => {
  const { g, world } = miningGame(undefined, "profundo"), floor = mp(0, 15);
  world.put(mp(0), "air"); world.put(floor, "iron_ore", { 2: true });
  for (let y = 1; y <= 14; y++) world.put(mp(0, y), "cave_air");
  assert.equal(await g._harvest([floor], 1, target => pickFor(g.bot, target), ["profundo"]), 0);
  assert.equal(world.blockAt(floor).name, "iron_ore");
});

test("live cap3: harvesting never navigates down to ore more than three blocks below", async () => {
  const { g, world } = miningGame(undefined, "profundo"), ore = mp(2, 12);
  world.put(ore, "iron_ore", { 2: true }); world.put(ore.offset(0, 1, 0), "air");
  g.bot.pathfinder.goto = () => assert.fail("do not chase the vein into a pit");
  assert.equal(await g._harvest([ore], 1, target => pickFor(g.bot, target), ["profundo"]), 0);
});

test("live cap3: a descending mining step checks the shaft before any excavation", async () => {
  const { g, world } = miningGame(undefined, "profundo");
  for (let y = 1; y <= 14; y++) world.put(mp(1, y), "cave_air");
  let dug = 0; g.bot.dig = async () => { dug++; };
  assert.equal(await g._step(1, -1, 0), false); assert.equal(dug, 0);
});

test("live cap3: mine route clearance rejects an open step without safe support", async () => {
  const { g, world } = miningGame(undefined, "profundo");
  for (let y = 1; y <= 17; y++) world.put(mp(1, y), "cave_air");
  assert.equal(await g._clearMineStep(mp(1), Date.now() + 1000), false);
});

test("live cap3: every protected movement rejects deep drops and unsafe floor excavation", () => {
  const { g, world } = miningGame(undefined, "profundo"), b = g.bot;
  b.registry.blocksArray = [];
  for (let y = 1; y <= 14; y++) world.put(mp(0, y), "cave_air");
  const moves = [{ x: 1, y: 16, z: 0 }, { x: 1, y: 12, z: 0 },
    { x: 0, y: 15, z: 0, toBreak: [mp(0, 15)] }];
  const mv = { exclusionAreasBreak: [], exclusionAreasPlace: [], blocksCantBreak: new Set(), getNeighbors: () => moves };
  mining.protectHouseMovements(mv, b, g.memory);
  assert.deepEqual(mv.getNeighbors(mp(0)), [moves[0]]);
});

test("live cap3: disconnect diagnostics retain both structured kick and end reasons in the journal", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const bots = [], journal = [], warnings = [];
  t.mock.method(mineflayer, "createBot", () => {
    const b = Object.assign(new EventEmitter(), { loadPlugin() {}, quit() {},
      entity: {}, inventory: new EventEmitter(), pathfinder: {} });
    bots.push(b); return b;
  });
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const g = new MinecraftGame({ viewerPort: 0, log: { log() {}, warn: s => warnings.push(s) } });
  g._journal = s => journal.push(s); t.after(() => g.stop());
  await g.start();
  bots[0].emit("kicked", { text: "Disconnected", extra: [{ text: "Timed out" }] }, true);
  bots[0].emit("end", "socketClosed");
  assert.ok(journal.some(s => /kicked.*Disconnected.*Timed out/.test(s)));
  assert.ok(journal.some(s => /end.*socketClosed/.test(s)));
  assert.ok(warnings.some(s => /Timed out.*socketClosed/.test(s)));
  await g.start(); bots[1].emit("end", "connectionLost\nsecond line");
  assert.ok(journal.some(s => /end.*connectionLost/.test(s)));
  assert.ok(warnings.some(s => /connectionLost/.test(s)));
  assert.ok(journal.every(s => !s.includes("\n")));
});

test("live cap3: mining support allows three-block drops and rejects deeper, wet or unknown landings", () => {
  for (const [depth, name, expected] of [[1, "stone", true], [4, "stone", true], [5, "stone", false],
    [2, "water", false], [2, "lava", false], [2, "magma_block", false], [2, null, false]]) {
    const feet = mp(0), w = miningWorld();
    for (let d = 1; d <= 5; d++) w.put(feet.offset(0, -d, 0), "cave_air");
    if (name) w.put(feet.offset(0, -depth, 0), name);
    const at = p => !name && p.y === feet.y - depth ? null : w.blockAt(p);
    assert.equal(mining.safeMineSupport(at, feet), expected, `${depth}/${name}`);
  }
});

test("live cap3: harvesting rechecks the floor after equipping the pick", async () => {
  const { g, world } = miningGame(undefined, "profundo"), ore = mp(0, 15);
  world.put(mp(0), "air"); world.put(ore, "iron_ore", { 2: true });
  g.bot.equip = async () => { for (let y = 1; y <= 14; y++) world.put(mp(0, y), "cave_air"); };
  assert.equal(await g._harvest([ore], 1, t => pickFor(g.bot, t), ["profundo"]), 0);
  assert.equal(world.blockAt(ore).name, "iron_ore");
});

test("live cap3: mining confirms a placed landing before moving over it", async t => {
  const { g, world, inventory } = miningGame(undefined, "profundo");
  world.put(mp(1), "air"); world.put(mp(1, 17), "air"); world.put(mp(1, 15), "air");
  inventory.push({ name: "cobblestone", count: 8 });
  g.bot.placeBlock = async () => {}; // server never confirms the placement
  g.bot.lookAt = async () => {};
  g.bot.setControlState = () => assert.fail("must not step over the unconfirmed floor");
  assert.equal(await g._step(1, 0, 0), false);
});

test("live cap3: emergency shore fallback cannot send a submerged bot downward", async () => {
  const { g } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.entity.position = mp(59.7, 42.2, 76.3); b.entity.metadata = { 1: 60 };
  b.blockAt = p => ({ position: p.floored(), name: "water", boundingBox: "empty" });
  const shore = { position: mp(63, 35, 71), name: "stone", boundingBox: "block" };
  b.findBlock = ({ matching }) => { assert.equal(matching(shore), false); return shore; };
  b.lookAt = () => assert.fail("a lower shore must never become a swim target");
  await g._swimToShore(Date.now() + 1000);
});

test("live cap3: returning through the mine never steps into a newly opened shaft", async () => {
  const { g } = followupGame(), b = g.bot;
  g.current.name = "profundo";
  b.setControlState = (name, state) => { if (name === "forward" && state) assert.fail("stop before the shaft"); };
  assert.equal(await g._retrace([mp(2, 63, 2)]), false);
});


test("live followup: deep preparation replaces short-lived picks and crafts sticks from carried wood", async () => {
  const { g, inventory } = branchMiningGame();
  Object.assign(inventory[0], { maxDurability: 131, durabilityUsed: 93 }); // 38 uses is no reserve
  inventory.push({ name: "stone_pickaxe", count: 1, maxDurability: 131 },
    { name: "cobblestone", count: 3 }, { name: "oak_log", count: 1 });
  const crafted = [];
  g._table = async () => ({});
  g._planks = async () => { inventory.find(i => i.name === "oak_log").count--; inventory.push({ name: "oak_planks", count: 4 }); return true; };
  g._craft = async name => {
    crafted.push(name);
    if (name === "stick") inventory.push({ name, count: 4 });
    else { assert.equal(name, "stone_pickaxe"); inventory.push({ name, count: 1, maxDurability: 131 }); }
    return true;
  };
  g._stockTorches = async () => { g.current = { name: "respirar" }; };
  await g._profundo();
  assert.deepEqual(crafted, ["stick", "stone_pickaxe"]);
});

test("live followup: a spent iron pick does not force retreat while a sound stone spare can mine", async () => {
  const { g, inventory, steps } = branchMiningGame(({ g, inventory }, steps) => {
    inventory[0].durabilityUsed = 213;
    if (steps.length === 2) g.bot.food = 6;
  });
  Object.assign(inventory[0], { name: "iron_pickaxe", maxDurability: 250 });
  inventory.push({ name: "stone_pickaxe", count: 1, type: 2, maxDurability: 131 });
  await g._profundo();
  assert.equal(steps.length, 2, "keep working with the spare until a real safety stop");
});

test("live followup: principal profundo outranks the exploration fallback of unavailable minar", () => {
  const { g, items } = followupGame();
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 }, { name: "torch", count: 16 }, { name: "cobblestone", count: 32 });
  g.memory.plan = { items: [
    { cat: "principal", text: "Bajar a minar hierro en profundidad", actions: ["profundo", "minar", "fundir"] },
    { cat: "secundario", text: "Explorar", actions: ["explorar"] },
  ] };
  assert.equal(available(g.bot).includes("profundo"), true);
  assert.equal(available(g.bot).includes("minar"), false);
  assert.equal(nextAuto(g.bot, Array(4).fill("explorar"), g.memory), "profundo");
});

test("live followup: exploration filters wet steps even with full oxygen and restores house movement rules", async () => {
  const { g, put } = followupGame(), b = g.bot;
  g.current.name = "explorar"; b.oxygenLevel = 20;
  g._libs.pf.goals.GoalXZ = class { constructor(x, z) { Object.assign(this, { x, z }); } };
  const dry = { x: 2, y: 64, z: 2 }, feetWet = { x: 3, y: 64, z: 2 }, headWet = { x: 4, y: 64, z: 2 };
  put(mp(3, 64, 2), "water"); put(mp(4, 65, 2), "water");
  const neighbors = () => [dry, feetWet, headWet]; b.pathfinder.movements.getNeighbors = neighbors;
  b.pathfinder.goto = async () => {
    assert.deepEqual(b.pathfinder.movements.getNeighbors({}), [dry]);
    b.entity.position = b.entity.position.offset(10, 0, 0);
  };
  assert.equal((await g._explorar()).ok, true);
  assert.equal(b.pathfinder.movements.getNeighbors, neighbors);
});

test("live followup: deep preparation transfers real chest slots before any crafting", async () => {
  for (const short of [false, true]) {
    const { g, items, put } = followupGame(); g.current.name = "profundo";
    g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
    g.bot.entity.position = mp(-2, 64, 2);
    items.push({ name: "stone_pickaxe", count: 1, slot: 9, type: 7, maxDurability: 131, durabilityUsed: short ? 93 : 0 });
    const stock = Array.from({ length: 4 }, (_, slot) => ({ name: "stone_pickaxe", count: 1, slot, type: 7, maxDurability: 131 }));
    g.memory.chest = { items: stock.map(i => ({ ...i })) };
    let closed = false;
    g._goto = async () => true;
    g.bot.openContainer = async () => ({ inventoryStart: 27, inventoryEnd: 63, containerItems: () => stock.filter(i => i.count), close() { closed = true; } });
    g.bot.transfer = async opts => {
      assert.equal(opts.sourceEnd, opts.sourceStart + 1); assert.equal(opts.count, 1);
      const item = stock.find(i => i.slot === opts.sourceStart); assert.equal(item.count, 1);
      item.count--; items.push({ ...item, slot: items.length + 9, count: 1 });
    };
    g._table = g._craft = async () => assert.fail("use existing reserves first");
    g._stockTorches = async () => { g.current = { name: "respirar" }; };
    await g._profundo();
    assert.equal(items.filter(i => i.maxDurability - (i.durabilityUsed || 0) >= 60).length, 2);
    assert.equal(stock.reduce((n, i) => n + i.count, 0), short ? 2 : 3);
    assert.equal(closed, true);
  }
});

test("live followup: tunnel clearing equips a healthy spare before spending the last 38 escape uses", async () => {
  const { g, items, put } = followupGame(); g.current.name = "profundo";
  const worn = { name: "stone_pickaxe", count: 1, type: 2, maxDurability: 131, durabilityUsed: 93 };
  const spare = { ...worn, durabilityUsed: 0 };
  items.push(worn, spare);
  const next = mp(2, 64, 2);
  for (const y of [-1, 0, 1]) { put(next.offset(0, y, 0), "stone"); g.bot.blockAt(next.offset(0, y, 0)).harvestTools = { 2: true }; }
  const dig = g.bot.dig;
  g.bot.dig = async blk => { assert.equal(g.bot.heldItem, spare); spare.durabilityUsed++; await dig(blk); };
  assert.equal(await g._clearMineStep(next, Date.now() + 10000), true);
  assert.equal(worn.durabilityUsed, 93); assert.equal(spare.durabilityUsed, 2);
});

test("live followup: failed spare crafting stops before starting the mine route", async () => {
  const { g, inventory, steps } = branchMiningGame();
  Object.assign(inventory[0], { maxDurability: 131 });
  inventory.push({ name: "cobblestone", count: 3 }, { name: "stick", count: 2 });
  g._table = async () => ({}); g._craft = async () => false;
  const result = await g._profundo();
  assert.equal(result.ok, false); assert.match(result.text, /repuesto|dos picos/);
  assert.equal(steps.length, 0);
});

test("live followup: stick preparation yields immediately to an oxygen rescue", async () => {
  const { g, inventory, steps } = branchMiningGame();
  inventory.push({ name: "cobblestone", count: 3 }, { name: "oak_planks", count: 2 });
  g._table = async () => ({}); g._planks = async () => {};
  g._craft = async name => { assert.equal(name, "stick"); g.current = { name: "respirar" }; return true; };
  assert.equal(await g._profundo(), null);
  assert.equal(steps.length, 0); assert.equal(g.current.name, "respirar");
});

test("door recovery: pathfinder errors retain their message and movement diagnostics", async () => {
  const { g, events } = followupGame();
  g.bot.pathfinder.movements.nyraHouseProtected = true;
  g.bot.pathfinder.goto = async () => { throw Object.assign(Error("No path to the goal!"), { name: "NoPath" }); };
  assert.equal(await g._travelPath(new g._libs.pf.goals.GoalNear(9, 68, -175), 1000, 67), false);
  assert.ok(events.some(s => s.includes("NoPath: No path to the goal!") && s.includes("canDig=true")
    && s.includes("minY=67") && s.includes("nyraHouseProtected=true")));
});

test("door recovery: the installed goto's empty noPath is not mistaken for arrival", async () => {
  const { g, events } = followupGame(), b = g.bot, emitter = new EventEmitter();
  const { default: pf } = await import("mineflayer-pathfinder");
  const goto = createRequire(import.meta.url)("mineflayer-pathfinder/lib/goto.js");
  b.on = emitter.on.bind(emitter); b.removeListener = emitter.removeListener.bind(emitter);
  b.pathfinder.setGoal = goal => { if (goal) emitter.emit("path_update", { status: "noPath", path: [] }); };
  b.pathfinder.goto = goal => goto(b, goal);
  assert.equal(await g._travelPath(new pf.goals.GoalNear(9, 68, -175, 1), 1000, null), false);
  assert.ok(events.some(s => s.includes("noPath") && s.includes("vacía")));
  assert.equal(emitter.eventNames().length, 0, "temporary diagnostics and goto listeners are released");
});

function doorRecoveryGame() {
  const fixture = followupGame(), { g, put, items } = fixture;
  g.memory.house = { x: 8, y: 68, z: -177, material: "dirt" };
  const door = mp(8, 68, -175);
  for (let x = 7; x <= 13; x++) for (let z = -178; z <= -172; z++) put(mp(x, 67, z), "dirt");
  put(door.offset(0, 2, 0), "dirt");
  g.bot.entity.position = mp(7.5, 68, -174.5);
  items.push({ name: "oak_door", count: 3 });
  return { ...fixture, door };
}

test("door opening: two air cells marked undiggable by Mineflayer accept a real two-block door", async () => {
  for (const name of ["air", "cave_air", "void_air"]) {
    const { g, put, at, door, events } = doorRecoveryGame();
    g.bot.entity.position = mp(7.5, 68.9, -174.4);
    for (const q of [door, door.offset(0, 1, 0)]) {
      put(q, name); Object.assign(at(q), { boundingBox: "empty", diggable: false });
    }
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true, name);
    assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 1, 0)).name, "oak_door");
    assert.equal(at(door.offset(0, -1, 0)).name, "dirt"); assert.equal(at(door.offset(0, 2, 0)).name, "dirt");
    assert.equal(events.some(s => s.startsWith("dig:")), false, "air needs no digging");
  }
});

test("door opening: a mixed air and dirt opening clears only its occupied cell", async () => {
  for (const dy of [0, 1]) {
    const { g, put, at, door, events } = doorRecoveryGame();
    for (const y of [0, 1]) {
      put(door.offset(0, y, 0), y === dy ? "dirt" : "air");
      at(door.offset(0, y, 0)).diggable = y === dy;
    }
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
    assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 1, 0)).name, "oak_door");
    assert.equal(events.filter(s => s.startsWith("dig:")).length, 1);
  }
});

test("door opening: existing non-solid door halves are preserved and opened", async () => {
  const { g, put, at, door, events } = doorRecoveryGame();
  for (const dy of [0, 1]) {
    put(door.offset(0, dy, 0), "oak_door", { half: dy ? "upper" : "lower" });
    Object.assign(at(door.offset(0, dy, 0)), { boundingBox: "empty", diggable: true });
  }
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(events.filter(s => s === "dig:oak_door").length, 0);
  assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 1, 0)).name, "oak_door");
});

test("door opening: floor and lintel must both be loaded solid blocks before opening the wall", async () => {
  for (const dy of [-1, 2]) for (const name of ["air", "water", null]) {
    const { g, put, at, door, events } = doorRecoveryGame(), q = door.offset(0, dy, 0);
    put(door, "dirt"); put(door.offset(0, 1, 0), "dirt");
    if (name) put(q, name);
    else g.bot.blockAt = p => p.floored().equals(q) ? null : at(p);
    let placements = 0;
    const place = g.bot.placeBlock;
    g.bot.placeBlock = async (...args) => { placements++; await place(...args); };
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false, `${dy}: ${name}`);
    assert.equal(placements, 0);
    assert.equal(events.some(s => s.startsWith("dig:")), false);
    assert.ok(events.some(s => s.includes(dy === -1 ? "piso firme" : "dintel firme")));
  }
});

test("door opening: undiggable solid cells still reject repair", async () => {
  for (const dy of [0, 1]) {
    const { g, put, at, door, events } = doorRecoveryGame();
    put(door.offset(0, dy, 0), "stone"); at(door.offset(0, dy, 0)).diggable = false;
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
    assert.ok(events.some(s => s.includes("hueco inseguro"))); assert.equal(at(door).name, dy === 0 ? "stone" : "air");
  }
});

test("door opening: an unconfirmed cleared cell cannot receive the replacement door", async t => {
  const { g, put, door } = doorRecoveryGame();
  put(door, "dirt"); put(door.offset(0, 1, 0), "dirt");
  g.bot.dig = async () => {}; // server never confirms the break
  let placements = 0;
  const place = g.bot.placeBlock;
  g.bot.placeBlock = async (...args) => { placements++; await place(...args); };
  let now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
  assert.equal(placements, 0, "both cells must be confirmed air");
});

test("door opening: changed support or occupied air just before placement aborts safely", async () => {
  for (const dy of [-1, 0, 1, 2]) {
    const { g, put, at, door } = doorRecoveryGame();
    g.bot.lookAt = async () => put(door.offset(0, dy, 0), dy === 0 || dy === 1 ? "stone" : "air");
    let placements = 0;
    const place = g.bot.placeBlock;
    g.bot.placeBlock = async (...args) => { placements++; await place(...args); };
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false, `changed y offset ${dy}`);
    assert.equal(placements, 0, "recheck after asynchronous equip and aiming");
    assert.notEqual(at(door).name, "oak_door");
  }
});

test("door opening: nightfall lets the nearby prepared door finish before seeking shelter", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { g, at, door } = doorRecoveryGame();
  const b = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
  g.bot = null; g._scheduleAuto = g._event = () => {};
  t.mock.method(mineflayer, "createBot", () => b);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  await g.start(); t.after(() => g.stop());
  const job = g.current, equip = b.equip, actions = [];
  g._run = name => { actions.push(name); g.current = { name }; };
  g._timeOfDay = 12000;
  b.equip = async item => {
    await equip(item);
    b.time.timeOfDay = 14000; b.emit("time");
  };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.deepEqual(actions, []); assert.equal(g.current, job);
  assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 1, 0)).name, "oak_door");
  assert.equal(g._doorRepair, undefined);
  assert.equal(g._timeOfDay, 12000, "nightfall stays pending while finishing the door");
  b.emit("time"); assert.deepEqual(actions, ["refugio"], "resume shelter priority once the door is ready");
});

test("door opening: the nightfall grace expires and yields to danger or distant repairs", async t => {
  const { default: mineflayer } = await import("mineflayer");
  for (const mode of ["expired", "low health", "hostile", "air", "distant", "changed house", "approach"]) {
    const { g } = doorRecoveryGame();
    const b = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
    g.bot = null; g._scheduleAuto = g._event = () => {};
    t.mock.method(mineflayer, "createBot", () => b);
    t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
    let now = 10000;
    t.mock.method(Date, "now", () => now);
    await g.start();
    try {
      g._timeOfDay = 12000; b.time.timeOfDay = 14000;
      g._doorRepair = { bot: b, job: g.current, house: g.memory.house, cells: [mp(8, 69, -175), mp(8, 68, -175)], until: 18000 };
      const actions = [], job = g.current;
      g._run = name => { actions.push(name); g.current = { name }; };
      b.emit("time"); assert.deepEqual(actions, []); assert.equal(g.current, job);
      if (mode === "expired") now = 18000;
      if (mode === "low health") b.health = 8;
      if (mode === "hostile") {
        const mob = { name: "zombie", isValid: true, position: b.entity.position.offset(6, 0, 0) };
        b.nearestEntity = filter => filter(mob) ? mob : null;
      }
      if (mode === "air") {
        b.nyraAirRecovery = true; b.oxygenLevel = 0;
        b.blockAt = p => ({ position: p.floored(), name: "water", boundingBox: "empty" });
      }
      if (mode === "distant") b.entity.position = mp(20, 68, -175);
      if (mode === "changed house") g.memory.house = { x: 100, y: 68, z: 100 };
      if (mode === "approach") delete g._doorRepair;
      b.emit("time"); assert.deepEqual(actions, ["refugio"], mode);
    } finally { g.stop(); t.mock.restoreAll(); }
  }
});

test("door recovery: exits below the house before approaching with walking-only movements", async () => {
  const { g, at, door, events } = doorRecoveryGame(), b = g.bot;
  b.entity.position = mp(11.5, 61, -171.5);
  b.pathfinder.movements.canDig = false; b.pathfinder.movements.allow1by1towers = false;
  let climbed = false;
  g._exitCave = async () => {
    assert.equal(b.pathfinder.movements.canDig, true);
    assert.equal(b.pathfinder.movements.allow1by1towers, true);
    climbed = true; b.entity.position = mp(15, 68, -175); return true;
  };
  b.pathfinder.goto = async goal => {
    assert.equal(climbed, true); assert.equal(b.pathfinder.movements.canDig, false);
    b.entity.position = mp(goal.x, goal.y, goal.z);
  };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(at(door).name, "oak_door"); assert.equal(climbed, true);
  assert.ok(events.some(s => s.includes("superficie")));
  assert.equal(b.pathfinder.movements.canDig, false); assert.equal(b.pathfinder.movements.allow1by1towers, false);
});

test("door recovery: failed ascent cannot route toward the door from the bottom or steal a rescue", async () => {
  for (const cancelled of [false, true]) {
    const { g, events } = doorRecoveryGame(), b = g.bot, rescue = { name: "respirar" };
    b.entity.position = mp(11.5, 61, -171.5);
    g._exitCave = async () => { if (cancelled) g.current = rescue; return false; };
    g._climbUp = async () => false;
    b.pathfinder.goto = async () => assert.fail("surface approach must wait for a confirmed ascent");
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
    assert.equal(events.some(s => s.startsWith("dig:")), false);
    if (cancelled) assert.equal(g.current, rescue);
  }
});

test("door recovery: a creeper interruption retreats and immediately retries the real door", async () => {
  const { g, door, at, events } = doorRecoveryGame(), b = g.bot;
  const creeper = { name: "creeper", isValid: true, position: b.entity.position.offset(2, 0, 0) };
  b.nearestEntity = filter => filter(creeper) ? creeper : null;
  let retreats = 0;
  g._escapar = async mob => { assert.equal(mob, creeper); retreats++; creeper.isValid = false; };
  g._fight = async () => assert.fail("do not fight a creeper beside the house");
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(retreats, 1); assert.equal(at(door).name, "oak_door");
  assert.ok(events.some(s => s.includes("reintenta")));
  assert.equal(g._doorRepairTask, undefined);
});

test("door recovery: repeated hostiles are bounded and cancellation or low life stops the retry", async () => {
  for (const mode of ["persistent", "cancelled", "low life"]) {
    const { g, at, door } = doorRecoveryGame(), b = g.bot, rescue = { name: "respirar" };
    const mob = { name: "zombie", isValid: true, position: b.entity.position.offset(2, 0, 0) };
    b.nearestEntity = filter => filter(mob) ? mob : null;
    g._shouldFlee = () => false;
    let fights = 0;
    g._fight = async () => { fights++; if (mode === "cancelled") g.current = rescue; if (mode === "low life") b.health = 8; };
    assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
    assert.ok(fights >= 1 && fights <= 2); assert.equal(at(door).name, "air");
    if (mode === "cancelled") assert.equal(g.current, rescue);
    assert.equal(g._doorRepairTask, undefined);
  }
});

test("door recovery: caps the reachable pit under and beside the house before crossing", async () => {
  const { g, put, at, items, door } = doorRecoveryGame(), b = g.bot;
  b.entity.position = mp(10.5, 68, -174.5);
  const holes = [mp(11, 67, -174), mp(11, 67, -172)];
  for (const p of holes) put(p, "air");
  items.push({ name: "cobblestone", count: 16 });
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(at(door).name, "oak_door");
  for (const p of holes) assert.equal(at(p).boundingBox, "block", `${p} must not let NYRA fall again`);
  assert.equal(at(mp(8, 68, -175)).name, "oak_door", "caps never seal the doorway");
});

test("door recovery: pit caps preserve loaded solids, unknown chunks, fluids and the mine entrance", async () => {
  const { g, put, at, items } = doorRecoveryGame(), b = g.bot;
  b.entity.position = mp(10.5, 68, -174.5);
  const mine = mp(11, 67, -172), water = mp(10, 67, -172), unknown = mp(9, 67, -172);
  put(mine, "air"); put(water, "water"); put(unknown, "air");
  g.memory.mine = { top: [11, 68, -172], trail: [[11, 67, -172]], bottom: [11, 63, -172] };
  items.push({ name: "dirt", count: 16 });
  b.blockAt = p => p.floored().equals(unknown) ? null : at(p);
  const before = items[1].count;
  await g._patchDoorPit(() => true);
  assert.equal(at(mine).name, "air"); assert.equal(at(water).name, "water"); assert.equal(at(unknown).name, "air");
  assert.equal(items[1].count, before);
});

test("door recovery: escapes laterally outside the protected footprint before climbing a roofed pit", async () => {
  const { g, at, door } = doorRecoveryGame(), b = g.bot;
  b.entity.position = mp(11.5, 63, -174.5);
  g._exitCave = async () => false;
  const legs = [];
  b.pathfinder.goto = async goal => {
    legs.push([goal.x, goal.y, goal.z]);
    if (goal.y === 63) assert.equal(goal.x >= 8 && goal.x < 13 && goal.z >= -177 && goal.z < -172, false);
    b.entity.position = mp(goal.x, goal.y, goal.z);
  };
  g._climbUp = async () => {
    assert.ok(legs.length > 0, "the protected floor must not trap the staircase underneath it");
    b.entity.position.y = 68; return true;
  };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(at(door).name, "oak_door"); assert.ok(legs.some(a => a[1] === 63));
});

test("door recovery: cancellation while equipping a pit cap prevents any placement", async () => {
  const { g, put, items, at } = doorRecoveryGame(), b = g.bot;
  const hole = mp(7, 67, -175); put(hole, "air"); items.push({ name: "dirt", count: 4 });
  const job = g.current; b.equip = async () => { g.current = { name: "respirar" }; };
  await g._patchDoorPit(() => g.current === job);
  assert.equal(at(hole).name, "air"); assert.equal(items[1].count, 4);
});

test("door recovery: a hit during placement defends and keeps an already placed real door", async () => {
  const { g, at, door } = doorRecoveryGame(), b = g.bot, equip = b.equip;
  const mob = { name: "zombie", position: b.entity.position.offset(2, 0, 0), isValid: true };
  let arrived = false, fights = 0;
  b.nearestEntity = filter => arrived && filter(mob) ? mob : null;
  b.equip = async item => { await equip(item); if (item.name === "oak_door" && !arrived) arrived = true; };
  g._shouldFlee = () => false;
  g._fight = async () => { fights++; mob.isValid = false; };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.equal(fights, 1); assert.equal(at(door).name, "oak_door");
});

test("door recovery: pending repair resumes immediately after a separately running combat job", async t => {
  const { g, at, door } = doorRecoveryGame(), b = g.bot;
  g._pendingHouseDoor = { bot: b, house: g.memory.house, door: { x: 8, y: 68, z: -175 } };
  g._pelear = async () => ({ ok: true });
  g._eat = g._equipArmor = g._checkFootProgress = async () => true;
  g._event = g._scheduleAuto = () => {};
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  await g._run("pelear");
  assert.equal(at(door).name, "oak_door"); assert.equal(g._pendingHouseDoor, undefined);
});

test("door recovery: automatic pending repair bypasses home cooldown after the hostile leaves", async t => {
  const { g, at, door } = doorRecoveryGame(), b = g.bot;
  g.current = null; b.nyraHomeRetryAfter = Date.now() + 300000;
  g._pendingHouseDoor = { bot: b, house: g.memory.house, door: { x: 8, y: 68, z: -175 } };
  let tick, next;
  t.mock.method(globalThis, "setTimeout", fn => { tick = fn; return { unref() {} }; });
  g._run = name => { next = name; };
  g._scheduleAuto(1); tick(); assert.equal(next, "ir_casa");
  g.current = { name: "ir_casa" };
  assert.equal((await g._ir_casa()).ok, true); assert.equal(at(door).name, "oak_door");
  assert.equal(g._pendingHouseDoor, undefined);
});

test("door recovery: automatic pending repair respects low health, air rescue and a changed house", async t => {
  for (const mode of ["low health", "air", "changed house"]) {
    const { g } = doorRecoveryGame(), b = g.bot;
    g.current = null;
    g._pendingHouseDoor = { bot: b, house: g.memory.house, door: { x: 8, y: 68, z: -175 } };
    if (mode === "low health") b.health = 6;
    if (mode === "air") { b.nyraAirRecovery = true; b.oxygenLevel = 0; b.blockAt = p => ({ name: "water", boundingBox: "empty", position: p.floored() }); }
    if (mode === "changed house") g.memory.house = { x: 100, y: 68, z: 100 };
    let tick, next;
    t.mock.method(globalThis, "setTimeout", fn => { tick = fn; return { unref() {} }; });
    g._run = name => { next = name; };
    g._scheduleAuto(1); tick(); assert.notEqual(next, "ir_casa", mode);
    t.mock.restoreAll();
  }
});

test("door recovery: a lower door without the server's upper half is not a successful repair", async t => {
  const { g, put, door, events } = doorRecoveryGame();
  let now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  g.bot.placeBlock = async () => put(door, "oak_door", { half: "lower" });
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
  assert.ok(events.some(s => s.includes("no confirmó")));
});

test("door recovery: an actual hurt event keeps the repair job and records its attacker", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { g } = doorRecoveryGame();
  const b = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
  g.bot = null; g._scheduleAuto = () => {};
  t.mock.method(mineflayer, "createBot", () => b);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  await g.start(); t.after(() => g.stop());
  const job = g.current = { name: "fundir" }, mob = { name: "creeper", isValid: true, position: b.entity.position.offset(2, 0, 0) };
  b.nearestEntity = filter => filter(mob) ? mob : null;
  const task = g._doorRepairTask = { bot: b, job, hit: null, fighting: false };
  g._run = async () => assert.fail("the repair must retain its job to retry after defending");
  b.emit("entityHurt", b.entity);
  assert.equal(g.current, job); assert.equal(job.cancelled, undefined); assert.equal(task.hit, mob);
  task.hit = null; task.fighting = true;
  b.emit("entityHurt", b.entity);
  assert.equal(task.hit, null, "defense must not recursively start another combat");
});

test("shelter dawn followup: healthy NYRA leaves at sunrise despite distant hidden hostiles and a stale isDay", async t => {
  for (const time of [0, 600, 1000, 6000, 12500]) {
    const { g, zombie } = coveredFollowupGame(), b = g.bot;
    b.health = 20; b.time = { timeOfDay: time, isDay: false };
    zombie.position = b.entity.position.offset(17, -3, 0);
    t.mock.method(globalThis, "setTimeout", () => { throw Error("must leave during this day rather than wait another night"); });
    assert.equal(await g._waitShelterNight(g.current), true, `time ${time}`);
    t.mock.restoreAll();
  }
});

test("shelter dawn followup: waits through night and a hidden hostile within sixteen blocks, then leaves", async t => {
  const { g, zombie } = coveredFollowupGame(), b = g.bot;
  b.health = 20; b.time = { timeOfDay: 23999, isDay: true };
  zombie.position = b.entity.position.offset(16, 0, 0);
  let waits = 0;
  t.mock.method(globalThis, "setTimeout", fn => {
    if (++waits === 1) b.time.timeOfDay = 0;
    else if (waits === 2) zombie.position = b.entity.position.offset(17, 0, 0);
    else throw Error("a hostile seventeen blocks away must not prolong the refuge");
    queueMicrotask(fn); return {};
  });
  assert.equal(await g._waitShelterNight(g.current), true); assert.equal(waits, 2);
});

test("shelter dawn followup: an extended refuge climbs out on the first safe dawn", async t => {
  const { g, zombie, events } = coveredFollowupGame(), b = g.bot;
  b.health = 20; b.food = 17; b.time.timeOfDay = 14000;
  const entrance = b.entity.position.floored().offset(0, 3, 0);
  g.memory.shelterPit = { entrance: [entrance.x, entrance.y, entrance.z] };
  b.waitForChunksToLoad = async () => {};
  zombie.position = b.entity.position.offset(17, -3, 0);
  const timers = [];
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { const timer = { fn, ms, unref() {} }; timers.push(timer); return timer; });
  t.mock.method(globalThis, "clearTimeout", () => {});
  g._eat = g._equipArmor = g._scheduleAuto = g._checkFootProgress = async () => true;
  g._climbOut = async top => { assert.equal(b.time.timeOfDay, 0); assert.ok(top.equals(entrance)); b.entity.position.y = top.y; events.push("climbed"); };
  const flush = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };
  const run = g._run("refugio"); await flush();
  timers.find(timer => timer.ms === 660000).fn(); await flush();
  assert.ok(timers.some(timer => timer.ms === 30000)); assert.equal(g.current.name, "refugio");
  try {
    b.time.timeOfDay = 0;
    timers.find(timer => timer.ms === 500).fn(); await flush();
    assert.ok(events.includes("climbed"));
    await run;
    assert.equal(g.memory.actions.refugio.ok, 1); assert.equal(g.memory.shelterPit, undefined);
  } finally {
    if (g.current) { g.current.cancelled = true; timers.filter(timer => timer.ms === 500).at(-1).fn(); }
    await run;
  }
});

test("door approach followup: an inaccessible inner landing tries the outer landing before abandoning repair", async () => {
  const { g, put, at, items, events } = followupGame(), b = g.bot;
  const { default: pf } = await import("mineflayer-pathfinder"); g._libs.pf = pf;
  g.memory.house = { x: 8, y: 68, z: -177 };
  const door = mp(8, 68, -175); b.entity.position = mp(20.4, 70, -178.5);
  for (const y of [-1, 0, 1, 2]) put(door.offset(0, y, 0), y === -1 ? "oak_planks" : "dirt");
  put(mp(9, 67, -175), "cobblestone"); put(mp(7, 67, -175), "dirt"); put(mp(7, 68, -175), "dirt");
  items.push({ name: "oak_door", count: 1 });
  const approaches = [];
  b.pathfinder.goto = async goal => {
    assert.ok(goal instanceof pf.goals.GoalNear); assert.equal(goal.rangeSq, 1);
    assert.equal(b.pathfinder.movements.canDig, false); assert.equal(b.pathfinder.movements.allow1by1towers, false);
    assert.equal(at(door).name, "dirt", "walk before opening the doorway");
    approaches.push([goal.x, goal.y, goal.z]);
    if (goal.x === 9) throw Error("NoPath: the east wall separates NYRA from the inner landing");
    b.entity.position = mp(7.5, 69, -174.5);
  };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), true);
  assert.deepEqual(approaches, [[9, 68, -175], [7, 68, -175]]);
  assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 2, 0)).name, "dirt");
  assert.equal(events.filter(s => s === "dig:dirt").length, 2); assert.equal(at(mp(7, 68, -175)).name, "dirt");
  assert.equal(b.pathfinder.movements.canDig, true); assert.equal(g._doorRepair, undefined);
});

test("door repair followup: both diagnostics reach the real repair, even after a distant failed approach", async () => {
  for (const distant of [false, true]) {
    const { g, put, at, items, events } = followupGame(), b = g.bot;
    g.memory.house = { x: 8, y: 68, z: -177 };
    const door = mp(8, 68, -175);
    b.entity.position = distant ? mp(23, 74, -167) : mp(7.4, 68, -174.5);
    for (const y of [-1, 0, 1, 2]) put(door.offset(0, y, 0), y === -1 ? "oak_planks" : "dirt");
    items.push({ name: "oak_door", count: 1 });
    const navigate = b.pathfinder.goto, place = b.placeBlock;
    b.pathfinder.goto = async goal => {
      if (distant && at(door).name === "dirt" && !(goal instanceof g._libs.pf.goals.GoalNear)) throw Error("blocked exact approach");
      if (goal instanceof g._libs.pf.goals.GoalNear) {
        assert.equal(b.pathfinder.movements.canDig, false);
        assert.equal(b.pathfinder.movements.allow1by1towers, false);
      }
      await navigate(goal);
    };
    b.placeBlock = async (ref, face) => {
      assert.ok(door.distanceTo(b.entity.position) <= 4.5);
      await place(ref, face); put(door.offset(0, 1, 0), "oak_door", { half: "upper" });
    };
    assert.equal(await g._entrarACasa(), true, distant ? "distant repair approach" : "missing real door");
    assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 2, 0)).name, "dirt");
    assert.equal(events.filter(s => s === "dig:dirt").length, 2);
    assert.ok(events.some(s => /puerta: reparación.*inicia/.test(s)));
    assert.equal(b.pathfinder.movements.canDig, true); assert.equal(g._doorRepair, undefined);
  }
});

test("door repair followup: every refusal explains why without opening the wall", async () => {
  for (const reason of ["sin madera", "sin mesa", "no llega al hueco", "poca vida", "hostil", "sin piso", "sin chunk", "trabajo cancelado", "sin receta"] ) {
    const { g, put, at, items, events } = followupGame(), b = g.bot, door = mp(0, 64, 2);
    g.memory.house = { x: 0, y: 64, z: 0 };
    for (const y of [-1, 0, 1, 2]) put(door.offset(0, y, 0), "dirt");
    b.registry.blocksByName.crafting_table = { id: 1 };
    b.registry.itemsByName.oak_door = { id: 2 }; b.recipesFor = () => [];
    if (!["sin madera", "sin mesa", "sin receta"].includes(reason)) items.push({ name: "oak_door", count: 1 });
    if (reason === "sin mesa") { items.push({ name: "oak_planks", count: 10 }); g._table = async () => null; }
    if (reason === "sin receta") { items.push({ name: "oak_planks", count: 8 }); b.findBlock = () => ({ name: "crafting_table" }); }
    if (reason === "no llega al hueco") { b.entity.position = mp(-9, 64, 2); b.pathfinder.goto = async () => { throw Error("no path"); }; }
    if (reason === "poca vida") b.health = 8;
    if (reason === "hostil") {
      b.entities[1] = { name: "zombie", isValid: true, position: mp(2, 64, 2) };
      b.nearestEntity = filter => Object.values(b.entities).find(filter);
    }
    if (reason === "sin piso") put(door.offset(0, -1, 0), "air");
    if (reason === "sin chunk") b.blockAt = p => p.equals(door) ? null : at(p);
    if (reason === "trabajo cancelado") g.current.cancelled = true;
    assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), false, reason);
    assert.ok(events.some(s => s.includes(reason)), `missing diagnosis: ${reason}: ${events.join("; ")}`);
    assert.equal(events.some(s => s.startsWith("dig:")), false, reason);
    assert.equal(g._doorRepair, undefined); assert.equal(b.pathfinder.movements.canDig, true);
  }
});

test("door repair followup: a rescue during the repair approach retains control", async () => {
  const { g, put, items, events } = followupGame(), b = g.bot;
  g.memory.house = { x: 0, y: 64, z: 0 }; b.entity.position = mp(-9, 64, 2);
  put(mp(0, 63, 2), "dirt"); put(mp(0, 64, 2), "dirt"); items.push({ name: "oak_door", count: 1 });
  const rescue = { name: "respirar" };
  b.pathfinder.goto = async () => { g.current = rescue; };
  assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), false);
  assert.equal(g.current, rescue); assert.equal(events.some(s => s.startsWith("dig:")), false);
  assert.ok(events.some(s => /trabajo cancelado/.test(s)));
  assert.equal(b.pathfinder.movements.canDig, true);
});

test("door repair followup: a failed travel leg still repairs and retries the doorway once", async () => {
  const { g, put, at, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  g.bot.entity.position = mp(-2, 64, 2);
  for (const y of [63, 64, 65, 66]) put(mp(0, y, 2), "dirt");
  items.push({ name: "oak_door", count: 1 });
  let legs = 0;
  g._travel = async () => ++legs > 1;
  assert.equal(await g._entrarACasa(), true);
  assert.equal(at(mp(0, 64, 2)).name, "oak_door"); assert.equal(legs, 2);
});

function pendingRoofGame(t) {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const fixture = followupGame(), { g, put, items } = fixture, b = g.bot;
  g.current.name = "refugio"; b.time.timeOfDay = 14000; b.waitForChunksToLoad = async () => {};
  b.entity.position = mp(1.5, 64, 2.5);
  for (let y = 54; y <= 63; y++) for (let x = 0; x <= 2; x++) for (let z = 1; z <= 3; z++) put(mp(x, y, z), "stone");
  items.push({ name: "cobblestone", count: 20 });
  const dig = b.dig;
  b.dig = async block => { await dig(block); b.entity.position.y--; };
  g._climbOut = async top => { b.entity.position.y = top.y; };
  g._waitShelterNight = async () => assert.fail("a failed cap must not start the sheltered wait");
  return fixture;
}

test("shelter roof followup: reequips cobblestone and confirms a delayed roof after a refused face", async t => {
  const { g, at, events } = pendingRoofGame(t), b = g.bot, place = b.placeBlock;
  let attempts = 0, confirmation;
  b.placeBlock = async (ref, face) => {
    assert.equal(b.heldItem.name, "cobblestone"); attempts++;
    if (attempts === 1) { b.heldItem = { name: "stone_pickaxe" }; throw Error("face refused"); }
    confirmation = () => place(ref, face);
  };
  // Simulate the server's block update arriving after placeBlock resolves.
  t.mock.restoreAll();
  t.mock.method(globalThis, "setTimeout", fn => {
    if (confirmation) { const confirm = confirmation; confirmation = null; void confirm(); }
    queueMicrotask(fn); return {};
  });
  g._waitShelterNight = async () => { assert.equal(at(mp(1, 63, 2)).name, "cobblestone"); return true; };
  assert.equal((await g._refugio()).ok, true);
  assert.equal(events.filter(s => s === "dig:stone").length, 3); assert.equal(attempts, 2);
});

test("shelter roof followup: failed roof resumes at the same depth on the next job and after memory reload", async t => {
  const { g, at, events } = pendingRoofGame(t), b = g.bot, place = b.placeBlock;
  g._waitBlock = async (p, predicate) => predicate(b.blockAt(p));
  b.placeBlock = async () => { throw Error("server refused"); };
  assert.equal((await g._refugio()).ok, false); assert.equal(b.entity.position.y, 61);
  assert.ok(g.memory.shelterPit, "remember the unsealed pit");
  g.memory = JSON.parse(JSON.stringify(g.memory)); b.nyraMemory = g.memory; g.current = { name: "refugio" };
  b.placeBlock = place;
  g._dormirEnCasa = g._shelterGround = async () => assert.fail("finish this roof before traveling or digging another pit");
  g._waitShelterNight = async () => true;
  assert.equal((await g._refugio()).ok, true);
  assert.equal(events.filter(s => s === "dig:stone").length, 3);
  assert.equal(b.entity.position.y, 64); assert.equal(at(mp(1, 63, 2)).name, "cobblestone");
  assert.equal(g.memory.shelterPit, undefined);
});

test("shelter roof followup: an existing open shaft is capped without digging even without saved pit memory", async t => {
  const { g, put, at, events } = pendingRoofGame(t), b = g.bot;
  b.entity.position.y = 61;
  for (const y of [61, 62, 63]) put(mp(1, y, 2), "air");
  g._waitShelterNight = async () => { assert.equal(at(mp(1, 63, 2)).name, "cobblestone"); return true; };
  assert.equal((await g._refugio()).ok, true);
  assert.equal(events.some(s => s.startsWith("dig:")), false);
});

test("shelter roof followup: stone pit requires a roof block before descending", async t => {
  const { g, items, events } = pendingRoofGame(t);
  items.length = 0; items.push({ name: "stone_pickaxe", count: 1 });
  let gathered = 0; g._gatherShelterDirt = async () => { gathered++; };
  assert.equal((await g._refugio()).ok, false);
  assert.equal(gathered, 1); assert.equal(events.some(s => s.startsWith("dig:")), false);
});

test("shelter roof followup: brings collected roof stock back before digging and yields if the return is cancelled", async t => {
  for (const cancel of [false, true]) {
    const { g, items, events, at } = pendingRoofGame(t), b = g.bot, rescue = { name: "respirar" };
    items.length = 0; items.push({ name: "stone_pickaxe", count: 1 });
    g._gatherShelterDirt = async want => {
      assert.equal(want, 1); items.push({ name: "dirt", count: 1 }); b.entity.position = mp(6.5, 64, 2.5);
    };
    if (cancel) g._goto = async () => { g.current = rescue; return false; };
    g._waitShelterNight = async () => { assert.equal(at(mp(1, 63, 2)).name, "dirt"); return true; };
    const result = await g._refugio();
    if (cancel) { assert.equal(result, null); assert.equal(g.current, rescue); assert.equal(events.some(s => s.startsWith("dig:")), false); }
    else { assert.equal(result.ok, true); assert.equal(events.filter(s => s === "dig:stone").length, 3); }
    t.mock.restoreAll();
  }
});

test("shelter roof followup: rescue during roof equip stops placement and keeps the pending cap", async t => {
  const { g, events } = pendingRoofGame(t), rescue = { name: "respirar" };
  g.bot.equip = async () => { g.current = rescue; };
  g.bot.placeBlock = async () => assert.fail("rescue owns the controls");
  assert.equal(await g._refugio(), null); assert.equal(g.current, rescue);
  assert.equal(events.filter(s => s === "dig:stone").length, 3);
  assert.ok(g.memory.shelterPit);
});

test("shelter roof followup: a pending pit never deepens when its roof stock disappears", async t => {
  const { g, put, items, events } = pendingRoofGame(t), b = g.bot;
  b.entity.position.y = 61; g.memory.shelterPit = { entrance: [1, 64, 2] };
  put(mp(1, 63, 2), "air");
  items.length = 0; items.push({ name: "cobblestone", count: 0 });
  assert.equal((await g._refugio()).ok, false);
  assert.equal(events.some(s => s.startsWith("dig:")), false);
  assert.ok(events.some(s => /sin bloques/.test(s))); assert.ok(g.memory.shelterPit);
});

test("shelter roof followup: an abandoned pending pit is discarded without sealing it remotely", async t => {
  const { g } = pendingRoofGame(t);
  g.memory.shelterPit = { entrance: [20, 64, 20] };
  g._capShelterRoof = async () => assert.fail("do not roof the abandoned coordinates");
  const result = { ok: true }; g._dormirEnCasa = async () => result;
  g.memory.house = { x: 0, y: 64, z: 0 };
  assert.equal(await g._refugio(), result); assert.equal(g.memory.shelterPit, undefined);
});

test("shelter roof followup: roof with no lateral support stays pending and reports its cause", async t => {
  const { g, put, events } = pendingRoofGame(t), b = g.bot;
  b.entity.position.y = 61; g.memory.shelterPit = { entrance: [1, 64, 2] };
  put(mp(1, 63, 2), "air");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(mp(1 + x, 63, 2 + z), "air");
  assert.equal((await g._refugio()).ok, false);
  assert.ok(events.some(s => /sin apoyo lateral/.test(s)));
  assert.equal(events.some(s => s.startsWith("dig:")), false); assert.ok(g.memory.shelterPit);
});

test("followup repair: dirt doorway crafts oak planks and a real door using or crafting a table", async () => {
  for (const carried of [true, false]) {
  const { g, put, at, items, events } = followupGame();
  g.memory.house = { x: 8, y: 68, z: -177 };
  g.bot.entity.position = mp(7.4, 68, -174.5);
  const door = mp(8, 68, -175), tablePos = mp(7, 68, -173);
  for (const y of [-1, 0, 1, 2]) put(door.offset(0, y, 0), y === -1 ? "oak_planks" : "dirt");
  put(tablePos.offset(0, -1, 0), "dirt");
  items.push({ name: "oak_log", count: 8 }, { name: "birch_log", count: 7 });
  if (carried) items.push({ name: "crafting_table", count: 1 });
  g.bot.registry.blocksByName.crafting_table = { id: 1 };
  for (const name of ["oak_planks", "birch_planks"]) g.bot.registry.itemsByName[name] = {};
  g.bot.findBlock = () => at(tablePos).name === "crafting_table" ? at(tablePos) : null;
  const crafts = [];
  g._craft = async name => {
    crafts.push(name);
    if (name === "oak_planks") {
      const log = items.find(i => i.name === "oak_log"); assert.ok(log.count > 0); log.count--;
      const planks = items.find(i => i.name === name);
      if (planks) planks.count += 4; else items.push({ name, count: 4 });
    } else if (name === "crafting_table") {
      const planks = items.find(i => i.name === "oak_planks"); assert.ok(planks.count >= 4);
      planks.count -= 4; items.push({ name, count: 1 });
    } else {
      assert.equal(name, "oak_door"); assert.equal(at(tablePos).name, "crafting_table");
      assert.ok(items.find(i => i.name === "oak_planks").count >= 6);
      items.find(i => i.name === "oak_planks").count -= 6; items.push({ name, count: 3 });
    }
    return true;
  };
  const place = g.bot.placeBlock;
  g.bot.placeBlock = async (ref, face) => {
    await place(ref, face);
    if (g.bot.heldItem.name === "oak_door") put(door.offset(0, 1, 0), "oak_door", { half: "upper", open: false });
  };
  // Keep the real _table/_placeNear path, with one supported placement outside the protected shell.
  assert.equal(await g._entrarACasa(), true);
  assert.equal(at(door).name, "oak_door"); assert.equal(at(door.offset(0, 1, 0)).name, "oak_door");
  assert.equal(at(door.offset(0, 2, 0)).name, "dirt", "leave the lintel intact");
  assert.equal(events.filter(s => s === "dig:dirt").length, 2);
  assert.ok(crafts.includes("oak_door")); assert.equal(g._doorRepair, undefined);
  assert.equal(crafts.includes("crafting_table"), !carried);
  }
});

test("followup repair: door preparation yields to air rescue before opening the wall", async () => {
  const { g, put, items, events } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  for (const y of [63, 64, 65, 66]) put(mp(0, y, 2), "dirt");
  items.push({ name: "oak_log", count: 8 });
  g.bot.registry.blocksByName.crafting_table = { id: 1 };
  g._planks = async () => { g.current = { name: "respirar" }; };
  g._table = async () => assert.fail("old repair cannot place a table");
  assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), false);
  assert.equal(g.current.name, "respirar");
  assert.equal(events.some(s => s.startsWith("dig:")), false);
});

test("followup repair: shelter action outlives its deadline until daylight and hostiles clear", async t => {
  const { g, zombie } = coveredFollowupGame(); g.bot.health = 20; g.bot.time.timeOfDay = 14000;
  const timers = []; let now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { const timer = { fn, ms, unref() {} }; timers.push(timer); return timer; });
  const cleared = []; t.mock.method(globalThis, "clearTimeout", timer => cleared.push(timer));
  g._eat = g._equipArmor = g._scheduleAuto = g._checkFootProgress = async () => true;
  g._defendShelter = () => false;
  g._refugio = async () => { g._shelteredJob = g.current; return await g._waitShelterNight(g.current) ? { ok: true } : null; };
  let finished = false;
  const run = g._run("refugio").then(() => { finished = true; });
  const flush = async () => { for (let i = 0; i < 30; i++) await Promise.resolve(); };
  await flush();
  const deadline = timers.find(timer => timer.ms === 660000); assert.ok(deadline);
  now += 660000; deadline.fn(); await flush();
  assert.equal(finished, false, "night must retain the refuge job beyond eleven minutes");
  assert.equal(g.current.name, "refugio");
  g.bot.time.timeOfDay = 2000;
  const retry = timers.find(timer => timer.ms === 30000); assert.ok(retry);
  now += 30000; retry.fn(); await flush();
  assert.equal(finished, false, "daylight with a nearby zombie still needs cover");
  zombie.isValid = false;
  timers.find(timer => timer.ms === 500).fn(); await run;
  assert.equal(g.memory.actions.refugio.ok, 1); assert.equal(g.memory.shelterFailedAt, undefined);
  assert.ok(cleared.includes(timers.at(-1)), "finished shelter clears its deadline timer");
});

test("followup repair: a stalled shelter still times out once it is safe outside", async t => {
  const { g } = followupGame(); const timers = [];
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { timers.push({ fn, ms }); return { unref() {} }; });
  g._refugio = async () => new Promise(() => {});
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  const run = g._run("refugio");
  timers.find(timer => timer.ms === 660000).fn(); await run;
  assert.equal(g.memory.actions.refugio.fail, 1);
});

test("followup repair: failed furnace load pauses direct and automatic retries until stock changes or five minutes pass", async t => {
  const { g, inventory } = furnaceGame([["raw_iron", 4], ["coal", 2]]);
  let now = 10000, opens = 0;
  t.mock.method(Date, "now", () => now);
  g.bot.openFurnace = async () => { opens++; throw Error("window unavailable"); };
  assert.equal((await g._fundir()).ok, false); assert.ok(opens > 0);
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false);
  const first = opens;
  await g._fundir(); assert.equal(opens, first);
  inventory.reverse(); assert.equal(mining.ACTIONS.fundir.can(g.bot), false, "slot organization is not new stock");
  inventory.find(i => i.name === "coal").count++;
  assert.equal(mining.ACTIONS.fundir.can(g.bot), true);
  await g._fundir(); assert.ok(opens > first); assert.equal(mining.ACTIONS.fundir.can(g.bot), false);
  now += 299999; assert.equal(mining.ACTIONS.fundir.can(g.bot), false);
  now++; assert.equal(mining.ACTIONS.fundir.can(g.bot), true);
});

test("followup repair: stone sword melee stops the digging chase and keeps hitting on cooldown", async t => {
  const { g, items } = followupGame(), b = g.bot;
  g.current.name = "pelear"; items.push({ name: "stone_sword", count: 1 });
  const mob = { name: "zombie", isValid: true, height: 1.8, position: b.entity.position.offset(2.8, 0, 0) };
  let now = 10000, goal, stops = 0; const hits = [];
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; b.heldItem = { name: "stone_pickaxe" }; queueMicrotask(fn); return {}; });
  b.pathfinder.setGoal = next => { goal = next; };
  b.stopDigging = () => { stops++; }; g._equipArmor = async () => {};
  b.attack = () => {
    assert.equal(goal, null, "pathfinder must stop digging and moving at melee range");
    assert.equal(b.heldItem.name, "stone_sword"); hits.push(now);
    if (hits.length === 6) mob.isValid = false;
  };
  await g._fight(mob);
  assert.equal(hits.length, 6); assert.ok(hits[5] - hits[0] <= 3500); assert.ok(stops > 0);
});

test("followup repair: furnace pause records inventory after a failed input transfer and clears after success", async t => {
  const { g, inventory, windows } = furnaceGame([["raw_iron", 4], ["coal", 2]]);
  let now = 10000; t.mock.method(Date, "now", () => now);
  const window = [...windows.values()][0], insert = window.putInput;
  window.putInput = async () => { throw Error("input rejected after fuel transfer"); };
  assert.equal((await g._fundir()).ok, false);
  assert.equal(inventory.find(i => i.name === "coal").count, 1);
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false, "spent fuel must not immediately invalidate the pause");
  g.memory.furnaceLoadFailure = JSON.parse(JSON.stringify(g.memory.furnaceLoadFailure));
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false, "pause survives memory serialization");
  window.putInput = insert; now += 300000;
  assert.equal((await g._fundir()).ok, true);
  assert.equal(g.memory.furnaceLoadFailure, undefined);
});

test("followup repair: furnace action timeout pauses loading without delaying collection", async t => {
  const { g } = furnaceGame([["raw_iron", 4], ["coal", 2]]); const timers = [];
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { timers.push({ fn, ms }); return { unref() {} }; });
  g._fundir = async () => new Promise(() => {});
  g._unstuck = g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  const run = g._run("fundir");
  timers.find(timer => timer.ms === 300000).fn(); await run;
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false);
  g.memory.furnaces = [{ pos: { x: 1, y: 16, z: 0 }, input: "beef", out: "cooked_beef", n: 1, at: Date.now() - 60000 }];
  assert.equal(mining.ACTIONS.recoger_horno.can(g.bot), true);
});

test("followup repair: an extended shelter deadline yields to cancellation without touching rescue", async t => {
  const { g } = followupGame(); g.bot.time.timeOfDay = 14000;
  const timers = [], rescue = { name: "respirar" }; let release;
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { const timer = { fn, ms, unref() {} }; timers.push(timer); return timer; });
  g._refugio = async () => new Promise(resolve => { release = resolve; });
  g._eat = g._equipArmor = g._scheduleAuto = async () => assert.fail("old shelter must not finish a rescue");
  const run = g._run("refugio");
  for (let i = 0; i < 20; i++) await Promise.resolve();
  timers.find(timer => timer.ms === 660000).fn();
  g._cancel(); g.current = rescue;
  timers.find(timer => timer.ms === 30000).fn();
  release(null); await run;
  assert.equal(g.current, rescue); assert.equal(g.memory.actions.refugio, undefined);
});

test("followup route: ascending clears the launch ceiling, including on the return trip", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, put, at } = followupGame(); g.current.name = "profundo";
  g.bot.entity.position = mp(19.5, 75, 32.5);
  const target = mp(19, 76, 31), ceiling = mp(19, 77, 32);
  put(target.offset(0, -1, 0), "stone"); put(ceiling, "dirt");
  g.bot.setControlState = () => {};
  g._walkTo = async p => { if (at(ceiling).boundingBox === "block") return false; g.bot.entity.position = p; return true; };
  assert.equal(await g._retrace([target]), true);
  assert.equal(at(ceiling).name, "air");
});

test("followup route: missing stair support is repaired before descent or after failed return walks", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const forward of [false, true]) {
    const { g, put, at, items } = followupGame(); g.current.name = "profundo";
    g.bot.entity.position = mp(29.49, 67.92, 32.5);
    const target = mp(30, 66, 32), floor = target.offset(0, -1, 0);
    put(floor.offset(0, -1, 0), "stone"); items.push({ name: "cobblestone", count: 8 });
    let attempts = 0; g.bot.setControlState = () => {};
    g._walkTo = async p => { attempts++; if (at(floor).boundingBox !== "block") return false; g.bot.entity.position = p; return true; };
    assert.equal(await g._retrace([target], forward), true);
    assert.equal(at(floor).name, "cobblestone"); assert.ok(attempts >= (forward ? 1 : 3));
  }
});

test("followup door: discovers the real west-wall door instead of aiming at a solid wall", async () => {
  const { g, put, at, events } = followupGame();
  g.memory.house = { x: 8, y: 68, z: -177 }; g.bot.entity.position = mp(11, 68, -174);
  put(mp(8, 68, -175), "oak_planks"); put(mp(8, 69, -175), "oak_planks");
  put(mp(8, 68, -174), "oak_door", { open: false, half: "lower", facing: "east" });
  g.bot.pathfinder.goto = async goal => {
    if (goal.z !== -174) throw Error("wrong doorway");
    g.bot.entity.position = mp(goal.x, goal.y, goal.z);
  };
  assert.equal(await g._salirDeCasa(), true);
  assert.deepEqual(mining.houseDoor(g.memory.house), { x: 8, y: 68, z: -174 });
  assert.equal(at(mp(8, 68, -175)).name, "oak_planks");
  assert.ok(events.some(s => /puerta.*real/.test(s)));
});

test("followup shelter: an occupied unfinished house counts even with its exit blocked", async () => {
  const { g, put } = followupGame(); g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.memory.house = { x: 0, y: 64, z: 0, done: false, blocks: 71, furniture: ["door"], exitRetryAfter: Date.now() + 120000 };
  put(mp(0, 64, 2), "oak_door", { open: false });
  g.bot.waitForChunksToLoad = async () => {};
  let secured = 0; g._secureHouse = async () => { secured++; return true; };
  g._goto = async () => false;
  g._waitShelterNight = async () => true;
  g._shelterGround = async () => assert.fail("stay in the house");
  assert.equal((await g._refugio()).ok, true); assert.equal(secured, 1);
});

test("followup mining: crafts a stone spare before descending, never counts wood or duplicates healthy picks", async () => {
  for (const supplied of [false, true]) {
    const { g, inventory } = branchMiningGame();
    inventory[0].maxDurability = 131;
    inventory.push({ name: supplied ? "stone_pickaxe" : "wooden_pickaxe", count: 1, maxDurability: 131 },
      { name: "cobblestone", count: 6 }, { name: "stick", count: 4 });
    let made = 0; g._table = async () => ({});
    g._craft = async name => { assert.equal(name, "stone_pickaxe"); made++; inventory.push({ name, count: 1, maxDurability: 131 }); return true; };
    g._stockTorches = async () => { g.current = { name: "respirar" }; };
    await g._profundo(); assert.equal(made, supplied ? 0 : 1);
  }
});

test("followup mining: a failed ore return continues stairs from the current safe cell", async () => {
  let gatherings = 0;
  const { g, steps } = branchMiningGame(({ g }, steps) => { if (steps.length === 2) g.bot.food = 6; });
  g.memory.mine = null; g.bot.entity.position = mp(20, 76, 32);
  g._harvest = async () => { if (++gatherings === 1) g.bot.entity.position = mp(32, 62, 30); return 0; };
  g._goto = async () => false;
  await g._profundo();
  assert.equal(steps.length, 2); assert.deepEqual(steps[1].slice(0, 3), [32, 62, 30]);
  assert.deepEqual(g.memory.mine.top, [20, 76, 32], "keep the known surface entrance when a detour has no complete recorded connection");
  const points = [...(g.memory.mine?.trail || []), ...(g.memory.mine ? [g.memory.mine.bottom] : [])];
  for (let i = 1; i < points.length; i++) assert.ok(points[i].every((n, j) => Math.abs(n - points[i - 1][j]) <= 1), "persist only contiguous stairs");
});

test("followup shelter: uses a safe pit underfoot without searching remote ground", async () => {
  const { g, put, items } = followupGame(), p = g.bot.entity.position.floored();
  for (let d = 1; d <= 4; d++) put(p.offset(0, -d, 0), "dirt");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(p.offset(x, -1, z), "dirt");
  items.push({ name: "wooden_pickaxe", count: 1 });
  g.bot.findBlocks = () => assert.fail("dig at the current safe spot first");
  assert.deepEqual(await g._shelterGround(() => true), p);
});

test("followup route: fractional height is not an arrived stair and the next ascent still jumps", async t => {
  const { g, put } = followupGame(), b = g.bot; g.current.name = "profundo";
  put(mp(29, 66, 32), "stone"); put(mp(28, 67, 32), "stone");
  b.entity.position = mp(29.49, 67.92, 32.5);
  let jumping = false, settled = false;
  b.setControlState = (key, value) => { if (key === "jump") jumping = value; };
  g._walkTo = async () => assert.fail("settle at the existing step before advancing");
  t.mock.method(globalThis, "setTimeout", fn => {
    if (!settled) { b.entity.position.y = 67; settled = true; }
    else { assert.equal(jumping, true); b.entity.position = mp(28.5, 68, 32.5); }
    queueMicrotask(fn); return {};
  });
  assert.equal(await g._retrace([mp(29, 67, 32)], true), true); assert.equal(settled, true);
  b.entity.position = mp(29.49, 67.92, 32.5);
  assert.equal(await g._retrace([mp(28, 68, 32)]), true);
});

test("followup mining: a corrupt saved stair link continues digging at the last reachable step", async () => {
  const { g, steps } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  g.memory.mine = { top: [28, 68, 32], trail: [[28, 68, 32], [29, 67, 32]], bottom: [32, 62, 30] };
  g.bot.entity.position = mp(28.5, 68, 32.5);
  const retrace = g._retrace;
  g._retrace = async (route, forward) => {
    if (forward) assert.ok(route.every(p => p.distanceTo(mp(32, 62, 30)) > 1), "do not pretend the ore endpoint is adjacent");
    return retrace(route, forward);
  };
  await g._profundo(); assert.deepEqual(steps[0].slice(0, 3), [29, 67, 32]);
});

test("followup mining: grounded ore detours are recorded and listeners always removed", async () => {
  const { g } = followupGame(), b = Object.assign(new EventEmitter(), g.bot); g.bot = b;
  const tracking = g._trackMineWalk();
  b.entity.position = mp(29.5, 67, 32.5); b.emit("physicsTick"); b.emit("physicsTick");
  b.entity.position = mp(30.5, 66.92, 32.5); b.emit("physicsTick");
  b.entity.position = mp(30.5, 66, 32.5); b.entity.onGround = false; b.emit("physicsTick");
  b.entity.onGround = true; b.emit("physicsTick");
  assert.deepEqual(tracking.points, [mp(29, 67, 32), mp(30, 66, 32)]);
  tracking.stop(); assert.equal(b.listenerCount("physicsTick"), 0);
});

test("followup mining: an active stone pick plus a healthy spare does not craft a third", async () => {
  const { g, items } = followupGame(); g.current.name = "herramientas";
  items.push({ name: "stone_pickaxe", count: 1, maxDurability: 131, durabilityUsed: 90 },
    { name: "stone_pickaxe", count: 1, maxDurability: 131 }, { name: "stone_sword", count: 1 },
    { name: "stone_axe", count: 1 }, { name: "stone_shovel", count: 1 }, { name: "cobblestone", count: 64 });
  g._planks = async () => assert.fail("41 uses in the active pick plus a full spare is enough");
  assert.equal((await g._herramientas()).ok, false);
});

test("followup door: recovery preserves facing, hinge and both protected halves without a spare", async () => {
  for (const facing of ["north", "south", "east", "west"]) for (const hinge of ["left", "right"]) {
    const { g, put, at, events } = followupGame(), b = g.bot, p = mp(0, 64, 2);
    g.memory.house = { x: 0, y: 64, z: 0 }; b.entity.position = mp(1.5, 64, 2.5);
    put(p.offset(0, -1, 0), "oak_planks"); put(p.offset(0, 2, 0), "oak_planks");
    put(p, "birch_door", { facing, hinge, half: "lower", open: false });
    put(p.offset(0, 1, 0), "birch_door", { facing, hinge, half: "upper", open: false });
    b.placeBlock = b.dig = g._craftFurniture = async () => assert.fail("keep the original door");
    assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), true);
    for (const y of [0, 1]) {
      assert.equal(at(p.offset(0, y, 0)).name, "birch_door");
      assert.equal(at(p.offset(0, y, 0)).getProperties().facing, facing);
      assert.equal(at(p.offset(0, y, 0)).getProperties().hinge, hinge);
    }
    assert.equal(events.some(s => s.startsWith("dig:")), false);
  }
});

test("followup door: opens the reachable protected door before pathfinding to its landing", async () => {
  for (const enter of [true, false]) {
    const { g, put, at } = followupGame(), b = g.bot, p = mp(0, 64, 2);
    g.memory.house = { x: 0, y: 64, z: 0 }; b.entity.position = mp(enter ? -1 : 1, 64, 2);
    put(p, "birch_door", { half: "lower", facing: "south", hinge: "right", open: false });
    put(p.offset(0, 1, 0), "birch_door", { half: "upper", facing: "south", hinge: "right" });
    g._travel = async () => true; g._waterAhead = () => false;
    g._repairHouseDoor = async () => assert.fail("opening an intact door must permit the route");
    g._walkTo = async target => {
      assert.equal(at(p).getProperties().open, true, "open before approach and crossing");
      b.entity.position = target; return true;
    };
    assert.equal(await g._crossHouse(enter), true);
    assert.equal(at(p).name, "birch_door");
    assert.equal(at(p).getProperties().open, false, "close after crossing");
  }
});

test("followup door: incomplete and iron doors are refused without destroying either half", async () => {
  for (const name of ["birch_door", "iron_door"]) {
    const { g, put, items, events } = followupGame(), p = mp(0, 64, 2);
    g.memory.house = { x: 0, y: 64, z: 0 };
    put(p.offset(0, -1, 0), "stone"); put(p.offset(0, 2, 0), "stone");
    put(p, name, { half: "lower" }); items.push({ name: "oak_door", count: 1 });
    assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), false);
    assert.equal(events.some(s => s.startsWith("dig:")), false);
  }
});

test("followup door: replacement yields after equip and never breaks a wall without a replacement", async () => {
  for (const cancel of [false, true]) {
    const { g, put, items, events } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0 };
    put(mp(0, 63, 2), "dirt"); put(mp(0, 64, 2), "oak_door");
    g._craftFurniture = async () => false;
    if (cancel) { items.push({ name: "oak_door", count: 1 }); g.bot.equip = async () => { g.current = { name: "respirar" }; }; }
    assert.equal(await g._repairHouseDoor({ x: 0, y: 64, z: 2 }), false);
    if (!cancel) assert.ok(!events.some(s => s.startsWith("dig:")));
    assert.equal(g._doorRepair, undefined);
  }
});

test("followup shelter: a safe pit uses its own drops and leaves two blocks below the cap", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, put, at, items } = followupGame(), b = g.bot, p = b.entity.position.floored();
  g.current.name = "refugio"; b.time.timeOfDay = 14000; b.waitForChunksToLoad = async () => {};
  for (let d = 1; d <= 4; d++) put(p.offset(0, -d, 0), "dirt");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(p.offset(x, -1, z), "dirt");
  g._gatherShelterDirt = async () => assert.fail("the pit itself supplies the cap");
  b.dig = async block => {
    put(block.position, "air"); b.entity.position.y--;
    if (!items.length) items.push({ name: "dirt", count: 0 }); items[0].count++;
  };
  g._waitShelterNight = async () => {
    assert.equal(at(p.offset(0, -1, 0)).name, "dirt");
    assert.equal(b.entity.position.y, p.y - 3);
    assert.equal(at(p.offset(0, -2, 0)).name, "air"); return true;
  };
  g._climbOut = async top => { b.entity.position.y = top.y; };
  assert.equal((await g._refugio()).ok, true);
});

test("followup shelter: an interrupted shelter keeps night priority after fleeing underground", async () => {
  const { g } = followupGame(); g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g._defendShelter = () => { g.current = { name: "escapar" }; return true; };
  await g._refugio();
  g.bot.entity.position = mp(4, 40, 2); g.bot.blockAt = caveBlocks(g.bot);
  assert.equal(nextAuto(g.bot, [], g.memory), "refugio");
});

test("followup shelter: already inside closes its real door before repairing and waiting", async () => {
  const { g, put, at } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0 };
  const door = mp(0, 64, 3); put(door, "oak_door", { open: true });
  g._secureHouse = async () => { assert.equal(at(door).getProperties().open, false); return true; };
  g._waitShelterNight = async () => true;
  assert.equal((await g._dormirEnCasa()).ok, true);
});

test("followup shelter: a missing door requires a real replacement rather than a dirt seal", async () => {
  const f = followupGame(), { g, put, at, items } = f;
  g.memory.house = { x: 0, y: 64, z: 0, material: "dirt" }; completeShelterHouse(f);
  put(mp(0, 64, 2), "air"); put(mp(0, 65, 2), "air");
  g._craftFurniture = async () => false;
  assert.equal(await g._secureHouse(), false);
  items.push({ name: "dirt", count: 4 });
  g._craftFurniture = async () => false;
  assert.equal(await g._secureHouse(), false);
  assert.equal(at(mp(0, 64, 2)).name, "air"); assert.equal(at(mp(0, 65, 2)).name, "air");
  items.push({ name: "oak_door", count: 1 });
  const place = g.bot.placeBlock;
  g.bot.placeBlock = async (block, face) => {
    await place(block, face);
    if (g.bot.heldItem.name === "oak_door") put(mp(0, 65, 2), "oak_door", { half: "upper" });
  };
  assert.equal(await g._secureHouse(), true);
  assert.equal(at(mp(0, 64, 2)).name, "oak_door"); assert.equal(at(mp(0, 65, 2)).name, "oak_door");
});

test("followup door: repairs a remembered dirt-filled entrance before attempting to cross", async () => {
  const { g, put, at, items, events } = followupGame();
  g.memory.house = { x: 7, y: 68, z: -177, door: [7, 68, -175] };
  g.bot.entity.position = mp(8, 68, -175);
  const p = mp(7, 68, -175);
  for (const y of [-1, 0, 1, 2]) put(p.offset(0, y, 0), "dirt");
  g._craftFurniture = async name => { assert.equal(name, "door"); items.push({ name: "oak_door", count: 1 }); return true; };
  g.bot.placeBlock = async () => {
    assert.equal(g.bot.heldItem.name, "oak_door");
    put(p, "oak_door", { open: false, half: "lower" }); put(p.offset(0, 1, 0), "oak_door", { half: "upper" });
  };
  assert.equal(await g._salirDeCasa(), true);
  assert.equal(at(p).name, "oak_door"); assert.equal(at(p).getProperties().open, false);
  assert.equal(events.filter(s => s === "dig:dirt").length, 2);
});

test("followup door: shell repair preserves both cells of a discovered off-plan entrance", async () => {
  const f = followupGame(), { g, put, at, items } = f;
  g.memory.house = { x: 0, y: 64, z: 0 }; completeShelterHouse(f);
  for (const y of [64, 65]) { put(mp(0, y, 2), "air"); put(mp(0, y, 3), "oak_door", { half: y === 64 ? "lower" : "upper", open: false }); }
  // A door's collision box is not a full solid cube in the real registry.
  at(mp(0, 64, 3)).boundingBox = at(mp(0, 65, 3)).boundingBox = "empty";
  items.push({ name: "dirt", count: 8 });
  assert.equal(await g._secureHouse(), true);
  assert.deepEqual(g.memory.house.door, [0, 64, 3]);
  assert.equal(at(mp(0, 64, 2)).name, "dirt"); assert.equal(at(mp(0, 65, 2)).name, "dirt");
  assert.equal(at(mp(0, 64, 3)).name, "oak_door"); assert.equal(at(mp(0, 65, 3)).name, "oak_door");
});

test("followup route: local repair cannot place a stair inside the bot's body", async () => {
  const { g, put, items } = followupGame();
  g.bot.entity.position = mp(30.5, 86, 32.5); put(mp(30, 85, 32), "stone");
  items.push({ name: "cobblestone", count: 8 });
  let placed = 0; g.bot.placeBlock = async () => { placed++; };
  assert.equal(await g._repairMineStep(mp(30, 87, 32), Infinity, () => true), false);
  assert.equal(placed, 0, "a vertical ascent needs a different launch cell");
});

test("followup door: a door that never confirms open is diagnosed and replaced once", async () => {
  const { g, put, at, events } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0 };
  const p = mp(0, 64, 2); put(p, "iron_door", { open: false, facing: "north" });
  const activate = g.bot.activateBlock; let broken = true, replaced = 0;
  g.bot.activateBlock = async block => { if (!broken) await activate(block); };
  g._waitBlock = async (q, predicate) => predicate(at(q));
  g._repairHouseDoor = async () => { replaced++; broken = false; put(p, "oak_door", { open: false, facing: "west" }); return true; };
  assert.equal(await g._salirDeCasa(), true); assert.equal(replaced, 1);
  assert.ok(events.some(s => /diagnóstico.*abrir.*iron_door/.test(s)));
});

function pitExitFollowupGame() {
  const fixture = followupGame(), { g, put } = fixture;
  g.current.name = "explorar";
  g.memory.house = { x: 8, y: 68, z: -177, done: true, exitRetryAfter: Date.now() + 120000 };
  g.memory.shelterPit = { entrance: [20, 70, -179] };
  g.bot.entity.position = mp(20, 67, -179);
  for (let x = 19; x <= 25; x++) for (let z = -180; z <= -178; z++)
    for (let y = 66; y <= 69; y++) put(mp(x, y, z), "dirt");
  put(mp(20, 67, -179), "air"); put(mp(20, 68, -179), "air");
  return fixture;
}

test("pit exit followup: an unsafe pit backs off outdoor planning without blaming the distant house", async t => {
  const { g, events, put } = pitExitFollowupGame(), b = g.bot;
  let now = Date.now(); t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const zombie = { name: "zombie", isValid: true, position: b.entity.position.offset(3, 0, 0) };
  b.nearestEntity = filter => [zombie].find(filter);
  g._salirDeCasa = g._climbOut = async () => assert.fail("do not approach the house or open an unsafe pit");
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  g._event = text => events.push(text);
  const housePause = g.memory.house.exitRetryAfter;
  await g._run("explorar");
  assert.equal(g.memory.actions.explorar.fail, 1);
  assert.ok(events.some(s => /pozo|refugio/.test(s) && /salir|salida/.test(s)));
  assert.equal(events.some(s => /salir de casa/.test(s)), false);
  assert.equal(g.memory.house.exitRetryAfter, housePause);
  for (const food of [4, 10, 20]) {
    b.food = food;
    g.memory.plan = { items: [{ actions: ["explorar", "cazar", "madera", "profundo"], priority: "principal" }] };
    for (let i = 0; i < 4; i++) {
      assert.equal(nextAuto(b, ["explorar"], g.memory), undefined, `food ${food}, retry ${i}`);
      assert.equal(available(b).some(a => ["explorar", "cazar", "madera", "profundo", "minar"].includes(a)), false);
    }
  }
  b.oxygenLevel = 5; put(b.entity.position.offset(0, 1, 0), "water");
  assert.equal(nextAuto(b, [], g.memory), "respirar", "the pause must not delay emergency breathing");
  b.oxygenLevel = 20; put(b.entity.position.offset(0, 1, 0), "air");
  b.time.timeOfDay = 14000; g.memory.shelterFailedAt = now;
  assert.equal(nextAuto(b, [], g.memory), "refugio", "night shelter remains available during the pause");
  b.time.timeOfDay = 6000;
  now += 120001;
  assert.equal(available(b).includes("explorar"), true, "retry becomes eligible after two minutes");
  assert.equal(nextAuto(b, [], g.memory), "explorar");
});

test("pit exit followup: failed pillar ascent digs a staircase through dirt outside the house", async t => {
  const { g, at, events } = pitExitFollowupGame(), b = g.bot;
  g._salirDeCasa = async () => assert.fail("the pit is twelve blocks from the door");
  b.pathfinder.goto = async () => {}; // Paper cannot find a walking route out of the sealed pit.
  b.setControlState = (key, value) => {
    if (key === "forward" && value) b.entity.position = b.entity.position.offset(1, 1, 0);
  };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.notEqual(await g._unstuck(), false);
  assert.ok(b.entity.position.y >= 70, "reaches the entrance height without carried building blocks");
  assert.equal(at(mp(20, 69, -179)).name, "air", "opens the dirt cap");
  assert.ok(events.filter(s => s === "dig:dirt").length >= 3, "digs the headroom for the stairs");
  assert.equal(g.memory.shelterPit, undefined, "only forgets the pit once outside");
  assert.equal(available(b).includes("explorar"), true, "the distant house pause does not block exploration");
});

test("pit exit followup: a failed staircase pauses only at that pit and preserves its entrance", async t => {
  const { g } = pitExitFollowupGame(), b = g.bot;
  let now = Date.now(); t.mock.method(Date, "now", () => now);
  g._climbOut = async () => {};
  g._climbUp = async () => false;
  assert.equal(await g._unstuck(), false);
  assert.deepEqual(g.memory.shelterPit.entrance, [20, 70, -179]);
  assert.equal(nextAuto(b, [], g.memory), undefined);
  b.entity.position = mp(24, 70, -179);
  assert.equal(available(b).includes("explorar"), true, "a rescue moving her out must not carry the pause along");
  b.entity.position = mp(20, 67, -179); now += 120001;
  assert.equal(available(b).includes("explorar"), true);
});

test("pit exit followup: cancelling ascent cannot dig stairs or pause the replacement job", async () => {
  const { g } = pitExitFollowupGame(), b = g.bot, rescue = { name: "respirar" };
  g._climbOut = async () => { g.current = rescue; };
  g._climbUp = async () => assert.fail("old ascent must stop on cancellation");
  await g._unstuck();
  assert.equal(g.current, rescue);
  assert.equal(available(b).includes("explorar"), true);
  assert.ok(g.memory.shelterPit);
});

test("pit exit followup: partial ascent pauses at the last reached step instead of the old pit floor", async () => {
  const { g } = pitExitFollowupGame(), b = g.bot;
  g._climbOut = async () => { b.entity.position = mp(22, 68, -179); };
  g._climbUp = async () => false;
  assert.equal(await g._unstuck(), false);
  assert.deepEqual(g.memory.shelterPit.entrance, [20, 70, -179]);
  assert.equal(available(b).includes("explorar"), false);
  assert.equal(nextAuto(b, [], g.memory), undefined);
  g._climbOut = g._climbUp = async () => assert.fail("partial ascent must also wait before retrying");
  assert.equal(await g._unstuck(), false);
  b.entity.position.x = 26;
  assert.equal(available(b).includes("explorar"), true, "a rescue releases the local pause even when position is mutated in place");
});

test("followup safety: failed home exit backs off, permits indoor work and retries after expiry", async t => {
  const { g, items } = followupGame(); g.current.name = "explorar";
  g.memory.house = { x: 0, y: 64, z: 0, done: true };
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 }, { name: "torch", count: 8 });
  const cows = Array.from({ length: 4 }, (_, id) => ({ id, name: "cow", position: mp(3 + id, 64, 2) }));
  g.bot.entities = Object.fromEntries(cows.map(cow => [cow.id, cow]));
  g.bot.nearestEntity = filter => cows.find(filter);
  g.bot.registry.blocksByName.oak_log = { id: 1, name: "oak_log" };
  g.bot.findBlocks = () => [mp(3, 64, 2)];
  const outdoor = ["explorar", "cazar", "madera", "profundo", "minar"];
  for (const action of outdoor) assert.equal(available(g.bot).includes(action), true, `${action} is otherwise eligible`);
  let now = Date.now(), attempts = 0; t.mock.method(Date, "now", () => now);
  g._crossHouse = async (enter, minY, repair, attempt) => { attempts++; attempt.failed = true; return false; };
  assert.equal(await g._salirDeCasa(), false);
  assert.equal(await g._salirDeCasa(), false);
  assert.equal(attempts, 1);
  assert.ok(g.memory.house.exitRetryAfter > now);
  for (const action of outdoor) assert.equal(available(g.bot).includes(action), false, `${action} must respect the pause`);
  for (const food of [4, 10, 20]) {
    g.bot.food = food;
    assert.notEqual(nextAuto(g.bot, ["explorar"], g.memory), "explorar", `hunger ${food}`);
  }
  items.push({ name: "coal", count: 1 }, { name: "stick", count: 1 });
  assert.equal(nextAuto(g.bot, [], g.memory), "antorchas");
  now = g.memory.house.exitRetryAfter + 1;
  g._crossHouse = async () => { attempts++; g.bot.entity.position = mp(-2, 64, 2); return true; };
  assert.equal(await g._salirDeCasa(), true);
  assert.equal(attempts, 2); assert.equal(g.memory.house.exitRetryAfter, undefined);
});

test("followup safety: failed unstuck exit ends the action before a second exit attempt", async t => {
  const { g } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0, done: true };
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  let attempts = 0, actions = 0;
  g._crossHouse = async () => { attempts++; return false; };
  g._explorar = async () => { actions++; return { ok: true }; };
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  await g._run("explorar");
  assert.equal(attempts, 1); assert.equal(actions, 0);
  assert.equal(g.memory.actions.explorar.fail, 1);
});

test("followup safety: cancelled exit does not impose cooldown on its replacement job", async () => {
  const { g } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0 };
  const rescue = { name: "respirar" };
  g._crossHouse = async () => { g.current = rescue; return false; };
  assert.equal(await g._salirDeCasa(), false);
  assert.equal(g.memory.house.exitRetryAfter, undefined); assert.equal(g.current, rescue);
});

test("followup safety: nearby furnace uses a direct protected GoalNear without surface loops", async () => {
  const { g } = followupGame(); g.current.name = "recoger_horno";
  g.bot.entity.position = mp(28, 72, -180);
  const pos = mp(8, 68, -174), mv = g.bot.pathfinder.movements;
  const neighbors = mv.getNeighbors = () => [{ x: 9, y: 68, z: -174 }, { x: 9, y: 60, z: -174 }];
  g._travel = async () => assert.fail("nearby furnace must not repeat surface waypoints");
  g.bot.pathfinder.goto = async goal => {
    assert.ok(goal instanceof g._libs.pf.goals.GoalNear);
    assert.deepEqual([goal.x, goal.y, goal.z], [8, 68, -174]);
    assert.deepEqual(mv.getNeighbors({}), [neighbors()[0]]);
    g.bot.entity.position = pos.offset(1, 0, 0);
  };
  assert.equal(await g._approachFurnace(pos), true); assert.equal(mv.getNeighbors, neighbors);
});

test("followup safety: furnace access still crosses the house door and yields to rescue", async () => {
  const { g } = followupGame(); g.current.name = "recoger_horno";
  g.memory.house = { x: 20, y: 64, z: 0 };
  const rescue = { name: "respirar" }; let entries = 0;
  g._entrarACasa = async () => { entries++; g.current = rescue; return true; };
  g.bot.pathfinder.goto = async () => assert.fail("old furnace job must stop at cancellation");
  assert.equal(await g._approachFurnace(mp(22, 64, 2)), false);
  assert.equal(entries, 1); assert.equal(g.current, rescue);
});

test("followup safety: two furnace action timeouts back off automatic and direct collection", async t => {
  const { g } = followupGame(); g.current = null;
  let now = Date.now(); t.mock.method(Date, "now", () => now);
  const entry = { pos: { x: 8, y: 64, z: 2 }, input: "beef", out: "cooked_beef", n: 1, at: now - 60000 };
  g.memory.furnaces = [entry];
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return { unref() {} }; });
  g._unstuck = g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  const collect = g._recoger_horno; let attempts = 0;
  g._recoger_horno = async () => { attempts++; return new Promise(() => {}); };
  await g._run("recoger_horno");
  assert.equal(mining.ACTIONS.recoger_horno.can(g.bot), true);
  await g._run("recoger_horno");
  assert.ok(g.memory.furnaceRetryAfter >= now + 5 * 60000);
  assert.equal(mining.ACTIONS.recoger_horno.can(g.bot), false);
  g.memory.foodPrep = true; g.bot.food = 10;
  assert.equal(nextAuto(g.bot, [], g.memory), "explorar", "a cooled furnace must not freeze all food work");
  g._recoger_horno = collect; g.bot.openFurnace = async () => assert.fail("cooling furnace must stay pending");
  assert.equal((await g._recoger_horno()).ok, false);
  assert.equal(g.memory.furnaces.length, 1);
  now = g.memory.furnaceRetryAfter + 1;
  assert.equal(mining.ACTIONS.recoger_horno.can(g.bot), true);
  assert.equal(attempts, 2, "only the two timed-out jobs attempted collection");
});

test("followup safety: repeated failed furnace approaches back off without losing cooked output", async t => {
  const { g } = followupGame(); g.current.name = "recoger_horno";
  let now = Date.now(); t.mock.method(Date, "now", () => now);
  g.memory.furnaces = [{ pos: { x: 8, y: 64, z: 2 }, input: "beef", out: "cooked_beef", n: 1, at: now - 60000 }];
  g._approachFurnace = async () => false;
  await g._recoger_horno(); now += 60000;
  await g._recoger_horno();
  assert.ok(g.memory.furnaceRetryAfter >= now + 5 * 60000);
  assert.equal(g.memory.furnaces.length, 1);
});

function coveredFollowupGame() {
  const fixture = followupGame(), { g, put } = fixture;
  g.current.name = "refugio"; g.bot.health = 8;
  const p = g.bot.entity.position;
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]])
    for (const y of [0, 1]) put(p.offset(x, y, z), "dirt");
  put(p.offset(0, 2, 0), "dirt");
  const zombie = { name: "zombie", isValid: true, height: 1.8, position: p.offset(3, 0, 0) };
  g.bot.entities[1] = zombie; g.bot.nearestEntity = filter => [zombie].find(filter);
  return { ...fixture, zombie };
}

test("followup survival: low health without food prioritizes a nearby ripe crop or lone adult", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.health = 6; b.food = 16;
  const cow = { id: 9, name: "cow", isValid: true, position: mp(8, 64, 2) };
  b.entities[9] = cow; b.nearestEntity = f => Object.values(b.entities).find(f);
  g.memory.plan = { items: [{ text: "madera", cat: "principal", actions: ["madera", "explorar"] }] };
  g.memory.farm = { plots: [{ x: 5, y: 63, z: 2 }] }; put(mp(5, 64, 2), "carrots", { age: 7 });
  assert.equal(nextAuto(b, ["granja"], g.memory), "granja");
  put(mp(5, 64, 2), "air");
  assert.equal(nextAuto(b, ["cazar", "cazar"], g.memory), "cazar");
  cow.metadata = { 16: true };
  assert.equal(nextAuto(b, [], g.memory), undefined, "no random exploration when no safe food is known");
  cow.metadata = {}; cow.position = mp(22, 64, 2);
  assert.equal(nextAuto(b, [], g.memory), undefined, "emergency hunting stays within sixteen blocks");
  cow.position = mp(8, 64, 2); b.entities[10] = { name: "creeper", isValid: true, position: mp(9, 64, 2) };
  assert.equal(nextAuto(b, [], g.memory), undefined, "a hostile prevents the food sortie");
});

test("followup survival: direct gathering becomes safe food acquisition despite shelter recovery", async t => {
  const { g, zombie, put } = coveredFollowupGame(), b = g.bot;
  zombie.isValid = false; b.food = 12; g._shelterRecovery = b;
  g.memory.farm = { plots: [{ x: 5, y: 63, z: 2 }] }; put(mp(5, 64, 2), "carrots", { age: 7 });
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const actions = [];
  g._unstuck = async () => {}; g._granja = async () => { actions.push("granja"); return { ok: true }; };
  g._madera = g._holdShelter = async () => assert.fail("safe food must break the starvation loop");
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  await g._run("madera"); assert.deepEqual(actions, ["granja"]);
});

test("followup survival: shelter only releases during daylight after hostiles within eight blocks leave", async t => {
  const { g, zombie } = coveredFollowupGame(), b = g.bot, job = g.current;
  b.health = 20; b.time.timeOfDay = 1000;
  zombie.position = mp(7, 67, 2); zombie.name = "creeper";
  let waits = 0;
  t.mock.method(globalThis, "setTimeout", fn => {
    if (++waits === 1) b.time.timeOfDay = 2000;
    else if (waits === 2) zombie.isValid = false;
    else assert.fail("must release once safe");
    queueMicrotask(fn); return {};
  });
  assert.equal(await g._waitShelterNight(job), true); assert.equal(waits, 2);
});

test("followup survival: a starving sheltered bot can leave for known safe food without waiting for impossible healing", async t => {
  const { g, zombie, put } = coveredFollowupGame(), b = g.bot;
  b.food = 12; b.time.timeOfDay = 2000; zombie.isValid = false;
  g.memory.farm = { plots: [{ x: 5, y: 63, z: 2 }] }; put(mp(5, 64, 2), "carrots", { age: 7 });
  t.mock.method(globalThis, "setTimeout", () => { assert.fail("food must precede waiting for regeneration"); });
  g._eat = async () => {};
  assert.equal(await g._waitShelterNight(g.current), true);
  assert.equal((await g._holdShelter()).ok, false);
  assert.equal(nextAuto(b, [], g.memory), "granja");
});

test("followup survival: unstuck preserves a sealed pit at dawn or with a hostile outside", async () => {
  for (const reason of ["dawn", "hostile"]) {
    const { g, zombie } = coveredFollowupGame(); g.current.name = "explorar";
    g.bot.time.timeOfDay = reason === "dawn" ? 1000 : 6000;
    zombie.isValid = reason === "hostile";
    g._climbOut = async () => assert.fail("do not expose the pit");
    assert.equal(await g._unstuck(), false, reason);
  }
});

test("followup survival: escaping a zombie avoids a creeper along the route and restores movement costs on cancellation", async t => {
  const { default: pf } = await import("mineflayer-pathfinder");
  const { g } = followupGame(), b = g.bot, mv = b.pathfinder.movements;
  g.current.name = "escapar"; g._libs.pf = pf;
  const zombie = { name: "zombie", isValid: true, position: mp(0, 64, 2) };
  const creeper = { name: "creeper", isValid: true, position: mp(7, 64, 2) };
  b.entities = { 1: zombie, 2: creeper };
  const original = [() => 3]; mv.exclusionAreasStep = original;
  const goals = []; b.pathfinder.setGoal = goal => { if (goal) goals.push(goal); };
  t.mock.method(globalThis, "setTimeout", fn => {
    assert.ok(mv.exclusionAreasStep.some(cost => cost({ position: mp(7, 64, 2) }) >= 100), "forbid stepping beside the creeper");
    g.current = { name: "respirar" }; queueMicrotask(fn); return {};
  });
  await g._escapar(zombie);
  assert.ok(goals[0] instanceof pf.goals.GoalCompositeAll);
  assert.equal(goals[0].isEnd(mp(8, 64, 2)), false, "away from zombie but beside creeper is unsafe");
  assert.equal(mv.exclusionAreasStep, original);
});

test("followup survival: partial healing followed by hunger still prioritizes food", async t => {
  const { g, zombie, put } = coveredFollowupGame(), b = g.bot;
  zombie.isValid = false; b.food = 18; g.current.name = "escapar";
  g._eat = async () => { b.health = 10; b.food = 16; };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  await g._holdShelter();
  g.memory.farm = { plots: [{ x: 5, y: 63, z: 2 }] }; put(mp(5, 64, 2), "carrots", { age: 7 });
  assert.equal(nextAuto(b, ["granja"], g.memory), "granja");
  b.health = 6;
  const bread = { name: "bread", count: 0 }; b.registry.foodsByName.bread = {}; b.inventory.items = () => [bread];
  assert.equal(nextAuto(b, ["granja"], g.memory), "granja", "an empty food stack cannot enable impossible healing");
});

test("followup survival: critical health can withdraw food from a nearby safe chest and collect cooked meals", () => {
  const { g, put } = followupGame(), b = g.bot; b.health = 6; b.food = 12;
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  g.memory.chest = { pos: { x: 3, y: 64, z: 3 }, items: [{ name: "bread", count: 4 }] };
  assert.equal(nextAuto(b, [], g.memory), "retirar");
  g.memory.chest.items = [];
  g.memory.furnaces = [{ pos: { x: 2, y: 64, z: 3 }, input: "beef", out: "cooked_beef", n: 1, at: Date.now() - 60000 }];
  assert.equal(nextAuto(b, [], g.memory), "recoger_horno");
});

test("followup survival: an emergency harvest never starts a new farm or walks to a distant plot", async () => {
  const { g, put, items } = followupGame(), b = g.bot; b.health = 6; b.food = 12;
  g.memory.farm = { plots: [{ x: 5, y: 63, z: 2 }, { x: 30, y: 63, z: 2 }] };
  put(mp(5, 64, 2), "carrots", { age: 7 }); put(mp(30, 64, 2), "carrots", { age: 7 });
  b.findBlocks = () => assert.fail("do not gather grass or expand a farm while critically hurt");
  g._approachFurnace = async p => { assert.ok(p.distanceTo(b.entity.position) <= 16); return true; };
  const digs = []; b.dig = async block => { digs.push(block.position); put(block.position, "air"); };
  assert.equal((await g._granja()).ok, true);
  assert.deepEqual(digs, [mp(5, 64, 2)]);
});

test("followup survival: escape keeps its dynamic path and replans for a newly visible creeper", async t => {
  const { default: pf } = await import("mineflayer-pathfinder");
  const { g } = followupGame(), b = g.bot; g._libs.pf = pf; g.current.name = "escapar";
  const zombie = { name: "zombie", isValid: true, position: mp(0, 64, 2) };
  const creeper = { name: "creeper", isValid: true, position: mp(7, 64, 2) };
  b.entities = { 1: zombie }; let waits = 0; const goals = [];
  b.pathfinder.setGoal = goal => { if (goal) goals.push(goal); };
  t.mock.method(globalThis, "setTimeout", fn => {
    if (++waits === 2) b.entities[2] = creeper;
    if (waits === 3) g.current = { name: "respirar" };
    queueMicrotask(fn); return {};
  });
  await g._escapar(zombie);
  assert.equal(goals.length, 2); assert.ok(goals[1] instanceof pf.goals.GoalCompositeAll);
});

test("followup safety: furnace success clears access failures and cancelled travel does not count", async () => {
  const { g, windows } = furnaceGame([]);
  g.current = { name: "recoger_horno" }; g.memory.furnaceAccessFailures = 1;
  g.memory.furnaces = [{ pos: { x: 1, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 1, at: Date.now() - 60000 }];
  windows.get(mp(1).toString()).slot.output = { name: "iron_ingot", count: 1 };
  assert.equal((await g._recoger_horno()).ok, true);
  assert.equal(g.memory.furnaceAccessFailures, undefined);
  g.memory.furnaces = [{ pos: { x: 1, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 1, at: Date.now() - 60000 }];
  g._approachFurnace = async () => { g.current = { name: "respirar" }; return false; };
  await g._recoger_horno(); assert.equal(g.memory.furnaceAccessFailures, undefined);
});

test("followup safety: stationary shelter defense hits through an opening but yields after aiming", async () => {
  for (const cancelled of [false, true]) {
    const { g, put, zombie, items } = coveredFollowupGame(), p = g.bot.entity.position.clone();
    for (const y of [0, 1]) put(p.offset(1, y, 0), "air");
    zombie.position = p.offset(2, 0, 0); items.push({ name: "stone_sword", count: 1 });
    let hits = 0; g.bot.attack = target => { assert.equal(target, zombie); hits++; };
    g.bot.pathfinder.setGoal = goal => assert.equal(goal, null);
    g._eat = async () => {};
    const rescue = { name: "respirar" };
    g.bot.lookAt = async () => { if (cancelled) g.current = rescue; };
    await g._guardShelter(zombie);
    assert.equal(hits, cancelled ? 0 : 1); assert.deepEqual(g.bot.entity.position, p);
    if (cancelled) assert.equal(g.current, rescue);
  }
});

test("followup safety: a wounded bot does not resume outdoor work while a mob guards its cover", async t => {
  const { g, zombie } = coveredFollowupGame();
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  let holds = 0;
  g._holdShelter = async target => { assert.equal(target, zombie); holds++; return { ok: false }; };
  g._unstuck = g._explorar = async () => assert.fail("must not open the shelter on the next automatic job");
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  await g._run("explorar"); assert.equal(holds, 1);
});

test("followup safety: critically wounded covered shelter does not switch to flight", () => {
  const { g } = coveredFollowupGame(), job = g.current;
  g._run = () => assert.fail("keep existing covered shelter job");
  assert.equal(g._defendShelter(), false); assert.equal(g.current, job);
});

test("followup safety: covered escape eats until healed without opening the roof or chasing a mob", async t => {
  const { g, zombie, at } = coveredFollowupGame(), p = g.bot.entity.position.clone();
  g.current.name = "escapar";
  g._exitCave = g._climbOut = async () => assert.fail("must stay covered");
  g.bot.pathfinder.setGoal = goal => assert.equal(goal, null, "never pursue from cover");
  g.bot.dig = async () => assert.fail("must preserve cover");
  g.bot.attack = () => assert.fail("wall blocks the attack");
  let meals = 0; g._eat = async () => { meals++; if (meals === 2) g.bot.health = 16; };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.equal((await g._escapar(zombie)).ok, true);
  assert.ok(meals >= 2); assert.deepEqual(g.bot.entity.position, p);
  assert.equal(at(p.offset(0, 2, 0)).name, "dirt");
});

test("followup safety: incomplete recovery keeps cover on the next job even if the original mob leaves", async t => {
  const { g, zombie } = coveredFollowupGame(); g.current.name = "escapar";
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return { unref() {} }; });
  assert.equal((await g._escapar(zombie)).ok, false);
  g.bot.health = 10; zombie.isValid = false;
  let holds = 0; g._holdShelter = async () => { holds++; return { ok: false }; };
  g._unstuck = g._explorar = async () => assert.fail("partial healing must not open the shelter");
  // Keep the action timeout pending; the bounded hold above already exercised its waits.
  t.mock.restoreAll(); t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  await g._run("explorar"); assert.equal(holds, 1);
});

test("followup safety: shelter wait continues healing after dawn and yields to oxygen rescue", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const cancelled of [false, true]) {
    const { g, zombie } = coveredFollowupGame(), job = g.current, rescue = { name: "respirar" };
    g.bot.time.timeOfDay = 2000; zombie.isValid = false;
    let meals = 0;
    g._eat = async () => { meals++; if (cancelled) g.current = rescue; else g.bot.health = meals < 2 ? 10 : 16; };
    assert.equal(await g._waitShelterNight(job), !cancelled);
    assert.ok(meals > 0); if (cancelled) assert.equal(g.current, rescue);
  }
});

test("followup: kit replaces worn picks, carries two sound picks and retains seeds", () => {
  const worn = { name: "stone_pickaxe", count: 1, maxDurability: 131, durabilityUsed: 120 };
  const picks = Array.from({ length: 8 }, (_, slot) => ({ ...worn, slot, durabilityUsed: slot }));
  const seeds = { name: "wheat_seeds", count: 64 };
  const plan = mining.reserveWithdrawal([worn], [...picks, seeds]);
  assert.equal(plan.filter(e => /pickaxe$/.test(e.item.name)).length, 2);
  assert.ok(plan.some(e => e.item === seeds && e.count >= 8));
  const kit = mining.reserveKit([worn, ...picks, seeds]);
  assert.equal(kit.carry.filter(e => /pickaxe$/.test(e.item.name)).length, 2);
  assert.ok(kit.store.some(e => e.item === worn));
  assert.equal(kit.carry.some(e => e.item === worn), false);
  assert.equal(mining.reserveWithdrawal(picks.slice(0, 2), picks.slice(2)).length, 0);
});

test("followup: chest accepts at most two reserve picks", () => {
  const picks = Array.from({ length: 6 }, (_, slot) => ({ name: "stone_pickaxe", slot, count: 1, maxDurability: 131 }));
  for (const count of [0, 1, 2, 8]) {
    const stored = picks.slice(0, 1).map(i => ({ ...i, count }));
    assert.equal(mining.reserveDeposit(picks, stored).filter(e => /pickaxe$/.test(e.item.name)).length, Math.max(0, 2 - count));
  }
});

test("followup: upgrading to iron keeps or retrieves a sound stone backup", () => {
  const iron = { name: "iron_pickaxe", count: 1, maxDurability: 250 };
  const stone = { name: "stone_pickaxe", count: 1, maxDurability: 131 };
  const plan = mining.reserveWithdrawal([iron], [stone]);
  assert.deepEqual(plan, [{ item: stone, count: 1 }]);
  assert.equal(mining.reserveKit([iron, stone]).store.length, 0);
});

test("followup: worn pick is replaced from actual chest stock without crafting", async () => {
  const { g, items, put } = followupGame(); g.current.name = "herramientas";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
  const worn = { name: "stone_pickaxe", slot: 9, count: 1, maxDurability: 131, durabilityUsed: 120 };
  items.push(worn, { name: "cobblestone", count: 32 }, { name: "stone_sword", count: 1 });
  const stock = Array.from({ length: 8 }, (_, slot) => ({ ...worn, slot, type: 7, durabilityUsed: 0 }));
  g.memory.chest = { items: stock.map(i => ({ ...i })) };
  let transfers = 0, closed = false;
  g.bot.openContainer = async () => ({ inventoryStart: 27, inventoryEnd: 63, containerItems: () => stock, close() { closed = true; } });
  g.bot.transfer = async opts => { const i = stock.find(i => i.slot === opts.sourceStart); assert.ok(i.count > 0); i.count--; items.push({ ...i, slot: 10 + transfers++, count: 1 }); };
  g.bot.tossStack = async i => { assert.equal(closed, true); items.splice(items.indexOf(i), 1); };
  g._craft = g._planks = async () => assert.fail("must reuse chest picks");
  assert.equal((await g._herramientas()).ok, true);
  assert.equal(transfers, 2); assert.equal(items.includes(worn), false);
});

test("followup: empty withdrawals back off even when called directly", async () => {
  const { g, put } = followupGame(); g.current.name = "retirar";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
  let opens = 0;
  g.bot.openContainer = async () => { opens++; return { containerItems: () => [], close() {} }; };
  await g._retirar(); await g._retirar();
  assert.equal(opens, 1); assert.equal(mining.ACTIONS.retirar.can(g.bot), false);
});

test("followup: small herds and babies are protected even during direct hunting", async () => {
  for (const species of ["cow", "sheep", "pig", "chicken", "rabbit"]) {
    const { g } = followupGame(); g.current.name = "cazar";
    const herd = Array.from({ length: 4 }, (_, id) => ({ id, name: species, isValid: true, position: mp(2 + id, 64, 2) }));
    g.bot.nearestEntity = filter => Object.values(g.bot.entities).find(filter);
    g.bot.entities = Object.fromEntries(herd.slice(0, 3).map(e => [e.id, e]));
    assert.equal(mining.ACTIONS.cazar.can(g.bot), false, species);
    g._fight = async () => assert.fail("preserve the herd");
    await g._cazar();
    g.bot.entities[3] = herd[3];
    assert.equal(mining.ACTIONS.cazar.can(g.bot), true, species);
    herd[0].metadata = { 16: true };
    assert.equal(mining.huntable(g.bot, herd[0]), false);
    herd[3].isValid = false;
    assert.equal(mining.ACTIONS.cazar.can(g.bot), false, "recount after each kill");
  }
});

test("followup: hungry food preparation harvests ripe wheat before hunting surplus", () => {
  const { g, items, put } = followupGame(); g.bot.food = 10;
  items.push({ name: "stone_sword", count: 1 });
  g.memory.farm = { plots: [{ x: 2, y: 63, z: 2 }] }; put(mp(2, 64, 2), "wheat", { age: 7 });
  g.bot.entities = Object.fromEntries(Array.from({ length: 4 }, (_, id) => [id, { id, name: "cow", position: mp(3 + id, 64, 2) }]));
  g.bot.nearestEntity = filter => Object.values(g.bot.entities).find(filter);
  assert.equal(nextAuto(g.bot, ["granja"], g.memory), "granja");
  g.memory.farm = null; items.push({ name: "wheat", count: 3 });
  assert.equal(nextAuto(g.bot, [], g.memory), "granja", "bread before a hunt");
});

test("followup: healthy iron-ready bot establishes sustainable food before more mining", () => {
  const { g, items, put, at } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true };
  g.memory.plan = { items: [{ cat: "principal", text: "Conseguir hierro", actions: ["profundo"] }] };
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 }, { name: "torch", count: 16 },
    { name: "bread", count: 8 }, { name: "stone_hoe", count: 1 }, { name: "wheat_seeds", count: 8 });
  put(mp(-3, 63, 2), "water"); put(mp(-2, 63, 2), "dirt");
  g.bot.findBlock = () => at(mp(-3, 63, 2));
  assert.equal(nextAuto(g.bot, [], g.memory), "granja");
});

test("followup: deep mining restocks two stone picks before leaving home", async () => {
  const { g, items, put } = followupGame(); g.current.name = "profundo";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
  g.bot.entity.position = mp(-2, 64, 2);
  items.push({ name: "stone_pickaxe", count: 1, maxDurability: 131 }, { name: "torch", count: 16 });
  g.memory.chest = { items: [{ name: "stone_pickaxe", count: 8, maxDurability: 131 }] };
  let restocked = 0;
  g._retirar = async () => { restocked++; items.push({ name: "stone_pickaxe", count: 1, maxDurability: 131 }); return { ok: true }; };
  g._stockTorches = async () => { g.current = { name: "respirar" }; return 0; };
  await g._profundo(); assert.equal(restocked, 1);
});

test("followup: second obstruction forgets the same mine, safety stops do not", async () => {
  const { g } = branchMiningGame(); const mine = g.memory.mine;
  g.bot.entity.position = mp(0, 20);
  g._retrace = async (_trail, forward) => !forward;
  await g._profundo(); assert.equal(mine.failures, 1); assert.equal(g.memory.mine, mine);
  mine.retryAfter = 0;
  await g._profundo(); assert.equal(g.memory.mine, null);
});

test("followup: dry home farm crafts a bucket, collects a distant source and irrigates outside the house", async () => {
  for (const supplied of ["iron_ingot", "water_bucket"]) {
    const { g, items, put, at } = followupGame();
    g.memory.house = { x: 0, y: 64, z: 0, done: true };
    const site = mp(-3, 63, 2), source = mp(40, 63, 2);
    for (let x = -4; x <= -2; x++) for (let z = 1; z <= 3; z++) { put(mp(x, 63, z), "dirt"); put(mp(x, 62, z), "stone"); }
    put(source, "water", { level: 0 }); put(source.offset(-1, 0, 0), "dirt");
    items.push({ name: "stone_hoe", count: 1 }, { name: "wheat_seeds", count: 8 }, { name: supplied, count: 3 });
    g.bot.registry.blocksByName.water = { id: 9 };
    g.bot.findBlock = opts => opts.maxDistance > 32 ? at(source) : null;
    g._table = async () => ({ name: "crafting_table" });
    g._craft = async name => { assert.equal(name, "bucket"); items.find(i => i.name === "iron_ingot").count -= 3; items.push({ name: "bucket", count: 1 }); return true; };
    g._goto = async p => { g.bot.entity.position = p; return true; };
    let aimed, fills = 0;
    g.bot.lookAt = async p => { aimed = p; };
    g.bot.activateItem = () => {
      const bucket = g.bot.heldItem;
      if (bucket.name === "bucket") { assert.ok(aimed.distanceTo(source) < 2); bucket.name = "water_bucket"; fills++; }
      else { assert.equal(bucket.name, "water_bucket"); put(aimed.floored(), "water", { level: 0 }); bucket.name = "bucket"; }
    };
    assert.equal(mining.ACTIONS.granja.can(g.bot), true);
    assert.equal((await g._granja()).ok, true);
    assert.ok(g.memory.farm.plots.length > 0);
    assert.ok(g.memory.farm.plots.every(p => !mining.houseProtected(g.memory.house, mp(p.x, p.y, p.z))));
    assert.equal(fills, supplied === "iron_ingot" ? 1 : 0);
    assert.ok(items.some(i => i.name === "bucket"));
  }
});

test("followup: irrigation never invents water without a source or continues after cancellation", async () => {
  const { g, items, put } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  items.push({ name: "stone_hoe", count: 1 }, { name: "wheat_seeds", count: 8 }, { name: "iron_ingot", count: 3 });
  put(mp(-3, 63, 2), "dirt"); put(mp(-2, 63, 2), "dirt"); put(mp(-3, 62, 2), "stone");
  g._craft = async () => assert.fail("no bucket crafting without accessible water");
  assert.equal(mining.ACTIONS.granja.can(g.bot), false);
  assert.equal(await g._farmWater(mp(0, 64, 0), () => false), null);
  assert.equal(await g._farmWater(mp(0, 64, 0), () => true), null);
});

test("followup: failed entrance approach digs a new staircase from the current position", async () => {
  const { g, steps } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  g.bot.entity.position = mp(12, 21, 0);
  g._goto = g._walkTo = async () => false;
  g._climbUp = async () => false;
  await g._profundo();
  assert.ok(steps.some(s => s[0] === 12 && s[1] === 21));
});

test("followup: mine approach retries with digging and towers and restores movement policy", async () => {
  const { g } = followupGame(); g.current.name = "profundo";
  const mv = g.bot.pathfinder.movements; mv.canDig = false; mv.allow1by1towers = false;
  let tries = 0;
  g._goto = async () => { tries++; return false; };
  g._walkTo = async () => { tries++; assert.equal(mv.canDig, true); assert.equal(mv.allow1by1towers, true); return true; };
  assert.equal(await g._approachMine(mp(49, 67, 177), () => true), true);
  assert.equal(tries, 2); assert.equal(mv.canDig, false); assert.equal(mv.allow1by1towers, false);
});

test("followup: bridge re-equips after looking when Paper clears the held stack", async () => {
  const { g, items } = riverGame(3); items.push({ name: "cobblestone", count: 2 }, { name: "dirt", count: 16 });
  const place = g.bot.placeBlock;
  g.bot.lookAt = async () => { g.bot.heldItem = null; };
  g.bot.placeBlock = async (...args) => { assert.ok(g.bot.heldItem?.count > 0); return place(...args); };
  const crossing = mining.waterCrossing(p => g.bot.blockAt(p), g.bot.entity.position, mp(40, 64, 2));
  assert.equal(await g._crossWater(crossing), true);
});

test("followup: sealing explicitly preserves the next step and head across a gap in breadcrumbs", async () => {
  const { g, items, at } = mineRouteGame(); items.push({ name: "cobblestone", count: 32 });
  const p = g.bot.entity.position.floored(), next = p.offset(0, -1, 1);
  await g._sealMineRoute([p.offset(-1, 0, 0), p.offset(1, 0, 0)], () => true, Infinity, next);
  assert.equal(at(next).boundingBox, "empty"); assert.equal(at(next.offset(0, 1, 0)).boundingBox, "empty");
});

test("followup: planner treats farming and breeding as normal food work and reports farm progress", async () => {
  const { g } = followupGame(); let prompt;
  g.onPlan = async text => { prompt = text; return '{"plan":[{"texto":"Comida sostenible","acciones":["granja","criar"]}]}'; };
  await g._replan("comida", true);
  assert.match(prompt, /- granja:/); assert.match(prompt, /- criar:/);
  assert.match(prompt, /Huerta: 0 parcelas/); assert.match(prompt, /3 animales/);
});

test("followup: boat spawn after three seconds is reused without placing a second boat", async t => {
  const { g, items, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
  const boat = { id: 5, name: "oak_boat", position: mp(3, 63, 2), isValid: true };
  b.on = emitter.on.bind(emitter); b.off = emitter.off.bind(emitter);
  b.findBlock = () => ({ name: "water", position: mp(3, 63, 2) });
  for (let x = 2; x <= 4; x++) for (let z = 1; z <= 3; z++) put(mp(x, 63, z), "water");
  items.push({ name: "oak_boat", count: 1 }); let placements = 0, mounted = 0;
  b.activateItem = () => { placements++; };
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    queueMicrotask(() => { if (ms >= 5000) { b.entities[5] = boat; emitter.emit("entitySpawn", boat); } fn(); }); return {};
  });
  g._mountBoat = async e => { assert.equal(e, boat); mounted++; g.current = { name: "respirar" }; return false; };
  await g._rowTo(mp(60, 64, 2));
  assert.equal(placements, 1); assert.equal(mounted, 1); assert.equal(emitter.listenerCount("entitySpawn"), 0);
});

test("followup: home approach seeks a dry detour with house filters preserved before crossing water", async () => {
  const { g, put } = followupGame(); g.memory.house = { x: 51, y: 68, z: 175 };
  const b = g.bot, mv = b.pathfinder.movements, outside = mp(50, 68, 177);
  b.entity.position = mp(17, 68, 208); put(mp(30, 67, 190), "water");
  const nodes = [{ x: 30, y: 68, z: 190 }, { x: 29, y: 68, z: 190 }];
  const original = mv.getNeighbors = () => nodes;
  g._travelPath = async () => { assert.deepEqual(mv.getNeighbors({}), [nodes[1]]); b.entity.position = outside; return true; };
  assert.equal(await g._dryHomeApproach(outside, 64), true);
  assert.equal(mv.getNeighbors, original);
});

test("followup: farm supplies are retrieved from the chest ahead of another iron trip", () => {
  const { g, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.chest = { items: [{ name: "wheat_seeds", count: 1 }, { name: "stone_hoe", count: 1 }] };
  g.memory.plan = { items: [{ text: "Hierro", cat: "principal", actions: ["profundo"] }] };
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 },
    { name: "stone_axe", count: 1 }, { name: "stone_shovel", count: 1 }, { name: "torch", count: 16 }, { name: "bread", count: 8 });
  assert.equal(nextAuto(g.bot, [], g.memory), "retirar");
});

test("followup: full inventory swaps a worn pick only after confirming a sound replacement", async () => {
  for (const used of [101, 120]) {
  const { g, put, items } = followupGame(); g.current.name = "herramientas";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
  const worn = { name: "stone_pickaxe", slot: 9, count: 1, maxDurability: 131, durabilityUsed: used };
  items.push(worn);
  const stock = [{ ...worn, slot: 0, type: 7, durabilityUsed: 0 }];
  g.memory.chest = { items: stock.map(i => ({ ...i })) };
  g.bot.inventory.emptySlotCount = () => items.includes(worn) ? 0 : 1;
  let open = false, inspected = false;
  g.bot.openContainer = async () => { open = true; return { inventoryStart: 27, inventoryEnd: 63,
    containerItems() { inspected = true; return stock; }, close() { open = false; } }; };
  g.bot.tossStack = async i => { assert.equal(open, false); assert.equal(inspected, true); items.splice(items.indexOf(i), 1); };
  g.bot.transfer = async opts => { assert.equal(items.includes(worn), false); stock[0].count = 0; items.push({ ...stock[0], count: 1, slot: 9 }); };
  g._planks = async () => assert.fail("use the healthy reserve");
  assert.equal((await g._herramientas()).ok, true);
  assert.equal(items.includes(worn), false);
  }
});

test("followup: a herd shrinking to three during approach prevents the hunting strike", async () => {
  const { g } = followupGame(); g.current.name = "cazar";
  const animals = Array.from({ length: 4 }, (_, id) => ({ id, name: "cow", height: 1.4, isValid: true, position: mp(2, 64, 2) }));
  g.bot.entities = Object.fromEntries(animals.map(e => [e.id, e]));
  g.bot.nearestEntity = filter => animals.find(filter);
  g._equipArmor = async () => {};
  g.bot.lookAt = async () => { animals[3].isValid = false; };
  g.bot.attack = () => assert.fail("recount herd immediately before striking");
  await g._cazar(); assert.equal(animals[0].isValid, true);
});

test("followup: a hungry hunt takes adult surplus instead of spending the breeding wheat", async () => {
  const { g, items } = followupGame(); g.current.name = "cazar"; g.bot.food = 6;
  items.push({ name: "wheat", count: 2 });
  g.bot.entities = Object.fromEntries(Array.from({ length: 4 }, (_, id) => [id, { id, name: "cow", isValid: true, position: mp(2, 64, 2) }]));
  g.bot.nearestEntity = filter => Object.values(g.bot.entities).find(filter);
  g._huntPath = () => true; g._fight = async e => { e.isValid = false; };
  g._criar = async () => assert.fail("food comes from the surplus now");
  assert.equal((await g._cazar()).ok, true);
  assert.equal(items[0].count, 2);
});

test("followup: inventory pressure retains two sound picks ahead of a spent iron pick", async () => {
  const { g, add } = inventoryGame();
  for (let i = 9; i < 42; i++) add(i, `keep_${i}`);
  add(9, "iron_pickaxe"); add(10, "stone_pickaxe"); add(11, "stone_pickaxe");
  Object.assign(g.bot.inventory.slots[9], { maxDurability: 250, durabilityUsed: 240 });
  await g._organizeInventory();
  assert.equal(g.bot.inventory.items().filter(i => i.name === "stone_pickaxe").length, 2);
});

test("followup: hunger makes bread immediately before irrigation or farm expansion", async () => {
  const { g, items } = followupGame(); g.bot.food = 6;
  items.push({ name: "wheat", count: 3 }, { name: "wheat_seeds", count: 8 }, { name: "stone_hoe", count: 1 });
  g._table = async () => ({ name: "crafting_table" });
  g._craft = async name => { assert.equal(name, "bread"); items[0].count -= 3; items.push({ name: "bread", count: 1 }); return true; };
  g._farmWater = async () => assert.fail("make food before transport or expansion");
  assert.equal((await g._granja()).ok, true);
  assert.equal(items.find(i => i.name === "bread")?.count, 1);
});

test("followup: a protected small herd is bred instead of choosing another food search", () => {
  const { g, items } = followupGame(); g.bot.food = 6;
  items.push({ name: "wheat", count: 2 });
  g.bot.entities = Object.fromEntries(Array.from({ length: 3 }, (_, id) => [id, { id, name: "cow", isValid: true, position: mp(2, 64, 2) }]));
  g.bot.nearestEntity = filter => Object.values(g.bot.entities).find(filter);
  assert.equal(nextAuto(g.bot, [], g.memory), "criar");
});

test("direct reserve withdrawal ignores tiny supply deficits but still retrieves food and tools", async () => {
  const { g, put, items } = followupGame(); g.current.name = "retirar";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
  items.push({ name: "cobblestone", count: 31 });
  const stock = [{ name: "cobblestone", type: 1, count: 64 }, { name: "bread", type: 2, count: 8 }];
  const transfers = [];
  g.bot.openContainer = async () => ({ containerItems: () => stock, close() {},
    withdraw: async (type, _meta, count) => { transfers.push([type, count]); const i = stock.find(i => i.type === type); i.count -= count; items.push({ ...i, count }); } });
  await g._retirar();
  assert.deepEqual(transfers, [[2, 8]]);
  assert.equal(mining.ACTIONS.retirar.can(g.bot), false);
});

test("raw meat waits for a nearby furnace above six hunger and cooked food is eaten first", async () => {
  for (const hunger of [6, 7, 12]) for (const cooked of [false, true]) {
    const { g, items } = followupGame(); g.bot.food = hunger;
    items.push({ name: "beef", count: 3 }); if (cooked) items.push({ name: "bread", count: 2 });
    g.bot.registry.foodsByName = { beef: {}, bread: {} };
    g.bot.registry.blocksByName.furnace = { id: 1 };
    g.bot.findBlock = () => ({ name: "furnace", position: mp(3, 64, 2) });
    let eaten; g.bot.consume = async () => { eaten = g.bot.heldItem.name; };
    await g._eat();
    assert.equal(eaten, cooked ? "bread" : hunger <= 6 ? "beef" : undefined, `${hunger}, cooked=${cooked}`);
  }
});

test("food preparation persists after eating and blocks random exploration until eight cooked meals", async () => {
  const { g, items } = followupGame(); g.current.name = "explorar"; g.bot.food = 10;
  g.memory.plan = { items: [{ text: "Explorar lejos", cat: "principal", actions: ["explorar"] }] };
  g.bot.pathfinder.goto = async () => assert.fail("no random travel without a food reserve");
  items.push({ name: "beef", count: 1 }); // con crudo para cocinar no se aleja (sin nada, explorar es buscar comida)
  assert.equal((await g._explorar()).ok, false);
  assert.equal(g.memory.foodPrep, true);
  g.bot.food = 16;
  items.push({ name: "bread", count: 7 });
  assert.equal((await g._explorar()).ok, false);
  items.shift(); items[0].count = 8;
  g._leaveVehicle = async () => false;
  await g._explorar(); assert.notEqual(g.memory.foodPrep, true);
});

test("food preparation cooks small batches even after hunger rises and otherwise hunts before mining", () => {
  const { g, items } = followupGame(); g.bot.food = 10;
  const cow = { name: "cow", position: mp(6, 64, 2) };
  g.bot.nearestEntity = f => f(cow) ? cow : null; surplusHerd(g.bot, cow);
  assert.equal(nextAuto(g.bot, [], g.memory), "cazar");
  g.bot.food = 16;
  items.push({ name: "beef", count: 2 }, { name: "coal", count: 2 }, { name: "cobblestone", count: 8 });
  assert.equal(nextAuto(g.bot, [], g.memory), "fundir");
  items.length = 0;
  assert.equal(nextAuto(g.bot, [], g.memory), "cazar");
});

test("food preparation waits for cooking instead of hunting or exploring with a pending meal batch", () => {
  const { g } = followupGame(); g.memory.foodPrep = true; g.bot.food = 16;
  g.memory.furnaces = [{ pos: { x: 3, y: 64, z: 1 }, input: "beef", out: "cooked_beef", n: 8, at: Date.now() }];
  assert.equal(nextAuto(g.bot, [], g.memory), undefined);
});

test("eating from the first cooked batch leaves preparation pending until eight meals remain", async () => {
  const { g, items } = followupGame(); g.bot.food = 12; g.memory.foodPrep = true;
  items.push({ name: "bread", count: 8 }); g.bot.registry.foodsByName.bread = {};
  g.bot.consume = async () => { items[0].count--; g.bot.food = 18; };
  await g._eat();
  assert.equal(g.memory.foodPrep, true);
  g.current.name = "explorar"; items.push({ name: "beef", count: 1 });
  assert.equal((await g._explorar()).ok, false);
});

test("food preparation approaches known prey without sprinting and restores movement settings", async t => {
  const { g } = followupGame(); g.current.name = "explorar"; g.bot.food = 10;
  const cow = { id: 7, name: "cow", isValid: true, position: mp(40, 64, 2) };
  g.bot.entities[7] = cow; surplusHerd(g.bot, cow);
  const mv = g.bot.pathfinder.movements; mv.allowSprinting = true;
  stubFoodHunt(g, cow);
  g.bot.pathfinder.goto = async goal => {
    assert.equal(mv.allowSprinting, false); assert.equal(mv.canDig, false);
    g.bot.entity.position = mp(goal.x - 10, 64, goal.z);
  };
  const result = await g._explorar();
  assert.equal(result.ok, true); assert.equal(mv.allowSprinting, true); assert.equal(mv.canDig, true);
  assert.equal(g.memory.foodPrep, true);
});

test("raw meat away from a furnace stays available for hunger emergencies", async () => {
  const { g, items } = followupGame(); g.bot.food = 8;
  items.push({ name: "porkchop", count: 2 }); g.bot.registry.foodsByName.porkchop = {};
  let consumed = false; g.bot.consume = async () => { consumed = true; };
  await g._eat(); assert.equal(consumed, true); assert.equal(g.memory.foodPrep, true);
});

test("a healthy equipped iron milestone overrides precaution plans and recently completed chores", async () => {
  for (const hunger of [14, 16, 20]) {
    const { g, items } = followupGame(); g.bot.food = hunger;
    g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
    g.memory.chest = { items: [{ name: "cobblestone", count: 64 }] };
    items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 }, { name: "torch", count: 16 }, { name: "cobblestone", count: 31 });
    g.memory.goals = [{ action: "dragon", step: "hierro" }];
    g.memory.lastSuccess = { retirar: Date.now(), fundir: Date.now() };
    g.onPlan = async () => JSON.stringify({ plan: [{ texto: "Volver a casa y retirar kit", categoria: "principal", acciones: ["ir_casa", "retirar"] },
      { texto: "Conseguir comida cocinada", categoria: "necesario", acciones: ["cazar", "fundir"] }] });
    await g._replan("tres muertes", true);
    assert.deepEqual(g.memory.plan.items.find(i => i.cat === "principal").actions, ["profundo"]);
    assert.equal(nextAuto(g.bot, ["retirar", "fundir"], g.memory), "profundo");
  }
});

test("recently fulfilled plans are not proposed again for five minutes but new deficits still count", async t => {
  let now = 1000000; t.mock.method(Date, "now", () => now);
  const { g, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.chest = { items: [{ name: "cobblestone", count: 64 }] };
  items.push({ name: "cobblestone", count: 31 }, { name: "bread", count: 8 });
  g.memory.lastSuccess = { retirar: now };
  g.onPlan = async () => '{"plan":[{"texto":"Retirar kit","categoria":"principal","acciones":["retirar"]},{"texto":"Explorar","acciones":["explorar"]}]}';
  await g._replan("revisar", true);
  assert.equal(g.memory.plan.items.some(i => i.cat === "principal" && i.actions.includes("retirar")), false);
  now += 5 * 60000;
  await g._replan("pasaron cinco minutos", true);
  assert.deepEqual(g.memory.plan.items.find(i => i.cat === "principal").actions, ["retirar"]);
  items[0].count = 0; now += 1000;
  g.memory.lastSuccess.retirar = now;
  await g._replan("perdí bloques", true);
  assert.deepEqual(g.memory.plan.items.find(i => i.cat === "principal").actions, ["retirar"]);
});

test("a recent complete reserve plan does not send an equipped bot back home after leaving", () => {
  const { g, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.chest = { items: [{ name: "cobblestone", count: 64 }] };
  g.memory.lastSuccess = { retirar: Date.now() };
  items.push({ name: "iron_pickaxe", count: 1 }, { name: "iron_sword", count: 1 }, { name: "cobblestone", count: 31 }, { name: "bread", count: 8 });
  g.bot.entity.position = mp(30, 64, 2);
  g.memory.plan = { items: [{ text: "Volver a casa y retirar kit", cat: "principal", actions: ["ir_casa", "retirar"] }] };
  assert.notEqual(nextAuto(g.bot, [], g.memory), "ir_casa");
});

test("activity heartbeat reports current phase or idle every sixty seconds and ends with its bot", async t => {
  const { g, events } = followupGame(), b = Object.assign(new EventEmitter(), g.bot); g.bot = b;
  let beat, interval, cleared;
  t.mock.method(globalThis, "setInterval", (fn, ms) => { beat = fn; interval = ms; return { unref() {} }; });
  t.mock.method(globalThis, "clearInterval", () => { cleared = true; });
  g._installActivityBeat(b); assert.equal(interval, 60000);
  g.current = { name: "profundo", phase: "regreso por escalera" }; beat();
  assert.match(events.at(-1), /latido.*profundo.*regreso por escalera.*vida.*hambre/);
  g.current = null; beat(); assert.match(events.at(-1), /latido.*sin acción/);
  b.emit("end"); assert.equal(cleared, true);
  const n = events.length; g.bot = null; beat(); assert.equal(events.length, n);
});

test("successful actions timestamp completion for future plans, failures do not", async t => {
  const { g } = followupGame(); g.current = null;
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  g._retirar = async () => ({ ok: true });
  await g._run("retirar"); assert.ok(Date.now() - g.memory.lastSuccess.retirar < 1000);
  const at = g.memory.lastSuccess.retirar;
  g._retirar = async () => ({ ok: false }); await g._run("retirar");
  assert.equal(g.memory.lastSuccess.retirar, at);
});

test("profundo logs the explicit interruption reason before returning, including obstructed stairs", async () => {
  for (const reason of ["hambre", "vida", "pico", "luz", "paso bloqueado"]) {
    const { g, inventory } = branchMiningGame(({ g, inventory }) => {
      if (reason === "hambre") g.bot.food = 6;
      if (reason === "vida") g.bot.health = 11;
      if (reason === "pico") inventory[0].durabilityUsed = inventory[0].maxDurability - 1;
      if (reason === "luz") inventory.find(i => i.name === "torch").count = 0;
    });
    const logs = []; g._journal = s => logs.push(s);
    if (reason === "paso bloqueado") {
      const retrace = g._retrace; let called = false;
      g._retrace = async (...args) => { if (!called) { called = true; return false; } return retrace(...args); };
      // Start at the mouth so this failure actually interrupts the descent.
      g.bot.entity.position = mp(0, 20, 0);
    }
    await g._profundo();
    assert.ok(logs.some(s => /profundo: termina/.test(s) && s.includes(reason)), logs.join("\n"));
  }
});

test("profundo reports its return-time reserve and mining errors as reasons for stopping", async t => {
  let now = 1000; t.mock.method(Date, "now", () => now);
  for (const failure of [false, true]) {
    const { g } = branchMiningGame(() => { now += 4 * 60000; });
    const logs = []; g._journal = s => logs.push(s);
    if (failure) {
      g._step = async () => { throw new Error("bloque de prueba rechazado"); };
      await assert.rejects(g._profundo(), /bloque de prueba rechazado/);
    } else await g._profundo();
    assert.ok(logs.some(s => /profundo: termina/.test(s) && (failure ? /error: bloque de prueba rechazado/ : /presupuesto de tiempo/).test(s)), logs.join("\n"));
  }
});

test("profundo logs an early stop when it cannot obtain eight torches", async () => {
  const { g, inventory } = branchMiningGame(); inventory.find(i => i.name === "torch").count = 0;
  const logs = []; g._journal = s => logs.push(s);
  await g._profundo();
  assert.ok(logs.some(s => /profundo: termina.*luz insuficiente/.test(s)));
});

test("mine sealing closes side openings with cobblestone in either direction without filling the stairs", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const forward of [true, false]) {
    const { g, items, put, at, events } = mineRouteGame();
    items.push({ name: "cobblestone", count: 32 });
    const from = g.bot.entity.position.floored(), dest = from.offset(-1, forward ? -1 : 1, 0);
    put(dest.offset(0, -1, 0), "stone"); put(dest.offset(0, 2, 0), "stone");
    await g._retrace([dest], forward);
    assert.equal(at(from.offset(0, 0, 1)).name, "cobblestone");
    assert.equal(at(from.offset(0, 1, 1)).name, "cobblestone");
    assert.equal(at(dest).boundingBox, "empty"); assert.equal(at(dest.offset(0, 1, 0)).boundingBox, "empty");
    assert.ok(events.some(s => /selló.*lateral/.test(s)));
  }
});

test("mine sealing preserves turns, saved branch mouths, house cells and unknown chunks", async () => {
  const { g, items, put, at } = mineRouteGame();
  g.bot.entity.position = mp(3.5, 16, 0.5);
  items.push({ name: "cobblestone", count: 32 });
  for (let x = 2; x <= 4; x++) put(mp(x, 15, 0), "stone");
  g.memory.mine = { top: [0, 20, 0], trail: [], bottom: [0, 16, 0],
    tunnel: { origin: [0, 16, 0], dir: 0, main: 3, side: 1, length: 0 } };
  const route = [mp(2, 16, 0), mp(3, 16, 0), mp(3, 16, 1)];
  await g._sealMineRoute(route, () => true);
  assert.equal(at(mp(3, 16, -1)).boundingBox, "empty", "completed branch mouth stays open");
  assert.equal(at(mp(3, 16, 1)).boundingBox, "empty", "turn stays open");
  const blockAt = g.bot.blockAt; g.bot.blockAt = p => p.z === 1 ? null : blockAt(p);
  g.memory.house = { x: 2, y: 16, z: -2 };
  const count = items.at(-1).count;
  await g._sealMineRoute([mp(2, 16, 0), mp(4, 16, 0)], () => true);
  assert.equal(items.at(-1).count, count);
});

test("mine sealing yields to rescue after equipping and does nothing during emergency retreat", async () => {
  for (const retreat of [false, true]) {
    const { g, items } = mineRouteGame(); items.push({ name: "cobblestone", count: 16 });
    g.current.mineRetreat = retreat;
    if (!retreat) g.bot.equip = async () => { g.current = { name: "respirar" }; };
    g.bot.placeBlock = async () => assert.fail("do not wall during retreat or after rescue takes over");
    await g._sealMineRoute([mp(64, 18, 180), mp(66, 18, 180)], () => true);
    assert.equal(items.at(-1).count, 16);
  }
});

test("mine sealing leaves both corner cells open on diagonal stairs", async () => {
  const { g, items, at } = mineRouteGame(); items.push({ name: "cobblestone", count: 16 });
  const p = g.bot.entity.position.floored();
  await g._sealMineRoute([p.offset(-1, -1, -1)], () => true);
  for (const [x, z] of [[-1, 0], [0, -1], [1, 0], [0, 1]]) for (const y of [0, 1])
    assert.equal(at(p.offset(x, y, z)).boundingBox, "empty");
});

test("tool rebuilding withdraws stone reserves before crafting, including an unknown chest snapshot", async () => {
  for (const kind of ["pickaxe", "sword", "axe", "shovel"]) for (const known of [true, false]) {
    const { g, items, put } = followupGame(); g.current.name = "herramientas";
    g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] }; put(mp(3, 64, 3), "chest");
    const tool = `stone_${kind}`;
    items.push({ name: "cobblestone", count: 16 }, { name: "oak_planks", count: 16 });
    for (const other of ["pickaxe", "sword", "axe", "shovel"].slice(0, ["pickaxe", "sword", "axe", "shovel"].indexOf(kind)))
      items.push({ name: `stone_${other}`, count: 1 });
    const stock = Array.from({ length: 6 }, (_, slot) => ({ name: tool, type: 17, slot, count: 1, maxDurability: 131, durabilityUsed: 0 }));
    if (known) g.memory.chest = { items: stock.map(i => ({ ...i })) };
    let closed = false;
    g.bot.openContainer = async () => ({ inventoryStart: 27, inventoryEnd: 63, containerItems: () => stock,
      close: async () => { closed = true; } });
    g.bot.transfer = async options => {
      assert.equal(options.sourceStart, 0); assert.equal(options.count, 1);
      stock[0].count--; items.push({ ...stock[0], count: 1, slot: 9 });
    };
    g._craft = g._planks = async () => assert.fail("withdraw the reserve before consuming any materials");
    const result = await g._herramientas();
    assert.equal(result.ok, true, `${kind}, known=${known}`);
    assert.ok(items.some(i => i.name === tool)); assert.equal(stock.reduce((n, i) => n + i.count, 0), 5); assert.equal(closed, true);
    assert.doesNotMatch(result.text, /fabricaste/i);
  }
});

test("mining prefers a sound replacement pick while keeping a worn pick usable for escape", () => {
  const { g, items } = followupGame();
  const worn = { name: "iron_pickaxe", type: 3, count: 1, maxDurability: 250, durabilityUsed: 213 };
  const spare = { ...worn, durabilityUsed: 0 };
  items.push(worn, spare);
  assert.equal(pickFor(g.bot, { harvestTools: { 3: true } }), spare);
  assert.equal(pickFor(g.bot, { harvestTools: { 3: true } }, true), spare);
  items.pop(); assert.equal(pickFor(g.bot, { harvestTools: { 3: true } }), worn);
});

test("profundo warns and returns below fifteen percent pick durability without losing its ore", async () => {
  for (const [max, used] of [[250, 213], [1561, 1327], [1000, 851]]) {
    const { g, inventory, steps } = branchMiningGame(({ inventory }) => { inventory[0].durabilityUsed = used; });
    inventory[0].maxDurability = max; inventory.push({ name: "raw_iron", count: 17 });
    const events = []; g._event = text => events.push(text);
    await g._profundo();
    assert.equal(steps.length, 1, `${max}: no additional digging below 15%`);
    assert.equal(g.bot.entity.position.y, 20); assert.equal(inventory.find(i => i.name === "raw_iron").count, 17);
    assert.ok(events.some(e => /pico/i.test(e) && /durabilidad|romper/i.test(e)), events.join("\n"));
  }
});

test("a living bot's milestone regression does not claim death or lost inventory", () => {
  const { g, items, events } = followupGame();
  g.memory.goals = [{ action: "dragon", step: "diamante", fails: 0 }];
  items.push({ name: "iron_sword", count: 1 }, { name: "raw_iron", count: 17 });
  g._event = text => events.push(text); g._replan = () => {};
  g._trackGoal("profundo", { ok: true });
  assert.equal(g.memory.goals[0].step, "piedra");
  assert.doesNotMatch(events.join("\n"), /perdiste lo que tenías|te moriste/i);
});

test("a pick breaking during stair clearing is reported as breakage while the ore remains carried", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, items, put, at, events } = followupGame(); g.current.name = "profundo";
  g.bot.entity.position = mp(65.5, 18, 180.5);
  const target = mp(64, 18, 180);
  put(target.offset(0, -1, 0), "stone"); put(target, "stone"); at(target).harvestTools = { 3: true };
  items.push({ name: "iron_pickaxe", type: 3, slot: 36, count: 1, maxDurability: 250, durabilityUsed: 249 }, { name: "raw_iron", count: 17 });
  g.bot.dig = async block => { items.shift(); put(block.position, "air"); };
  g._event = text => events.push(text);
  assert.equal(await g._clearMineStep(target, Infinity), true);
  assert.ok(events.some(e => /se rompió.*pico de hierro/i.test(e)), events.join("\n"));
  assert.equal(items[0].name, "raw_iron"); assert.equal(items[0].count, 17);
});

function mineRouteGame() {
  const f = followupGame(), { g, put, items } = f, b = g.bot;
  g.current.name = "profundo"; b.entity.position = mp(65.5, 18, 180.5);
  for (let x = 55; x <= 72; x++) for (const y of [17, 21]) put(mp(x, y, 180), "stone");
  const at = b.blockAt; b.blockAt = p => ({ ...at(p), skyLight: 0, light: 0 });
  b.nearestEntity = filter => Object.values(b.entities).filter(filter).sort((a, c) => a.position.distanceTo(b.entity.position) - c.position.distanceTo(b.entity.position))[0] || null;
  items.push({ name: "iron_sword", count: 1 }, { name: "torch", count: 16 });
  b.setControlState = () => {};
  g._walkTo = async p => { b.entity.position = p.offset(0.5, 0, 0.5); return true; };
  return f;
}

test("NYRA: recorrido con espada de piedra enfrenta a un único atacante incluso con 9 de vida", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const name of ["zombie", "husk", "spider"]) for (const health of [20, 9]) {
    const { g, items } = mineRouteGame(), b = g.bot;
    b.health = health; b.food = 16;
    items[0].name = "stone_sword";
    g.memory.deaths = { [name]: 8 };
    const mob = b.entities[2] = { id: 2, name, height: 1.8, isValid: true, position: b.entity.position.offset(3.8, 0, 0) };
    g._escapar = async () => assert.fail("no huir del único atacante");
    b.pathfinder.setGoal = goal => { if (goal) mob.position = b.entity.position.offset(2, 0, 0); };
    b.attack = target => { assert.equal(target, mob); assert.equal(b.heldItem.name, "stone_sword"); mob.isValid = false; };
    await g._retrace([b.entity.position.floored()], true);
    assert.equal(mob.isValid, false);
  }
});

test("NYRA: pelear desde 3.3 bloques se acerca y usa la espada sana", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, items } = mineRouteGame(), b = g.bot;
  g.current.name = "pelear";
  Object.assign(items[0], { maxDurability: 250, durabilityUsed: 250 });
  items.push({ name: "stone_sword", count: 1 });
  const z = { id: 3, name: "zombie", isValid: true, height: 1.8, position: b.entity.position.offset(3.3, 0, 0) };
  b.entities[3] = { ...z };
  g._pickup = async () => {};
  b.pathfinder.setGoal = goal => { if (goal) z.position = b.entity.position.offset(2, 0, 0); };
  b.attack = () => { assert.equal(b.heldItem.name, "stone_sword"); z.isValid = false; };
  assert.equal((await g._pelear(z)).ok, true);
});

test("NYRA: huida con hueco y zombie a cuatro bloques busca camino sin cavar ni reparar", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, items, events } = mineRouteGame(), b = g.bot;
  items.length = 0;
  const z = b.entities[2] = { name: "zombie", isValid: true, position: b.entity.position.offset(4, 0, 0) };
  g._trail = [mp(64, 19, 180)];
  Object.assign(g._libs.pf.goals, { GoalFollow: class {}, GoalInvert: class {} });
  g._fillAt = g._climbUp = async () => assert.fail("no construir bajo ataque");
  b.pathfinder.setGoal = goal => {
    if (goal) { assert.equal(b.pathfinder.movements.canDig, false); z.isValid = false; }
  };
  assert.equal(await g._retrace(g._trail, true), false);
  assert.equal(z.isValid, false);
  assert.ok(events.some(s => s.includes("hueco sin piso")));
  assert.ok(!events.some(s => /paso obstruido|repara paso/.test(s)));
  assert.equal(b.nyraBlockedAirStep, undefined);
  assert.equal(b.pathfinder.movements.canDig, true);
});

for (const armed of [true, false]) test(`NYRA: daño interrumpe ${armed ? "excavación y pelea" : "relleno y escapa"} sin esperar al servidor`, async t => {
  const { g, b, zombie, actions } = await survivalEvents(t);
  g.current = { name: "profundo" }; b.food = 20;
  if (!armed) b.inventory.items = () => [{ name: "dirt", count: 2 }];
  const step = b.entity.position.floored().offset(1, 0, 0), floor = step.offset(0, -1, 0);
  const at = b.blockAt, order = [];
  b.blockAt = p => (armed && (p.equals(step) || p.equals(floor)) || p.equals(floor.offset(0,-1,0)))
    ? { name: "dirt", position: p, boundingBox: "block" } : at(p);
  zombie.isValid = false;
  g._lightMineRoute = g._sealMineRoute = async () => {};
  let finish;
  b.stopDigging = () => order.push("stop");
  b[armed ? "dig" : "equip"] = () => new Promise(resolve => {
    finish = resolve;
    zombie.isValid = true; zombie.position = b.entity.position.offset(2, 0, 0);
    if (armed) b.emit("entityHurt", b.entity);
    else { b.health -= 2; b.emit("health"); }
  });
  b.placeBlock = async () => order.push("place");
  g._fight = async () => order.push("fight");
  g._escapar = async () => order.push("escape");
  const run = g._retrace([step], true);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(order, ["stop", armed ? "fight" : "escape"]);
  finish();
  assert.equal(await run, false);
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(!order.includes("place"));
  assert.equal(b.nyraBlockedAirStep, undefined);
  assert.deepEqual(actions, []);
});

test("tunnel traversal fights at four blocks and resumes its waypoint in either direction", async t => {
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  for (const forward of [false, true]) for (const when of ["before", "walking", "pathfinder"]) {
    const { g, items, events } = mineRouteGame(), b = g.bot, job = g.current;
    const mob = { id: 2, name: "zombie", height: 1.8, isValid: true, position: b.entity.position.offset(4, 0, 0) };
    if (when === "before") b.entities[2] = mob;
    let attacked = 0, walking = false;
    b.setControlState = (key, value) => {
      if (key === "forward") { walking = value; if (value && when === "walking" && !attacked) b.entities[2] = mob; }
    };
    b.clearControlStates = () => { walking = false; };
    b.attack = target => { assert.equal(target, mob); assert.equal(walking, false); attacked++; mob.isValid = false; };
    b.lookAt = async p => { if (p.distanceTo(mob.position.offset(0, 1.08, 0)) < 0.1) mob.position = b.entity.position.offset(2, 0, 0); };
    // The actual fight approaches first; the fake server acknowledges its combat goal.
    b.pathfinder.setGoal = goal => { if (goal && mob.isValid) mob.position = b.entity.position.offset(2, 0, 0); };
    const walk = g._walkTo;
    g._walkTo = async p => {
      if (when === "pathfinder" && !attacked) { b.entities[2] = mob; await new Promise(r => setTimeout(r, 50)); }
      return walk(p);
    };
    const result = await g._retrace([mp(64, 18, 180)], forward);
    assert.equal(attacked, 1, `${forward}: ${when}`); assert.equal(result, true);
    assert.equal(g.current, job); assert.equal(job.cancelled, undefined);
    assert.deepEqual(b.entity.position.floored(), mp(64, 18, 180));
    assert.ok(events.some(e => /recorrido.*zombie.*pelear/.test(e)), events.join("\n"));
    assert.ok(items.find(i => i.name === "torch").count < 16, "lights the dark cave crossing");
  }
});

test("the return route eats enough to regenerate before its first movement", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, items } = mineRouteGame(), b = g.bot;
  b.health = 12; b.food = 11; b.registry.foodsByName.bread = {};
  items.push({ name: "bread", count: 3 });
  let meals = 0;
  b.consume = async () => { meals++; b.food = Math.min(20, b.food + 5); };
  b.setControlState = (key, value) => { if (key === "forward" && value) assert.ok(b.food >= 18, "eat before walking"); };
  assert.equal(await g._retrace([mp(64, 18, 180)]), true);
  assert.equal(meals, 2);
});

test("low-health tunnel defense flees without recursively fighting or resuming descent", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, events } = mineRouteGame(), b = g.bot; b.health = 6;
  b.entities[2] = { id: 2, name: "skeleton", height: 1.8, isValid: true, position: b.entity.position.offset(3, 0, 0) };
  let exits = 0;
  g._exitCave = async emergency => {
    assert.equal(emergency, true); assert.equal(++exits, 1);
    assert.equal(await g._retrace([mp(66, 18, 180)]), true, "escape may retrace without nested combat");
    return true;
  };
  g._fight = async () => assert.fail("low health must flee");
  assert.equal(await g._retrace([mp(64, 18, 180)], true), false);
  assert.equal(exits, 1); assert.equal(g.current.mineRetreat, true);
  assert.ok(events.some(e => /recorrido.*skeleton.*escapar/.test(e)));
});

test("route lighting yields to oxygen rescue during equip and does not consume exit time on bright steps", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const bright of [false, true]) {
    const { g, items } = mineRouteGame(), b = g.bot;
    if (bright) { const at = b.blockAt; b.blockAt = p => ({ ...at(p), light: 8 }); }
    b.equip = async i => { if (i.name === "torch") g.current = { name: "respirar" }; };
    b.placeBlock = async () => assert.fail("do not place after cancellation or on an already lit step");
    assert.equal(await g._retrace([mp(64, 18, 180)]), bright);
    assert.equal(items.find(i => i.name === "torch").count, 16);
  }
});

test("a skeleton hit during a pathfinder step defends and resumes the original route job", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { g, events } = mineRouteGame();
  const b = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
  g.bot = null; g._scheduleAuto = () => {};
  t.mock.method(mineflayer, "createBot", () => b);
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return { unref() {} }; });
  await g.start(); t.after(() => g.stop());
  const job = g.current = { name: "retirar" };
  const mob = { id: 2, name: "skeleton", height: 1.8, isValid: true, position: b.entity.position.offset(10, 0, 0) };
  let shots = 0, attacked = 0;
  b.attack = target => { assert.equal(target, mob); attacked++; mob.isValid = false; };
  b.pathfinder.setGoal = goal => { if (goal && mob.isValid) mob.position = b.entity.position.offset(2, 0, 0); };
  g._run = async () => assert.fail("a route hit must not replace the original job");
  g._walkTo = async p => {
    if (!shots++) { b.entities[2] = mob; b.emit("entityHurt", b.entity); await new Promise(r => setTimeout(r, 50)); }
    else b.entity.position = p.offset(0.5, 0, 0.5);
    return true;
  };
  assert.equal(await g._retrace([mp(64, 18, 180)]), true);
  assert.equal(attacked, 1); assert.equal(g.current, job); assert.equal(job.cancelled, undefined);
  assert.equal(g._lastHitBy, "skeleton");
  assert.ok(events.some(e => /recorrido.*skeleton.*pelear/.test(e)));
});

test("the stranded no-pick exception still crafts far from home instead of attempting the reserve", async () => {
  const { g, items } = followupGame(); g.current.name = "herramientas";
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  g.memory.chest = { items: [{ name: "stone_pickaxe", count: 6 }] };
  g.bot.entity.position = mp(50, 18, 0); g.bot.registry.blocksByName.crafting_table = { id: 1 };
  items.push({ name: "cobblestone", count: 16 }, { name: "stick", count: 2 });
  g._retirar = async () => assert.fail("a stranded bot must first regain a pick");
  g._planks = async () => {}; g._table = async () => ({ name: "crafting_table" });
  g._craft = async name => { assert.equal(name, "stone_pickaxe"); items.push({ name, count: 1 }); return true; };
  assert.equal((await g._herramientas()).ok, true);
  assert.ok(items.some(i => i.name === "stone_pickaxe"));
});

test("durability is checked per pick at the fifteen percent boundary, and a fresh backup permits mining", async () => {
  for (const [used, spare, wantSteps] of [[850, false, 1], [851, false, 0], [851, true, 1]]) {
    const { g, inventory, steps } = branchMiningGame(({ g }) => { g.bot.food = 6; });
    inventory[0].durabilityUsed = used;
    if (spare) inventory.push({ ...inventory[0], durabilityUsed: 0 });
    await g._profundo();
    assert.equal(steps.length, wantSteps, `used=${used}, spare=${spare}`);
  }
  const { g, inventory, steps } = branchMiningGame();
  inventory[0].durabilityUsed = 900;
  inventory.push({ ...inventory[0] }); // combined 200 uses must not hide two individually worn picks
  assert.equal((await g._profundo()).ok, false); assert.equal(steps.length, 0);
  const f = followupGame();
  f.items.push({ name: "diamond_pickaxe", count: 1, maxDurability: 1561, durabilityUsed: 1327 }, { name: "torch", count: 16 });
  assert.equal(mining.ACTIONS.profundo.can(f.g.bot), false, "do not immediately descend again with the same worn pick");
});

test("route defense yields to a new oxygen job without clearing its controls or restoring the old task", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g } = mineRouteGame(), b = g.bot, original = g.current;
  b.entities[2] = { id: 2, name: "zombie", isValid: true, position: b.entity.position.offset(3, 0, 0) };
  let rescuing = false;
  const rescue = { name: "respirar" };
  b.clearControlStates = () => assert.equal(rescuing, false, "do not stop emergency swimming");
  g._fight = async () => { original.cancelled = true; g.current = rescue; rescuing = true; };
  assert.equal(await g._retrace([mp(64, 18, 180)]), false);
  assert.equal(g.current, rescue); assert.equal(g._mineRoute, undefined);
});

test("route lighting is spaced along dark stairs and does not block an unlit emergency exit", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const stock of [0, 16]) {
    const { g, items, events } = mineRouteGame(), b = g.bot;
    items.find(i => i.name === "torch").count = stock;
    const route = Array.from({ length: 8 }, (_, i) => mp(64 - i, 18, 180));
    assert.equal(await g._retrace(route, true), true);
    const placed = events.filter(e => /recorrido: iluminó/.test(e));
    assert.equal(placed.length, stock ? 2 : 0);
    assert.equal(items.find(i => i.name === "torch").count, stock ? 14 : 0);
  }
});

test("a torch behind a wall does not suppress lighting an actually dark mine crossing", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const { g, items, put } = mineRouteGame();
  put(mp(65, 18, 181), "stone"); put(mp(65, 19, 181), "stone");
  put(mp(65, 18, 182), "torch");
  assert.equal(await g._retrace([mp(64, 18, 180)]), true);
  assert.equal(items.find(i => i.name === "torch").count, 15);
});

test("a hostile arriving while reopening a remembered step is fought before clearing resumes", async t => {
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  const { g, put, at, items } = mineRouteGame(), b = g.bot, target = mp(64, 18, 180);
  const mob = { id: 2, name: "zombie", height: 1.8, isValid: true, position: b.entity.position.offset(2, 0, 0) };
  items.push({ name: "iron_pickaxe", type: 3, count: 1 });
  for (const y of [0, 1]) { put(target.offset(0, y, 0), "stone"); at(target.offset(0, y, 0)).harvestTools = { 3: true }; }
  let hits = 0, digs = 0;
  b.attack = () => { hits++; mob.isValid = false; };
  const dig = b.dig;
  b.dig = async block => {
    if (++digs === 1) b.entities[2] = mob;
    else assert.equal(hits, 1, "fight before exposing the next cell");
    await dig(block);
  };
  assert.equal(await g._retrace([target], true), true);
  assert.equal(hits, 1); assert.equal(digs, 2);
});

test("a rejected route path restores movement settings and propagates its error without background rejection", async t => {
  const timer = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", fn => timer(fn, 0));
  const { g } = mineRouteGame();
  g._walkTo = async () => { throw Error("route walk failed"); };
  await assert.rejects(g._retrace([mp(64, 18, 180)]), /route walk failed/);
  assert.equal(g.bot.pathfinder.movements.canDig, true);
  assert.equal(g.bot.pathfinder.movements.allow1by1towers, true);
  assert.equal(g._mineRoute, undefined);
});

test("plugin movement replacements are protected before installation and remain idempotent", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { default: pf } = await import("mineflayer-pathfinder");
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const { g } = followupGame();
  const b = Object.assign(new EventEmitter(), g.bot, {
    registry: require("minecraft-data")("1.21.4"),
    inventory: Object.assign(new EventEmitter(), g.bot.inventory),
    loadPlugin() {}, quit() { this.emit("end"); }, swingArm() {},
  });
  g.bot = null; g.viewerPort = 0; g._scheduleAuto = () => {};
  t.mock.method(mineflayer, "createBot", () => b);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const installed = [];
  b.pathfinder.setMovements = function (mv) {
    assert.equal(this, b.pathfinder);
    assert.equal(mv.nyraHouseProtected, true, "must protect before a plugin's new movements can plan");
    installed.push(mv); this.movements = mv;
  };
  await g.start(); t.after(() => g.stop());
  b.emit("spawn");
  g.memory.house = { x: 51, y: 68, z: 175 };
  for (const plugin of ["collectBlock", "pvp"]) {
    const mv = new pf.Movements(b);
    const wall = mp(51, 69, 176), outside = mp(49, 69, 176);
    // A generator bypassing safeToBreak must still be blocked at the neighbor boundary.
    mv.getNeighbors = () => [{ toBreak: [wall] }, { toBreak: [outside] }];
    b[plugin] = { movements: mv, stop() {}, cancelTask() {} };
    b.pathfinder.setMovements(mv);
    b.pathfinder.setMovements(mv);
    assert.equal(b.pathfinder.movements, mv);
    assert.deepEqual(mv.getNeighbors({}), [{ toBreak: [outside] }]);
    assert.equal(mv.safeToBreak({ position: wall }), false);
    assert.equal(mv.exclusionAreasBreak.length, 1, "repeated installation cannot stack guards");
    assert.equal(mv.exclusionAreasPlace.length, 1);
    assert.equal(mv.nyraHouseProtected, true);
  }
  assert.equal(installed.length, 5);
});

test("outdoor jobs cross the door before searching, and yield on failure or cancellation", async () => {
  for (const name of ["explorar", "cazar", "madera"]) for (const outcome of ["left", "blocked", "still inside", "cancelled", "reconnected"]) {
    const { g } = followupGame(); g.current.name = name;
    g.memory.house = { x: 0, y: 64, z: 0 };
    const b = g.bot, order = [];
    g._salirDeCasa = async () => {
      order.push("door");
      if (outcome === "cancelled") g.current = { name: "respirar" };
      if (outcome === "reconnected") g.bot = { entity: { position: mp(-1, 64, 2) } };
      if (outcome === "left") b.entity.position = mp(-1, 64, 2);
      return outcome !== "blocked";
    };
    b.nearestEntity = () => { order.push("search"); return null; };
    b.findBlocks = () => { order.push("search"); return []; };
    g._libs.pf.goals.GoalXZ = class {};
    b.pathfinder.goto = async () => { order.push("search"); b.entity.position = mp(-20, 64, 2); };
    const result = await g[`_${name}`]();
    assert.equal(order[0], "door", `${name}: ${outcome}`);
    if (outcome === "left") assert.ok(order.includes("search"), name);
    else {
      assert.deepEqual(order, ["door"], `${name}: ${outcome} must not start outdoor work`);
      if (["blocked", "still inside"].includes(outcome)) assert.equal(result.ok, false);
      else assert.equal(result, null);
    }
  }
});

test("remembered mine steps clear feet and head with suitable tools, including falling gravel", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const descending of [false, true]) {
    const { g, put, at, items, events } = followupGame(); g.current.name = "profundo";
    const target = mp(48, 47, 197);
    g.bot.entity.position = mp(49.5, descending ? 48 : 47, 197.5);
    const shovel = { name: "stone_shovel", type: 1, count: 1 }, pick = { name: "stone_pickaxe", type: 2, count: 1 };
    items.push(shovel, pick);
    put(target.offset(0, -1, 0), "stone");
    put(target, "gravel"); at(target).material = "shovel";
    put(target.offset(0, 1, 0), "stone"); at(target.offset(0, 1, 0)).harvestTools = { 2: true };
    put(target.offset(0, 2, 0), "stone"); at(target.offset(0, 2, 0)).harvestTools = { 2: true };
    let gravel = 0;
    g.bot.dig = async blk => {
      assert.equal(g.bot.heldItem, blk.name === "gravel" ? shovel : pick);
      assert.ok(!blk.position.equals(target.offset(0, -1, 0)), "preserve the stair floor");
      events.push(`dig:${blk.name}`);
      if (blk.name === "gravel" && ++gravel < 3) return; // sand/gravel falls into the same cell
      put(blk.position, "air");
    };
    g.bot.setControlState = () => {};
    g._walkTo = async p => {
      assert.equal(at(target).name, "air"); assert.equal(at(target.offset(0, 1, 0)).name, "air");
      if (descending) assert.equal(at(target.offset(0, 2, 0)).name, "air", "clear descent headroom");
      g.bot.entity.position = p; return true;
    };
    assert.equal(await g._retrace([target], true), true);
    assert.equal(gravel, 3);
    assert.ok(events.includes("dig:stone"));
    assert.equal(at(target.offset(0, -1, 0)).name, "stone");
    if (!descending) assert.equal(at(target.offset(0, 2, 0)).name, "stone", "level passage needs only two cells");
  }
});

test("remembered stair clearing refuses unsafe blocks and yields after equip or a deadline", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  let now = 1000; t.mock.method(Date, "now", () => now);
  for (const reason of ["house", "water", "lava", "near water", "bedrock", "unloaded", "no floor", "no pick", "undiggable", "too far", "falling forever", "cancelled", "deadline", "new house", "low food", "low health", "hostile", "reconnected"]) {
    const { g, put, at, items, events } = followupGame(); g.current.name = "profundo";
    const target = mp(48, 47, 197); g.bot.entity.position = mp(reason === "too far" ? 60 : 49.5, 47, 197.5);
    put(target.offset(0, -1, 0), "stone"); put(target, "dirt"); at(target).material = "shovel";
    items.push({ name: "stone_shovel", type: 1, count: 1 });
    if (reason === "house") g.memory.house = { x: 48, y: 47, z: 197 };
    if (["water", "lava", "bedrock"].includes(reason)) put(target, reason);
    if (reason === "near water") put(target.offset(-1, 0, 0), "water");
    if (reason === "no floor") put(target.offset(0, -1, 0), "air");
    if (reason === "no pick") at(target).harvestTools = { 2: true };
    if (reason === "undiggable") at(target).diggable = false;
    if (reason === "unloaded") g.bot.blockAt = p => p.floored().equals(target) ? null : at(p);
    if (reason === "low food") g.bot.food = 6;
    if (reason === "low health") g.bot.health = 11;
    if (reason === "hostile") {
      g.bot.blockAt = p => ({ ...at(p), skyLight: 0 });
      g.bot.entities = Object.fromEntries([1, 2].map(id => [id, { id, name: "zombie", position: target, isValid: true }]));
    }
    now = 1000;
    g.bot.equip = async () => {
      if (reason === "cancelled") g.current = { name: "respirar" };
      if (reason === "deadline") now = 3000;
      if (reason === "new house") g.memory.house = { x: 48, y: 47, z: 197 };
      if (reason === "reconnected") g.bot = { entity: { position: mp(0, 64, 0) } };
    };
    if (reason === "falling forever") g.bot.dig = async () => { events.push("dig:dirt"); };
    g.bot.setControlState = () => {};
    g._walkTo = async () => false;
    assert.equal(await g._retrace([target], true, 2000), false, reason);
    const digs = events.filter(e => e.startsWith("dig:"));
    if (reason === "falling forever") assert.ok(digs.length > 0 && digs.length <= 8, "bound falling-block retries");
    else assert.deepEqual(digs, [], reason);
  }
});

test("real pathfinder neighbors never dig the house through horizontal, up, down or parkour moves", async () => {
  const { default: pf } = await import("mineflayer-pathfinder");
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const registry = require("minecraft-data")("1.21.4"), Block = require("prismarine-block")(registry);
  const { g, items } = followupGame(), b = g.bot;
  b.registry = registry; b.entity.effects = {}; b.game = { minY: -64 };
  items.push({ name: "cobblestone", type: registry.itemsByName.cobblestone.id, count: 32 });
  b.pathfinder.bestHarvestTool = () => null;
  g.memory.house = { x: 51, y: 68, z: 175 };
  b.blockAt = p => {
    const q = p.floored();
    const shell = q.x >= 51 && q.x <= 55 && q.z >= 175 && q.z <= 179 && q.y >= 68 && q.y <= 71
      && (q.x === 51 || q.x === 55 || q.z === 175 || q.z === 179 || q.y === 71);
    const blk = Block.fromStateId(registry.blocksByName[shell ? "dirt" : q.y < 68 ? "stone" : "air"].defaultState, 0);
    blk.position = q; return blk;
  };
  const original = new pf.Movements(b), guarded = new pf.Movements(b);
  mining.protectHouseMovements(guarded, b, g.memory);
  let wallPlans = 0, outsideDigs = 0, walkPlans = 0;
  for (let x = 50; x <= 56; x++) for (let z = 174; z <= 180; z++) for (let y = 67; y <= 72; y++) {
    const node = Object.assign(mp(x, y, z), { remainingBlocks: 32 });
    wallPlans += original.getNeighbors(node).filter(n => n.toBreak.some(p => mining.houseProtected(g.memory.house, p))).length;
    for (const next of guarded.getNeighbors(node)) {
      assert.equal(next.toBreak.some(p => mining.houseProtected(g.memory.house, p)), false);
      outsideDigs += next.toBreak.length; walkPlans++;
    }
  }
  assert.ok(wallPlans > 0, "the unprotected library can generate wall/floor/roof excavation here");
  assert.ok(outsideDigs > 0, "protection must still permit mining outside the house");
  assert.ok(walkPlans > 0, "protection must not disable walking");
});

function completeShelterHouse({ g, put }) {
  const h = g.memory.house;
  for (const [x, y, z] of [...housePlan().walls, ...housePlan().roof,
    ...Array.from({ length: 25 }, (_, i) => [i % 5, -1, Math.floor(i / 5)])])
    put(mp(h.x + x, h.y + y, h.z + z), "dirt");
  for (const y of [0, 1]) put(mp(h.x, h.y + y, h.z + 2), "oak_door", { open: false });
}

test("a sheltered bot reacts to a zombie hit instead of only eating and roofing", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { g, items } = followupGame();
  const bot = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
  g.bot = null;
  t.mock.method(mineflayer, "createBot", () => bot);
  await g.start(); t.after(() => g.stop());
  const mob = { name: "zombie", isValid: true, position: mp(3, 64, 2) };
  bot.nearestEntity = filter => filter(mob) ? mob : null;
  items.push({ name: "stone_sword", count: 1 });
  g._roof = async () => assert.fail("a roof cannot stop an intruder");
  const actions = []; g._run = (name, target) => { actions.push([name, target]); g.current = { name }; };
  for (const event of ["entityHurt", "time", "health"]) for (const [health, expected] of [[10, "pelear"], [6, "escapar"]]) {
    bot.health = health; g.current = { name: "refugio" }; g._shelteredJob = g.current;
    actions.length = 0; bot.emit(event, bot.entity);
    assert.deepEqual(actions.at(-1), [expected, mob]);
  }
  g.current = { name: "respirar" }; actions.length = 0;
  for (const event of ["entityHurt", "time", "health"]) bot.emit(event, bot.entity);
  assert.deepEqual(actions, [], "combat must not replace oxygen recovery");
});

test("sleeping in an exposed home or bed defends against a hostile at exactly four blocks", async t => {
  t.mock.method(globalThis, "setTimeout", () => { throw Error("must defend before waiting"); });
  for (const method of ["_dormirEnCasa", "_dormirEnCama"]) for (const [health, expected] of [[10, "pelear"], [6, "escapar"]]) {
    const fixture = followupGame(), { g, put, items } = fixture;
    g.current.name = "refugio"; g.bot.time.timeOfDay = 14000; g.bot.health = health;
    g.memory.house = { x: 0, y: 64, z: 0, done: true }; completeShelterHouse(fixture);
    put(mp(0, 64, 2), "oak_door", { open: true }); // Sin cobertura cerrada, sigue defendiéndose o escapando.
    g.memory.bed = [2, 64, 1]; put(mp(2, 64, 1), "red_bed");
    const mob = { name: "zombie", isValid: true, position: mp(5, 64, 2) };
    g.bot.nearestEntity = f => f(mob) ? mob : null;
    items.push({ name: "stone_sword", count: 1 });
    g._goto = async () => true; g.bot.findBlock = () => g.bot.blockAt(mp(2, 64, 1));
    g.bot.sleep = async () => assert.fail("must defend before trying to sleep");
    const actions = []; g._run = (name, target) => { actions.push([name, target]); g.current = { name }; };
    assert.equal(await g[method](), null);
    assert.deepEqual(actions, [[expected, mob]]);
  }
});

test("a zombie arriving during the night interrupts the wait without reporting dawn", async t => {
  let arrive;
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    assert.ok(ms <= 1000, "defense must check before the next fatal hit");
    arrive(); queueMicrotask(fn); return {};
  });
  for (const method of ["_dormirEnCasa", "_dormirEnCama"]) {
    const fixture = followupGame(), { g, put, items } = fixture;
    g.current.name = "refugio"; g.bot.time.timeOfDay = 14000; g.bot.health = 10;
    g.memory.house = { x: 0, y: 64, z: 0, done: true }; completeShelterHouse(fixture);
    g.memory.bed = [2, 64, 1]; put(mp(2, 64, 1), "red_bed"); items.push({ name: "stone_sword", count: 1 });
    let mob = null, waits = 0;
    g.bot.nearestEntity = f => mob && f(mob) ? mob : null;
    g._goto = async () => true; g.bot.findBlock = () => g.bot.blockAt(mp(2, 64, 1));
    g.bot.sleep = async () => {}; // no salto de noche: hay otros jugadores en el servidor
    arrive = () => {
      if (++waits > 2) assert.fail("night wait ignored the intruder");
      mob = { name: "zombie", isValid: true, position: mp(3, 64, 2) };
    };
    const actions = []; g._run = name => { actions.push(name); g.current = { name }; };
    assert.equal(await g[method](), null); assert.deepEqual(actions, ["pelear"]);
  }
});

test("lost house blocks are remembered and repaired before sleeping, including old unlogged holes", async () => {
  for (const recorded of [true, false]) {
    const fixture = followupGame(), { g, put, at, items } = fixture;
    g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
    g.memory.house = { x: 0, y: 64, z: 0, done: true, material: "dirt", repairFailAt: Date.now() };
    completeShelterHouse(fixture); items.push({ name: "dirt", count: 12 });
    const holes = [mp(0, 65, 1), mp(0, 64, 1), mp(2, 67, 2), mp(2, 63, 2)];
    for (const p of holes) {
      const old = at(p); put(p, "air"); if (recorded) g._houseBlockUpdate(old, at(p));
    }
    if (recorded) assert.equal(g.memory.house.lostBlocks.length, 4);
    g._goto = async () => true;
    const bed = mp(2, 64, 1); put(bed, "red_bed"); g.bot.findBlock = () => at(bed);
    g.bot.sleep = async () => {
      for (const p of holes) assert.equal(at(p).boundingBox, "block", `hole at ${p}`);
      assert.match(at(bed).name, /_bed$/); assert.equal(at(mp(0, 64, 2)).name, "oak_door");
      g.bot.time.timeOfDay = 2000;
    };
    assert.equal((await g._dormirEnCasa())?.ok, true);
    assert.deepEqual(g.memory.house.lostBlocks || [], []);
  }
});

test("a house with an unrepairable or unloaded shell cannot be treated as safe", async t => {
  t.mock.method(globalThis, "setTimeout", () => { throw Error("must reject the unsafe house before waiting"); });
  for (const reason of ["no materials", "unloaded", "rejected placement"]) {
    const fixture = followupGame(), { g, put, at, items } = fixture;
    g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
    g.memory.house = { x: 0, y: 64, z: 0, done: true, material: "dirt" }; completeShelterHouse(fixture);
    const hole = mp(4, 64, 2); put(hole, "air");
    if (reason !== "no materials") items.push({ name: "dirt", count: 8 });
    if (reason === "unloaded") g.bot.blockAt = p => p.floored().equals(hole) ? null : at(p);
    if (reason === "rejected placement") g._placeAt = async () => false;
    g._goto = async () => true; g.bot.sleep = async () => assert.fail("unsafe house");
    assert.equal(await g._dormirEnCasa(), null, reason); assert.notEqual(g._shelteredJob, g.current);
  }
});

test("remembered beds inside the house also repair the shell before sleeping", async () => {
  const fixture = followupGame(), { g, put, at, items } = fixture;
  g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.memory.house = { x: 0, y: 64, z: 0, done: true, material: "dirt" }; completeShelterHouse(fixture);
  g.memory.bed = [2, 64, 1]; put(mp(2, 64, 1), "red_bed");
  const hole = mp(0, 64, 1); put(hole, "air"); items.push({ name: "dirt", count: 3 });
  g.bot.sleep = async () => { assert.equal(at(hole).name, "dirt"); g.bot.time.timeOfDay = 2000; };
  assert.equal((await g._dormirEnCama())?.ok, true);
});

test("retrace centers on a descending stair and waits for falling before continuing", async t => {
  const { g, put } = followupGame(); g.current.name = "profundo"; g.bot.entity.position = mp(50.5, 68, 177.5);
  put(mp(49, 66, 177), "stone");
  let forward = false, stoppedAboveStep = false;
  g.bot.setControlState = (key, value) => { if (key === "forward") forward = value; };
  g.bot.clearControlStates = () => { forward = false; };
  g._walkTo = async () => assert.fail("the clear stair needs no pathfinder");
  t.mock.method(globalThis, "setTimeout", fn => {
    if (forward) g.bot.entity.position = g.bot.entity.position.offset(-0.2, 0, 0);
    else { stoppedAboveStep = true; g.bot.entity.position = mp(49.5, 67, 177.5); }
    queueMicrotask(fn); return {};
  });
  assert.equal(await g._retrace([mp(49, 67, 177)], true), true);
  assert.equal(stoppedAboveStep, true); assert.equal(forward, false);
});

test("a stuck remembered step retries walking without digging and reports the failed waypoint", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const reachable of [true, false]) {
    const { g, events, put } = followupGame(); g.current.name = "profundo";
    g.bot.setControlState = () => {};
    const target = mp(0, 63, 2), mv = g.bot.pathfinder.movements;
    put(target.offset(0, -1, 0), "stone");
    g._walkTo = async p => {
      assert.equal(mv.canDig, false); assert.equal(mv.allow1by1towers, false);
      if (reachable) g.bot.entity.position = p; return reachable;
    };
    assert.equal(await g._retrace([target], true), reachable);
    assert.equal(mv.canDig, true); assert.equal(mv.allow1by1towers, true);
    if (!reachable) assert.ok(events.some(e => e.includes("recorrido") && e.includes("63")));
  }
});

test("profundo joins its existing stairs after interruption without first returning to the top", async () => {
  for (const start of [mp(0, 20), mp(0, 18)]) {
    const { g } = branchMiningGame(({ g }) => { g.bot.food = 6; });
    g.bot.entity.position = start;
    const walked = [], goto = g._goto;
    g._goto = async p => { walked.push(p.y); return goto(p); };
    const retrace = g._retrace;
    g._retrace = async (trail, forward) => { if (forward) walked.push(...trail.map(p => p.y)); return retrace(trail, forward); };
    await g._profundo();
    assert.ok(walked.length > 0); assert.ok(walked.every(y => y <= start.y), JSON.stringify(walked));
    assert.equal(g.memory.mine.top[1], 20); assert.equal(g.bot.entity.position.y, 20, "returns normally when work finishes");
  }
});

test("a failed stair walk backs off without forgetting the mine, while a safety interruption does not penalize it", async t => {
  for (const safetyStop of [false, true]) {
    const { g } = branchMiningGame();
    const mine = g.memory.mine;
    g.bot.nyraMemory = g.memory;
    g.bot.entity.position = mp(0, 20);
    const retrace = g._retrace;
    g._retrace = async (trail, forward) => {
      if (forward) { if (safetyStop) g.bot.food = 6; return false; }
      return retrace(trail, forward);
    };
    await g._profundo();
    assert.equal(g.memory.mine, mine, "transient movement failure must preserve the stairs");
    if (safetyStop) assert.equal(mine.retryAfter, undefined);
    else {
      assert.ok(mine.retryAfter > Date.now());
      assert.equal(mining.ACTIONS.profundo.can(g.bot), false);
      g._goto = async () => assert.fail("no walking during the retry delay");
      assert.equal((await g._profundo()).ok, false);
      const after = mine.retryAfter + 1;
      t.mock.method(Date, "now", () => after);
      assert.equal(mining.ACTIONS.profundo.can(g.bot), true);
    }
  }
});

test("combat wakes a sleeping bot before acting and yields if waking is interrupted", async () => {
  for (const interrupted of [false, true]) {
    const { g, items } = followupGame(), order = [];
    items.push({ name: "stone_sword", count: 1 }); g.bot.isSleeping = true;
    g.bot.wake = async () => {
      order.push("wake"); g.bot.isSleeping = false;
      if (interrupted) { g._cancel(); g.current = { name: "respirar" }; }
    };
    g._pelear = async () => { assert.equal(g.bot.isSleeping, false); order.push("fight"); return { ok: true }; };
    g._eat = g._equipArmor = g._scheduleAuto = async () => {};
    await g._run("pelear", { name: "zombie", position: mp(2, 64, 2) });
    assert.deepEqual(order, interrupted ? ["wake"] : ["wake", "fight"]);
    if (interrupted) assert.equal(g.current.name, "respirar");
  }
});

test("an old night wait cannot wake or report success for a replacement refuge job", async t => {
  const { g, put } = followupGame(); g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.memory.bed = [2, 64, 1]; put(mp(2, 64, 1), "red_bed");
  t.mock.method(globalThis, "setTimeout", () => { throw Error("old night wait must have stopped"); });
  g.bot.sleep = async () => { g.bot.isSleeping = true; g.current = { name: "refugio" }; };
  g.bot.wake = async () => assert.fail("cannot wake the replacement job");
  assert.equal(await g._dormirEnCama(), null);
  assert.equal(g.bot.isSleeping, true);
});

test("distant roof repairs approach a clear interior cell instead of walking into furniture", async () => {
  const fixture = followupGame(), { g, put, at, items } = fixture;
  g.current.name = "refugio";
  g.memory.house = { x: 0, y: 64, z: 0, done: true, material: "dirt" }; completeShelterHouse(fixture);
  for (const x of [1, 2, 3]) put(mp(x, 64, 3), ["crafting_table", "furnace", "chest"][x - 1]);
  const hole = mp(4, 67, 4); put(hole, "air"); items.push({ name: "dirt", count: 3 });
  g._walkTo = async p => {
    if (at(p).boundingBox === "block") return false;
    g.bot.entity.position = p; return true;
  };
  assert.equal(await g._secureHouse(), true);
  assert.equal(at(hole).name, "dirt"); assert.equal(at(mp(3, 64, 3)).name, "chest");
});

test("home roof and entrance are not caves, but a mine below home still is", () => {
  const { g } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  g.bot.blockAt = caveBlocks(g.bot);
  for (const p of [mp(2, 64, 2), mp(-1, 64, 2)]) {
    g.bot.entity.position = p; assert.equal(mining.underground(g.bot), false);
  }
  g.bot.entity.position = mp(2, 60, 2); assert.equal(mining.underground(g.bot), true);
});

test("hungry withdrawals put chicken before stone and deposits keep food until cooked or eaten", () => {
  const stock = [{ name: "cobblestone", count: 64 }, { name: "chicken", count: 1 }];
  assert.equal(mining.reserveWithdrawal([], stock, [], 14)[0].item.name, "chicken");
  assert.equal(mining.reserveKit(stock, [], 14).store.some(e => e.item.name === "chicken"), false);
  const { g, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.chest = { items: stock }; g.bot.food = 14;
  assert.equal(nextAuto(g.bot, [], g.memory), "retirar");
  items.push({ name: "chicken", count: 1 });
  g.bot.registry.foodsByName.chicken = {};
});

test("raw chicken is eaten only at four hunger or below", async () => {
  const { g, items } = followupGame(); items.push({ name: "chicken", count: 1 });
  g.bot.registry.foodsByName.chicken = {}; let ate = 0;
  g.bot.consume = async () => { ate++; }; g._event = () => {};
  g.bot.food = 5; await g._eat(); assert.equal(ate, 0);
  g.bot.food = 4; await g._eat(); assert.equal(ate, 1);
});

test("tools reuse an equal or better chest tool even through a direct crafting call", async () => {
  const { g, items } = followupGame();
  g.memory.chest = { items: [{ name: "iron_pickaxe", count: 1 }] };
  items.push({ name: "cobblestone", count: 20 }, { name: "oak_planks", count: 20 });
  assert.equal(mining.ACTIONS.herramientas.can(g.bot), false);
  g._planks = async () => assert.fail("must withdraw the pickaxe");
  assert.equal((await g._herramientas()).ok, false);
});

test("nearby prey and recently hit prey get time to close the final gap", async t => {
  const { g } = followupGame(); g.current.name = "cazar";
  const mob = { name: "cow", height: 1, isValid: true, position: mp(4.7, 64, 2) };
  let now = 10000; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    now += ms;
    if (now >= 18000) mob.position = mp(3, 64, 2);
    queueMicrotask(fn); return {};
  });
  g._equipArmor = async () => {}; let hits = 0;
  g.bot.attack = () => { hits++; mob.isValid = false; };
  await g._fight(mob); assert.equal(hits, 1); assert.ok(now >= 18000);
});

test("placing furniture never targets water and boat wood is selected after crafting the table", async () => {
  const { g, items, put } = followupGame();
  items.push({ name: "crafting_table", count: 1 }); g.bot.registry.blocksByName.crafting_table = { id: 1 };
  for (let x = -2; x <= 4; x++) for (let z = 0; z <= 4; z++) {
    put(mp(x, 63, z), "stone"); put(mp(x, 64, z), "water");
  }
  g.bot.placeBlock = async () => assert.fail("water placement");
  assert.equal(await g._placeNear("crafting_table"), null);
  items.length = 0;
  items.push({ name: "birch_planks", count: 5 }, { name: "oak_planks", count: 9 });
  g.bot.registry.itemsByName = { birch_boat: {}, oak_boat: {} };
  g._planks = async () => {};
  g._table = async () => { items[0].count -= 3; items[1].count--; return {}; };
  g._craft = async name => { assert.equal(name, "oak_boat"); items.push({ name, count: 1 }); return true; };
  assert.equal((await g._boat()).name, "oak_boat");
});

test("completed houses keep their completion announcement after later repairs", async () => {
  const { g, put, items } = followupGame(); g.current.name = "casa";
  g.memory.house = { x: 0, y: 64, z: 0, material: "dirt", done: true, blocks: 70, furniture: FURNITURE.map(f => f.item) };
  for (const c of [...housePlan().walls, ...housePlan().roof]) put(mp(...[c[0], c[1] + 64, c[2]]), "dirt");
  for (const f of FURNITURE) put(mp(f.at[0], f.at[1] + 64, f.at[2]), f.item === "door" ? "oak_door" : f.item === "bed" ? "white_bed" : f.item);
  items.push({ name: "dirt", count: 64 });
  g._repairHouseFloor = async () => 1; g._goto = async () => true;
  g._furnish = async () => false; g._save = () => {}; g.setGoal = () => {};
  const result = await g._casa(); assert.doesNotMatch(result.text || "", /Terminaste tu casa/);
});

test("completed house repairs wait for materials and back off after a failed repair", () => {
  const { g, items } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0, done: true };
  assert.equal(mining.ACTIONS.casa.can(g.bot), false);
  items.push({ name: "dirt", count: 8 }); assert.equal(mining.ACTIONS.casa.can(g.bot), true);
  g.memory.house.repairFailAt = Date.now(); assert.equal(mining.ACTIONS.casa.can(g.bot), false);
});

test("returning home stores surplus, organizes and avoids immediately repeating the home plan", async () => {
  const { g, items } = followupGame();
  g.current.name = "ir_casa"; g.bot.entity.position = mp(40, 64, 2);
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.plan = { items: [{ actions: ["guardar"], priority: "principal" }] };
  items.push({ name: "cobblestone", count: 64 });
  g._goto = async () => { g.bot.entity.position = mp(2, 64, 2); return true; };
  let stored = 0; g._guardar = async () => { stored++; };
  assert.equal((await g._ir_casa()).ok, true); assert.equal(stored, 1);
  assert.ok(g.bot.nyraHomeRetryAfter >= Date.now() + 299000);
});

test("house protection includes the floor and door routing uses the west entrance", () => {
  const h = { x: 10, y: 64, z: -10 };
  for (const p of [{ x: 10, y: 63, z: -10 }, { x: 14, y: 67, z: -6 }])
    assert.equal(mining.houseProtected(h, p), true);
  assert.equal(mining.houseProtected(h, { x: 12, y: 62, z: -8 }), false);
  assert.equal(mining.insideHouse(h, { x: 11.5, y: 64, z: -7.5 }), true);
  assert.equal(mining.insideHouse(h, { x: 9.5, y: 64, z: -7.5 }), false);
  assert.deepEqual(mining.houseDoor(h), { x: 10, y: 64, z: -8 });
  assert.equal(mining.houseProtected({ done: true }, { x: 0, y: 0, z: 0 }), false);
});

test("boat preference requires a long watery route and usable boat resources", () => {
  const route = { distance: 60, waterRatio: 0.7, hasBoat: true };
  assert.equal(mining.shouldBoat(route), true);
  assert.equal(mining.shouldBoat({ ...route, distance: 20 }), false);
  assert.equal(mining.shouldBoat({ ...route, hasBoat: false }), false);
  assert.equal(mining.shouldBoat({ ...route, waterRatio: 0, swimming: true }), true);
  assert.equal(mining.shouldBoat({ ...route, waterRatio: 0, failed: true }), true);
  assert.equal(mining.shouldBoat({ ...route, waterRatio: 0 }), false);
  assert.equal(mining.shouldBoat({ ...route, hasBoat: false, canCraft: true }), true);
});

test("crops use modern age properties and only harvest ripe plants", () => {
  assert.equal(mining.cropMature({ name: "wheat", metadata: 7, getProperties: () => ({ age: 2 }) }), false);
  assert.equal(mining.cropMature({ name: "wheat", getProperties: () => ({ age: "7" }) }), true);
  assert.equal(mining.cropMature({ name: "wheat", metadata: 7 }), true);
  assert.equal(mining.cropMature({ name: "carrots", getProperties: () => ({ age: 7 }) }), true);
  assert.equal(mining.cropMature({ name: "potatoes", getProperties: () => ({ age: 6 }) }), false);
  assert.equal(mining.cropMature({ name: "grass_block", metadata: 7 }), false);
});

test("breeding food matches species and never uses poisonous potatoes", () => {
  const items = ["wheat", "wheat_seeds", "potato", "poisonous_potato"].map(name => ({ name, count: 2 }));
  assert.equal(mining.breedingFood("cow", items)?.name, "wheat");
  assert.equal(mining.breedingFood("sheep", items)?.name, "wheat");
  assert.equal(mining.breedingFood("chicken", items)?.name, "wheat_seeds");
  assert.equal(mining.breedingFood("pig", items)?.name, "potato");
  assert.equal(mining.breedingFood("pig", [{ name: "poisonous_potato", count: 2 }]), undefined);
  assert.equal(mining.breedingFood("cow", [{ name: "wheat", count: 0 }]), undefined);
});

test("planner accepts sustainable food actions", () => {
  const plan = parsePlan(JSON.stringify({ plan: [{ texto: "Comida sostenible", acciones: ["granja", "criar"] }] }), { itemsByName: {} });
  assert.deepEqual(plan?.items[0].actions, ["granja", "criar"]);
});

// Hunting scenarios have an adult surplus; the three reserved animals are not chase candidates.
function surplusHerd(bot, ...animals) {
  bot.entities ||= {};
  bot.nyraEscaped ||= new Set();
  for (const animal of animals) for (let n = 1; n <= 3; n++) {
    const id = 'reserve-' + animal.name + '-' + n;
    bot.entities[id] = { ...animal, id };
    bot.nyraEscaped.add(id);
    if (bot.nyraMemory) (bot.nyraMemory.escaped ||= {})[id] = Date.now();
  }
}

const pos = d => ({ distanceTo: () => d });
const fakeBot = ({ logs = false, animal = null, hostile = null, health = 20, weapon = false } = {}) => ({
  health,
  entities: animal ? Object.fromEntries(Array.from({ length: 4 }, (_, n) => [n, n ? { ...animal, id: n } : animal])) : {},
  inventory: { items: () => weapon ? [{ name: "stone_sword", count: 1 }] : [] },
  nyraMemory: { house: { done: true } }, // con casa terminada, "casa" no aparece como opción
  registry: { blocksByName: { oak_log: { id: 1, name: "oak_log" }, stone: { id: 2, name: "stone" } } },
  entity: { position: pos(0) },
  findBlocks: ({ matching }) => (logs && matching.includes(1) ? [{}] : []),
  nearestEntity: f => [animal, hostile].filter(Boolean).find(f) || null,
});

test("solo ofrece acciones posibles", () => {
  assert.deepEqual(available(fakeBot()), ["explorar"]);
  const all = available(fakeBot({ logs: true, weapon: true, animal: { name: "cow", position: pos(10) }, hostile: { name: "zombie", position: pos(10) } }));
  assert.deepEqual(all, ["madera", "explorar", "cazar", "pelear"]);
  assert.deepEqual(available(fakeBot({ hostile: { name: "zombie", position: pos(50) } })), ["explorar"]); // lejos no cuenta
  assert.deepEqual(available(fakeBot({ hostile: { name: "zombie", position: pos(5) }, health: 8 })), ["explorar"]); // con poca vida no sale a pelear (sin comida tampoco descansa)
});

test("la acción sola no repite las últimas 2 si hay otra", () => {
  const bot = fakeBot({ logs: true, animal: { name: "pig", position: pos(5) } });
  for (let i = 0; i < 20; i++) assert.equal(nextAuto(bot, ["madera", "explorar"]), "cazar");
  assert.equal(nextAuto(fakeBot(), ["explorar"]), "explorar"); // única opción
});

test("plan: hace el paso más avanzado que ya se pueda (no vuelve a talar si puede seguir)", () => {
  const bot = fakeBot({ logs: true, animal: { name: "pig", position: pos(5) } });
  const plan = { items: [{ text: "equiparme", cat: "principal", actions: ["madera", "cazar"], fails: 0 }] };
  assert.equal(nextAuto(bot, [], { plan }), "cazar");
  assert.equal(nextAuto(fakeBot({ logs: true }), [], { plan }), "madera"); // si el último no se puede, el anterior
});

test("prueba y error: elige más lo que le sale bien", () => {
  assert.equal(successRate(), 0.5);
  assert.equal(successRate({ ok: 8, fail: 0 }), 0.9);
  const bot = fakeBot({ logs: true });
  const memory = { actions: { madera: { ok: 9, fail: 0 }, explorar: { ok: 0, fail: 9 } } };
  let wood = 0;
  for (let i = 0; i < 100; i++) wood += nextAuto(bot, [], memory, () => i / 100) === "madera";
  assert.ok(wood > 80, `madera salió ${wood}/100`);
});

test("consejos del chat sobre el juego", () => {
  assert.equal(isGameTip("no pelees de noche"), true);
  assert.equal(isGameTip("cuidado con el creeper"), true);
  assert.equal(isGameTip("tenés que hacerte una casa"), true);
  assert.equal(isGameTip("hola nyra como estas"), false);
  assert.equal(isGameTip("la noche está linda"), false); // sin consejo
});

test("los consejos se guardan sin repetir y persisten", () => {
  const file = join(mkdtempSync(join(tmpdir(), "mc-")), "mem.json");
  const g = new MinecraftGame({ memoryFile: file, log: { warn() {}, log() {} } });
  assert.equal(g.addTip("ana", "no pelees de noche"), true);
  assert.equal(g.addTip("beto", "No pelees de noche"), false);
  assert.equal(g.addTip("beto", "hola"), false);
  assert.equal(JSON.parse(readFileSync(file, "utf8")).tips.length, 1);
  assert.equal(new MinecraftGame({ memoryFile: file }).memory.tips[0].user, "ana");
});

test("elige qué herramienta fabricar", () => {
  assert.equal(nextTool([]), "wooden_pickaxe");
  assert.equal(nextTool(["wooden_pickaxe"]), "wooden_sword");
  assert.equal(nextTool(["wooden_pickaxe", "wooden_sword"], 3), "stone_pickaxe");
  assert.equal(nextTool(["stone_pickaxe", "wooden_sword"], 2), "stone_sword");
  assert.equal(nextTool(["stone_pickaxe", "stone_sword"]), "wooden_axe");
  assert.equal(nextTool(["stone_pickaxe", "stone_sword", "wooden_axe"]), null);
});

test("prioriza el equipo de piedra disponible aunque el plan principal siga minando o explorando", () => {
  const items = [
    ["oak_log", 1], ["wheat_seeds", 1], ["rotten_flesh", 2], ["cobblestone", 38],
    ["chicken", 2], ["egg", 1], ["dirt", 25], ["birch_log", 1], ["oak_planks", 9],
    ["stick", 1], ["wooden_pickaxe", 1], ["wooden_sword", 1],
  ].map(([name, count]) => ({ name, count }));
  const bot = {
    ...fakeBot(), food: 15,
    inventory: { items: () => items, slots: [] },
    registry: { blocksByName: { crafting_table: { id: 3 } } },
    findBlock: () => ({ name: "crafting_table" }),
  };
  const tools = { text: "Fabricar pico y espada de piedra", cat: "necesario", actions: ["herramientas"], fails: 0 };
  assert.equal(nextTool(items.map(i => i.name), 38), "stone_pickaxe");
  assert.ok(available(bot).includes("herramientas"));
  for (const action of ["minar", "explorar"]) {
    const memory = { actions: {}, goals: [{ action: "dragon" }], plan: { items: [
      tools,
      { text: "Juntar recursos", cat: "principal", actions: [action], fails: 0 },
    ] } };
    assert.equal(nextAuto(bot, [action, action, action], memory), "herramientas", action);
    assert.equal(nextAuto(bot, [action, "herramientas", "herramientas"], memory), action === "minar" ? "explorar" : action); // 38 piedras y ningún mineral visible: buscar otro lugar
  }
  // Completa la espada antes de retomar el principal; equipada, respeta el plan.
  const memory = { actions: {}, plan: { items: [tools,
    { text: "Explorar", cat: "principal", actions: ["explorar"], fails: 0 },
  ] } };
  items.push({ name: "stone_pickaxe", count: 1 });
  assert.equal(nextAuto(bot, ["herramientas"], memory), "herramientas");
  items.push({ name: "stone_sword", count: 1 });
  assert.equal(nextAuto(bot, ["herramientas", "herramientas"], memory), "explorar");
});

test("objetivo que persiste: vuelve a él, salvo hambre o justo después de fallar", () => {
  const bot = { ...fakeBot({ logs: true, animal: { name: "cow", position: pos(5) } }), food: 20, nyraMemory: {} }; // sin casa: "casa" disponible
  const memory = { actions: {}, goals: [{ action: "casa", fails: 0 }] };
  for (let i = 0; i < 10; i++) assert.equal(nextAuto(bot, ["casa", "casa"], memory), "casa"); // no lo frena el "no repetir"
  assert.equal(nextAuto({ ...bot, food: 10 }, [], memory), "cazar"); // con hambre, primero comida
  memory.goals[0].rest = true;
  assert.notEqual(nextAuto(bot, [], memory, () => 0), "casa");
});

test("objetivo final: el dragón; avanza por pasos, se frustra sin abandonarlo y saca lo cumplido del plan", () => {
  const events = [], g = new MinecraftGame({ log: { log() {}, warn() {} } });
  g._event = t => events.push(t);
  const items = [];
  g.bot = { inventory: { items: () => items, slots: [] }, registry: { itemsByName: { iron_ingot: {} } }, nyraMemory: g.memory };
  assert.equal(g.memory.goals[0].action, "dragon");
  g.setGoal("casa"); // la casa es un paso del dragón: no se suma aparte
  assert.equal(g.memory.goals.length, 1);
  g._trackGoal("madera", { ok: true });
  assert.equal(g.memory.goals[0].step, "piedra");
  for (let i = 0; i < GOAL_GIVE_UP; i++) g._trackGoal("herramientas", { ok: false });
  assert.equal(g.memory.goals.length, 1); // nunca lo abandona
  assert.match(events.at(-1), /frustraste/);
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 });
  g._trackGoal("herramientas", { ok: true });
  assert.equal(g.memory.goals[0].step, "casa");
  assert.ok(events.some(e => /Cumpliste un paso/.test(e)));
  // su plan: lo cumplido sale
  g.memory.plan = { items: [{ text: "juntar hierro", cat: "principal", actions: ["profundo"], until: { item: "iron_ingot", count: 3 }, fails: 0 }] };
  items.push({ name: "iron_ingot", count: 3 });
  g._trackGoal("profundo", { ok: true });
  assert.equal(g.memory.plan.items.length, 0);
  assert.ok(events.some(e => /Cumpliste en Minecraft: juntar hierro/.test(e)));
});

test("plan de la IA: solo acciones e ítems válidos, siempre un principal", () => {
  const reg = { itemsByName: { iron_ingot: {}, diamond: {} } };
  const p = parsePlan('bla {"plan":[{"texto":"hierro","categoria":"necesario","acciones":["profundo","volar"],"hasta":{"item":"minecraft:iron_ingot","cantidad":3}},{"texto":"nada","acciones":["volar"]},{"texto":"casa","categoria":"secundario","acciones":["casa"],"hasta":{"casa":true}}],"por_que":"porque sí"} bla', reg);
  assert.equal(p.items.length, 2);
  assert.deepEqual(p.items[0].actions, ["profundo"]);
  assert.deepEqual(p.items[0].until, { item: "iron_ingot", count: 3 });
  assert.equal(p.items[0].cat, "principal"); // ninguno era principal: el primero pasa a serlo
  assert.deepEqual(p.items[1].until, { house: true });
  assert.equal(parsePlan("no sé", reg), null);
});
test("hierro: herramientas y armadura según los lingotes", () => {
  const stone = ["stone_pickaxe", "stone_sword", "wooden_axe"];
  assert.equal(nextTool(stone, 0, 2), "iron_sword");
  assert.equal(nextTool(stone, 0, 3), "iron_pickaxe");
  assert.equal(nextTool([...stone, "iron_pickaxe", "iron_sword"], 0, 9), "shield"); // con pico y espada de hierro, el escudo
  assert.equal(nextTool([...stone, "iron_pickaxe", "iron_sword", "shield"], 0, 9), null);
  assert.equal(nextTool([...stone, "iron_pickaxe"], 0, 1), "shield"); // sin hierro para espada, el escudo igual
  const inv = (names, worn = {}) => ({ inventory: { items: () => names.map(name => ({ name })), slots: worn } });
  assert.equal(nextArmor(inv([]), 8).item, "iron_chestplate");
  assert.equal(nextArmor(inv([]), 5).item, "iron_helmet"); // no le alcanza para pechera ni grebas
  assert.equal(nextArmor(inv([], { 6: { name: "iron_chestplate" } }), 7).item, "iron_leggings"); // la que tiene puesta no la repite
  assert.equal(nextArmor(inv([]), 3), null);
  assert.equal(SMELT.raw_iron, "iron_ingot");
  assert.equal(SMELT.beef, "cooked_beef");
});

test("mañas: de novata usa lo mejor y quema madera; aprendidas, ahorra", () => {
  const items = names => names.map(([name, count = 1]) => ({ name, count }));
  const reg = { itemsByName: { wooden_pickaxe: { id: 1 }, stone_pickaxe: { id: 2 }, iron_pickaxe: { id: 3 } } };
  const bot = inv => ({ inventory: { items: () => items(inv) }, registry: reg });
  const picks = bot([["wooden_pickaxe"], ["stone_pickaxe"], ["iron_pickaxe"]]);
  assert.equal(pickFor(picks, { name: "stone" }, false).name, "iron_pickaxe"); // novata: el mejor
  assert.equal(pickFor(picks, { name: "stone", harvestTools: { 1: true, 2: true, 3: true } }, true).name, "wooden_pickaxe");
  assert.equal(pickFor(picks, { name: "iron_ore", harvestTools: { 2: true, 3: true } }, true).name, "stone_pickaxe");
  assert.equal(pickFor(bot([["wooden_pickaxe"]]), { name: "iron_ore", harvestTools: { 2: true, 3: true } }, true), undefined);
  const wood = bot([["oak_planks", 10], ["coal", 2]]);
  assert.equal(fuelOf(wood, false).name, "oak_planks"); // novata: lo primero que encuentra
  assert.equal(fuelOf(wood, true).name, "coal");
  assert.equal(fuelOf(bot([["oak_planks", 6]]), true), undefined); // guarda la madera
  assert.equal(fuelOf(bot([["oak_planks", 40]]), true).name, "oak_planks"); // le sobra: la usa
  assert.equal(lessonFromTip("no gastes el pico de hierro en piedra"), "ahorrar_pico");
  assert.equal(lessonFromTip("usá carbón en el horno"), "combustible");
  assert.equal(lessonFromTip("andá a talar"), null);
});

test("aprende una maña una sola vez y la cuenta", () => {
  const events = [], g = new MinecraftGame({ log: { log() {}, warn() {} } });
  g._event = t => events.push(t);
  assert.equal(g.learn("combustible", "porque sí"), true);
  assert.equal(g.learn("combustible", "otra vez"), false);
  assert.equal(events.length, 1);
  assert.match(events[0], /carbón/);
});

test("plano de la casa", () => {
  const { walls, roof } = housePlan();
  assert.equal(walls.length, 46); // 16 de perímetro x 3 de alto, menos los 2 de la puerta
  assert.equal(roof.length, 25);
  assert.ok(!walls.some(([x, y, z]) => x === 0 && z === 2 && y < 2), "deja el hueco de la puerta");
  const ring = ([x, , z]) => Math.min(x, z, 4 - x, 4 - z);
  assert.ok(roof.every((c, i) => i === 0 || ring(roof[i - 1]) <= ring(c)), "techo de afuera hacia adentro");
  const inside = FURNITURE.filter(f => f.item !== "door").map(f => f.at.join());
  assert.equal(new Set(inside).size, inside.length);
  assert.ok(!inside.includes("3,0,1") && !inside.includes("1,0,1"), "la cabecera de la cama y donde se para quedan libres");
});

test("elige material según lo que tiene", () => {
  assert.equal(chooseMaterial({ planks: 40, cobblestone: 64, dirt: 64 }), "planks");
  assert.equal(chooseMaterial({ planks: 10, cobblestone: 35, dirt: 64 }), "cobblestone");
  assert.equal(chooseMaterial({ planks: 10, cobblestone: 5, dirt: 20 }), "dirt");
  assert.equal(chooseMaterial({ planks: 12, cobblestone: 5, dirt: 3 }), "planks");
});

test("detecta cuando arranca la noche", () => {
  assert.equal(isNight(14000), true);
  assert.equal(isNight(6000), false);
  assert.equal(nightStarted(12900, 13010), true);
  assert.equal(nightStarted(13010, 13100), false);
  assert.equal(nightStarted(23500, 100), false);
});

test("después de morir, con la maña aprendida se equipa antes de retomar el objetivo", () => {
  const bot = { ...fakeBot({ logs: true }), food: 20, inventory: { items: () => [] } };
  const goal = { action: "casa", prep: true };
  // novata: no sabe la maña, va derecho (casa no está disponible en fakeBot → cae en lo de siempre, nunca fuerza prep)
  const novata = { actions: {}, goals: [goal], lessons: {} };
  assert.equal(nextAuto(bot, ["madera"], novata, () => 0), "explorar");
  const sabe = { actions: {}, goals: [goal], lessons: { equiparse: {} } };
  assert.equal(nextAuto(bot, [], sabe), "madera"); // sin herramientas a mano: primero madera para hacerlas
});

class BedPosition {
  constructor(x = 0, y = 64, z = 0) { Object.assign(this, { x, y, z }); }
  distanceTo(p) { return Math.hypot(this.x - p.x, this.y - p.y, this.z - p.z); }
}

// Armor counts only when worn, not just carried in the inventory.
const nightBot = ({ names = ["iron_sword", "stone_pickaxe", "bread"], worn = { 6: { name: "iron_chestplate" }, 7: { name: "iron_leggings" } }, health = 20, time = 14000 } = {}) => ({
  ...fakeBot({ health }), food: 20, time: { timeOfDay: time },
  entity: { position: new BedPosition() },
  inventory: { items: () => names.map(name => ({ name, count: 1 })), slots: worn },
  registry: { blocksByName: {}, foodsByName: { bread: {}, rotten_flesh: {}, chicken: {} } },
  findBlock: () => null,
});

test("night without gear prioritizes refugio over the exploration plan", () => {
  const bot = nightBot({ names: [], worn: {} });
  const memory = { actions: {}, plan: { items: [{ text: "Explore", cat: "principal", actions: ["explorar"], fails: 0 }] } };
  assert.ok(available(bot).includes("refugio"));
  assert.equal(nextAuto(bot, [], memory, () => 0), "refugio");
});

test("night-ready equipment allows normal play without refugio", () => {
  for (const names of [
    ["iron_sword", "bread"], ["diamond_sword", "bread"], ["netherite_sword", "bread"],
    ["stone_sword", "shield", "bread"],
  ]) {
    const bot = nightBot({ names, health: 14 });
    assert.ok(!available(bot).includes("refugio"), names.join(", "));
    for (const rand of [0, 0.5, 0.99]) assert.notEqual(nextAuto(bot, [], { actions: {} }, () => rand), "refugio");
  }
  const bot = nightBot({ worn: { 5: { name: "diamond_helmet" }, 8: { name: "netherite_boots" } } });
  assert.ok(!available(bot).includes("refugio"));
});

test("night-ready bot prioritizes a reachable bed at night, then resumes by day", () => {
  for (const distance of [3, 48, 96, 150]) {
    const bot = nightBot();
    bot.nyraMemory.bed = [distance, 64, 0];
    const memory = { plan: { items: [{ actions: ["explorar"], fails: 0 }] } };
    assert.equal(nightStarted(12900, bot.time.timeOfDay), true);
    assert.ok(available(bot).includes("refugio"));
    assert.equal(nextAuto(bot, ["refugio", "refugio"], memory), "refugio");
    bot.time.timeOfDay = 0;
    assert.ok(!available(bot).includes("refugio"));
    assert.equal(nextAuto(bot, [], memory), "explorar");
  }
  const bot = nightBot();
  bot.nyraMemory.bed = [151, 64, 0];
  assert.ok(!available(bot).includes("refugio"));
  assert.notEqual(nextAuto(bot, []), "refugio");
});

test("refugio remains available without a suitable weapon, worn armor, health or safe food", () => {
  for (const options of [
    { names: ["stone_sword", "bread"] }, { names: ["golden_sword", "shield", "bread"] },
    { worn: { 6: { name: "iron_chestplate" } } },
    { worn: { 6: { name: "golden_chestplate" }, 7: { name: "chainmail_leggings" } } },
    { names: ["iron_sword", "bread", "iron_chestplate", "iron_leggings"], worn: {} },
    { health: 13 }, { names: ["iron_sword"] },
    { names: ["iron_sword", "rotten_flesh", "chicken"] },
  ]) assert.ok(available(nightBot(options)).includes("refugio"), JSON.stringify(options));
});

test("good gear with low HP still selects refugio at night and descansar by day", () => {
  const bot = nightBot({ health: 8 });
  assert.ok(available(bot).includes("refugio"));
  assert.equal(nextAuto(bot, []), "refugio");
  bot.time.timeOfDay = 6000;
  assert.ok(!available(bot).includes("refugio"));
  assert.equal(nextAuto(bot, []), "descansar");
});

test("night blocks profundo even when requested by the plan or goal", () => {
  const bot = nightBot({ names: ["iron_sword", "stone_pickaxe", "bread", "coal", "coal", "stick", "stick"] }); // con materiales para antorchas: profundo no baja desde superficie de noche
  assert.ok(!available(bot).includes("profundo"));
  const plan = { items: [{ text: "Buscar hierro", cat: "principal", actions: ["profundo"], fails: 0 }] };
  assert.notEqual(nextAuto(bot, [], { actions: {}, plan }), "profundo");
  assert.notEqual(nextAuto(bot, [], { actions: {}, goals: [{ action: "profundo" }] }), "profundo");
  bot.time.timeOfDay = 6000;
  assert.ok(available(bot).includes("profundo"));
  assert.equal(nextAuto(bot, [], { actions: {}, plan }), "profundo");
});

test("refugio tries sleeping at home or in a bed before digging", async () => {
  const g = new MinecraftGame({ log: { log() {}, warn() {} } });
  g._connected = true;
  g.bot = { ...nightBot({ names: [], worn: {} }), waitForChunksToLoad: async () => {} };
  const slept = { ok: true, text: "Slept in bed." };
  g.memory.house = { done: true };
  g._dormirEnCasa = async () => slept;
  assert.equal(await g._refugio(), slept);
  g._dormirEnCasa = async () => null;
  g.memory.bed = [0, 64, 0];
  g._dormirEnCama = async () => slept;
  assert.equal(await g._refugio(), slept);
});

test("night-ready refugio sleeps in the remembered bed and wakes without using the house", async () => {
  const g = new MinecraftGame({ log: { log() {}, warn() {} } });
  g._connected = true;
  g.memory.house = { done: true };
  g.memory.bed = [96, 64, 0];
  const bed = { name: "red_bed", position: new BedPosition(...g.memory.bed) };
  g.bot = { ...nightBot(), nyraMemory: g.memory, waitForChunksToLoad: async () => {},
    blockAt: p => { assert.deepEqual(p, bed.position); return bed; },
    sleep: async b => { assert.equal(b, bed); g.bot.isSleeping = true; g.bot.time.timeOfDay = 2000; },
    wake: async () => { g.bot.isSleeping = false; },
  };
  g._goto = async p => { g.bot.entity.position = p; return true; };
  g._dormirEnCasa = async () => assert.fail("Equipped bot should only try its bed");
  g.current = { name: "refugio" };
  assert.equal((await g._refugio()).ok, true);
  assert.equal(g.bot.time.timeOfDay, 2000);
  assert.equal(g.bot.isSleeping, false);
  assert.ok(!available(g.bot).includes("refugio"));
});

test("night-ready refugio returns without shelter when the bed is absent, far or fails", async () => {
  for (const reason of ["absent", "far", "path", "missing", "monsters"]) {
    const g = new MinecraftGame({ log: { log() {}, warn() {} } });
    g._connected = true;
    g.memory.house = { done: true };
    if (reason !== "absent") g.memory.bed = [reason === "far" ? 151 : 48, 64, 0];
    g.bot = { ...nightBot(), nyraMemory: g.memory, waitForChunksToLoad: async () => {},
      blockAt: () => reason === "missing" ? { name: "air" } : { name: "red_bed" },
      sleep: async () => { throw new Error("Monsters nearby"); },
    };
    g._journal = () => {};
    g._goto = async p => { if (reason === "path") return false; g.bot.entity.position = p; return true; };
    g._dormirEnCasa = async () => assert.fail("Equipped bot should not shelter in the house");
    g._cama = async () => assert.fail("Equipped bot should not craft a bed here");
    g._caja = async () => assert.fail("Equipped bot should not build shelter");
    const started = Date.now();
    assert.equal(await g._refugio(), null, reason);
    if (["path", "missing", "monsters"].includes(reason)) {
      assert.ok(g.bot.nyraBedFailAt >= started, reason);
      assert.ok(!available(g.bot).includes("refugio"), reason);
      assert.notEqual(nextAuto(g.bot, ["refugio"]), "refugio", reason);
    }
  }
});


test("a failed bed attempt blocks retries for eight minutes without blocking emergency shelter", () => {
  const bot = nightBot();
  bot.nyraMemory.bed = [48, 64, 0];
  bot.nyraBedFailAt = Date.now() - 7.5 * 60000;
  assert.ok(!available(bot).includes("refugio"));
  assert.notEqual(nextAuto(bot, ["refugio"]), "refugio");
  bot.health = 8;
  assert.ok(available(bot).includes("refugio"));
  assert.equal(nextAuto(bot, []), "refugio");
  bot.health = 20;
  bot.nyraBedFailAt = Date.now() - 8 * 60000 - 1000;
  assert.ok(available(bot).includes("refugio"));
  assert.equal(nextAuto(bot, ["refugio"]), "refugio");
});

test("Minecraft retry backoff doubles from 30 seconds and caps at five minutes", () => {
  let delay = 0;
  const schedule = Array.from({ length: 7 }, () => delay = nextReconnectDelay(delay));
  assert.deepEqual(schedule, [30000, 60000, 120000, 240000, 300000, 300000, 300000]);
  assert.equal(nextReconnectDelay(0), 30000);
});

test("Minecraft emits no events, context or planning prompts before spawn or after disconnect", async () => {
  const events = [], plans = [];
  const g = new MinecraftGame({ onEvent: text => events.push(text), onPlan: prompt => plans.push(prompt) });
  g._event("Not an in-game event", true);
  g.bot = fakeBot(); // an entity alone does not mean the first spawn has happened
  assert.equal(g.ready(), false);
  g._event("Still connecting", true);
  assert.equal(g.context(), "");
  await g._replan("Still connecting", true);
  g._connected = true;
  assert.equal(g.ready(), true);
  g._event("A real in-game event", true);
  g._connected = false;
  g._event("Late event after disconnect", true);
  assert.equal(g.context(), "");
  await g._replan("Disconnected", true);
  assert.deepEqual(events, ["A real in-game event"]);
  assert.deepEqual(plans, []);
});

test("Minecraft retries an offline server silently, resets on spawn and warns once on disconnect", async t => {
  const [{ default: mineflayer }, { default: pf }] = await Promise.all([
    import("mineflayer"), import("mineflayer-pathfinder"), import("mineflayer-collectblock"), import("mineflayer-pvp"),
  ]);
  const warnings = [], logs = [], events = [], bots = [], timers = [];
  t.mock.method(mineflayer, "createBot", options => {
    assert.equal(options.logErrors, false, "Mineflayer must not install its raw-error console logger");
    const bot = Object.assign(new EventEmitter(), {
      loadPlugin() {}, quit() { this.emit("end"); }, dig() {}, swingArm() {},
      registry: { blocksArray: [] }, time: { timeOfDay: 6000 },
      inventory: new EventEmitter(), entity: {},
      pathfinder: { setMovements() {} },
    });
    bots.push(bot);
    return bot;
  });
  t.mock.method(pf, "Movements", function () {
    this.exclusionAreasBreak = [];
    this.exclusionAreasPlace = [];
    this.blocksCantBreak = new Set();
  });
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    const timer = { fn, ms, unref() {} };
    timers.push(timer);
    return timer;
  });
  const g = new MinecraftGame({ viewerPort: 0, onEvent: text => events.push(text),
    log: { warn: (...args) => warnings.push(args), log: (...args) => logs.push(args) } });
  t.mock.method(g, "_scheduleAuto", () => {});
  t.after(() => g.stop());
  for (const [i, code] of ["ECONNREFUSED", "ETIMEDOUT", "ENOTFOUND", "ECONNREFUSED", "ETIMEDOUT", "ENOTFOUND"].entries()) {
    if (!i) await g.start();
    else await timers.at(-1).fn();
    const bot = bots.at(-1);
    bot.emit("error", Object.assign(new Error(`connect ${code}\nstack-like second line`), { code }));
    bot.emit("end");
    assert.equal(timers.at(-1).ms, [30000, 60000, 120000, 240000, 300000, 300000][i]);
  }
  assert.deepEqual(warnings, [["\u26a0\ufe0f Minecraft: el server no est\u00e1 prendido; reintento en segundo plano"]]);
  assert.deepEqual(events, []);
  await timers.at(-1).fn();
  bots.at(-1).emit("spawn");
  assert.equal(g.ready(), true);
  assert.deepEqual(logs, [["\ud83d\udfe2 Minecraft: conectada"]]);
  assert.equal(events.length, 1);
  bots.at(-1).emit("error", new Error("socket closed\nno stack please"));
  bots.at(-1).emit("end");
  assert.equal(g.ready(), false);
  assert.equal(warnings.length, 2, "one warning for the established connection dropping");
  assert.match(warnings[1][0], /socket closed.*reintento en 30 s/);
  assert.ok(warnings.every(args => args.every(arg => typeof arg === "string" && !arg.includes("\n"))));
  assert.equal(timers.at(-1).ms, 30000);
  await timers.at(-1).fn();
  bots.at(-1).emit("error", Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" }));
  bots.at(-1).emit("end");
  assert.equal(timers.at(-1).ms, 30000, "first failed reconnect uses a reset backoff");
  assert.equal(warnings.length, 2);
});

test("Minecraft stop closes the viewer, clears timers and waits for the bot to end", async () => {
  const hud = [];
  const g = new MinecraftGame({ onHud: state => hud.push(state), log: { log() {}, warn() {} } });
  const bot = new EventEmitter();
  let viewerOpen = true, quit = false;
  bot.viewer = { close() { viewerOpen = false; } };
  bot.quit = () => { quit = true; };
  g.bot = bot;
  g._connected = true;
  g._retryTimer = setTimeout(() => assert.fail("retry after stop"), 10000);
  g._autoTimer = setTimeout(() => assert.fail("action after stop"), 10000);
  g._hudT = setTimeout(() => assert.fail("HUD after stop"), 10000);
  g._hudBeat = setInterval(() => assert.fail("HUD heartbeat after stop"), 10000);
  g._waterBeat = setInterval(() => assert.fail("water heartbeat after stop"), 10000);
  const timers = [g._retryTimer, g._autoTimer, g._hudT, g._hudBeat, g._waterBeat];
  let stopped = false;
  const stopping = Promise.resolve(g.stop()).then(() => { stopped = true; });
  try {
    assert.equal(viewerOpen, false);
    assert.equal(quit, true);
    assert.equal(g.ready(), false);
    g.onHud({ swing: true });
    assert.deepEqual(hud, [], "late actions cannot overwrite the replacement HUD");
    assert.ok(timers.every(timer => timer._destroyed));
    await Promise.resolve();
    assert.equal(stopped, false, "replacement must wait until the old bot disconnects");
    bot.emit("end");
    await stopping;
    assert.equal(g.bot, null);
    await g.stop();
  } finally {
    timers.forEach(clearTimeout);
    bot.emit("end");
    await stopping;
  }
});

test("Minecraft stop still disconnects the bot when viewer shutdown fails", async () => {
  const g = new MinecraftGame({});
  const bot = new EventEmitter();
  bot.viewer = { close() { throw new Error("viewer shutdown failed"); } };
  bot.quit = () => bot.emit("end");
  g.bot = bot;
  await assert.rejects(g.stop(), /viewer shutdown failed/);
  assert.equal(g.bot, null);
});

// Mining tests use an in-memory world: no Minecraft connection or live files.
class Vec3 {
  constructor(x, y, z) { Object.assign(this, { x, y, z }); }
  offset(x, y, z) { return new Vec3(this.x + x, this.y + y, this.z + z); }
  floored() { return new Vec3(Math.floor(this.x), Math.floor(this.y), Math.floor(this.z)); }
  clone() { return new Vec3(this.x, this.y, this.z); }
  equals(p) { return this.x === p.x && this.y === p.y && this.z === p.z; }
  distanceTo(p) { return Math.hypot(this.x - p.x, this.y - p.y, this.z - p.z); }
  toString() { return [this.x, this.y, this.z].join(","); }
}
const mp = (x, y = 16, z = 0) => new Vec3(x, y, z);
// A cave fixture needs actual overhead geometry, not just missing skylight.
function caveBlocks(bot, skyLight = () => 0) {
  return p => {
    const roof = p.y >= Math.floor(bot.entity.position.y) + 2;
    return { name: roof ? "stone" : "air", boundingBox: roof ? "block" : "empty", skyLight: skyLight(p) };
  };
}

test("zero skylight requires a solid ceiling within twenty blocks or a depth below fifty", () => {
  const b = { entity: { position: mp(31, 66, 258) }, blockAt: p => ({ name: "air", boundingBox: "empty", skyLight: 0 }) };
  assert.equal(mining.underground(b), false, "open surface with missing light data");
  for (const height of [68, 87]) {
    b.blockAt = p => ({ name: p.y === height ? "stone" : "air", boundingBox: p.y === height ? "block" : "empty", skyLight: 0 });
    assert.equal(mining.underground(b), true, `ceiling at ${height}`);
  }
  b.blockAt = p => ({ boundingBox: p.y === 88 ? "block" : "empty", skyLight: 0 });
  assert.equal(mining.underground(b), false, "a distant roof is outside the scan");
  b.entity.position = mp(0, 49);
  b.blockAt = () => ({ name: "air", boundingBox: "empty", skyLight: 0 });
  assert.equal(mining.underground(b), true, "deep cavern with a high roof");
  b.entity.position = mp(0, 50);
  assert.equal(mining.underground(b), false);
  b.entity.position = mp(0, 49);
  b.blockAt = () => ({ skyLight: 15 });
  assert.equal(mining.underground(b), false, "a sunlit valley still counts as surface");
  b.blockAt = () => null;
  assert.equal(mining.underground(b), false, "unloaded blocks are not a ceiling");
});

test("surface hunting survives zero skylight appearing between selection and the first chase tick", async t => {
  const { g, events } = followupGame(); g.current.name = "cazar";
  g.bot.entity.position = mp(-4, 72, 305);
  const pig = { name: "pig", isValid: true, height: 1, position: mp(3, 72, 305) };
  let ownLight = 15, now = 10000, hits = 0;
  g.bot.blockAt = p => ({ name: "air", boundingBox: "empty", skyLight: p.x < 0 ? ownLight : 15 });
  g._equipArmor = async () => { ownLight = 0; };
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; g.bot.entity.position = mp(1, 72, 305); queueMicrotask(fn); return {}; });
  g.bot.attack = () => { hits++; pig.isValid = false; };
  await g._fight(pig);
  assert.equal(hits, 1);
  assert.equal(events.some(e => /0 golpes en 0s/.test(e)), false);
});

test("hunting treats a timed out or partial path search as inconclusive, but respects noPath", () => {
  const { g } = followupGame();
  const pig = { name: "pig", position: mp(8, 64, 2), isValid: true };
  for (const [status, allowed] of [["success", true], ["partial", true], ["timeout", true], ["noPath", false]]) {
    let closed = false;
    g.bot.pathfinder.getPathFromTo = function* () { try { yield { result: { status } }; } finally { closed = true; } };
    assert.equal(g._huntPath(pig), allowed, status);
    assert.equal(closed, true);
  }
});

test("pathfinder rejects protected coordinates without banning the same material elsewhere", async () => {
  const { default: pf } = await import("mineflayer-pathfinder");
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const registry = require("minecraft-data")("1.21.4");
  const { g } = followupGame(); g.bot.registry = registry;
  g.bot.blockAt = p => ({ position: p, name: "air", boundingBox: "empty", type: registry.blocksByName.air.id, shapes: [] });
  const mv = new pf.Movements(g.bot);
  mining.protectHouseMovements(mv, g.bot, g.memory);
  g.memory.house = { x: 51, y: 68, z: 175 }; // house can be set after movements are installed
  const block = p => ({ position: p, type: registry.blocksByName.dirt.id, diggable: true });
  for (const p of [mp(52, 67, 176), mp(51, 68, 176), mp(55, 71, 179)]) {
    assert.equal(mv.safeToBreak(block(p)), false);
    // Hard protection still applies if a caller temporarily replaces cost exclusions.
    const exclusions = mv.exclusionAreasBreak; mv.exclusionAreasBreak = [];
    assert.equal(mv.safeToBreak(block(p)), false);
    mv.exclusionAreasBreak = exclusions;
  }
  assert.equal(mv.safeToBreak(block(mp(60, 67, 176))), true);
});

test("harvesting skips protected house blocks, including newly exposed vein neighbours", async () => {
  const { g, world } = miningGame();
  g.memory.house = { x: 2, y: 17, z: 0 };
  world.put(mp(1), "iron_ore", { 2: true }); world.put(mp(1, 17), "air");
  world.put(mp(2), "iron_ore", { 2: true }); world.put(mp(2, 17), "air");
  assert.equal(await g._harvest([mp(1), mp(2)], 12, b => pickFor(g.bot, b), ["minar"]), 1);
  assert.equal(world.blockAt(mp(2)).name, "iron_ore");
});

test("harvesting rechecks house protection after navigation", async () => {
  const { g, world } = miningGame(); world.put(mp(6), "stone");
  g.bot.pathfinder.goto = async () => { g.memory.house = { x: 6, y: 17, z: 0 }; };
  assert.equal(await g._harvest([mp(6)], 1, b => pickFor(g.bot, b), ["minar"]), 0);
  assert.equal(world.blockAt(mp(6)).name, "stone");
});

test("mining steps reject the entire house intersection before breaking any block", async t => {
  const { g, world } = miningGame();
  g.memory.house = { x: 1, y: 18, z: 0 };
  g._libs.pf.goals.GoalBlock = class {};
  g.bot.lookAt = async () => {};
  g.bot.setControlState = () => {};
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.equal(await g._step(1, 0, 0), false);
  assert.equal(world.blockAt(mp(1)).name, "stone", "the lower block outside protection must also remain intact");
  assert.equal(world.blockAt(mp(1, 17)).name, "stone", "protected floor");
});

test("minar and profundo must leave home before attempting any excavation", async () => {
  for (const name of ["minar", "profundo"]) {
    for (const exit of [false, true, "cancel"]) {
      const { g } = miningGame(undefined, name);
      g.memory.house = { x: 0, y: 16, z: 0 }; g.bot.entity.position = mp(2, 16, 2);
      let tried = 0;
      g._salirDeCasa = async () => { tried++; if (exit === "cancel") g.current = { name: "respirar" }; return exit !== false; };
      g.bot.dig = async () => assert.fail("must not excavate while still inside home");
      g._step = async () => assert.fail("must not start a staircase inside home");
      g._harvest = async () => assert.fail("must leave before gathering minerals");
      await g[`_${name}`]();
      assert.equal(tried, 1, `${name}: ${exit}`);
    }
  }
});

test("juntar yields to cancellation while leaving home", async () => {
  const { g } = followupGame(); g.current.name = "casa";
  g.memory.house = { x: 0, y: 64, z: 0 };
  g._salirDeCasa = async () => { g.current = { name: "respirar" }; g.bot.entity.position = mp(-2, 64, 2); return true; };
  let gathered = 0;
  g._tierra = async () => { gathered++; };
  await g._juntar("dirt", 16);
  assert.equal(gathered, 0, "must leave controls to air rescue");
});

test("live dig guard preserves house shell during travel and unburying but permits construction clearance", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const inventory = Object.assign(new EventEmitter(), { items: () => [], slots: [] });
  const dug = [], logs = [];
  const b = Object.assign(new EventEmitter(), {
    registry: require("minecraft-data")("1.21.4"), inventory, entity: { position: mp(52, 68, 177) }, time: { timeOfDay: 6000 },
    loadPlugin() {}, quit() { this.emit("end"); }, swingArm() {}, digTime: () => 100,
    blockAt: p => ({ position: p.floored(), name: "air", boundingBox: "empty" }),
    dig: async block => { dug.push(block.position.toString()); },
    pathfinder: { setMovements(mv) { this.movements = mv; }, bestHarvestTool: () => null },
  });
  t.mock.method(mineflayer, "createBot", () => b);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const g = new MinecraftGame({ viewerPort: 0, log: { log() {}, warn() {} } });
  g._save = () => {}; g._journal = text => logs.push(text); g._scheduleAuto = () => {};
  await g.start(); t.after(() => g.stop());
  g.memory.house = { x: 51, y: 68, z: 175 }; b.emit("spawn");
  const block = position => ({ position, name: "dirt", boundingBox: "block", diggable: true });
  for (const name of ["explorar", "retirar", "profundo", "minar", "casa"]) {
    g.current = { name };
    for (const p of [mp(52, 67, 176), mp(51, 69, 176), mp(54, 71, 178)]) await assert.rejects(b.dig(block(p)), /casa/);
  }
  assert.equal(dug.length, 0);
  g.current = { name: "explorar" };
  b.blockAt = p => block(p.floored()); b.entity.position = mp(51, 68, 176);
  b.emit("health"); await new Promise(resolve => queueMicrotask(resolve));
  assert.equal(dug.length, 0, "health listener must not remove a wall at eye height");
  assert.ok(logs.some(text => /explorar/.test(text)), "blocked excavation records its action");
  g.current = { name: "casa" };
  await b.dig(block(mp(52, 68, 178))); // interior leveling
  await b.dig(block(mp(51, 68, 177))); // door opening
  assert.equal(dug.length, 2);
  g.current = { name: "cama" }; g._digBed = true;
  await b.dig({ ...block(mp(53, 68, 176)), name: "red_bed" });
  assert.equal(dug.length, 3, "intentional bed relocation survives protection");
  g._digBed = false; g.current = { name: "casa" };
  b.pathfinder.bestHarvestTool = () => ({ type: 999 });
  b.equip = async () => { g.current = { name: "explorar" }; };
  await assert.rejects(b.dig(block(mp(52, 68, 178))), /casa/);
  assert.equal(dug.length, 3, "recheck protection after equipping yields to another action");
  g.current = { name: "explorar" }; b.pathfinder.bestHarvestTool = () => null;
  const door = { ...block(mp(51, 68, 177)), name: "oak_door" };
  await assert.rejects(b.dig(door), /puertas/);
  g._doorRepair = { bot: b, job: g.current, house: g.memory.house, cells: [door.position] };
  await b.dig(door);
  await assert.rejects(b.dig(block(mp(51, 68, 178))), /casa/);
  g._doorRepair = undefined;
  await assert.rejects(b.dig(door), /puertas/);
  const worn = { name: "stone_pickaxe", type: 2, maxDurability: 131, durabilityUsed: 120 }, spare = { ...worn, durabilityUsed: 0 };
  inventory.items = () => [worn, spare]; b.pathfinder.bestHarvestTool = () => worn;
  let equipped; b.equip = async item => { equipped = item; };
  await b.dig({ ...block(mp(50, 68, 177)), name: "stone", harvestTools: { 2: true } });
  assert.equal(equipped, spare, "the live wrapper must not re-equip the worn pick chosen by pathfinder");
  g.current = { name: "profundo" }; b.entity.position = mp(50.5, 68, 177.5);
  const floor = mp(50, 67, 177);
  b.blockAt = p => p.floored().equals(floor) ? block(floor) : { position: p.floored(), name: "cave_air", boundingBox: "empty" };
  await assert.rejects(b.dig(block(floor)), /caída profunda/);
  // Even if the floor was safe before equip, the live dig wrapper must check again afterwards.
  b.blockAt = p => block(p.floored()); b.heldItem = null;
  b.equip = async () => { b.blockAt = p => p.floored().equals(floor) ? block(floor) : { position: p.floored(), name: "cave_air", boundingBox: "empty" }; };
  await assert.rejects(b.dig({ ...block(floor), harvestTools: { 2: true } }), /caída profunda/);
});

test("profundo never uses its vertical fallback on a newly protected house floor", async () => {
  const { g } = miningGame(undefined, "profundo");
  g.bot.entity.position = mp(2, 68, 2);
  let steps = 0, dug = 0;
  g._step = async () => { steps++; g.memory.house = { x: 0, y: 68, z: 0 }; return false; };
  g._stockTorches = async () => 0; g._placeTorch = async () => false;
  g._goto = async () => false; g._retrace = async () => true;
  g.bot.dig = async () => { dug++; };
  await g._profundo();
  assert.ok(steps >= 4, "exercise the blocked stairs fallback");
  assert.equal(dug, 0);
});

test("dirt gathering rechecks house protection after walking to its target", async () => {
  const { g, put, at, events } = followupGame(); g.current.name = "casa";
  const target = mp(6, 63, 2); put(target, "dirt");
  g._libs.pf.goals.GoalLookAtBlock = class {};
  g.bot.findBlocks = () => [target];
  g.bot.pathfinder.goto = async () => { g.memory.house = { x: 6, y: 64, z: 0 }; };
  await g._tierra(1);
  assert.equal(at(target).name, "dirt");
  assert.equal(events.includes("dig:dirt"), false);
});

function inventoryGame() {
  const { g } = followupGame(), slots = Array(46).fill(null);
  g.bot.inventory = { slots, items: () => slots.slice(9, 45).filter(Boolean),
    emptySlotCount: () => slots.slice(9, 45).filter(i => !i).length };
  const add = (slot, name, count = 1, extra = {}) => { slots[slot] = { name, count, type: name, slot, stackSize: /_(sword|pickaxe|axe|shovel)$/.test(name) ? 1 : 64, ...extra }; };
  g.bot.moveSlotItem = async (a, b) => {
    assert.equal(g.bot.currentWindow, undefined);
    const i = slots[a], target = slots[b];
    if (target?.name === i.name && target.stackSize > 1 && target.metadata === i.metadata && JSON.stringify(target.nbt) === JSON.stringify(i.nbt)) {
      const n = Math.min(i.count, target.stackSize - target.count); target.count += n; i.count -= n;
      if (!i.count) slots[a] = null;
    } else { slots[a] = target; slots[b] = i; }
    if (slots[a]) slots[a].slot = a;
    if (slots[b]) slots[b].slot = b;
  };
  g.bot.tossStack = async i => { slots[i.slot] = null; };
  g.bot.toss = async (type, metadata, count) => {
    const i = g.bot.inventory.items().find(i => i.type === type && (i.metadata ?? null) === metadata);
    assert.ok(i && i.count >= count); i.count -= count;
  };
  return { g, slots, add };
}

test("inventory merges stacks and puts the survival kit in hotbar 1 through 7", async () => {
  const { g, slots, add } = inventoryGame();
  ["stone_sword", "iron_pickaxe", "stone_axe", "stone_shovel", "bread", "torch", "cobblestone"].forEach((n, i) => add(9 + i, n, i >= 4 ? 10 : 1));
  add(25, "cobblestone", 12); add(43, "oak_log", 2); add(44, "coal", 3);
  await g._organizeInventory();
  assert.deepEqual(slots.slice(36, 43).map(i => i?.name), ["stone_sword", "iron_pickaxe", "stone_axe", "stone_shovel", "bread", "torch", "cobblestone"]);
  assert.equal(slots[42].count, 22); assert.equal(slots[43], null); assert.equal(slots[44], null);
});

test("inventory never merges distinct NBT and yields to windows, combat and oxygen", async () => {
  const { g, add } = inventoryGame(); add(9, "bread", 2, { nbt: { custom: 1 } }); add(10, "bread", 2, { nbt: { custom: 2 } });
  await g._organizeInventory(); assert.equal(g.bot.inventory.items().filter(i => i.name === "bread").length, 2);
  g.bot.moveSlotItem = async () => assert.fail("unsafe inventory move");
  for (const name of ["pelear", "cazar", "escapar", "respirar"]) { g.current = { name }; await g._organizeInventory(); }
  g.current = { name: "guardar" }; g.bot.currentWindow = {}; await g._organizeInventory();
  delete g.bot.currentWindow; g.bot.oxygenLevel = 5; g.bot.entity.isInWater = true;
  g.bot.blockAt = p => ({ position: p.floored(), name: "water", boundingBox: "empty" });
  await g._organizeInventory();
});

test("inventory preserves modern item components when compacting stacks", async () => {
  const { g, add } = inventoryGame();
  add(9, "bread", 2, { components: [{ type: "custom_name", data: "A" }] });
  add(10, "bread", 2, { components: [{ type: "custom_name", data: "B" }] });
  await g._organizeInventory(); assert.equal(g.bot.inventory.items().filter(i => i.name === "bread").length, 2);
});

test("inventory pressure discards surplus junk and inferior tools while keeping a mining spare", async () => {
  const { g, add } = inventoryGame();
  for (let i = 9; i < 42; i++) add(i, `keep_${i}`);
  add(9, "iron_pickaxe"); add(10, "stone_pickaxe"); add(11, "gravel", 10);
  add(12, "pointed_dripstone", 2); add(13, "arrow", 2); add(14, "wheat_seeds", 40);
  add(15, "stone_axe"); add(16, "wooden_axe");
  await g._organizeInventory();
  const names = g.bot.inventory.items().map(i => i.name);
  for (const n of ["gravel", "pointed_dripstone", "arrow", "wooden_axe"]) assert.ok(!names.includes(n), n);
  assert.ok(names.includes("iron_pickaxe")); assert.ok(names.includes("stone_pickaxe"));
  assert.equal(g.bot.inventory.items().find(i => i.name === "wheat_seeds").count, 16);
});

test("inventory aborts further moves after an oxygen action preempts an awaited transfer", async () => {
  const { g, add } = inventoryGame(); add(9, "stone_sword"); add(10, "iron_pickaxe");
  let calls = 0; g.bot.moveSlotItem = async () => { calls++; g.current = { name: "respirar" }; };
  await g._organizeInventory(); assert.equal(calls, 1);
});

test("inventory pressure deposits inferior tools at a nearby chest before discarding", async () => {
  const { g, add } = inventoryGame();
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  for (let i = 9; i < 42; i++) add(i, `keep_${i}`);
  add(9, "iron_axe"); add(10, "wooden_axe");
  let stored = 0; g._guardar = async () => { stored++; g.bot.inventory.slots[10] = null; };
  await g._organizeInventory(); assert.equal(stored, 1);
});

test("boat mounting approaches within three blocks and retries without crafting another boat", async t => {
  const { g } = followupGame(); let now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  const boat = { name: "oak_boat", position: mp(12, 64, 2), isValid: true };
  let mounts = 0;
  g.bot.mount = e => { assert.ok(e.position.distanceTo(g.bot.entity.position) <= 3); if (++mounts === 2) g.bot.vehicle = e; };
  assert.equal(await g._mountBoat(boat), true); assert.equal(mounts, 2);
});

test("boat recovery approaches a stranded boat and picks up its drop after breaking", async t => {
  const { g } = followupGame(); const boat = { name: "oak_boat", position: mp(10, 64, 2), isValid: true };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  let attacks = 0, pickups = 0;
  g.bot.attack = e => { assert.ok(e.position.distanceTo(g.bot.entity.position) <= 3); attacks++; boat.isValid = false; };
  g._pickup = async () => { pickups++; };
  assert.equal(await g._recoverBoat(boat), true); assert.equal(attacks, 1); assert.equal(pickups, 1);
});

test("failed home chest routes impose cooldown instead of repeating every few seconds", async () => {
  const { g } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  g._goto = async () => false; g.current.name = "retirar";
  assert.equal((await g._retirar()).ok, false);
  assert.ok(g.memory.chest.retryAfter > Date.now());
  assert.equal(mining.ACTIONS.retirar.can(g.bot), false);
});

test("house placement never clicks a door as support or reports an unconfirmed block", async t => {
  const { g, items, put } = followupGame(); items.push({ name: "dirt", count: 4 });
  const q = mp(2, 64, 2); put(q.offset(1, 0, 0), "oak_door");
  let clicks = 0; g.bot.placeBlock = async () => { clicks++; };
  assert.equal(await g._placeAt(q, "dirt"), false); assert.equal(clicks, 0);
  put(q.offset(0, -1, 0), "stone"); g.bot.placeBlock = async () => {};
  let now = 10000; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  assert.equal(await g._placeAt(q, "dirt"), false);
});

test("house damage diagnostics identify the exact block and action while ignoring door toggles", () => {
  const { g, events } = followupGame(); g.memory.house = { x: 0, y: 64, z: 0 };
  g.current.name = "explorar";
  const old = { name: "dirt", position: mp(0, 63, 2), boundingBox: "block" };
  g._houseBlockUpdate(old, { ...old, name: "air", boundingBox: "empty" });
  assert.match(events[0], /dirt.*0,63,2.*air.*explorar/);
  g._houseBlockUpdate({ ...old, name: "oak_door" }, { ...old, name: "oak_door" });
  assert.equal(events.length, 1);
});

test("a wounded pig beyond six blocks gets twenty seconds of hunting patience after the hit", async t => {
  const { g } = followupGame(); g.current.name = "cazar"; g._equipArmor = async () => {};
  const mob = { name: "pig", isValid: true, height: 1, position: mp(3, 64, 2) };
  let now = 10000, hitAt = 0;
  t.mock.method(Date, "now", () => now);
  g.bot.attack = () => { hitAt = now; mob.position = mp(8, 69, 2); };
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  await g._fight(mob);
  assert.ok(now - hitAt >= 20000 && now - hitAt <= 20400, `gave up ${now - hitAt}ms after the hit`);
});

test("unhit prey within six blocks gets twenty seconds instead of the distant chase cutoff", async t => {
  let now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  for (const distance of [4.8, 6]) {
    const { g } = followupGame(); g.current.name = "cazar"; g._equipArmor = async () => {};
    const mob = { name: "pig", isValid: true, height: 1, position: mp(1 + distance, 64, 2) };
    g.bot.attack = () => assert.fail("prey is outside attack range");
    const started = now;
    await g._fight(mob);
    assert.ok(now - started >= 20000 && now - started <= 20400, `distance ${distance}: stopped after ${now - started}ms`);
  }
});

test("a wounded pig at 4.8 blocks can be caught after the old six second cutoff", async t => {
  const { g } = followupGame(); g.current.name = "cazar"; g._equipArmor = async () => {};
  const mob = { name: "pig", isValid: true, height: 1, position: mp(3, 64, 2) };
  let now = 10000, hits = 0;
  t.mock.method(Date, "now", () => now);
  g.bot.attack = () => { if (++hits === 1) mob.position = mp(5.8, 64, 2); else mob.isValid = false; };
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    now += ms; if (now >= 25000) mob.position = mp(3, 64, 2);
    queueMicrotask(fn); return {};
  });
  await g._fight(mob);
  assert.equal(hits, 2); assert.equal(mob.isValid, false);
});

test("close hunting patience still yields immediately to a new air rescue", async t => {
  const { g } = followupGame(); g.current.name = "cazar"; g._equipArmor = async () => {};
  const mob = { name: "pig", isValid: true, position: mp(5.8, 64, 2) };
  const rescue = { name: "respirar" }, goals = [];
  let now = 10000;
  t.mock.method(Date, "now", () => now);
  g.bot.pathfinder.setGoal = goal => goals.push(goal);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    now += ms; g.current = rescue; goals.length = 0; queueMicrotask(fn); return {};
  });
  await g._fight(mob);
  assert.equal(g.current, rescue); assert.deepEqual(goals, []);
});

test("low global oxygen and foreign breath events never interrupt a bot with its head above shallow water", async () => {
  for (const ownAir of [undefined, 0, 300]) {
    const { g, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
    b.on = emitter.on.bind(emitter); b.health = 10; b.entity.isInWater = true; b.oxygenLevel = 0;
    b.entity.metadata = ownAir === undefined ? {} : { 1: ownAir };
    put(mp(1, 64, 2), "water"); // feet wet, head in air, no dry support
    const oldJob = g.current;
    const controls = []; b.setControlState = (key, value) => controls.push([key, value]);
    let rescues = 0; g._run = async () => { rescues++; };
    g._installAirGuard(b);
    for (let i = 0; i < 400; i++) {
      emitter.emit("breath"); emitter.emit("physicsTick"); await Promise.resolve();
    }
    assert.equal(mining.ACTIONS.respirar.can(b), false);
    assert.equal(mining.airEscapeDecision(b).kind, ownAir === 300 ? "safe" : "breathe");
    assert.equal(rescues, 0); assert.equal(g.current, oldJob);
    assert.equal(oldJob.cancelled, undefined); assert.deepEqual(controls, []);
  }
});

test("foreign oxygen updates cannot hide a submerged bot's own low air or invent an emergency", async () => {
  for (const [ownAir, sharedOxygen, expected] of [[300, 0, 0], [15, 20, 1]]) {
    const { g, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
    b.on = emitter.on.bind(emitter); b.entity.isInWater = true;
    b.entity.metadata = { 1: ownAir }; b.oxygenLevel = sharedOxygen;
    put(mp(1, 65, 2), "water"); b.setControlState = () => {};
    let rescues = 0; g._run = async () => { rescues++; };
    g._installAirGuard(b); emitter.emit("breath"); await g._airTask;
    assert.equal(rescues, expected);
    assert.equal(mining.ACTIONS.respirar.can(b), expected === 1);
  }
});

test("head immersion activates air rescue immediately after ignoring a false zero at the surface", async () => {
  const { g, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
  b.on = emitter.on.bind(emitter); b.entity.isInWater = true; b.oxygenLevel = 0;
  b.setControlState = () => {};
  let rescues = 0; g._run = async () => { rescues++; };
  g._installAirGuard(b); emitter.emit("physicsTick"); await g._airTask;
  assert.equal(rescues, 0);
  put(mp(1, 65, 2), "water"); emitter.emit("physicsTick"); await g._airTask;
  assert.equal(rescues, 1);
});

test("rowTo reuses an unoccupied boat sixteen blocks away before crafting and keeps cooldown", async () => {
  const { g } = followupGame(), emitter = new EventEmitter();
  const boat = { name: "oak_boat", isValid: true, position: mp(17, 64, 2) };
  g.bot.entities = { 1: boat }; g.bot.nearestEntity = predicate => predicate(boat) ? boat : null;
  g.bot.on = emitter.on.bind(emitter); g.bot.off = emitter.off.bind(emitter);
  g._boat = async () => assert.fail("existing boat must be reused");
  let mounts = 0, recovered = 0;
  g._mountBoat = async e => { assert.equal(e, boat); mounts++; return false; };
  g._recoverBoat = async e => { assert.equal(e, boat); recovered++; boat.isValid = false; };
  assert.equal(await g._rowTo(mp(40, 64, 2)), false);
  assert.equal(mounts, 1); assert.equal(recovered, 1);
  assert.equal(await g._rowTo(mp(40, 64, 2)), false); assert.equal(mounts, 1);
});

test("swimming fallback reaches shore and yields controls immediately to air rescue", async t => {
  const { g } = followupGame(); const b = g.bot; b.entity.isInWater = true; b.oxygenLevel = 20;
  let now = 10000; t.mock.method(Date, "now", () => now);
  const controls = []; b.setControlState = (key, value) => controls.push([key, value]);
  b.clearControlStates = () => controls.push(["clear"]);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; b.entity.position = mp(6, 64, 2); b.entity.isInWater = false; queueMicrotask(fn); return {}; });
  assert.equal(await g._swimAcross(mp(30, 64, 2)), true);
  assert.ok(controls.some(([k, v]) => k === "forward" && v));
  controls.length = 0; b.entity.isInWater = true;
  b.lookAt = async () => { g.current = { name: "respirar" }; };
  assert.equal(await g._swimAcross(mp(30, 64, 2)), false); assert.deepEqual(controls, []);
});

test("boat cooldown releases water scaffolding but keeps house exclusions", () => {
  const { g, items, put } = followupGame(); items.push({ name: "oak_boat", count: 1 });
  put(mp(9, 63, 2), "water"); g.memory.house = { x: 0, y: 64, z: 0 };
  const mv = { exclusionAreasBreak: [], exclusionAreasPlace: [], blocksCantBreak: new Set() };
  mining.protectHouseMovements(mv, g.bot, g.memory);
  const blocked = p => mv.exclusionAreasPlace[0]({ position: p });
  assert.equal(blocked(mp(9, 64, 2)), Infinity);
  g.bot.nyraBoatRetryAfter = Date.now() + 90000;
  assert.equal(blocked(mp(9, 64, 2)), 0); assert.equal(blocked(mp(1, 64, 2)), Infinity);
});

test("hungry chest transfer uses the last inventory slot for food before withdrawing stone", async () => {
  const { g, items, put } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.current.name = "retirar"; g.bot.food = 14; put(mp(3, 64, 3), "chest");
  const stock = [{ name: "cobblestone", type: 1, count: 64 }, { name: "chicken", type: 2, count: 1 }], order = [];
  g._goto = async () => true;
  let closed = false;
  g.bot.openContainer = async () => ({ inventoryStart: 27, slots: [], containerItems: () => stock,
    close: async () => { closed = true; },
    withdraw: async (type, _meta, count) => {
      order.push(type); if (items.length) throw new Error("inventory full");
      const item = stock.find(i => i.type === type); item.count -= count; items.push({ ...item, count });
    } });
  assert.equal((await g._retirar()).ok, true);
  assert.equal(order[0], 2); assert.equal(items[0].name, "chicken"); assert.equal(closed, true);
});

test("hungry chicken is cooked before another reserve withdrawal and tools do not duplicate stored upgrades", () => {
  const { g, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest"] };
  g.memory.chest = { items: [{ name: "chicken", count: 20 }, { name: "stone_pickaxe", count: 1, maxDurability: 131, durabilityUsed: 15 }] };
  items.push({ name: "chicken", count: 8 }, { name: "coal", count: 2 }, { name: "cobblestone", count: 16 }, { name: "oak_planks", count: 16 });
  g.bot.registry.blocksByName.crafting_table = { id: 1 }; g.bot.food = 2;
  assert.equal(nextAuto(g.bot, [], g.memory), "fundir");
  assert.equal(mining.ACTIONS.herramientas.can(g.bot), false);
});
function miningWorld() {
  const cells = new Map();
  const put = (p, name, harvestTools) => cells.set(p.toString(), { position: p, name, harvestTools,
    boundingBox: ["air", "cave_air", "water", "lava", "torch", "short_grass"].includes(name) ? "empty" : "block" });
  const blockAt = p => cells.get(p.floored().toString()) || { position: p.floored(), name: "stone", boundingBox: "block", harvestTools: { 2: true, 3: true } };
  return { cells, put, blockAt };
}
function miningGame(world = miningWorld(), name = "minar") {
  const g = new MinecraftGame({ log: { log() {}, warn() {} } });
  const inventory = [{ name: "stone_pickaxe", type: 2, count: 1, maxDurability: 1000, durabilityUsed: 0 }];
  if (name === "profundo") inventory.push({ name: "torch", count: 16 });
  g.bot = { health: 20, food: 20, entity: { position: mp(0) }, world: {},
    inventory: { items: () => inventory },
    registry: { itemsByName: { stone_pickaxe: { id: 2 }, iron_pickaxe: { id: 3 } },
      blocksByName: Object.fromEntries(["stone", "andesite", "diorite", "granite", "iron_ore", "coal_ore", "diamond_ore", "deepslate_diamond_ore", "deepslate_iron_ore", "deepslate_coal_ore"].map((n, i) => [n, { id: i, name: n }])) },
    blockAt: world.blockAt,
    findBlocks: ({ matching, maxDistance, count }) => [...world.cells.values()].filter(b => b.position.distanceTo(g.bot.entity.position) <= maxDistance && matching.includes(g.bot.registry.blocksByName[b.name]?.id)).slice(0, count).map(b => b.position),
    pathfinder: { goto: async goal => { g.bot.entity.position = goal.pos.offset(-1, 0, 0); }, setGoal() {} },
    equip: async () => {}, unequip: async () => {},
    dig: async block => { world.put(block.position, "air"); inventory[0].durabilityUsed++;
      const drop = block.name === "stone" ? "cobblestone" : block.name === "iron_ore" ? "raw_iron" : block.name === "coal_ore" ? "coal" : block.name;
      const item = inventory.find(i => i.name === drop);
      if (item) item.count++; else inventory.push({ name: drop, count: 1 }); },
  };
  g.current = { name };
  g._connected = true;
  g._libs = { pf: { goals: { GoalLookAtBlock: class { constructor(pos) { this.pos = pos; } }, GoalNear: class {} } } };
  g._pickup = async () => "";
  g._journal = () => {};
  g._save = () => {};
  return { g, inventory, world };
}

test("seen ores require an air face within eight blocks, never fluids, diagonals or unloaded cells", () => {
  assert.equal(typeof mining.seenOres, "function", "fair ore detection is missing");
  const w = miningWorld(), origin = mp(0);
  for (const p of [mp(1), mp(3), mp(5), mp(7), mp(-2), mp(-4), mp(-6), mp(9)]) w.put(p, "iron_ore");
  w.put(mp(1, 17), "air"); w.put(mp(3, 17), "cave_air"); w.put(mp(5, 17), "water");
  w.put(mp(7, 17, 1), "air"); w.put(mp(-2, 17), "lava"); w.put(mp(9, 17), "air");
  const candidates = [mp(1), mp(3), mp(5), mp(7), mp(-2), mp(-4), mp(-6), mp(9)];
  assert.deepEqual(mining.seenOres(p => p.equals(mp(-6, 17)) ? null : w.blockAt(p), candidates, origin).map(p => p.x), [1, 3]);
});

test("vein neighbours include diagonals of the same ore, exclude the root and other ore types", () => {
  assert.equal(typeof mining.veinNeighbours, "function", "26-neighbour vein traversal is missing");
  const w = miningWorld(), root = mp(0);
  w.put(root, "iron_ore"); w.put(mp(1, 17, 1), "iron_ore"); w.put(mp(-1, 15, -1), "iron_ore");
  w.put(mp(1), "coal_ore"); w.put(mp(2), "iron_ore");
  assert.deepEqual(mining.veinNeighbours(w.blockAt, root, "iron_ore").map(p => [p.x, p.y, p.z]).sort(), [[-1, 15, -1], [1, 17, 1]]);
});

test("harvest follows a newly exposed vein and caps it at twelve blocks", async () => {
  const { g, world, inventory } = miningGame();
  for (let x = 1; x <= 16; x++) world.put(mp(x), "iron_ore", { 2: true });
  world.put(mp(0), "air");
  const done = await g._harvest([mp(1)], 24, block => pickFor(g.bot, block), ["minar"]);
  assert.equal(done, 12);
  assert.equal(inventory.find(i => i.name === "raw_iron").count, 12);
  assert.equal(world.blockAt(mp(13)).name, "iron_ore");
});

test("multiple visible seeds of one connected vein share the twelve-block cap", async () => {
  const { g, world } = miningGame();
  g.bot.entity.position = mp(0, 15);
  g.bot.pathfinder.goto = async () => {}; // keep every seed in the visibility radius
  const seeds = [];
  for (let x = -7; x <= 7; x++) { seeds.push(mp(x)); world.put(mp(x), "iron_ore", { 2: true }); world.put(mp(x, 17), "air"); }
  assert.equal(await g._harvest(seeds, 24, b => pickFor(g.bot, b), ["minar"]), 12);
});

test("a vein opened by a tunnel step includes its first block in the cap", async () => {
  const { g, world } = miningGame();
  world.put(mp(0), "air");
  for (let x = 1; x <= 15; x++) world.put(mp(x), "iron_ore", { 2: true });
  assert.equal(await g._harvest([], 24, b => pickFor(g.bot, b), ["minar"], () => {},
    { opened: [{ pos: mp(0), name: "iron_ore" }] }), 11);
});

test("harvest abandons a block when its path exceeds nine seconds", async t => {
  const { g, world } = miningGame();
  world.put(mp(6), "iron_ore", { 2: true }); world.put(mp(6, 17), "air");
  g.bot.pathfinder.goto = () => new Promise(() => {});
  const waits = [];
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { waits.push(ms); queueMicrotask(fn); return {}; });
  assert.equal(await g._harvest([mp(6)], 12, b => pickFor(g.bot, b), ["minar"]), 0);
  assert.deepEqual(waits, [9000]);
  assert.equal(world.blockAt(mp(6)).name, "iron_ore");
});

test("minar uses the eight-minute action cap", async t => {
  const { g } = miningGame();
  const waits = [];
  t.mock.method(globalThis, "setTimeout", (_fn, ms) => { waits.push(ms); return { unref() {} }; });
  for (const method of ["_unstuck", "_tirarBasura", "_eat", "_equipArmor", "_scheduleAuto", "_trackGoal"]) g[method] = async () => {};
  g._minar = async () => ({ ok: true });
  await g._run("minar");
  assert.deepEqual(waits, [480000]);
});

test("harvest refuses hidden ore, a wrong pickaxe tier and ore adjoining lava", async () => {
  for (const reason of ["hidden", "tier", "lava"]) {
    const { g, world } = miningGame();
    world.put(mp(1), "iron_ore", { [reason === "tier" ? 3 : 2]: true });
    if (reason !== "hidden") world.put(mp(0), "air");
    if (reason === "lava") world.put(mp(1, 17), "lava");
    assert.equal(await g._harvest([mp(1)], 12, block => pickFor(g.bot, block), ["minar"]), 0, reason);
    assert.equal(world.blockAt(mp(1)).name, "iron_ore", reason);
  }
});

test("harvest rechecks exposure after navigation and expands exposed diagonal neighbours", async () => {
  const hidden = miningGame();
  hidden.world.put(mp(6), "iron_ore", { 2: true }); hidden.world.put(mp(6, 17), "air");
  hidden.g.bot.pathfinder.goto = async () => { hidden.world.put(mp(6, 17), "stone"); hidden.g.bot.entity.position = mp(5); };
  assert.equal(await hidden.g._harvest([mp(6)], 12, b => pickFor(hidden.g.bot, b), ["minar"]), 0);
  const { g, world } = miningGame();
  for (const p of [mp(1), mp(2, 17, 1), mp(2, 16, 1), mp(5)]) world.put(p, "iron_ore", { 2: true });
  world.put(mp(0), "air"); world.put(mp(2, 18, 1), "air");
  assert.equal(await g._harvest([mp(1)], 12, b => pickFor(g.bot, b), ["minar"]), 3);
  assert.equal(world.blockAt(mp(5)).name, "iron_ore", "a disconnected hidden vein is untouched");
});

test("minar gathers a useful stone batch and reports inventory gained during fallback steps", async () => {
  const { g, world, inventory } = miningGame();
  for (let x = 1; x <= 30; x++) { world.put(mp(x), "stone", { 2: true }); world.put(mp(x, 17), "air"); }
  g._step = async () => assert.fail("surface stone is available");
  assert.equal((await g._minar()).ok, true);
  assert.ok(inventory.find(i => i.name === "cobblestone").count >= 16);
  const fallback = miningGame();
  fallback.g._step = async () => { const i = fallback.inventory.find(i => i.name === "cobblestone"); if (i) i.count += 3; else fallback.inventory.push({ name: "cobblestone", count: 3 }); return true; };
  assert.equal((await fallback.g._minar()).ok, true);
  assert.ok(fallback.inventory.find(i => i.name === "cobblestone").count >= 16);
});

test("profundo makes paired twenty-block branches every three main blocks and resumes its saved mine", async () => {
  const { g } = miningGame(undefined, "profundo");
  g.memory.mine = { top: [0, 20, 0], trail: [[0, 20, 0], [0, 19, 0], [0, 18, 0], [0, 17, 0]], bottom: [0, 16, 0],
    tunnel: { origin: [0, 16, 0], dir: 0, main: 0, side: 0, length: 0, dug: 0 } };
  const steps = [], returns = [];
  let stopAt = 45;
  g._goto = async p => { g.bot.entity.position = p; return true; };
  g._retrace = async (trail, forward = false) => { returns.push({ trail: trail.map(p => [p.x, p.y, p.z]), forward }); if (trail.length) g.bot.entity.position = forward ? trail.at(-1) : trail[0]; return true; };
  g._step = async (dx, dy, dz) => {
    assert.equal(dy, 0, "an existing mine at target depth must reuse its staircase");
    const p = g.bot.entity.position.floored();
    steps.push([p.x, p.y, p.z, dx, dz]);
    g._trail?.push(p); g.bot.entity.position = p.offset(dx, dy, dz);
    if (steps.length === stopAt) g.bot.food = 6;
    return true;
  };
  await g._profundo();
  assert.deepEqual(steps.slice(0, 4), [[0, 16, 0, 1, 0], [1, 16, 0, 1, 0], [2, 16, 0, 1, 0], [3, 16, 0, 0, -1]]);
  assert.equal(steps.filter(s => s[0] === 3 && s[4] === -1).length, 20);
  assert.equal(steps.filter(s => s[0] === 3 && s[4] === 1).length, 20);
  assert.equal(g.memory.mine.tunnel.main, 5);
  assert.equal(g.bot.entity.position.y, 20, "returns up the staircase");
  g.bot.food = 20;
  const n = steps.length;
  stopAt = n + 1;
  await g._profundo();
  assert.deepEqual(steps[n], [5, 16, 0, 1, 0], "continues the main tunnel despite no ore drops");
  assert.ok(returns.some(r => !r.forward && r.trail.some(p => p[1] === 20)));
});

function branchMiningGame(onStep) {
  const fixture = miningGame(undefined, "profundo"), { g } = fixture;
  g.memory.mine = { top: [0, 20, 0], trail: [[0, 20, 0], [0, 19, 0], [0, 18, 0], [0, 17, 0]], bottom: [0, 16, 0],
    tunnel: { origin: [0, 16, 0], dir: 0, main: 0, side: 0, length: 0, dug: 0 } };
  g._goto = async p => { g.bot.entity.position = p; return true; };
  g._retrace = async (trail, forward = false) => { if (trail.length) g.bot.entity.position = forward ? trail.at(-1) : trail[0]; return true; };
  const steps = [];
  g._step = async (dx, dy, dz) => {
    const p = g.bot.entity.position.floored();
    steps.push([p.x, p.y, p.z, dx, dz]);
    g._trail?.push(p); g.bot.entity.position = p.offset(dx, dy, dz);
    fixture.world.put(g.bot.entity.position, "air");
    onStep?.(fixture, steps);
    return true;
  };
  return { ...fixture, steps };
}

test("profundo finds exposed wall, ceiling and floor veins across chunk corners despite a hundred buried ores", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const registry = require("minecraft-data")("1.21.4");
  const Chunk = require("prismarine-chunk")(registry), World = require("prismarine-world")(registry);
  const { g, inventory } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  const b = g.bot, scanned = new EventEmitter();
  Object.assign(scanned, { registry, _client: new EventEmitter(), game: { minY: -64, height: 384 }, entity: b.entity });
  require("./lib/plugins/blocks.js")(scanned, { version: "1.21.4" });
  scanned.world = new World().sync;
  // Four loaded chunks meet here. Other columns stay unloaded, never inferred as air.
  for (const x of [-1, 0]) for (const z of [-1, 0]) {
    const chunk = new Chunk({ minY: -64, worldHeight: 384 });
    scanned.world.setColumn(x, z, chunk);
  }
  const Vec3 = require("vec3").Vec3;
  const put = (p, name) => scanned.world.setBlockStateId(new Vec3(p.x, p.y, p.z), registry.blocksByName[name].defaultState);
  for (let x = -8; x <= 8; x++) for (let y = 8; y <= 24; y++) for (let z = -8; z <= 8; z++) put(mp(x, y, z), "stone");
  // More than findBlocks(count:100) can return before any exposure filtering.
  for (let x = -3; x <= 3; x++) for (let y = 13; y <= 19; y++) for (let z = -3; z <= 3; z++) put(mp(x, y, z), "coal_ore");
  const targets = [mp(-3, 16, -2), mp(-2, 19, -1), mp(-1, 13, -2)];
  const names = ["iron_ore", "deepslate_iron_ore", "iron_ore"];
  targets.forEach((p, i) => { put(p, names[i]); put(p.offset(0, 0, 1), "cave_air"); });
  const capped = scanned.findBlocks({ matching: names.map(n => registry.blocksByName[n].id).concat(registry.blocksByName.coal_ore.id), maxDistance: 8, count: 100 });
  assert.equal(capped.length, 100);
  assert.equal(targets.every(p => capped.some(q => p.equals(q))), false, "buried matches hide at least one exposed face before filtering");
  inventory[0].type = registry.itemsByName.stone_pickaxe.id;
  b.registry = registry; b.world = scanned.world; b.findBlocks = opts => scanned.findBlocks(opts); b.blockAt = p => scanned.blockAt(p);
  b.dig = async block => {
    put(block.position, "air"); inventory[0].durabilityUsed++;
    inventory.push({ name: block.name, count: 1 });
    if (targets.every(p => b.blockAt(p).name === "air")) b.food = 6;
  };
  g._placeTorch = async () => false;
  const result = await g._profundo();
  assert.equal(result.ok, true);
  assert.deepEqual(targets.map(p => b.blockAt(p).name), ["air", "air", "air"], "mine all three exposed faces, including deepslate iron");
  assert.equal(b.blockAt(mp(-2, 14, -2)).name, "coal_ore", "never use buried ore as a search seed");
});

test("profundo resumes an interrupted side branch from its saved tip", async () => {
  let stopAt = 7;
  const { g, steps } = branchMiningGame(({ g }, steps) => { if (steps.length === stopAt) g.bot.food = 6; });
  await g._profundo();
  assert.equal(g.memory.mine.tunnel.main, 3);
  assert.equal(g.memory.mine.tunnel.side, 0);
  assert.equal(g.memory.mine.tunnel.length, 4);
  assert.equal(g.bot.entity.position.y, 20);
  g.bot.food = 20; stopAt = 8;
  await g._profundo();
  assert.deepEqual(steps[7], [3, 16, -4, 0, -1]);
  assert.equal(g.memory.mine.tunnel.length, 5);
  assert.equal(g.bot.entity.position.y, 20);
});

test("profundo returns without further digging on low health, hunger, wear or time budget", async t => {
  let now = 0;
  t.mock.method(Date, "now", () => now);
  for (const reason of ["health", "food", "wear", "time"]) {
    now = 0;
    const { g, inventory, steps } = branchMiningGame(({ g, inventory }) => {
      if (reason === "health") g.bot.health = 8;
      if (reason === "food") g.bot.food = 6;
      if (reason === "wear") inventory[0].durabilityUsed = 989;
      if (reason === "time") now = 5 * 60000 + 1;
    });
    await g._profundo();
    assert.equal(steps.length, 1, reason);
    assert.equal(g.bot.entity.position.y, 20, reason);
    assert.equal(g.memory.mine.tunnel.main, 1, reason);
    assert.ok(inventory[0].durabilityUsed <= 989);
  }
});

test("profundo lights tunnel junctions and keeps branch lights at most eight steps apart", async () => {
  const { g, inventory } = branchMiningGame(({ g }, steps) => { if (steps.length === 12) g.bot.food = 6; });
  inventory.push({ name: "torch", count: 16 });
  const placed = [];
  g.bot.placeBlock = async (floor, face) => { placed.push([floor.position.x, floor.position.y, floor.position.z]); assert.deepEqual([face.x, face.y, face.z], [0, 1, 0]); };
  await g._profundo();
  assert.ok(placed.some(([x, y, z]) => x === 3 && y === 15 && z === 0), "lights the branch junction");
  assert.ok(placed.some(([x, y, z]) => x === 3 && y === 15 && z < 0 && z >= -8), "lights the branch within eight steps");
});

test("profundo lights both new and remembered stairs at intervals of eight steps", async () => {
  for (const reuse of [false, true]) {
    const { g, world, inventory } = miningGame(undefined, "profundo");
    inventory.push({ name: "torch", count: 16 });
    g.bot.entity.position = mp(0, reuse ? 34 : 28);
    if (reuse) {
      g.memory.mine = { top: [0, 34, 0], trail: Array.from({ length: 18 }, (_, i) => [0, 34 - i, 0]), bottom: [0, 16, 0] };
      for (let y = 16; y <= 35; y++) world.put(mp(0, y), "air");
    } else { world.put(mp(0, 28), "air"); world.put(mp(0, 29), "air"); }
    g._goto = async p => { g.bot.entity.position = p; return true; };
    g._retrace = async (trail, forward = false) => { if (trail.length) g.bot.entity.position = forward ? trail.at(-1) : trail[0]; return true; };
    let steps = 0;
    g._step = async (dx, dy, dz) => {
      const p = g.bot.entity.position.floored();
      g._trail.push(p); g.bot.entity.position = p.offset(dx, dy, dz);
      world.put(g.bot.entity.position, "air"); world.put(g.bot.entity.position.offset(0, 1, 0), "air");
      if (++steps === (reuse ? 1 : 10)) g.bot.food = 6;
      return true;
    };
    const placed = [], journal = [];
    g._journal = line => journal.push(line);
    g.bot.placeBlock = async (ref, face) => { const p = ref.position.offset(face.x, face.y, face.z); placed.push(p); world.put(p, "torch"); inventory.find(i => i.name === "torch").count--; };
    await g._profundo();
    if (reuse) { assert.ok(placed.some(p => p.y === 26)); assert.ok(placed.some(p => p.y === 18)); }
    else assert.ok(placed.some(p => p.y === 20), "new staircase gets a torch on its eighth step");
    assert.ok(journal.some(line => line.includes(`${placed.length} antorchas colocadas`)));
  }
});

test("profundo adds missing lights at existing main-tunnel junctions", async () => {
  const { g, world, inventory } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  g.memory.mine.tunnel.main = 6; g.memory.mine.tunnel.side = 2;
  for (let x = 0; x <= 7; x++) { world.put(mp(x), "air"); world.put(mp(x, 17), "air"); }
  inventory.push({ name: "torch", count: 16 });
  const placed = [];
  g.bot.placeBlock = async (ref, face) => { const p = ref.position.offset(face.x, face.y, face.z); placed.push(p); world.put(p, "torch"); };
  await g._profundo();
  assert.ok(placed.some(p => p.equals(mp(3))), "retrofits the first junction");
  assert.ok(placed.some(p => p.equals(mp(6))), "retrofits the second junction");
});

test("torch crafting plans four-torch batches up to stock sixteen using available fuel and sticks", () => {
  assert.equal(typeof mining.torchCraftsNeeded, "function");
  assert.equal(mining.torchCraftsNeeded(0, 9, 9), 4);
  assert.equal(mining.torchCraftsNeeded(13, 9, 9), 1);
  assert.equal(mining.torchCraftsNeeded(16, 9, 9), 0);
  assert.equal(mining.torchCraftsNeeded(0, 2, 9), 2);
  assert.equal(mining.torchCraftsNeeded(0, 9, 1), 1);
  assert.equal(mining.torchCraftsNeeded(0, 0, 9), 0);
});

test("dry landing accepts any solid support with two dry non-solid spaces, including cave air above", () => {
  assert.equal(typeof mining.isDryLanding, "function");
  const w = miningWorld(), p = mp(0, 55);
  w.put(p, "oak_planks"); w.put(p.offset(0, 1, 0), "cave_air"); w.put(p.offset(0, 2, 0), "short_grass");
  assert.equal(mining.isDryLanding(w.blockAt, p), true);
  for (const bad of ["water", "lava", "stone"]) {
    w.put(p.offset(0, 2, 0), bad);
    assert.equal(mining.isDryLanding(w.blockAt, p), false, bad);
  }
  w.put(p.offset(0, 2, 0), "air");
  assert.equal(mining.isDryLanding(q => q.equals(p.offset(0, 1, 0)) ? null : w.blockAt(q), p), false);
  w.put(p, "water");
  assert.equal(mining.isDryLanding(w.blockAt, p), false);
});

test("deep submerged targets are ignored but shallow water targets and dry mobs remain eligible", () => {
  assert.equal(typeof mining.avoidUnderwaterTarget, "function");
  const w = miningWorld(), origin = mp(22, 65, 136);
  const drowned = { name: "drowned", position: mp(22, 54, 136) };
  w.put(drowned.position, "water");
  assert.equal(mining.avoidUnderwaterTarget(origin, drowned, w.blockAt), true);
  drowned.position = mp(22, 62, 136); w.put(drowned.position, "water");
  assert.equal(mining.avoidUnderwaterTarget(origin, drowned, w.blockAt), false);
  drowned.position = mp(22, 54, 136); w.put(drowned.position, "air");
  assert.equal(mining.avoidUnderwaterTarget(origin, drowned, w.blockAt), false);
});

function torchCrafter(g, inventory, fuel = "coal") {
  const calls = [];
  g._craft = async (name, table) => {
    calls.push(name); assert.equal(name, "torch"); assert.equal(table, null);
    const carbon = inventory.find(i => i.name === fuel), sticks = inventory.find(i => i.name === "stick");
    assert.ok(carbon.count > 0 && sticks.count > 0);
    carbon.count--; sticks.count--;
    const torches = inventory.find(i => i.name === "torch");
    if (torches) torches.count += 4; else inventory.push({ name: "torch", count: 4 });
    return true;
  };
  return calls;
}

test("stock torches uses coal or charcoal and stops if crafting makes no progress", async () => {
  for (const fuel of ["coal", "charcoal"]) {
    const { g, inventory } = miningGame();
    inventory.push({ name: fuel, count: 8 }, { name: "stick", count: 8 });
    const calls = torchCrafter(g, inventory, fuel);
    assert.equal(typeof g._stockTorches, "function");
    await g._stockTorches();
    assert.equal(calls.length, 4);
    assert.equal(inventory.find(i => i.name === "torch").count, 16);
    await g._stockTorches(); assert.equal(calls.length, 4);
  }
  const { g, inventory } = miningGame();
  inventory.push({ name: "coal", count: 4 }, { name: "stick", count: 4 });
  let tries = 0; g._craft = async () => { tries++; return true; };
  await g._stockTorches();
  assert.equal(tries, 1);
});

test("torch placement falls back to a wall when the floor placement fails", async () => {
  const { g, inventory, world } = miningGame();
  inventory.push({ name: "torch", count: 1 });
  world.put(mp(0), "air");
  const faces = [];
  g.bot.placeBlock = async (_ref, face) => { faces.push([face.x + 0, face.y + 0, face.z + 0]); if (faces.length === 1) throw Error("floor cannot support torch"); };
  assert.equal(await g._placeTorch(), true);
  assert.deepEqual(faces, [[0, 1, 0], [-1, 0, 0]]);
});

test("profundo crafts before descending and replenishes immediately after collecting coal", async () => {
  const { g, inventory, world } = branchMiningGame(({ g }, steps) => { if (steps.length === 1) g.bot.food = 6; });
  inventory.find(i => i.name === "torch").count = 0;
  inventory.push({ name: "coal", count: 4 }, { name: "stick", count: 8 });
  const calls = torchCrafter(g, inventory);
  g.bot.placeBlock = async () => {};
  const step = g._step;
  g._step = async (...args) => { assert.equal(calls.length, 4, "crafts before the first digging step"); return step(...args); };
  await g._profundo();

  const late = branchMiningGame(({ g }, steps) => { if (steps.length === 1) g.bot.food = 6; });
  late.inventory.push({ name: "stick", count: 4 });
  late.g._pickup = async () => { if (late.inventory.some(i => i.name === "coal")) late.inventory.find(i => i.name === "torch").count = 0; return ""; };
  const lateCalls = torchCrafter(late.g, late.inventory);
  late.world.put(mp(0), "air"); late.world.put(mp(0, 16, 1), "coal_ore", { 2: true });
  late.g.bot.placeBlock = async () => {};
  assert.equal((await late.g._profundo()).ok, true, "coal used for lighting still counts as a productive mine");
  assert.equal(lateCalls.length, 1);
});

test("mining water exit searches dry supports above the bot out to forty-eight blocks", async () => {
  const { g, world } = miningGame();
  g.bot.entity.position = mp(22, 54, 136); world.put(g.bot.entity.position, "water");
  const floor = mp(22, 60, 136);
  world.put(floor, "oak_planks"); world.put(floor.offset(0, 1, 0), "cave_air"); world.put(floor.offset(0, 2, 0), "air");
  g.bot.findBlocks = ({ matching, maxDistance }) => { assert.equal(maxDistance, 48); assert.equal(matching(world.blockAt(floor)), true); return [floor]; };
  g._goto = async p => { g.bot.entity.position = p; return true; };
  assert.equal(typeof g._leaveMiningWater, "function");
  assert.equal(await g._leaveMiningWater(), true);
  assert.deepEqual(g.bot.entity.position, mp(22, 61, 136));
});

test("mining water exit builds a cobblestone ledge when no dry landing exists", async () => {
  const { g, world, inventory } = miningGame();
  inventory.push({ name: "cobblestone", count: 16 });
  world.put(mp(0), "water");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    world.put(mp(x, 16, z), "water"); world.put(mp(x, 17, z), "air"); world.put(mp(x, 18, z), "air");
  }
  g.bot.findBlocks = () => [];
  const placed = [];
  g.bot.placeBlock = async (ref, face) => { const p = ref.position.offset(face.x, face.y, face.z); placed.push(p); world.put(p, "cobblestone"); };
  g._goto = async p => { g.bot.entity.position = p; return true; };
  assert.equal(await g._leaveMiningWater(), true);
  assert.ok(placed.length > 0);
  assert.equal(world.blockAt(g.bot.entity.position.offset(0, -1, 0)).name, "cobblestone");
});

test("mining water platform builds successive supported steps to get above deeper water", async () => {
  const { g, world, inventory } = miningGame();
  inventory.push({ name: "cobblestone", count: 32 });
  for (let x = -3; x <= 6; x++) for (let z = -3; z <= 3; z++) {
    for (let y = 16; y <= 18; y++) world.put(mp(x, y, z), "water");
    world.put(mp(x, 19, z), "air"); world.put(mp(x, 20, z), "air");
  }
  g.bot.findBlocks = () => [];
  g.bot.placeBlock = async (ref, face) => { world.put(ref.position.offset(face.x, face.y, face.z), "cobblestone"); inventory.find(i => i.name === "cobblestone").count--; };
  g._goto = async p => { g.bot.entity.position = p; return true; };
  assert.equal(await g._leaveMiningWater(), true);
  assert.equal(g.bot.entity.position.y, 19);
  assert.equal(world.blockAt(g.bot.entity.position.offset(0, -1, 0)).name, "cobblestone");
});

test("combat never starts chasing a deep submerged mob, including an explicit target", async () => {
  const { g, world } = miningGame();
  g.bot.entity.position = mp(22, 65, 136);
  const drowned = { id: 17, name: "drowned", position: mp(22, 54, 136), isValid: true };
  world.put(drowned.position, "water");
  g.bot.nearestEntity = predicate => predicate(drowned) ? drowned : null;
  assert.ok(!available(g.bot).includes("pelear"));
  g._fight = async () => assert.fail("must not begin a chase");
  await g._pelear(drowned);
  const direct = miningGame();
  direct.g.bot.entity.position = mp(22, 65, 136); direct.world.put(drowned.position, "water");
  direct.g._equipArmor = async () => assert.fail("must skip even a direct fight call");
  await direct.g._fight(drowned);
});

test("profundo rejoins the tunnel after collecting a vein", async () => {
  const { g, world, steps } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  world.put(mp(0), "air"); world.put(mp(0, 16, 1), "iron_ore", { 2: true });
  g._pickup = async () => { g.bot.entity.position = mp(0, 16, 2); };
  assert.equal((await g._profundo()).ok, true);
  assert.deepEqual(steps[0], [0, 16, 0, 1, 0]);
  assert.equal(g.bot.entity.position.y, 20);
});

test("step records newly opened ore for vein mining and never uses an insufficient pickaxe", async () => {
  const { g, world } = miningGame();
  world.put(mp(1), "iron_ore", { 2: true }); world.put(mp(1, 17), "air");
  let destination;
  g.bot.lookAt = async p => { destination = p.offset(0, -1.6, 0); };
  g.bot.setControlState = (name, value) => { if (name === "forward" && value) g.bot.entity.position = destination; };
  const stats = { blocks: 0, ores: {}, opened: [] };
  assert.equal(await g._step(1, 0, 0, { stats }), true);
  assert.equal(stats.blocks, 1);
  assert.deepEqual(stats.ores, { iron_ore: 1 });
  assert.deepEqual(stats.opened.map(o => o.name), ["iron_ore"]);
  world.put(mp(2), "diamond_ore", { 3: true });
  assert.equal(await g._step(1, 0, 0, { stats }), false);
  assert.equal(world.blockAt(mp(2)).name, "diamond_ore");
});

test("underground uses raw skylight at the head, unaffected by nighttime or torches", () => {
  assert.equal(typeof mining.underground, "function");
  const bot = { entity: { position: mp(0, 70) }, time: { timeOfDay: 14000 }, blockAt: p => {
    assert.ok(p.y >= 71.62); return { skyLight: 0, light: 15, boundingBox: p.y >= 72 ? "block" : "empty" };
  } };
  assert.equal(mining.underground(bot), true);
  bot.blockAt = () => ({ skyLight: 15, light: 0 });
  assert.equal(mining.underground(bot), false);
  bot.blockAt = () => null;
  assert.equal(mining.underground(bot), false, "unloaded chunks must not suppress shelter");
  assert.equal(mining.underground({}), false);
});

test("underground night permits profundo and minar and never selects refugio, even near a bed", () => {
  const bot = nightBot({ names: ["stone_pickaxe", "coal", "coal", "stick", "stick"], worn: {} });
  bot.entity.position = mp(0, 64);
  bot.blockAt = caveBlocks(bot);
  bot.nyraMemory.bed = [1, 64, 1];
  assert.equal(mining.ACTIONS.refugio.can(bot), false);
  assert.equal(mining.ACTIONS.profundo.can(bot), true);
  assert.equal(mining.ACTIONS.minar.can(bot), true);
  assert.equal(nextAuto(bot, [], { actions: {}, plan: { items: [{ text: "minar", actions: ["profundo"] }] } }), "profundo");
  bot.blockAt = () => ({ skyLight: 15 });
  assert.equal(mining.ACTIONS.refugio.can(bot), true);
  assert.equal(mining.ACTIONS.profundo.can(bot), false);
  assert.equal(nextAuto(bot, []), "refugio");
});

test("profundo started underground at night never walks to the old surface entrance", async () => {
  const { g, world, steps } = branchMiningGame(({ g }) => { g.bot.food = 6; });
  g.bot.time = { timeOfDay: 14000 };
  const read = world.blockAt;
  g.bot.blockAt = p => ({ ...read(p), skyLight: 0 });
  const destinations = [];
  g._goto = async p => { destinations.push(p.y); g.bot.entity.position = p; return true; };
  await g._profundo();
  assert.ok(steps.length > 0);
  assert.ok(destinations.every(y => y <= 16), JSON.stringify(destinations));
});

test("unstuck does not lift nighttime miners out of underground cover", async () => {
  const { g } = miningGame(undefined, "profundo");
  g.bot.time = { timeOfDay: 14000 };
  g.bot.blockAt = () => ({ boundingBox: "block", skyLight: 0 });
  g._climbOut = async () => assert.fail("must not climb to the surface");
  await g._unstuck();
});

test("furnace selection prefers matching input then a free slot and never mixes output", () => {
  assert.equal(typeof mining.selectFurnace, "function");
  const busy = { pos: mp(1), input: { name: "raw_gold", count: 4 } };
  const free = { pos: mp(2), input: null, output: null };
  const same = { pos: mp(3), input: { name: "raw_iron", count: 4 } };
  assert.equal(mining.selectFurnace([busy, free, same], "raw_iron"), same);
  assert.equal(mining.selectFurnace([busy, free], "beef"), free);
  assert.equal(mining.selectFurnace([busy], "beef"), undefined);
  assert.equal(mining.selectFurnace([{ ...free, output: { name: "iron_ingot", count: 3 } }], "beef"), undefined);
  assert.equal(mining.selectFurnace([{ ...same, input: { name: "raw_iron", count: 64 } }], "raw_iron"), undefined);
});

test("pending furnace registration is pure, deduplicated, validated and selected by time and distance", () => {
  assert.equal(typeof mining.registerFurnace, "function");
  assert.equal(typeof mining.readyFurnaces, "function");
  const first = { pos: { x: 1, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 2, at: 1000 };
  const old = [null, {}, { ...first, pos: { x: "bad", y: 1, z: 2 } }];
  const one = mining.registerFurnace(old, first);
  assert.deepEqual(one, [first]); assert.equal(old.length, 3);
  const second = { pos: { x: 2, y: 16, z: 0 }, input: "beef", out: "cooked_beef", n: 4, at: 1000 };
  const both = mining.registerFurnace(one, second);
  assert.deepEqual(mining.registerFurnace(both, { ...first, n: 5 }).map(f => f.n), [4, 5]);
  assert.deepEqual(mining.readyFurnaces(both, mp(0), 20999), []);
  assert.deepEqual(mining.readyFurnaces(both, mp(0), 21000), [first]);
  assert.deepEqual(mining.readyFurnaces(both, mp(0), 41000), both);
  assert.deepEqual(mining.readyFurnaces(both, mp(100), 41000), []);
  assert.deepEqual(mining.readyFurnaces({ stale: true }, mp(0), 41000), []);
});

// Furnace windows model the real input/fuel/output slots; no live server or delays.
function furnaceGame(stacks = [["raw_iron", 4], ["beef", 4], ["coal", 2]], count = 1) {
  const { g, world, inventory } = miningGame(undefined, "fundir");
  inventory.push(...stacks.map(([name, count], i) => ({ name, count, type: 20 + i })));
  g.bot.inventory.items = () => inventory.filter(i => i.count > 0);
  g.bot.inventory.slots = [];
  g.bot.time = { timeOfDay: 6000 };
  g.bot.nyraMemory = g.memory;
  g.bot.nearestEntity = () => null;
  g.bot.registry.blocksByName.furnace = { id: 50 };
  g.bot.registry.blocksByName.crafting_table = { id: 51 };
  const windows = new Map();
  function add(p) {
    world.put(p, "furnace");
    const slot = { input: null, fuel: null, output: null, closed: false };
    const insert = (key, type, n) => {
      const item = inventory.find(i => i.type === type && i.count >= n);
      assert.ok(item, "only transfers inventory actually held");
      if (slot[key]) { assert.equal(slot[key].name, item.name); slot[key].count += n; }
      else slot[key] = { name: item.name, count: n };
      item.count -= n;
    };
    windows.set(p.toString(), { slot, inputItem: () => slot.input, fuelItem: () => slot.fuel, outputItem: () => slot.output,
      putInput: async (type, _meta, n) => insert("input", type, n),
      putFuel: async (type, _meta, n) => insert("fuel", type, n),
      takeOutput: async () => { const out = slot.output; assert.ok(out); inventory.push({ ...out }); slot.output = null; return out; },
      close: async () => { slot.closed = true; } });
  }
  for (let i = 0; i < count; i++) add(mp(i + 1));
  g.bot.findBlock = ({ matching, maxDistance = 32 }) => [...world.cells.values()].find(b => g.bot.registry.blocksByName[b.name]?.id === matching && b.position.distanceTo(g.bot.entity.position) <= maxDistance) || null;
  g.bot.openFurnace = async block => { assert.equal(block.name, "furnace"); return windows.get(block.position.toString()); };
  g._goto = async p => { g.bot.entity.position = p.offset(-1, 0, 0); return true; };
  g._table = async () => ({ name: "crafting_table" });
  g._craft = async name => {
    assert.equal(name, "furnace");
    const cobble = inventory.find(i => i.name === "cobblestone" && i.count >= 8);
    if (!cobble) return false;
    cobble.count -= 8; inventory.push({ name: "furnace", type: 50, count: 1 }); return true;
  };
  g.bot.placeBlock = async (ref, face) => {
    const item = inventory.find(i => i.name === "furnace" && i.count > 0); assert.ok(item);
    item.count--; add(ref.position.offset(face.x, face.y, face.z));
  };
  // A clear supported placement beside the first furnace.
  world.put(mp(count + 1), "air"); world.put(mp(count + 1, 15), "stone");
  return { g, world, inventory, windows, add };
}

test("fundir loads metal and food in parallel, crafts a neighbour, saves and returns without waiting", async t => {
  const { g, windows, inventory } = furnaceGame([["raw_iron", 4], ["beef", 4], ["coal", 2], ["cobblestone", 8]]);
  let saves = 0;
  g._save = () => saves++;
  t.mock.method(globalThis, "setTimeout", () => assert.fail("loading a furnace must not wait for smelting"));
  assert.equal((await g._fundir()).ok, true);
  assert.equal(windows.size, 2);
  assert.deepEqual([...windows.values()].map(f => f.slot.input?.name).sort(), ["beef", "raw_iron"]);
  assert.ok([...windows.values()].every(f => f.slot.closed));
  assert.deepEqual(g.memory.furnaces.map(f => [f.input, f.out, f.n]).sort(), [["beef", "cooked_beef", 4], ["raw_iron", "iron_ingot", 4]]);
  assert.ok(saves >= 2);
  assert.equal(inventory.find(i => i.name === "cobblestone").count, 0);
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false, "items in furnace slots are not inventory work");
});

test("fundir never crafts over the three-furnace limit and stops offering blocked loads", async () => {
  const { g, windows, inventory } = furnaceGame([["raw_iron", 4], ["coal", 4], ["cobblestone", 32]], 3);
  // All three slots are occupied by another recipe.
  for (const f of windows.values()) f.slot.input = { name: "raw_gold", count: 4 };
  g._craft = async () => assert.fail("already three furnaces");
  assert.equal((await g._fundir()).ok, false);
  assert.equal(windows.size, 3);
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false);
  assert.equal(inventory.find(i => i.name === "cobblestone").count, 32);
});

test("ready furnace collection precedes plans but yields to shelter and nearby combat", () => {
  const { g } = furnaceGame();
  g.memory.furnaces = [{ pos: { x: 1, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 4, at: Date.now() - 40001 }];
  const memory = { ...g.memory, plan: { items: [{ text: "Explorar", actions: ["explorar"] }] } };
  assert.equal(nextAuto(g.bot, [], memory), "recoger_horno");
  g.bot.time.timeOfDay = 14000;
  g.bot.blockAt = () => ({ skyLight: 15 });
  assert.equal(nextAuto(g.bot, [], memory), "refugio");
  g.bot.time.timeOfDay = 6000;
  g.bot.nearestEntity = f => { const mob = { name: "zombie", position: mp(1) }; return f(mob) ? mob : null; };
  assert.notEqual(nextAuto(g.bot, [], memory), "recoger_horno");
});

test("recoger_horno collects output, clears missing or empty furnaces and reschedules unfinished work", async () => {
  assert.equal(typeof MinecraftGame.prototype._recoger_horno, "function");
  const { g, windows, world } = furnaceGame([], 3);
  const entries = [1, 2, 3].map(x => ({ pos: { x, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 4, at: Date.now() - 50000 }));
  g.memory.furnaces = entries;
  g.current = { name: "recoger_horno" };
  windows.get(mp(1).toString()).slot.output = { name: "iron_ingot", count: 4 };
  world.put(mp(2), "air");
  windows.get(mp(3).toString()).slot.input = { name: "raw_iron", count: 2 };
  assert.equal((await g._recoger_horno()).ok, true);
  assert.equal(g.bot.inventory.items().find(i => i.name === "iron_ingot").count, 4);
  assert.equal(g.memory.furnaces.length, 1);
  assert.equal(g.memory.furnaces[0].pos.x, 3);
  assert.equal(g.memory.furnaces[0].n, 2);
  assert.ok(g.memory.furnaces[0].at > entries[0].at);
  windows.get(mp(3).toString()).slot.input = null;
  g.memory.furnaces[0].at -= 21000;
  await g._recoger_horno();
  assert.deepEqual(g.memory.furnaces, []);
});

test("pending furnaces survive save and reload while invalid legacy entries are discarded", () => {
  const file = join(mkdtempSync(join(tmpdir(), "mc-furnaces-")), "mem.json");
  const g = new MinecraftGame({ memoryFile: file });
  g.memory.furnaces = [null, { pos: {} }, { pos: { x: 1, y: 16, z: 0 }, input: "beef", out: "cooked_beef", n: 4, at: 1 }];
  g._save();
  const loaded = new MinecraftGame({ memoryFile: file });
  assert.deepEqual(loaded.memory.furnaces, [{ pos: { x: 1, y: 16, z: 0 }, input: "beef", out: "cooked_beef", n: 4, at: 1 }]);
});

test("furnace navigation approaches a solid furnace without targeting its occupied block", async () => {
  const { g } = furnaceGame();
  g.bot.entity.position = mp(10);
  g._libs.pf.goals.GoalNear = class { constructor(x, y, z, range) { Object.assign(this, { x, y, z, range }); } };
  const goals = [];
  g.bot.pathfinder.goto = async goal => { goals.push(goal); g.bot.entity.position = mp(2); };
  g._goto = async () => assert.fail("GoalBlock would target the solid furnace");
  assert.equal(typeof g._approachFurnace, "function");
  assert.equal(await g._approachFurnace(mp(1)), true);
  assert.equal(goals.length, 1);
  assert.equal(goals[0].range, 2);
});

test("fundir reserves fuel for food when a large metal batch could consume it all", async () => {
  const { g, windows } = furnaceGame([["raw_iron", 32], ["beef", 4], ["coal", 2], ["cobblestone", 8]]);
  await g._fundir();
  const food = [...windows.values()].find(f => f.slot.input?.name === "beef");
  assert.ok(food?.slot.input.count > 0, "both recipes must cook in parallel");
  assert.ok([...windows.values()].some(f => f.slot.input?.name === "raw_iron"));
});

test("fundir uses two existing free furnaces without crafting", async () => {
  const { g, windows } = furnaceGame([["raw_iron", 4], ["beef", 4], ["coal", 2]], 2);
  g._craft = async () => assert.fail("two furnaces already available");
  await g._fundir();
  assert.equal(g.memory.furnaces.length, 2);
  assert.ok([...windows.values()].every(f => f.slot.input));
});

test("recoger_horno keeps unloaded chunks and failed windows pending with a retry delay", async () => {
  for (const reason of ["unloaded", "open", "output"]) {
    const { g, windows } = furnaceGame([]);
    const entry = { pos: { x: 1, y: 16, z: 0 }, input: "raw_iron", out: "iron_ingot", n: 4, at: Date.now() - 50000 };
    g.memory.furnaces = [entry]; g.current = { name: "recoger_horno" };
    if (reason === "unloaded") g.bot.blockAt = () => null;
    if (reason === "open") g.bot.openFurnace = async () => { throw Error("window unavailable"); };
    if (reason === "output") {
      const f = windows.get(mp(1).toString()); f.slot.output = { name: "iron_ingot", count: 4 };
      f.takeOutput = async () => { throw Error("inventory full"); };
    }
    await g._recoger_horno();
    assert.equal(g.memory.furnaces.length, 1, reason);
    assert.ok(g.memory.furnaces[0].at > entry.at, reason);
    assert.deepEqual(mining.readyFurnaces(g.memory.furnaces, g.bot.entity.position), [], reason);
  }
});

test("fundir persists a transferred input even when interrupted immediately afterwards", async () => {
  const { g, windows } = furnaceGame([["raw_iron", 4], ["coal", 1]]);
  const f = windows.get(mp(1).toString()), transfer = f.putInput;
  f.putInput = async (...args) => { await transfer(...args); g.current.cancelled = true; g.current = null; };
  await g._fundir();
  assert.equal(g.memory.furnaces[0].n, 4);
  assert.equal(f.slot.closed, true);
});

test("fundir keeps the combustible lesson when burning its last wood", async () => {
  const { g } = furnaceGame([["raw_iron", 4], ["oak_planks", 3]]);
  assert.equal((await g._fundir()).ok, true);
  assert.ok(g.memory.lessons.combustible);
});

test("spawn and night listeners leave underground mining alone and shelter a low surface", async t => {
  const { default: mineflayer } = await import("mineflayer");
  let skyLight = 0;
  const bot = Object.assign(new EventEmitter(), nightBot({ names: [], worn: {} }), {
    entity: { position: mp(0, 30) }, blockAt: () => ({ skyLight }),
    loadPlugin() {}, quit() { this.emit("end"); },
  });
  t.mock.method(mineflayer, "createBot", () => bot);
  const timers = [], actions = [];
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { const timer = { fn, ms, unref() {} }; timers.push(timer); return timer; });
  const g = new MinecraftGame({ viewerPort: 0, log: { log() {}, warn() {} } });
  t.mock.method(g, "_run", name => actions.push(name));
  await g.start();
  t.after(() => g.stop());
  for (const light of [0, 15]) {
    skyLight = light;
    g.current = { name: "minar" }; g._timeOfDay = 12999;
    bot.time.timeOfDay = 14000; bot.emit("time");
    if (!light) { assert.deepEqual(actions, []); assert.equal(g.current.name, "minar"); }
    else assert.deepEqual(actions, ["refugio"], "surface protection must work below height fifty");
    actions.length = 0; g.current = { name: "minar" };
    bot.listeners("spawn").at(-1)();
    timers.at(-1).fn();
    assert.deepEqual(actions, light ? ["refugio"] : []);
  }
});


function followupGame() {
  const g = new MinecraftGame({ log: { log() {}, warn() {} } });
  const cells = new Map(), items = [], events = [];
  const put = (p, name, properties = {}) => cells.set(p.toString(), { position: p, name,
    boundingBox: /^(air|water|wheat|carrots|potatoes|short_grass)$/.test(name) ? "empty" : "block",
    getProperties: () => properties });
  const at = p => cells.get(p.floored().toString()) || { position: p.floored(), name: "air", boundingBox: "empty" };
  g.current = { name: "granja" }; g._connected = true;
  g.bot = { entity: { position: mp(1, 64, 2) }, health: 20, food: 20, entities: {},
    time: { timeOfDay: 6000 }, nyraMemory: g.memory, registry: { blocksArray: [], blocksByName: {}, itemsByName: {}, foodsByName: {} },
    inventory: { items: () => items, slots: [] }, blockAt: at,
    findBlocks: () => [], findBlock: () => null, nearestEntity: () => null,
    equip: async i => { g.bot.heldItem = i; },
    activateBlock: async b => {
      if (/_door$/.test(b.name)) b.getProperties().open = !b.getProperties().open;
      else if (/_hoe$/.test(g.bot.heldItem?.name || "")) put(b.position, "farmland");
    },
    placeBlock: async (b, face) => {
      const i = g.bot.heldItem; i.count--;
      put(b.position.offset(face.x, face.y, face.z), { wheat_seeds: "wheat", carrot: "carrots", potato: "potatoes" }[i.name] || i.name, { age: 0 });
      if (/_door$/.test(i.name)) put(b.position.offset(face.x, face.y + 1, face.z), i.name, { half: "upper" });
    },
    dig: async b => { events.push(`dig:${b.name}`); put(b.position, "air"); },
    lookAt: async target => { g.bot.target = target; }, waitForTicks: async () => {}, clearControlStates() {},
    setControlState(key, on) {
      if (key === "forward" && on && this.target) this.entity.position = this.target.offset(0, -1.6, 0).floored();
    },
    pathfinder: { movements: { canDig: true, allow1by1towers: true }, setGoal() {},
      goto: async goal => { g.bot.entity.position = mp(goal.x, goal.y ?? g.bot.entity.position.y, goal.z); } },
  };
  g._libs = { pf: { goals: { GoalBlock: class { constructor(x, y, z) { Object.assign(this, { x, y, z }); } },
    GoalNear: class { constructor(x, y, z) { Object.assign(this, { x, y, z }); } },
    GoalNearXZ: class { constructor(x, z) { Object.assign(this, { x, z }); } } } } };
  g._save = () => {}; g._journal = text => events.push(text); g._pickup = async () => "";
  return { g, put, at, items, events };
}

test("movement exclusions forbid digging and scaffolding in the house and bridging with a boat", () => {
  const { g, put, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  g.bot.registry.blocksArray = [{ id: 1, name: "oak_door" }, { id: 2, name: "red_bed" }];
  const mv = { exclusionAreasBreak: [], exclusionAreasPlace: [], blocksCantBreak: new Set() };
  mining.protectHouseMovements(mv, g.bot, g.memory);
  assert.equal(mv.exclusionAreasBreak[0]({ position: mp(2, 63, 2) }), Infinity);
  assert.equal(mv.exclusionAreasPlace[0]({ position: mp(2, 64, 2) }), Infinity);
  assert.ok(mv.blocksCantBreak.has(1) && mv.blocksCantBreak.has(2));
  const sea = mp(10, 63); put(sea, "water");
  assert.equal(mv.exclusionAreasPlace[0]({ position: sea }), 0);
  items.push({ name: "oak_boat", count: 1 });
  assert.equal(mv.exclusionAreasPlace[0]({ position: sea }), Infinity);
});

test("goto opens the west door, crosses and closes it in both directions", async () => {
  const { g, put, at } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  put(mp(0, 64, 2), "oak_door", { open: false });
  const states = [], navigate = g.bot.pathfinder.goto;
  g.bot.entity.position = mp(3.5, 64, 2.5);
  g.bot.pathfinder.goto = async goal => {
    states.push([goal.x, at(mp(0, 64, 2)).getProperties().open]);
    await navigate(goal);
  };
  assert.equal(await g._goto(mp(-3, 64, 2), 1000), true);
  assert.deepEqual(states.slice(0, 2), [[1, true], [-1, true]]);
  assert.equal(at(mp(0, 64, 2)).getProperties().open, false);
  states.length = 0;
  assert.equal(await g._goto(mp(2, 64, 2), 1000), true);
  assert.deepEqual(states.slice(0, 2), [[-1, true], [1, true]]);
  assert.equal(at(mp(0, 64, 2)).getProperties().open, false);
  assert.equal(g.bot.pathfinder.movements.canDig, true);
});

test("salida: cancelar, volver a entrar o no abrir no genera una espera", async () => {
  for (const reason of ["cancelar", "entrar", "sin abrir"]) {
    const { g, put } = followupGame(), b = g.bot;
    g.memory.house = { x: 0, y: 64, z: 0 };
    put(mp(0, 64, 2), "oak_door", { open: false });
    if (reason === "sin abrir") g._doorUnsafe = () => true;
    else {
      const activate = b.activateBlock;
      b.activateBlock = async block => {
        await activate(block);
        if (block.getProperties().open) return;
        b.activateBlock = activate;
        if (reason === "cancelar") g.current.cancelled = true;
        else assert.equal(await g._entrarACasa(), true);
      };
    }
    assert.equal(await g._salirDeCasa(), false, reason);
    assert.equal(g.memory.house.exitRetryAfter, undefined);
    assert.equal(g.memory.house.exitFailures, undefined);
  }
});

test("salida este: desde el apoyo interior abre, camina y cierra sin pedir ruta", async () => {
  const { g, put, at } = followupGame(), b = g.bot, p = mp(8, 68, -175);
  g.memory.house = { x: 4, y: 68, z: -177 };
  b.entity.position = mp(7.5, 68, -174.4);
  put(p, "birch_door", { facing: "east", hinge: "left", open: false });
  let routes = 0;
  b.pathfinder.goto = async () => { routes++; throw Error("partial: ruta vacía"); };
  b.setControlState = (key, on) => {
    if (!on) return;
    assert.equal(key, "forward");
    assert.equal(at(p).getProperties().open, true);
    assert.equal(b.target.x, 9.5);
    b.entity.position = mp(9.5, 68, -174.5);
  };
  assert.equal(await g._crossHouse(false), true);
  assert.equal(routes, 0);
  assert.equal(at(p).getProperties().open, false);
});

test("salida: tras dos esperas fuerza el cruce directo y diagnostica sin renovar", async t => {
  const { g, put, events } = followupGame(), b = g.bot;
  const h = g.memory.house = { x: 0, y: 64, z: 0 };
  put(mp(0, 64, 2), "birch_door", { open: false });
  let now = Date.now(), walks = 0;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", fn => queueMicrotask(fn));
  g._repairHouseDoor = async () => false;
  b.setControlState = (key, on) => { if (on) walks++; };
  for (let i = 1; i <= 2; i++) {
    assert.equal(await g._salirDeCasa(), false);
    assert.equal(h.exitRetryAfter, now + 120000);
    now = h.exitRetryAfter + 1;
  }
  b.entity.position = mp(3.5, 64, 2.5);
  g._walkTo = async () => assert.fail("tercer intento sin pathfinder");
  walks = 0;
  assert.equal(await g._salirDeCasa(), false);
  assert.ok(walks > 0);
  assert.equal(h.exitRetryAfter, undefined);
  assert.ok(events.some(s => /cruce directo.*birch_door.*open.*posición.*apoyo exterior.*air/.test(s)));
  b.setControlState = (key, on) => { if (on) b.entity.position = mp(-0.5, 64, 2.5); };
  assert.equal(await g._salirDeCasa(), true);
  assert.equal(h.exitFailures, undefined);
});

test("failed door crossing closes the door and preserves movement settings", async t => {
  t.mock.method(globalThis, "setTimeout", fn => queueMicrotask(fn));
  const { g, put, at } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0 };
  put(mp(0, 64, 2), "oak_door", { open: false });
  g.bot.pathfinder.goto = async goal => { if (goal.x === -1) throw new Error("blocked"); };
  g.bot.setControlState = () => {};
  assert.equal(await g._salirDeCasa(), false);
  assert.equal(at(mp(0, 64, 2)).getProperties().open, false);
  assert.equal(g.bot.pathfinder.movements.canDig, true);
});

test("house floor repairs use house material and preserve intact floor", async () => {
  const { g, put, at, items } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, material: "cobblestone", done: true };
  for (let x = 0; x < 5; x++) for (let z = 0; z < 5; z++) put(mp(x, 63, z), "dirt");
  put(mp(2, 63, 2), "air");
  items.push({ name: "cobblestone", count: 5 });
  assert.equal(available(g.bot).includes("casa"), true);
  assert.equal(await g._repairHouseFloor(), 1);
  assert.equal(at(mp(2, 63, 2)).name, "cobblestone");
  assert.equal(at(mp(1, 63, 2)).name, "dirt");
});

test("long watery trips attempt a boat before a scaffolding route", async () => {
  const { g, items, events } = followupGame();
  items.push({ name: "oak_boat", count: 1 });
  g._waterAhead = () => true; g._waterRatio = () => 0.8;
  g._rowTo = async p => { events.push("boat-first"); g.bot.entity.position = p; return true; };
  g.bot.pathfinder.goto = async () => { events.push("walk"); throw new Error("no path"); };
  assert.equal(await g._travel(mp(70, 64, 2)), true);
  assert.equal(events[0], "boat-first");
});

test("breeding feeds two of the same species and enforces persistent five-minute cooldowns", async () => {
  const { g, items } = followupGame();
  g.current.name = "criar";
  items.push({ name: "wheat", count: 4 });
  const fed = [];
  g.bot.entities = { 1: { id: 1, uuid: "cow1", name: "cow", position: mp(2, 64, 2), isValid: true },
    2: { id: 2, uuid: "cow2", name: "cow", position: mp(3, 64, 2), isValid: true } };
  g.bot.activateEntity = async e => fed.push(e.id);
  assert.equal(mining.ACTIONS.criar.can(g.bot), true);
  assert.equal((await g._criar()).ok, true);
  assert.deepEqual(fed, [1, 2]);
  assert.equal(mining.breedingPair(g.bot), null);
  const expiry = Math.max(...Object.values(g.memory.breedCooldowns)) + 300000;
  assert.ok(mining.breedingPair(g.bot, expiry));
});

test("farming tills hydrated soil, plants and remembers the plot; harvest replants only ripe crops", async () => {
  const { g, put, at, items, events } = followupGame();
  items.push({ name: "wooden_hoe", count: 1 }, { name: "wheat_seeds", count: 4 });
  put(mp(3, 63, 2), "water"); put(mp(2, 63, 2), "dirt");
  g.bot.findBlock = ({ matching }) => Array.isArray(matching) ? at(mp(3, 63, 2)) : null;
  g.bot.registry.blocksByName.water = { id: 9 };
  assert.equal((await g._granja()).ok, true);
  assert.equal(at(mp(2, 63, 2)).name, "farmland");
  assert.equal(at(mp(2, 64, 2)).name, "wheat");
  assert.deepEqual(g.memory.farm.plots[0], { x: 2, y: 63, z: 2 });
  assert.equal(mining.ACTIONS.granja.can(g.bot), false, "growing crops need no work");
  put(mp(2, 64, 2), "wheat", { age: 7 });
  assert.equal(mining.ACTIONS.granja.can(g.bot), true);
  assert.equal((await g._granja()).ok, true);
  assert.ok(events.includes("dig:wheat"));
  assert.equal(at(mp(2, 64, 2)).getProperties().age, 0);
});

test("sustainable food precedes an exploration plan when stock is low and a pair can breed", () => {
  const { g, items } = followupGame();
  items.push({ name: "wheat_seeds", count: 2 });
  g.bot.entities = { 1: { id: 1, name: "chicken", position: mp(2, 64, 2) }, 2: { id: 2, name: "chicken", position: mp(3, 64, 2) } };
  const memory = { actions: {}, plan: { items: [{ cat: "principal", text: "Explore", actions: ["explorar"] }] } };
  assert.equal(nextAuto(g.bot, [], memory), "criar");
  assert.equal(nextAuto(g.bot, ["criar"], memory), "explorar");
});

test("boat crafting converts matching logs even when mixed planks already exceed five", async () => {
  const { g, items } = followupGame();
  items.push({ name: "oak_planks", count: 4 }, { name: "birch_planks", count: 4 }, { name: "birch_log", count: 1 });
  Object.assign(g.bot.registry.itemsByName, { oak_boat: { id: 1 }, birch_boat: { id: 2 }, birch_planks: { id: 3 } });
  g._table = async () => ({ name: "crafting_table" });
  g._craft = async name => {
    if (name === "birch_planks") { items[2].count--; items[1].count += 4; return true; }
    assert.equal(name, "birch_boat");
    assert.ok(items[1].count >= 5); items[1].count -= 5;
    items.push({ name, count: 1 }); return true;
  };
  assert.equal((await g._boat())?.name, "birch_boat");
});

test("boat sailing steers, dismounts and recovers the boat without leaking listeners", async t => {
  const { g, items, events } = followupGame();
  const b = g.bot, emitter = new EventEmitter(), client = new EventEmitter();
  b.on = emitter.on.bind(emitter); b.off = emitter.off.bind(emitter);
  b._client = client;
  const boat = { name: "oak_boat", position: mp(3, 64, 2), isValid: true };
  boat.position.clone = () => mp(boat.position.x, boat.position.y, boat.position.z);
  boat.position.set = (x, y, z) => Object.assign(boat.position, { x, y, z });
  items.push({ name: "oak_boat", count: 1 });
  b.findBlock = () => ({ name: "water", position: mp(3, 63, 2) });
  b.blockAt = p => ({ position: p.floored(), name: p.y < 64 ? "water" : "air", boundingBox: "empty" });
  b.activateItem = () => emitter.emit("entitySpawn", boat);
  b.mount = e => { b.vehicle = e; };
  b.moveVehicle = (left, forward) => events.push(`steer:${left},${forward}`);
  b.dismount = () => { events.push("dismount"); b.vehicle = null; b.entity.position = boat.position.clone(); };
  b.attack = async () => { events.push("recover"); boat.isValid = false; };
  client.write = (name, packet) => {
    if (name === "player_input" && packet.inputs.shift) {
      events.push("dismount"); b.vehicle = null; b.entity.position = boat.position.clone();
    }
  };
  let now = 10000;
  t.mock.method(Date, "now", () => now);
  const nativeTimeout = globalThis.setTimeout;
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    if (ms === 3000) return nativeTimeout(fn, ms);
    return nativeTimeout(() => { now += ms; fn(); }, 0);
  });
  assert.equal(await g._rowTo(mp(12, 64, 2)), true);
  assert.ok(events.includes("steer:0,1"));
  assert.ok(events.indexOf("dismount") < events.indexOf("recover"));
  assert.equal(client.listenerCount("vehicle_move"), 0);
  assert.equal(emitter.listenerCount("entitySpawn"), 0);
  assert.equal(g._toShore, false);
});

test("unstuck leaves the house through the door before considering a dug escape", async () => {
  const { g, put } = followupGame();
  g.current.name = "explorar";
  g.memory.house = { x: 0, y: 64, z: 0 };
  g.bot.entity.position = mp(2, 64, 2);
  for (const [x, z] of [[1, 2], [3, 2], [2, 1], [2, 3]]) {
    put(mp(x, 64, z), "cobblestone"); put(mp(x, 65, z), "cobblestone");
  }
  put(mp(2, 66, 2), "cobblestone");
  g._climbOut = async () => assert.fail("do not dig a house escape");
  let left = false;
  g._salirDeCasa = async () => { left = true; return true; };
  await g._unstuck();
  assert.equal(left, true);
});

test("farming waits for Paper's farmland update before recording and planting", async t => {
  const { g, items, put, at } = followupGame();
  items.push({ name: "stone_hoe", count: 1 }, { name: "carrot", count: 2 });
  put(mp(3, 63, 2), "water"); put(mp(2, 63, 2), "grass_block");
  g.bot.findBlock = () => at(mp(3, 63, 2));
  g.bot.activateBlock = async b => { setTimeout(() => put(b.position, "farmland"), 10); };
  assert.equal((await g._granja()).ok, true);
  assert.equal(at(mp(2, 64, 2)).name, "carrots");
  assert.equal(g.memory.farm.plots.length, 1);
});

test("farming crafts bread with three wheat and a crafting table", async () => {
  const { g, items } = followupGame();
  items.push({ name: "wheat", count: 6 });
  const table = { name: "crafting_table" };
  g._table = async () => table;
  g._craft = async (name, at) => {
    assert.equal(name, "bread"); assert.equal(at, table);
    items[0].count -= 3; items.push({ name: "bread", count: 1 }); return true;
  };
  assert.equal((await g._granja()).ok, true);
  assert.equal(items[0].count, 0);
  assert.equal(items.filter(i => i.name === "bread").length, 2);
});


test("boat spawn timeout removes its listener and returns control to walking", async t => {
  const { g, items, put } = followupGame();
  const emitter = new EventEmitter(), b = g.bot;
  b.on = emitter.on.bind(emitter); b.off = emitter.off.bind(emitter);
  b.findBlock = () => ({ name: "water", position: mp(3, 63, 2) });
  for (let x = 2; x <= 4; x++) for (let z = 1; z <= 3; z++) put(mp(x, 63, z), "water");
  items.push({ name: "oak_boat", count: 1 });
  b.activateItem = () => {};
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.equal(await g._rowTo(mp(60, 64, 2)), false);
  assert.equal(emitter.listenerCount("entitySpawn"), 0);
  assert.equal(g._toShore, false);
});

function launchBoatGame() {
  const f = followupGame(), { g, put, at, items } = f, b = g.bot, emitter = new EventEmitter();
  const water = mp(3, 63, 2);
  for (let x = 0; x <= 5; x++) for (let z = 0; z <= 4; z++) put(mp(x, 63, z), "water", { level: 0 });
  b.findBlock = () => at(water);
  b.on = emitter.on.bind(emitter); b.off = emitter.off.bind(emitter);
  items.push({ name: "birch_boat", count: 1 });
  return { ...f, b, emitter, water };
}

test("followup boat: uses the item at the source surface without activateBlock resetting the aim", async t => {
  const { g, b, emitter, water, events } = launchBoatGame();
  let aim, mounted = 0, uses = 0;
  b.lookAt = async p => { aim = p; };
  b.activateBlock = async () => assert.fail("activateBlock resets aim to the center of the water block");
  b.placeEntity = async () => assert.fail("4.39 waits for boat instead of birch_boat and sends incomplete use_item");
  b.activateItem = () => {
    uses++;
    assert.deepEqual(aim, mp(3.5, 63 + 8 / 9, 2.5));
    emitter.emit("entitySpawn", { name: "birch_boat", position: water.offset(0.5, 1, 0.5), isValid: true });
  };
  g._mountBoat = async () => { mounted++; g.current = { name: "respirar" }; return false; };
  t.mock.method(globalThis, "setTimeout", () => ({}));
  assert.equal(await g._rowTo(mp(60, 64, 2)), false);
  assert.equal(uses, 1); assert.equal(mounted, 1); assert.equal(emitter.listenerCount("entitySpawn"), 0);
  assert.ok(events.some(s => /objetivo water.*3,63,2.*activateItem birch_boat/.test(s)));
});

test("followup boat: rejects distant, stale, covered, flowing or occluded water before consuming an item", async () => {
  for (const reason of ["far below", "stale", "covered", "flowing", "occluded", "cancelled equip", "cancelled aim", "water changed"]) {
    const { g, b, put, at, items, water } = launchBoatGame();
    if (reason === "far below") { b.entity.position = mp(2, 119, 2); g._approachBoat = async () => true; }
    if (reason === "stale") { b.findBlock = () => ({ name: "water", position: water }); put(water, "air"); }
    if (reason === "covered") put(water.offset(0, 1, 0), "stone");
    if (reason === "flowing") put(water, "water", { level: 4 });
    if (reason === "occluded") put(mp(2, 64, 2), "stone");
    const equip = b.equip;
    b.equip = async item => { await equip(item); if (reason === "cancelled equip") g.current = { name: "respirar" }; };
    b.lookAt = async () => {
      if (reason === "cancelled aim") g.current = { name: "respirar" };
      if (reason === "water changed") put(water, "dirt");
    };
    b.activateBlock = b.activateItem = () => assert.fail(`must not place on ${reason}`);
    assert.equal(await g._rowTo(mp(60, 64, 2)), false, reason);
    assert.equal(items[0].count, 1, reason);
  }
});

test("followup door: crafts oak from available oak logs even with more mixed planks", async () => {
  const { g, items } = followupGame();
  g.bot.registry.blocksByName.crafting_table = { id: 1 }; g.bot.findBlock = () => ({ name: "crafting_table" });
  items.push({ name: "birch_planks", count: 12 }, { name: "oak_log", count: 2 });
  const made = []; g._craft = async name => {
    made.push(name);
    if (name === "oak_planks") { items[1].count--; const stack = items.find(i => i.name === name); if (stack) stack.count += 4; else items.push({ name, count: 4 }); }
    return true;
  };
  assert.equal(await g._craftFurniture("door"), true);
  assert.deepEqual(made, ["oak_planks", "oak_planks", "oak_door"]);
});

test("followup boat: spawn timeout distinguishes inventory retention from an item lost without an entity", async t => {
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  for (const consumed of [false, true]) {
    const { g, b, items, events, emitter } = launchBoatGame();
    b.activateBlock = async () => {};
    b.activateItem = () => { if (consumed) items[0].count = 0; };
    assert.equal(await g._rowTo(mp(60, 64, 2)), false);
    const log = events.filter(s => /bote:/.test(s)).join("\n");
    assert.match(log, consumed ? /sin entidad.*ítem.*(?:gastado|ausente)/ : /ítem.*inventario/);
    assert.doesNotMatch(log, /conservado en el mundo/);
    assert.equal(emitter.listenerCount("entitySpawn"), 0);
  }
});

test("farming obtains seeds from grass before planting and leaves the house footprint alone", async () => {
  const { g, items, put, at } = followupGame();
  items.push({ name: "stone_hoe", count: 1 });
  g.memory.house = { x: 0, y: 64, z: 0, done: true };
  put(mp(0, 64, 2), "oak_door", { open: false });
  put(mp(2, 63, 2), "dirt");
  put(mp(-2, 63, 2), "dirt"); put(mp(-3, 63, 2), "water"); put(mp(-2, 64, 1), "short_grass");
  Object.assign(g.bot.registry.blocksByName, { short_grass: { id: 8 }, water: { id: 9 } });
  g.bot.findBlocks = () => [mp(-2, 64, 1)];
  g.bot.findBlock = ({ matching }) => matching.includes(9) ? at(mp(-3, 63, 2)) : at(mp(-2, 64, 1));
  const dig = g.bot.dig;
  g.bot.dig = async b => { await dig(b); items.push({ name: "wheat_seeds", count: 2 }); };
  assert.equal(mining.ACTIONS.granja.can(g.bot), true);
  assert.equal((await g._granja()).ok, true);
  assert.equal(at(mp(-2, 64, 2)).name, "wheat");
  assert.equal(at(mp(2, 63, 2)).name, "dirt");
});

test("minar stops offering surplus stone without exposed ores and coal plans choose depth or caves", () => {
  const { g, inventory, world } = miningGame();
  g.bot.nyraMemory = g.memory;
  inventory.push({ name: "cobblestone", count: 74 }, { name: "torch", count: 16 });
  world.put(mp(2), "coal_ore", { 2: true }); // buried: not visible
  assert.equal(mining.ACTIONS.minar.can(g.bot), false);
  const memory = { actions: {}, plan: { items: [{ text: "Buscar carbón", cat: "principal", actions: ["minar"] }] } };
  assert.equal(nextAuto(g.bot, [], memory), "profundo");
  g.bot.health = 10;
  assert.equal(nextAuto(g.bot, [], memory), "explorar");
  world.put(mp(2, 17), "air");
  assert.equal(mining.ACTIONS.minar.can(g.bot), true);
  assert.equal(nextAuto(g.bot, [], memory), "minar");
});

test("two empty mining attempts suppress further mining at the same location even through a plan", async () => {
  const { g } = miningGame();
  g.bot.nyraMemory = g.memory;
  g._step = async () => false;
  await g._minar(); await g._minar();
  assert.equal(mining.ACTIONS.minar.can(g.bot), false);
  const memory = { ...g.memory, plan: { items: [{ text: "Piedra", cat: "principal", actions: ["minar"] }] } };
  assert.notEqual(nextAuto(g.bot, [], memory), "minar");
  g.bot.entity.position = mp(20);
  assert.equal(mining.ACTIONS.minar.can(g.bot), true);
});

test("hunting and hostile selection reject mobs on another cave level", async () => {
  const { g, put } = followupGame();
  g.bot.entity.position = mp(85, 51, 189);
  const pig = { id: 1, name: "pig", position: mp(85, 77, 189), isValid: true };
  const zombie = { id: 2, name: "zombie", position: mp(85, 69, 189), isValid: true };
  const mobs = [pig, zombie];
  g.bot.nearestEntity = f => mobs.find(f) || null;
  put(mp(85, 52, 189), "air");
  g.bot.blockAt = caveBlocks(g.bot);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
  assert.equal(mining.ACTIONS.pelear.can(g.bot), false);
  g._fight = async () => assert.fail("must not chase a mob through a cave ceiling");
  assert.equal((await g._cazar()).ok, false);
  assert.equal((await g._pelear(zombie)).ok, false);
  pig.position = mp(85, 57, 189); surplusHerd(g.bot, pig);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), true);
  assert.equal(mining.mobReachable(g.bot, zombie), false);
});

test("air escape decisions find reachable surfaces, break a ceiling and avoid lava or bedrock", () => {
  const { g, put } = followupGame();
  g.bot.entity.position = mp(85, 55, 189);
  g.bot.entity.isInWater = true; g.bot.oxygenLevel = 7;
  const head = mp(85, 56, 189);
  for (let y = 55; y <= 58; y++) put(mp(85, y, 189), "water");
  assert.equal(mining.airEscapeDecision(g.bot).kind, "surface");
  put(head.offset(0, 1, 0), "stone");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(head.offset(x, 0, z), "stone");
  assert.equal(mining.airEscapeDecision(g.bot).kind, "dig");
  assert.deepEqual(mining.airEscapeDecision(g.bot).target, head.offset(0, 1, 0));
  put(head.offset(0, 1, 0), "bedrock");
  put(head.offset(1, 0, 0), "lava");
  assert.notEqual(mining.airEscapeDecision(g.bot).target?.toString(), head.offset(1, 0, 0).toString());
  g.bot.oxygenLevel = 20;
  assert.equal(mining.airEscapeDecision(g.bot).kind, "safe");
});

test("reserve kit keeps best gear and bounded supplies while storing spares and surplus", () => {
  const items = [
    ["wooden_pickaxe", 1], ["iron_pickaxe", 1], ["iron_sword", 1], ["stone_axe", 1],
    ["cobblestone", 74], ["cobbled_deepslate", 20], ["oak_log", 20], ["oak_planks", 40],
    ["coal", 30], ["torch", 40], ["bread", 18], ["raw_iron", 24], ["iron_ingot", 12], ["white_wool", 8],
  ].map(([name, count]) => ({ name, count }));
  const plan = mining.reserveKit(items);
  const count = (list, name) => list.filter(e => e.item.name === name).reduce((n, e) => n + e.count, 0);
  assert.equal(count(plan.carry, "iron_pickaxe"), 1);
  assert.equal(count(plan.store, "wooden_pickaxe"), 1);
  assert.equal(count(plan.carry, "cobblestone") + count(plan.carry, "cobbled_deepslate"), 32);
  assert.equal(count(plan.store, "cobblestone"), 42);
  assert.equal(count(plan.carry, "bread"), 8);
  assert.equal(count(plan.store, "raw_iron"), 0); assert.equal(count(plan.carry, "raw_iron"), 24); // se funde, no se guarda
  assert.equal(count(plan.carry, "iron_ingot"), 12); // el hierro es el camino: no se guarda
  assert.equal(count(plan.store, "white_wool"), 8);
  assert.equal(count(plan.carry, "oak_log"), 8);
  assert.equal(count(plan.carry, "oak_planks"), 16);
  assert.equal(count(plan.carry, "coal"), 8);
});

test("withdrawal after death builds a kit rather than emptying the reserve or duplicating gear", () => {
  const stock = [["wooden_pickaxe", 1], ["iron_pickaxe", 1], ["iron_sword", 1], ["bread", 24], ["cobblestone", 64], ["iron_chestplate", 1]]
    .map(([name, count]) => ({ name, count }));
  const plan = mining.reserveWithdrawal([], stock);
  const names = plan.map(e => e.item.name);
  assert.ok(names.includes("iron_pickaxe") && names.includes("iron_chestplate"));
  assert.ok(!names.includes("wooden_pickaxe"));
  assert.equal(plan.find(e => e.item.name === "bread").count, 8);
  assert.equal(plan.find(e => e.item.name === "cobblestone").count, 32);
  const carried = [{ name: "diamond_pickaxe", count: 1 }, { name: "bread", count: 8 }];
  assert.deepEqual(mining.reserveWithdrawal(carried, stock).filter(e => /pickaxe|bread/.test(e.item.name)).map(e => e.item.name), ["iron_pickaxe"], "one mining backup, no extra food or inferior wooden pick");
});

test("global air guard preempts mining even during shore recovery and ignores repeated breath events", async () => {
  const { g, put } = followupGame();
  const emitter = new EventEmitter(), b = g.bot;
  b.on = emitter.on.bind(emitter); b.off = emitter.off.bind(emitter);
  b.entity.isInWater = true; b.oxygenLevel = 8;
  put(mp(1, 65, 2), "water");
  const oldJob = g.current = { name: "profundo" };
  g._toShore = true;
  let resolve, rescues = 0;
  g._run = async name => { assert.equal(name, "respirar"); rescues++; await new Promise(r => { resolve = r; }); };
  b.setControlState = () => {};
  g._installAirGuard(b);
  emitter.emit("breath"); emitter.emit("physicsTick"); emitter.emit("breath");
  assert.equal(oldJob.cancelled, true);
  assert.equal(rescues, 1);
  resolve(); await g._airTask;
});

test("air rescue keeps jumping, digs a blocking ceiling and exits when oxygen recovers", async t => {
  const { g, put, events } = followupGame();
  g.current.name = "respirar";
  const b = g.bot, head = mp(1, 65, 2);
  b.entity.isInWater = true; b.oxygenLevel = 6;
  put(head, "water"); put(head.offset(0, 1, 0), "stone");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(head.offset(x, 0, z), "stone");
  b.setControlState = (name, value) => events.push(`${name}:${value}`);
  const dig = b.dig;
  b.dig = async blk => { await dig(blk); b.oxygenLevel = 20; };
  assert.equal((await g._respirar()).ok, true);
  assert.ok(events.includes("jump:true"));
  assert.ok(events.includes("dig:stone"));
});

test("open-water rescue immediately swims up toward the nearest dry shore without pathfinding", async t => {
  const { g, put, events } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.entity.position = mp(19, 60, 162); b.entity.isInWater = true;
  b.entity.metadata = { 1: 150 }; b.oxygenLevel = 20;
  b.blockAt = p => p.y < 64 ? { name: "water", boundingBox: "empty", position: p.floored() } : { name: "air", boundingBox: "empty", position: p.floored() };
  const shore = { name: "stone", boundingBox: "block", position: mp(22, 63, 162) };
  const at = b.blockAt; b.blockAt = p => p.floored().equals(shore.position) ? shore : at(p);
  const controls = new Map(); b.setControlState = (name, state) => controls.set(name, state);
  b.clearControlStates = () => controls.clear();
  b.findBlock = ({ matching }) => { assert.equal(controls.get("jump"), true, "start ascending before searching"); assert.equal(matching(shore), true); return shore; };
  b.pathfinder.goto = () => assert.fail("liquidCost=100 cannot delay emergency swimming");
  b.dig = () => assert.fail("open water needs swimming, not excavation");
  g._fillAt = () => assert.fail("do not build a pillar during the first reaction");
  const looked = []; b.lookAt = async p => { looked.push(p); };
  let now = 0, ticks = 0; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    assert.ok(ms <= 400); assert.equal(controls.get("jump"), true);
    assert.equal(controls.get("forward"), true, "swim toward shore, not only a vertical BFS waypoint");
    assert.notEqual(controls.get("sneak"), true);
    if (ms <= 200) assert.notEqual(controls.get("sprint"), true);
    now += ms; ticks++; b.entity.position = b.entity.position.offset(0.1, 0.4, 0);
    if (b.entity.position.y >= 64) b.entity.metadata[1] = 270;
    queueMicrotask(fn); return {};
  });
  assert.equal((await g._respirar()).ok, true);
  assert.ok(ticks > 1); assert.ok(looked.every(p => p.x === 22.5 && p.y > 62));
  assert.ok(events.some(s => /aire:.*nado/.test(s)), "log the first reaction and its progress");
});

test("stalled open-water rescue pulses Paper shift for a ghost boat and escalates within three seconds", async t => {
  const { g, put, events } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.version = "1.21.4"; b.entity.id = 7; b.oxygenLevel = 5;
  const start = b.entity.position.clone(), head = start.offset(0, 1, 0);
  for (let y = 0; y <= 5; y++) put(start.offset(0, y, 0), "water");
  const controls = new Map(), packets = [];
  b.setControlState = (name, state) => controls.set(name, state); b.clearControlStates = () => controls.clear();
  b._client = { write: (name, packet) => packets.push([name, packet]) };
  let now = 1000, dugAt;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    now += ms;
    // Cannot ascend; a low ceiling comes into view before the fallback.
    if (now >= 3500) {
      put(head.offset(0, 1, 0), "stone");
      for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(head.offset(x, 0, z), "stone");
    }
    queueMicrotask(fn); return {};
  });
  b.dig = async block => { dugAt = now; put(block.position, "air"); b.oxygenLevel = 20; };
  assert.equal((await g._respirar()).ok, true);
  assert.ok(packets.some(([name, p]) => name === "entity_action" && p.actionId === 0), "unknown mounting still needs real Paper shift");
  assert.ok(packets.some(([name, p]) => name === "entity_action" && p.actionId === 1), "release shift to avoid sinking");
  assert.ok(dugAt <= 4000, "bounded swimming phase must yield to ceiling escape");
  assert.ok(events.some(s => /aire:.*nado/.test(s)));
});

test("cancelled emergency swimming leaves the replacement action's controls untouched", async () => {
  const { g, put } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.oxygenLevel = 5;
  put(mp(1, 65, 2), "water"); put(mp(1, 66, 2), "water");
  put(mp(5, 63, 2), "stone");
  b.findBlock = () => b.blockAt(mp(5, 63, 2));
  const replacement = { name: "escapar" }, controls = [];
  b.setControlState = (name, state) => controls.push([name, state]);
  b.clearControlStates = () => controls.push(["clear"]);
  b.lookAt = async () => { g.current = replacement; controls.length = 0; };
  await g._respirar();
  assert.equal(g.current, replacement); assert.deepEqual(controls, []);
});

test("air escape locates the actual submerged head at fractional height before opening its ceiling", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.position = mp(19.5, 60.7, 162.5); b.entity.metadata = { 1: 75 };
  const head = mp(19, 62, 162);
  put(head, "water"); put(head.offset(0, 1, 0), "stone");
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) put(head.offset(x, 0, z), "stone");
  const decision = mining.airEscapeDecision(b);
  assert.equal(decision.kind, "dig", "air beside the neck does not let the submerged head breathe");
  assert.deepEqual(decision.target, mp(19, 63, 162));
});

test("running an air rescue cannot be blocked by the normal vehicle-exit prerequisite", async t => {
  const { g } = followupGame(); g.current = null;
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  g._leaveVehicle = async () => false; // Paper has not acknowledged the mount yet.
  let rescued = false;
  g._respirar = async () => { rescued = true; return { ok: true }; };
  g._eat = async () => {}; g._equipArmor = async () => {}; g._scheduleAuto = () => {};
  await g._run("respirar");
  assert.equal(rescued, true, "emergency swimming must take control before waiting for a normal dismount");
});

test("chest actions store surplus, refresh snapshots, close windows and restock before crafting", async () => {
  const { g, items, put, at } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"], done: true };
  const p = mp(3, 64, 3); put(p, "chest");
  g.bot.entity.position = mp(2, 64, 2);
  items.push({ name: "cobblestone", type: 1, count: 74 }, { name: "bread", type: 2, count: 16 });
  const stock = [], window = {
    inventoryStart: 27, slots: Array(63).fill(null),
    containerItems: () => stock, close: async () => { closed++; },
    deposit: async (type, meta, count) => {
      const item = items.find(i => i.type === type && i.count >= count); assert.ok(item);
      item.count -= count; stock.push({ ...item, count });
    },
    withdraw: async (type, meta, count) => {
      const item = stock.find(i => i.type === type && i.count >= count); assert.ok(item);
      item.count -= count; items.push({ ...item, count });
    },
  };
  let closed = 0;
  g.bot.openContainer = async block => { assert.equal(block, at(p)); return window; };
  g.current.name = "guardar";
  assert.equal((await g._guardar()).ok, true);
  assert.equal(items[0].count, 32); assert.equal(items[1].count, 8);
  assert.equal(g.memory.chest.items.find(i => i.name === "cobblestone").count, 42);
  assert.equal(closed, 1);
  items.length = 0; g.memory.restock = true;
  assert.equal(nextAuto(g.bot, [], g.memory), "retirar");
  g.current.name = "retirar";
  assert.equal((await g._retirar()).ok, true);
  assert.equal(items.find(i => i.name === "cobblestone").count, 32);
  assert.equal(g.memory.chest.items.find(i => i.name === "cobblestone").count, 10);
  assert.equal(closed, 2);
  assert.equal(g.memory.restock, false);
  assert.match(g.context(), /cofre.*10 cobblestone/i);
});

test("withdrawal leaves non-kit treasures and worn duplicate armor in the chest", () => {
  const worn = [{ name: "iron_chestplate", count: 1 }];
  const stored = [{ name: "iron_chestplate", count: 1 }, { name: "wheat_seeds", count: 64 }, { name: "redstone", count: 64 }];
  assert.deepEqual(mining.reserveWithdrawal([], stored, worn), [{ item: stored[1], count: 16 }]);
  assert.equal(mining.reserveKit([{ name: "iron_chestplate", count: 1 }], worn).store.length, 1);
});

test("chest deposits select the spare equipment slot even for two identical item types", async () => {
  const { g, put, items } = followupGame();
  g.current.name = "guardar"; g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  put(mp(3, 64, 3), "chest");
  const best = { name: "iron_pickaxe", type: 1, slot: 9, count: 1, maxDurability: 250, durabilityUsed: 0 };
  const spare = { ...best, slot: 10, durabilityUsed: 100 };
  const backup = { ...best, slot: 11, durabilityUsed: 50 };
  items.push(best, spare, backup);
  const stock = [], win = { inventoryStart: 27, inventoryEnd: 63, containerItems: () => stock, close: async () => {} };
  g.bot.openContainer = async () => win;
  g.bot.transfer = async options => {
    assert.equal(options.window, win); assert.equal(options.sourceStart, 28); assert.equal(options.sourceEnd, 29);
    assert.equal(options.destStart, 0); assert.equal(options.destEnd, 27);
    items.splice(items.indexOf(spare), 1); stock.push({ ...spare, slot: 0 });
  };
  assert.equal((await g._guardar()).ok, true);
  assert.deepEqual(items, [best, backup]);
  assert.equal(g.memory.chest.items[0].durabilityUsed, 100);
});

test("a failed chest transfer still snapshots actual contents and closes the window", async () => {
  const { g, put, items } = followupGame();
  g.current.name = "guardar"; g.memory.house = { x: 0, y: 64, z: 0, furniture: ["chest"] };
  put(mp(3, 64, 3), "chest"); items.push({ name: "coal", type: 1, count: 30 });
  let closed = 0;
  g.bot.openContainer = async () => ({ inventoryStart: 27, slots: Array(63).fill(null),
    containerItems: () => [{ name: "bread", type: 2, count: 7 }], close: async () => { closed++; },
    deposit: async () => { throw new Error("transaction rejected"); } });
  assert.equal((await g._guardar()).ok, false);
  assert.equal(items[0].count, 30); assert.equal(g.memory.chest.items[0].count, 7); assert.equal(closed, 1);
  assert.ok(g.memory.chest.retryAfter > Date.now());
});

test("a full chest expands with eight matching planks and matching orientation without breaking furniture", async () => {
  const { g, put, at, items } = followupGame();
  const p = mp(3, 64, 3), next = mp(3, 64, 2);
  g.memory.house = { x: 0, y: 64, z: 0 };
  put(p, "chest", { type: "single", facing: "west" }); put(next.offset(0, -1, 0), "cobblestone");
  items.push({ name: "oak_planks", count: 12 });
  g._table = async () => ({ name: "crafting_table" });
  g._craft = async (name, table) => { assert.equal(name, "chest"); assert.ok(table); items[0].count -= 8; items.push({ name: "chest", count: 1 }); return true; };
  g.bot._placeBlockWithOptions = async (ground, face, options) => {
    assert.deepEqual(ground.position, next.offset(0, -1, 0)); assert.equal(options.forceLook, "ignore");
    put(next, "chest", { type: "left", facing: "west" }); put(p, "chest", { type: "right", facing: "west" });
  };
  assert.equal(await g._expandHomeChest(p), true);
  assert.equal(items[0].count, 4); assert.equal(at(next).name, "chest");
});

test("chest reserve is visible to the AI planner with guardar and retirar available", async () => {
  const { g } = followupGame();
  g.memory.chest = { pos: { x: 3, y: 64, z: 3 }, items: [{ name: "iron_pickaxe", count: 1 }] };
  let prompt;
  g.onPlan = async text => { prompt = text; return '{"plan":[{"texto":"Reequiparme","acciones":["retirar"]}]}'; };
  await g._replan("moriste", true);
  assert.match(prompt, /Reserva.*1 iron_pickaxe/);
  assert.match(prompt, /- guardar:/); assert.match(prompt, /- retirar:/);
  assert.deepEqual(g.memory.plan.items[0].actions, ["retirar"]);
});

test("cave hunting also rejects a sunlit surface animal less than six blocks higher", () => {
  const { g } = followupGame();
  const pig = { name: "pig", position: mp(1, 69, 2) };
  g.bot.blockAt = caveBlocks(g.bot, p => p.y > 68 ? 15 : 0);
  assert.equal(mining.mobReachable(g.bot, pig), false);
});

test("cancelled shore swimming cannot overwrite the air rescue controls", async () => {
  const { g, events } = followupGame();
  g.bot.entity.isInWater = true;
  g.bot.findBlock = () => ({ position: mp(10, 63, 2) });
  g.bot.setControlState = (name, value) => events.push(`${name}:${value}`);
  g.bot.clearControlStates = () => events.push("clear");
  g.bot.lookAt = async () => { g.current = { name: "respirar" }; events.push("rescue-started"); };
  await g._swimToShore();
  assert.deepEqual(events, ["rescue-started"]);
});

test("cancelled retracing cannot overwrite the air rescue controls", async () => {
  const { g, events, put } = followupGame();
  put(mp(0, 63, 2), "stone");
  g.bot.setControlState = (name, value) => events.push(`${name}:${value}`);
  g.bot.clearControlStates = () => events.push("clear");
  g.bot.lookAt = async () => { g.current = { name: "respirar" }; events.push("rescue-started"); };
  assert.equal(await g._retrace([mp(0, 64, 2)]), false);
  assert.deepEqual(events, ["rescue-started"]);
});

test("equipping recovered reserve armor never downgrades armor already worn", async () => {
  const { g, items } = followupGame();
  items.push({ name: "iron_chestplate", count: 1 });
  g.bot.inventory.slots[6] = { name: "diamond_chestplate", count: 1 };
  const equips = [];
  g.bot.equip = async item => equips.push(item.name);
  await g._equipArmor();
  assert.deepEqual(equips, []);
});

test("reserve keeps cooked food first and stores surplus raw meat", () => {
  const plan = mining.reserveKit([{ name: "beef", count: 20 }, { name: "bread", count: 18 }, { name: "chicken", count: 12 }]);
  assert.equal(plan.carry.find(e => e.item.name === "bread").count, 8);
  assert.ok(!plan.carry.some(e => e.item.name === "beef" || e.item.name === "chicken"));
  assert.equal(plan.store.find(e => e.item.name === "beef").count, 20);
});

test("an air rescue cancelling unstuck prevents the old action from starting or touching inventory", async () => {
  const { g } = followupGame();
  const touched = [];
  g._unstuck = async () => { g.current.cancelled = true; g.current = { name: "respirar" }; };
  g._tirarBasura = async () => touched.push("inventory");
  g._minar = async () => touched.push("mining");
  await g._run("minar");
  assert.deepEqual(touched, []);
  assert.equal(g.current.name, "respirar");
});

test("shelter travel accepts beds through 150 blocks with a distance-based walking budget", () => {
  assert.ok(mining.shelterTravelBudget(51) >= 60000);
  assert.ok(mining.shelterTravelBudget(150) >= 150000);
  assert.equal(mining.shelterTravelBudget(151), 0);
});

test("an unequipped bot really walks to a bed 51 or 150 blocks away", async () => {
  for (const distance of [51, 150]) {
    const { g, put } = followupGame();
    g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
    const bed = mp(1 + distance, 64, 2); put(bed, "red_bed");
    g.memory.bed = [bed.x, bed.y, bed.z];
    const trips = [];
    g._goto = async (p, ms) => { trips.push(ms); g.bot.entity.position = p; return true; };
    g.bot.sleep = async () => { g.bot.time.timeOfDay = 2000; };
    assert.equal((await g._dormirEnCama())?.ok, true);
    assert.equal(trips.length, 1); assert.ok(trips[0] >= 60000);
  }
});

test("night refuge walks 51 blocks to the house, uses the door and closes it", async () => {
  const { g, put, at } = followupGame();
  g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.memory.house = { x: 53, y: 68, z: 176, done: true };
  completeShelterHouse({ g, put });
  g.bot.entity.position = mp(2, 68, 176);
  const door = mp(53, 68, 178), bed = mp(55, 68, 177);
  put(door, "oak_door", { open: false }); put(bed, "red_bed");
  g.bot.pathfinder.goto = async goal => { g.bot.entity.position = mp(goal.x, goal.y ?? 68, goal.z); };
  g.bot.findBlock = () => at(bed);
  g.bot.sleep = async () => { g.bot.time.timeOfDay = 2000; };
  const trips = [], goto = g._goto.bind(g);
  g._goto = async (p, ms) => { trips.push(ms); return goto(p, ms); };
  assert.equal((await g._dormirEnCasa())?.ok, true);
  assert.ok(trips[0] >= 60000);
  assert.equal(at(door).getProperties().open, false);
  assert.equal(g.bot.entity.position.x, 54);
});

test("failed night refuge keeps priority over surface work and loot recovery until safe", () => {
  const bot = nightBot({ names: [], worn: {} });
  bot.nyraMemory.shelterFailedAt = Date.now();
  bot.nyraMemory.bed = [51, 64, 0]; bot.nyraBedFailAt = Date.now();
  bot.nyraDeath = { pos: new BedPosition(2, 64, 0), at: Date.now() };
  const memory = { actions: {}, plan: { items: [{ cat: "principal", text: "Talar", actions: ["madera", "cazar", "explorar"] }] } };
  assert.equal(nextAuto(bot, ["refugio", "refugio"], memory), "refugio");
  bot.entity.position = mp(bot.entity.position.x, bot.entity.position.y, bot.entity.position.z);
  bot.blockAt = caveBlocks(bot); // el refugio fallido no habilita tareas por pararse bajo un saliente
  assert.equal(nextAuto(bot, ["refugio", "refugio"], memory), "refugio");
  bot.time.timeOfDay = 6000;
  assert.notEqual(nextAuto(bot, [], memory), "refugio");
});

test("unarmed combat flees and witches require an iron sword or better and at least sixteen HP", async () => {
  const { g, items } = followupGame();
  const zombie = { name: "zombie", position: mp(2, 64, 2), isValid: true };
  const witch = { ...zombie, name: "witch" };
  g.bot.nearestEntity = f => [zombie].find(f) || null;
  assert.equal(mining.ACTIONS.pelear.can(g.bot), false);
  const fled = [];
  g._escapar = async mob => { fled.push(mob.name); return { ok: true }; };
  g._fight = async () => assert.fail("unarmed bot must flee");
  await g._pelear(zombie);
  assert.deepEqual(fled, ["zombie"]);
  items.push({ name: "iron_sword", count: 1 });
  g.bot.health = 15; assert.equal(g._shouldFlee(witch), true);
  g.bot.health = 16; assert.equal(g._shouldFlee(witch), false);
  items[0].name = "stone_sword"; g.bot.health = 20;
  assert.equal(g._shouldFlee(witch), true);
});

test("recovery preserves the death marker and stays home when the killer could remain and no weapon is carried", async () => {
  const { g, items } = followupGame();
  g.current.name = "recuperar"; g._lastHitBy = "witch";
  g.bot.nyraLastHitBy = "witch";
  const death = g.bot.nyraDeath = { pos: mp(15, 64, 2), at: Date.now(), by: "witch" };
  g.memory.lastDeath = { pos: [15, 64, 2], at: death.at, by: "witch" };
  assert.equal(mining.ACTIONS.recuperar.can(g.bot), false);
  let trips = 0;
  g._goto = async () => { trips++; return true; };
  assert.equal((await g._recuperar()).ok, false);
  assert.equal(trips, 0); assert.equal(g.bot.nyraDeath, death);
  items.push({ name: "iron_sword", count: 1 }); g.bot.health = 16;
  assert.equal(mining.ACTIONS.recuperar.can(g.bot), true);
  g.bot.health = 10; assert.equal(mining.ACTIONS.recuperar.can(g.bot), false);
});

test("unsafe water refuge moves to dry ground and gathers dirt before digging and covering", async () => {
  const { g, put, at, items, events } = followupGame();
  const b = g.bot, shore = mp(8, 64, 2);
  g.current.name = "refugio"; b.time.timeOfDay = 14000;
  b.waitForChunksToLoad = async () => {};
  b.entity.isInWater = true;
  for (let y = 60; y <= 65; y++) put(mp(1, y, 2), "water");
  for (let y = 60; y <= 63; y++) {
    put(mp(8, y, 2), "dirt"); at(mp(8, y, 2)).diggable = true;
    put(mp(9, y, 2), "dirt"); at(mp(9, y, 2)).diggable = true;
  }
  const dirt = [mp(10, 63, 2), mp(10, 63, 3), mp(11, 63, 2), mp(11, 63, 3)];
  for (const p of dirt) { put(p, "dirt"); at(p).diggable = true; }
  const floors = [shore.offset(0, -1, 0), ...dirt];
  b.findBlocks = ({ maxDistance }) => maxDistance >= 16 ? floors : dirt;
  b.registry.blocksByName.dirt = { id: 1 };
  g._goto = async p => { events.push(`walk:${p}`); b.entity.position = p; b.entity.isInWater = false; return true; };
  const dig = b.dig;
  b.dig = async block => {
    assert.equal(b.entity.isInWater, false, "never dig while still over water");
    await dig(block);
    const i = items.find(i => i.name === "dirt"); if (i) i.count++; else items.push({ name: "dirt", count: 1 });
    if (block.position.x === b.entity.position.x && block.position.z === b.entity.position.z && block.position.y === b.entity.position.y - 1)
      b.entity.position = b.entity.position.offset(0, -1, 0);
  };
  const place = b.placeBlock;
  b.placeBlock = async (block, face) => { await place(block, face); b.time.timeOfDay = 2000; };
  g._climbOut = async top => { b.entity.position.y = top.y; };
  assert.equal((await g._refugio()).ok, true);
  assert.equal(events[0], "walk:8,64,2");
  assert.ok(events.filter(e => e === "dig:dirt").length >= 4);
  assert.equal(at(mp(8, 63, 2)).boundingBox, "block", "pit is actually covered");
});

test("refuge never tries to box itself in over water when no dry landing is reachable", async () => {
  const { g, put } = followupGame();
  g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.bot.waitForChunksToLoad = async () => {};
  put(mp(1, 63, 2), "water");
  g._caja = async () => assert.fail("cannot build a shelter over unsafe water");
  const result = await g._refugio();
  assert.equal(result.ok, false);
  assert.equal(nextAuto(g.bot, ["refugio"], g.memory), "refugio");
});

test("unarmed escape starts immediately without trying to unstuck or manage inventory", async () => {
  const { g, events } = followupGame();
  g._unstuck = async () => events.push("unstuck");
  g._tirarBasura = async () => events.push("inventory");
  g._escapar = async mob => { events.push(`escape:${mob.name}`); return { ok: true }; };
  g._eat = g._equipArmor = g._scheduleAuto = async () => {};
  await g._run("pelear", { name: "witch", position: mp(2, 64, 2) });
  assert.deepEqual(events, ["escape:witch"]);
});

test("a failed shelter roof is not reported as a protected night", async t => {
  const { g, put, at, items } = followupGame();
  g.current.name = "refugio"; g.bot.time.timeOfDay = 14000;
  g.bot.waitForChunksToLoad = async () => {};
  items.push({ name: "dirt", count: 4 });
  for (let y = 60; y <= 63; y++) { put(mp(1, y, 2), "dirt"); put(mp(2, y, 2), "dirt"); }
  const dig = g.bot.dig;
  g.bot.dig = async block => { await dig(block); g.bot.entity.position = g.bot.entity.position.offset(0, -1, 0); };
  g.bot.placeBlock = async () => { throw new Error("server refused"); };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const result = await g._refugio();
  assert.equal(result.ok, false);
  assert.equal(at(mp(1, 63, 2)).name, "air");
  assert.equal(g._shelteredJob, undefined);
  assert.equal(nextAuto(g.bot, ["refugio"], g.memory), "refugio");
});

test("profundo needs light: no torches and no coal keeps it off even by day", () => {
  const dark = nightBot({ names: ["stone_pickaxe"], worn: {}, time: 6000 });
  assert.ok(!available(dark).includes("profundo"));
  const lit = nightBot({ names: ["stone_pickaxe", "coal", "coal", "stick", "stick"], worn: {}, time: 6000 });
  assert.ok(available(lit).includes("profundo"));
});

test("profundo counts craftable light, requiring both carbon and sticks", () => {
  for (const [torches, coal, sticks, allowed] of [[7, 0, 9, false], [0, 2, 0, false], [0, 2, 1, false], [0, 2, 2, true], [4, 1, 1, true], [8, 0, 0, true]]) {
    const b = nightBot({ names: ["stone_pickaxe"], time: 6000 });
    const items = [{ name: "stone_pickaxe", count: 1 }, { name: "torch", count: torches }, { name: "coal", count: coal }, { name: "stick", count: sticks }];
    b.inventory.items = () => items;
    assert.equal(mining.ACTIONS.profundo.can(b), allowed, JSON.stringify({ torches, coal, sticks }));
  }
});

test("profundo refuses a direct call or a failed torch craft before walking to old stairs", async () => {
  for (const carbon of [0, 2]) {
    const { g, inventory } = miningGame(undefined, "profundo");
    inventory.find(i => i.name === "torch").count = 0;
    inventory.push({ name: "coal", count: carbon }, { name: "stick", count: 2 });
    g.memory.mine = { top: [0, 52, 0], trail: [[0, 52, 0]], bottom: [0, 23, 0] };
    g._craft = async () => false;
    g._goto = g._step = async () => assert.fail("no descent without eight real torches");
    const result = await g._profundo();
    assert.equal(result.ok, false); assert.match(result.text, /antorchas|luz/);
    assert.equal(g.bot.entity.position.y, 16);
  }
});

test("a deep-mining plan prepares charcoal or safely exposed coal instead of descending unlit", () => {
  const { g, world, inventory } = furnaceGame([["oak_log", 4], ["oak_planks", 2]]);
  const memory = g.memory;
  inventory.push({ name: "stone_sword", count: 1 });
  memory.plan = { items: [{ text: "Buscar hierro", cat: "principal", actions: ["profundo"] }] };
  assert.equal(nextAuto(g.bot, [], memory), "fundir");
  inventory.splice(1);
  const coal = mp(1); world.put(coal, "coal_ore", { 2: true }); world.put(coal.offset(0, 1, 0), "air");
  world.blockAt(coal.offset(0, 1, 0)).skyLight = 15;
  assert.equal(nextAuto(g.bot, [], memory), "minar");
  world.blockAt(coal.offset(0, 1, 0)).skyLight = 0;
  assert.equal(nextAuto(g.bot, [], memory), "explorar", "dark coal is not a preparation route");
});

test("fundir makes charcoal with planks or spare logs without double spending its input", async () => {
  for (const [wood, stacks] of [["oak_log", [["oak_log", 4], ["oak_planks", 2]]], ["birch_log", [["birch_log", 3]]], ["mangrove_log", [["mangrove_log", 2], ["stick", 2]]]]) {
    const { g, windows } = furnaceGame(stacks);
    g.memory.lessons.combustible = true;
    assert.equal(mining.ACTIONS.fundir.can(g.bot), true, wood);
    assert.equal((await g._fundir()).ok, true, wood);
    assert.equal(g.memory.furnaces[0].input, wood);
    assert.equal(g.memory.furnaces[0].out, "charcoal");
    assert.ok([...windows.values()][0].slot.input.count > 0);
  }
  const { g } = furnaceGame([["oak_log", 1]]);
  assert.equal(mining.ACTIONS.fundir.can(g.bot), false, "one log cannot be fuel and input");
});

test("underground combat retreats below twelve HP or against two nearby reachable hostiles", () => {
  const { g, items } = followupGame();
  items.push({ name: "stone_sword", count: 1 });
  g.bot.blockAt = caveBlocks(g.bot);
  const zombie = { id: 1, name: "zombie", position: mp(2, 64, 2), isValid: true };
  const skeleton = { id: 2, name: "skeleton", position: mp(4, 64, 2), isValid: true };
  g.bot.entities = { 1: zombie };
  g.bot.health = 12; assert.equal(g._shouldFlee(zombie), false);
  g.bot.health = 11; assert.equal(g._shouldFlee(zombie), true);
  g.bot.health = 20; g.bot.entities[2] = skeleton;
  assert.equal(g._shouldFlee(zombie), true);
  skeleton.position = mp(4, 78, 2); assert.equal(g._shouldFlee(zombie), false);
  skeleton.position = mp(30, 64, 2); assert.equal(g._shouldFlee(zombie), false);
});

test("mine escape retraces the active staircase upwards instead of running into the cave", async () => {
  const { g } = followupGame(); g.current.name = "escapar";
  g.bot.entity.position = mp(4, 43, 0);
  g.bot.blockAt = caveBlocks(g.bot);
  g._trail = [mp(0, 46, 0), mp(1, 45, 0), mp(2, 44, 0)];
  g._libs.pf.goals.GoalInvert = class { constructor() { assert.fail("must use staircase"); } };
  g._libs.pf.goals.GoalFollow = class {};
  g._retrace = async trail => { assert.deepEqual(trail.map(p => p.y), [46, 45, 44]); g.bot.entity.position = trail[0]; return true; };
  const result = await g._escapar({ name: "zombie" });
  assert.equal(result.ok, true); assert.equal(g.bot.entity.position.y, 46);
});

test("a deep-mining plan crafts sticks and torches before enabling descent", async () => {
  const { g, items } = followupGame();
  items.push({ name: "stone_pickaxe", count: 1 }, { name: "stone_sword", count: 1 }, { name: "coal", count: 2 }, { name: "oak_planks", count: 2 });
  g.memory.plan = { items: [{ text: "Hierro", actions: ["profundo"] }] };
  assert.equal(nextAuto(g.bot, [], g.memory), "antorchas");
  g.current.name = "antorchas";
  g._craft = async name => {
    if (name === "stick") { items.find(i => i.name === "oak_planks").count -= 2; items.push({ name: "stick", count: 4 }); }
    else { assert.equal(name, "torch"); items.find(i => i.name === "stick").count--; items.find(i => i.name === "coal").count--; const torch = items.find(i => i.name === "torch"); if (torch) torch.count += 4; else items.push({ name: "torch", count: 4 }); }
    return true;
  };
  assert.equal((await g._antorchas()).ok, true);
  assert.equal(items.find(i => i.name === "torch").count, 8);
  assert.equal(mining.ACTIONS.profundo.can(g.bot), true);
});

test("cave breadcrumbs preserve the entry and remove loops", () => {
  const { g } = followupGame();
  g.bot.blockAt = caveBlocks(g.bot, p => p.x === 0 ? 15 : 0);
  for (const p of [mp(0, 60), mp(1, 59), mp(2, 58), mp(1, 59), mp(3, 58)]) {
    g.bot.entity.position = p; g._recordCaveTrail(g.bot);
  }
  assert.deepEqual(g.bot.nyraCaveTrail.map(p => [p.x, p.y, p.z]), [[0, 60, 0], [1, 59, 0], [3, 58, 0]]);
});

test("explorar exits an enclosed cave using the entrance, or climbs when no entrance is known", async () => {
  for (const known of [true, false]) {
    const { g } = followupGame(); g.current.name = "explorar";
    g._libs.pf.goals.GoalXZ = class {};
    g.bot.entity.position = mp(3, 57, 143);
    g.bot.blockAt = caveBlocks(g.bot, () => g.bot.entity.position.y >= 67 ? 15 : 0);
    g.bot.pathfinder.goto = async () => { throw Error("noPath"); };
    g.bot.nyraCaveTrail = known ? [mp(0, 67, 140), mp(2, 60, 142), mp(3, 57, 143)] : [];
    const route = [];
    g._retrace = async trail => { route.push(...trail); g.bot.entity.position = trail[0]; return true; };
    g._climbUp = async y => { assert.ok(y >= 68); g.bot.entity.position = mp(4, y, 143); return true; };
    const result = await g._explorar();
    assert.equal(result.ok, true); assert.ok(g.bot.entity.position.y >= 67);
    assert.equal(route.length > 0, known);
  }
});

test("cazar ignores distant and pathless prey and tries another nearby animal", async () => {
  const { g } = followupGame(); g.current.name = "cazar";
  const mobs = [
    { id: 1, name: "sheep", position: mp(30, 64, 2), isValid: true },
    { id: 2, name: "cow", position: mp(8, 64, 2), isValid: true },
    { id: 3, name: "pig", position: mp(12, 64, 2), isValid: true },
  ];
  g.bot.nearestEntity = f => mobs.find(f) || null; surplusHerd(g.bot, ...mobs);
  g.bot.pathfinder.getPathFromTo = function* (mv, _start, goal) {
    assert.equal(mv.canDig, false);
    return { result: { status: goal.x === 8 ? "noPath" : "success" } };
  };
  g.bot.pathfinder.setGoal = goal => { if (goal) g.bot.entity.position = mp(goal.x - 1, goal.y, goal.z); };
  g.bot.attack = mob => { assert.equal(mob.id, 3); mob.isValid = false; };
  g._equipArmor = async () => {};
  assert.equal((await g._cazar()).ok, true);
  assert.equal(mobs[0].isValid, true); assert.equal(mobs[1].isValid, true);
  mobs[2].isValid = true; mobs[2].position = mp(31, 64, 2);
  g.bot.nyraEscaped = new Set([2]);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
});

test("hunting abandons a chase after six seconds without recent progress, even after an initial approach", async t => {
  const { g } = followupGame(); g.current.name = "cazar";
  const mob = { id: 7, name: "cow", height: 1.4, position: mp(14, 64, 2), isValid: true };
  let now = 1000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; if (now >= 2000) mob.position = mp(9, 64, 2); queueMicrotask(fn); return {}; });
  g._equipArmor = async () => {};
  g.bot.attack = () => assert.fail("out of range");
  await g._fight(mob);
  assert.ok(now >= 7800 && now <= 8500, `stopped at ${now}`);
});

test("dusk sends a poorly equipped bot home early even from beyond the night bed radius", async () => {
  const { g } = followupGame();
  g.bot.time.timeOfDay = 11499; g.memory.bed = [206, 64, 2];
  const memory = { plan: { items: [{ text: "Explorar", actions: ["explorar"] }] } };
  assert.equal(nextAuto(g.bot, [], memory), "explorar");
  g.bot.time.timeOfDay = 11500;
  assert.equal(nextAuto(g.bot, [], memory), "refugio");
  g.current.name = "refugio";
  const trips = [];
  g._goto = async (p, ms) => { trips.push(ms); g.bot.entity.position = p; return true; };
  assert.equal((await g._refugio()).ok, true);
  assert.equal(g.bot.entity.position.x, 206); assert.equal(trips.length, 1);
  assert.ok(trips[0] >= 60000);
  assert.equal(nextAuto(g.bot, [], memory), "explorar");
  const equipped = nightBot({ time: 11500 }); equipped.nyraMemory.bed = [205, 64, 0];
  assert.ok(!available(equipped).includes("refugio"));
});

test("coal preparation mines only exposed lit coal and never follows a vein into darkness or digs down", async t => {
  const { g, world, inventory } = miningGame();
  g.bot.time = { timeOfDay: 6000 }; g.bot.nyraMemory = g.memory;
  g.memory.plan = { items: [{ text: "Conseguir carbón antes de bajar", actions: ["profundo"] }] };
  inventory.push({ name: "stone_sword", count: 1 });
  for (const x of [1, 2]) { world.put(mp(x), "coal_ore", { 2: true }); world.put(mp(x, 17), "air"); }
  world.blockAt(mp(1, 17)).light = 12; // illuminated cave, with no skylight
  g._step = async () => assert.fail("light preparation cannot dig a descending staircase");
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.equal((await g._minar()).ok, true);
  assert.equal(world.blockAt(mp(1)).name, "air");
  assert.equal(world.blockAt(mp(2)).name, "coal_ore");
  assert.equal(inventory.find(i => i.name === "coal").count, 1);
});

test("profundo stops digging and returns up known stairs as soon as two hostiles appear", async () => {
  const { g, steps } = branchMiningGame(({ g }) => {
    const p = g.bot.entity.position;
    g.bot.entities = { 1: { name: "zombie", isValid: true, position: p.offset(1, 0, 0) }, 2: { name: "skeleton", isValid: true, position: p.offset(2, 0, 0) } };
  });
  const at = g.bot.blockAt;
  g.bot.blockAt = p => ({ ...at(p), skyLight: 0 });
  await g._profundo();
  assert.equal(steps.length, 1); assert.equal(g.bot.entity.position.y, 20);
});

test("combat rechecks underground health after a hit and escapes before a second attack", async t => {
  const { g, items } = followupGame(); g.current.name = "pelear";
  items.push({ name: "stone_sword", count: 1 });
  g.bot.blockAt = caveBlocks(g.bot);
  const zombie = { name: "zombie", isValid: true, height: 1.8, position: mp(2, 64, 2) };
  let hits = 0, fled = 0;
  g._equipArmor = async () => {};
  g.bot.attack = () => { hits++; g.bot.health = 11; };
  g._escapar = async () => { fled++; };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  await g._fight(zombie);
  assert.equal(hits, 1); assert.equal(fled, 1);
});

test("unknown cave exit climbs past a guessed surface height until skylight is reached", async t => {
  const { g, world } = miningGame(undefined, "explorar");
  g.bot.entity.position = mp(0, 57);
  const at = world.blockAt;
  g.bot.blockAt = p => ({ ...at(p), skyLight: p.y >= 70 ? 15 : 0 });
  let target;
  g.bot.lookAt = async p => { target = mp(Math.floor(p.x), Math.round(p.y - 1.6), Math.floor(p.z)); };
  g.bot.setControlState = (key, on) => { if (key === "forward" && on) g.bot.entity.position = target; };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  assert.equal(await g._exitCave(), true);
  assert.ok(g.bot.entity.position.y >= 69);
});

test("dusk and move listeners interrupt exploration early and record the cave entrance", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const bot = Object.assign(new EventEmitter(), nightBot({ names: [], worn: {}, time: 11499 }), {
    entity: { position: mp(0, 64) }, blockAt: () => ({ skyLight: 15 }),
    loadPlugin() {}, quit() { this.emit("end"); },
  });
  bot.nyraMemory.bed = [205, 64, 0];
  t.mock.method(mineflayer, "createBot", () => bot);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  const g = new MinecraftGame({ viewerPort: 0, log: { log() {}, warn() {} } });
  const actions = []; t.mock.method(g, "_run", name => actions.push(name));
  await g.start(); t.after(() => g.stop());
  g.memory.bed = [205, 64, 0];
  g.current = { name: "explorar" };
  bot.emit("move");
  bot.entity.position = mp(1, 63); bot.blockAt = caveBlocks(bot); bot.emit("move");
  assert.deepEqual(bot.nyraCaveTrail.map(p => p.y), [64, 63]);
  bot.time.timeOfDay = 11500; bot.emit("time");
  assert.deepEqual(actions, ["refugio"]);
});

test("charcoal is prepared before metal and an explicit charcoal plan can replenish it with torches already stocked", async () => {
  const { g } = furnaceGame([["raw_iron", 8], ["oak_log", 4], ["oak_planks", 4]], 2);
  assert.equal((await g._fundir()).ok, true);
  assert.equal(g.memory.furnaces[0].out, "charcoal", "lighting fuel must not be consumed by iron first");
  const planned = furnaceGame([["oak_log", 3], ["oak_planks", 2], ["torch", 16]]);
  planned.g.memory.plan = { items: [{ text: "Carbón vegetal", actions: ["fundir"], until: { item: "charcoal", count: 4 } }] };
  assert.equal(mining.ACTIONS.fundir.can(planned.g.bot), true);
  assert.equal((await planned.g._fundir()).ok, true);
  assert.equal(planned.g.memory.furnaces[0].out, "charcoal");
});

test("failed cave retracing climbs as a fallback and cancellation leaves air rescue controls alone", async () => {
  for (const cancel of [false, true]) {
    const { g } = followupGame(); g.current.name = "explorar";
    g.bot.blockAt = caveBlocks(g.bot);
    g.bot.nyraCaveTrail = [mp(0, 65), mp(1, 64)];
    let climbed = false;
    g._retrace = async () => { if (cancel) g.current = { name: "respirar" }; return false; };
    g._climbUp = async () => { climbed = true; g.bot.blockAt = () => ({ skyLight: 15 }); return true; };
    assert.equal(await g._exitCave(), !cancel);
    assert.equal(climbed, !cancel);
  }
});

test("an interrupted hunt does not clear the goal of a new air rescue", async t => {
  const { g, items } = followupGame(); g.current.name = "cazar";
  items.push({ name: "stone_sword", count: 1 });
  g._equipArmor = async () => {};
  const mob = { name: "cow", isValid: true, position: mp(8, 64, 2) };
  const goal = { rescue: true }; let activeGoal;
  g.bot.pathfinder.setGoal = next => { activeGoal = next; };
  t.mock.method(globalThis, "setTimeout", fn => { g.current = { name: "respirar" }; activeGoal = goal; queueMicrotask(fn); return {}; });
  await g._fight(mob);
  assert.equal(activeGoal, goal);
});

test("home plans travel toward home instead of exploring when their final action is unavailable", async () => {
  for (const [action, text] of [["retirar", "Volver a casa y retirar pollo"], ["guardar", "Guardar reservas"],
    ["descansar", "Descansar en casa"], ["explorar", "Volver a casa"]]) {
    const { g } = followupGame();
    g.memory.house = { x: 50, y: 68, z: 175, done: true, furniture: ["chest"] };
    g.memory.chest = { items: [{ name: "chicken", count: 1 }] };
    g.memory.plan = { items: [{ cat: "principal", text, actions: [action] }] };
    if (action === "descansar") g.bot.health = 17;
    g.bot.entity.position = mp(-1, 70, 328);
    assert.equal(nextAuto(g.bot, Array(6).fill("explorar"), g.memory), "ir_casa", action);
    g.current.name = "ir_casa";
    const trips = [];
    g._goto = async (p, ms) => { trips.push([p, ms]); g.bot.entity.position = p; return true; };
    assert.equal((await g._ir_casa()).ok, true);
    assert.deepEqual(trips[0][0], mp(51, 68, 177));
    assert.ok(trips[0][1] >= 60000);
    assert.notEqual(nextAuto(g.bot, [], g.memory), "ir_casa", "arrival ends the travel action");
  }
});

test("home travel has a distance limit, safety checks and a failed-route cooldown", async () => {
  const { g } = followupGame();
  g.memory.house = { x: 0, y: 64, z: 0, done: true };
  g.memory.plan = { items: [{ cat: "principal", text: "Volver a casa", actions: ["retirar"] }] };
  g.bot.entity.position = mp(252, 64, 2);
  assert.notEqual(nextAuto(g.bot, [], g.memory), "ir_casa");
  g.bot.entity.position = mp(151, 64, 2);
  g.bot.health = 6;
  assert.notEqual(nextAuto(g.bot, [], g.memory), "ir_casa");
  g.bot.health = 20;
  g.current.name = "ir_casa";
  g._goto = async () => false;
  assert.equal((await g._ir_casa()).ok, false);
  assert.notEqual(nextAuto(g.bot, [], g.memory), "ir_casa");
});

test("critical hunger retrieves home food before hunting or an exploration plan", () => {
  for (const source of ["chest", "chicken", "furnace"]) {
    const { g } = followupGame();
    g.bot.food = 6;
    g.memory.house = { x: 150, y: 64, z: 0, done: true, furniture: ["chest"] };
    g.memory.plan = { items: [{ cat: "principal", text: "Explorar", actions: ["explorar"] }] };
    const cow = { name: "cow", position: mp(10, 64, 2) };
    g.bot.nearestEntity = f => f(cow) ? cow : null;
    if (source === "furnace") g.memory.furnaces = [{ pos: { x: 153, y: 64, z: 1 }, input: "chicken", out: "cooked_chicken", n: 1, at: Date.now() - 20000 }];
    else g.memory.chest = { items: [{ name: source === "chicken" ? "chicken" : "bread", count: 1 }] };
    assert.equal(nextAuto(g.bot, [], g.memory), "ir_casa", source);
    g.bot.entity.position = mp(151, 64, 2);
    assert.equal(nextAuto(g.bot, [], g.memory), source === "furnace" ? "recoger_horno" : "retirar", source);
  }
});

test("withdrawal includes bounded raw chicken for cooking without treating it as safe food", () => {
  const stock = [{ name: "chicken", count: 20 }];
  assert.equal(mining.reserveWithdrawal([], stock).find(e => e.item.name === "chicken")?.count, 8);
  assert.equal(mining.reserveWithdrawal([{ name: "chicken", count: 7 }], stock).find(e => e.item.name === "chicken")?.count, 1);
  assert.deepEqual(mining.reserveWithdrawal([{ name: "chicken", count: 8 }], stock), []);
  assert.equal(mining.reserveKit(stock).store[0].count, 20);
});

test("critical hunger permits a reachable prey at thirty blocks but still abandons a stalled chase", async t => {
  const { g } = followupGame(); g.current.name = "cazar";
  const cow = { id: 30, name: "cow", position: mp(31, 64, 2), isValid: true };
  g.bot.nearestEntity = f => f(cow) ? cow : null; surplusHerd(g.bot, cow);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
  g.bot.food = 8;
  assert.equal(mining.ACTIONS.cazar.can(g.bot), true);
  cow.position = mp(34, 64, 2);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
  cow.position = mp(31, 64, 2);
  let radius, now = 1000;
  g.bot.pathfinder.getPathFromTo = function* (_mv, _start, _goal, options) {
    radius = options.searchRadius; return { result: { status: "success" } };
  };
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  g._equipArmor = async () => {};
  assert.equal((await g._cazar()).ok, false);
  assert.ok(radius >= 32);
  assert.ok(now >= 7000 && now <= 7600, `stalled chase stopped at ${now}`);
});

test("air decisions prefer the bot's own metadata over shared oxygenLevel and ignore stale air on land", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.isInWater = true; b.entity.metadata = { 1: 15 }; b.oxygenLevel = 20;
  put(mp(1, 65, 2), "water");
  assert.equal(mining.ACTIONS.respirar.can(b), true);
  assert.notEqual(mining.airEscapeDecision(b).kind, "safe");
  b.entity.metadata[1] = 300; b.oxygenLevel = 5;
  assert.equal(mining.ACTIONS.respirar.can(b), false);
  assert.equal(mining.airEscapeDecision(b).kind, "safe");
  put(mp(1, 65, 2), "air"); put(mp(1, 63, 2), "stone");
  assert.equal(mining.ACTIONS.respirar.can(b), false);
  assert.equal(mining.airEscapeDecision(b).kind, "safe");
});

test("air guard detects submerged vegetation when isInWater flickers off", async () => {
  for (const [name, properties] of [["water", {}], ["kelp", {}], ["seagrass", {}], ["oak_slab", { waterlogged: true }]]) {
    const { g, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
    b.on = emitter.on.bind(emitter); b.entity.isInWater = false; b.oxygenLevel = 4;
    put(mp(1, 65, 2), name, properties);
    let rescues = 0; b.setControlState = () => {};
    g._run = async () => { rescues++; };
    g._installAirGuard(b); emitter.emit("physicsTick"); await g._airTask;
    assert.equal(rescues, 1, name);
  }
});

test("a repeated safe air rescue at the same position moves to a dry landing", async t => {
  const { g, put } = followupGame(), b = g.bot;
  g.current.name = "respirar"; b.entity.isInWater = false; b.oxygenLevel = 5;
  put(mp(1, 63, 2), "stone");
  b.setControlState = () => {};
  assert.equal((await g._respirar()).ok, true);
  put(mp(1, 63, 2), "air");
  b.entity.isInWater = true; b.oxygenLevel = 5;
  put(mp(5, 63, 2), "stone"); put(mp(3, 63, 2), "stone"); put(mp(3, 65, 2), "water");
  const wet = b.blockAt(mp(3, 63, 2)), dry = b.blockAt(mp(5, 63, 2));
  b.findBlock = ({ matching }) => { assert.equal(matching(wet), false); assert.equal(matching(dry), true); return dry; };
  const looked = [];
  b.lookAt = async p => { looked.push(p); };
  t.mock.method(globalThis, "setTimeout", fn => { b.entity.position = mp(5, 64, 2); b.entity.isInWater = false; b.entity.onGround = true; queueMicrotask(fn); return {}; });
  assert.equal((await g._respirar()).ok, true);
  assert.ok(looked.some(p => p.x === 5.5));
  assert.equal(mining.isDryLanding(b.blockAt, b.entity.position.offset(0, -1, 0)), true);
});

test("antorchas crafts logs into planks and sticks in 2x2 even when replenishing eight torches", async () => {
  for (const stock of [0, 8, 12]) {
    const { g, items } = followupGame(); g.current.name = "antorchas";
    items.push({ name: "coal", count: 34 }, { name: "oak_log", count: 3 }, { name: "torch", count: stock });
    g.bot.registry.itemsByName.oak_planks = { id: 1 };
    const calls = [];
    g._craft = async (name, table) => {
      calls.push(name); assert.equal(table, null);
      const count = n => items.find(i => i.name === n);
      if (name === "oak_planks") { count("oak_log").count--; items.push({ name, count: 4 }); }
      else if (name === "stick") { assert.ok(count("oak_planks").count >= 2); count("oak_planks").count -= 2; items.push({ name, count: 4 }); }
      else { assert.equal(name, "torch"); assert.ok(count("stick").count > 0); count("stick").count--; count("coal").count--; count("torch").count += 4; }
      return true;
    };
    assert.equal((await g._antorchas()).ok, true, `initial stock ${stock}`);
    assert.deepEqual(calls.slice(0, 2), ["oak_planks", "stick"]);
    assert.equal(items.find(i => i.name === "torch").count, 16);
  }
});

test("critical hunger without known home food may explore, and carrying food preserves the short hunting range", () => {
  const { g, items } = followupGame();
  g.bot.food = 8;
  g.memory.house = { x: 150, y: 64, z: 0, done: true };
  g.memory.plan = { items: [{ cat: "principal", text: "Explorar", actions: ["explorar"] }] };
  g.memory.furnaces = [{ pos: { x: 153, y: 64, z: 1 }, input: "chicken", out: "cooked_chicken", n: 64, at: Date.now() }];
  assert.equal(nextAuto(g.bot, [], g.memory), "explorar");
  const cow = { id: 1, name: "cow", position: mp(30, 64, 2) };
  g.bot.nearestEntity = f => f(cow) ? cow : null; surplusHerd(g.bot, cow);
  assert.equal(mining.ACTIONS.cazar.can(g.bot), true);
  items.push({ name: "bread", count: 1 });
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
  items.length = 0; g.bot.food = 9;
  assert.equal(mining.ACTIONS.cazar.can(g.bot), false);
});

test("critical hunger cooks withdrawn chicken before depositing it or hunting again", () => {
  const { g, items } = followupGame();
  g.bot.food = 6;
  g.memory.house = { x: 0, y: 64, z: 0, done: true, furniture: ["chest", "furnace"] };
  items.push({ name: "chicken", count: 1 }, { name: "coal", count: 34 });
  const cow = { name: "cow", position: mp(10, 64, 2) };
  g.bot.nearestEntity = f => f(cow) ? cow : null;
  assert.equal(nextAuto(g.bot, [], g.memory), "fundir");
});

test("a repeated safe air rescue without reachable land remains unsuccessful and bounded", async t => {
  const { g, put } = followupGame(), b = g.bot;
  let now = 1000, searches = 0;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  b.entity.isInWater = false; b.oxygenLevel = 5; b.setControlState = () => {};
  g.current.name = "respirar";
  put(mp(1, 63, 2), "stone");
  assert.equal((await g._respirar()).ok, true);
  put(mp(1, 63, 2), "air");
  b.entity.isInWater = true;
  b.findBlock = () => { searches++; return null; };
  assert.equal((await g._respirar()).ok, false);
  assert.equal(searches, 1);
  assert.ok(now >= 21000 && now <= 21100);
});

test("cancelled home travel never claims arrival or changes the new action", async () => {
  const { g } = followupGame();
  g.memory.house = { x: 150, y: 64, z: 0, done: true };
  g.current.name = "ir_casa";
  const rescue = { name: "respirar" };
  g._goto = async () => { g.current = rescue; return false; };
  assert.equal(await g._ir_casa(), null);
  assert.equal(g.current, rescue);
  assert.equal(g.bot.nyraHomeRetryAfter, undefined);
});

test("dry-ground stale-air filtering never suppresses a submerged head at fractional height", () => {
  const { g, put } = followupGame();
  g.bot.entity.position = mp(1, 64.7, 2);
  put(mp(1, 63, 2), "stone"); put(mp(1, 66, 2), "water");
  g.bot.oxygenLevel = 3; g.bot.entity.isInWater = true;
  assert.equal(mining.ACTIONS.respirar.can(g.bot), true);
  assert.notEqual(mining.airEscapeDecision(g.bot).kind, "safe");
});

function vehicleGame(t) {
  const fixture = followupGame(), b = fixture.g.bot, events = new EventEmitter();
  b.entity.id = 7;
  b._client = new EventEmitter(); b._client.write = () => {};
  b.on = events.on.bind(events); b.emit = events.emit.bind(events);
  b.getControlState = () => false; b.setControlState = () => {};
  fixture.g._installVehicleGuard(b);
  t.after(() => events.emit("end"));
  return { ...fixture, events, b };
}

test("passengers arriving before boat spawn restore both vehicle references", t => {
  const { g, b, events } = vehicleGame(t);
  b._client.emit("set_passengers", { entityId: 42, passengers: [7] });
  events.emit("spawn");
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [], isValid: true };
  b.entities[42] = boat; events.emit("entitySpawn", boat);
  assert.equal(b.vehicle, boat); assert.equal(b.entity.vehicle, boat);
  assert.equal(g._recoverVehicle(), boat);
  b._client.emit("set_passengers", { entityId: 42, passengers: [] });
  assert.equal(b.vehicle, null); assert.equal(b.entity.vehicle, null);
  assert.equal(g._recoverVehicle(true), null, "a confirmed dismount must not infer the nearby boat again");
});

test("a stationary pathfinder recovers an unreported boat within one block and sends shift to leave", async t => {
  const { g, b, events } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [], isValid: true };
  b.entities[42] = boat;
  let now = 10000; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  b.pathfinder.isMoving = () => true;
  const packets = [];
  b._client.write = (name, packet) => {
    packets.push([name, packet]);
    if (packet.inputs?.shift) b._client.emit("set_passengers", { entityId: 42, passengers: [] });
  };
  events.emit("spawn"); events.emit("physicsTick");
  now += 1600; events.emit("physicsTick");
  await g._vehicleEscapeTask;
  assert.ok(packets.some(([name, p]) => name === "player_input" && p.inputs.shift === true));
  assert.ok(packets.some(([name, p]) => name === "player_input" && Object.keys(p.inputs).length === 0));
  assert.equal(b.vehicle, null);
});

test("boat inference rejects distant boats, other passengers and a bot that is moving", t => {
  const { g, b, events } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(2.1, 64, 2), passengers: [], isValid: true };
  b.entities[42] = boat;
  assert.equal(g._recoverVehicle(true), null);
  boat.position = mp(1, 63.5, 2); boat.passengers = [{ id: 8 }];
  assert.equal(g._recoverVehicle(true), null);
  boat.passengers = []; b.pathfinder.isMoving = () => true;
  events.emit("physicsTick"); b.entity.position = mp(1.5, 64, 2); events.emit("physicsTick");
  assert.equal(b.vehicle, undefined);
});

test("rowTo reuses an already mounted boat even during retry cooldown", async t => {
  const { g, b } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [b.entity], isValid: true };
  b.entities[42] = boat;
  b._client.emit("set_passengers", { entityId: 42, passengers: [7] });
  b.nyraBoatRetryAfter = Date.now() + 90000;
  g._boat = async () => assert.fail("must reuse the actual mount");
  let mounted = 0;
  g._mountBoat = async e => { assert.equal(e, boat); mounted++; g.current = { name: "respirar" }; return false; };
  assert.equal(await g._rowTo(mp(50, 64, 2)), false);
  assert.equal(mounted, 1);
});

test("failed dismount stays mounted and aborts walking; cancellation sends no later input", async t => {
  const { g, b } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [], isValid: true };
  b.vehicle = boat;
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  b.pathfinder.goto = async () => assert.fail("must not walk while still mounted");
  assert.equal(await g._walkTo(mp(5, 64, 2)), false);
  assert.equal(b.vehicle, boat);
  let packets = 0;
  b._client.write = () => { packets++; g.current = { name: "respirar" }; };
  assert.equal(await g._leaveVehicle(), false);
  assert.equal(packets, 1);
});

test("two failed hunts persist a food-search priority ahead of the iron plan, then success resets it", async () => {
  const { g } = followupGame(); g.current.name = "cazar"; g.bot.food = 0; g.bot.health = 10;
  g.memory.plan = { items: [{ text: "Hierro", actions: ["profundo", "minar"] }] };
  const cow = { id: 10, name: "cow", position: mp(10, 64, 2), isValid: true };
  g.bot.entities = { 10: cow }; surplusHerd(g.bot, cow); g.bot.nearestEntity = f => f(cow) ? cow : null;
  g._huntPath = () => false;
  assert.equal((await g._cazar()).ok, false);
  assert.equal((await g._cazar()).ok, false);
  assert.equal(g.memory.huntFailures, 2);
  cow.id = 11;
  assert.equal(nextAuto(g.bot, ["cazar"], g.memory), "explorar");
  g._huntPath = () => true; g._fight = async e => { e.isValid = false; };
  assert.equal((await g._cazar()).ok, true);
  assert.equal(g.memory.huntFailures, 0);
});

test("hungry selection allows the second hunt immediately instead of mining or breeding", () => {
  const { g } = followupGame(); g.bot.food = 0; g.bot.health = 10; g.memory.huntFailures = 1;
  const cow = { id: 10, name: "cow", position: mp(10, 64, 2), isValid: true };
  g.bot.nearestEntity = f => f(cow) ? cow : null; surplusHerd(g.bot, cow);
  assert.equal(nextAuto(g.bot, ["cazar"], g.memory), "cazar");
});

test("hungry exploration approaches visible animals under 64 blocks without digging or bridging", async () => {
  const { g } = followupGame(); g.current.name = "explorar";
  g.bot.food = 0; g.memory.huntFailures = 2;
  g.bot.entities = {
    1: { id: 1, name: "pig", position: mp(20, 64, 2), isValid: true },
    2: { id: 2, name: "cow", position: mp(45, 67, 2), isValid: true },
    3: { id: 3, name: "sheep", position: mp(65, 64, 2), isValid: true },
  };
  g.memory.escaped = { ...g.memory.escaped, 1: Date.now() }; surplusHerd(g.bot, ...Object.values(g.bot.entities));
  const movements = g.bot.pathfinder.movements;
  stubFoodHunt(g, g.bot.entities[2]);
  g.bot.pathfinder.goto = async goal => {
    assert.equal(goal.x, 45); assert.equal(goal.y, 67);
    assert.equal(g.bot.pathfinder.movements.canDig, false);
    assert.equal(g.bot.pathfinder.movements.allow1by1towers, false);
    assert.equal(g.bot.pathfinder.movements.exclusionAreasPlace.at(-1)(), Infinity);
    g.bot.entity.position = mp(38, 67, 2);
  };
  assert.equal((await g._explorar()).ok, true);
  assert.equal(g.bot.pathfinder.movements, movements);
  assert.equal(movements.canDig, true);
});

test("failed directed food routes are remembered and cancelled routes never touch the new job", async () => {
  const { g } = followupGame(); g.current.name = "explorar"; g.bot.food = 0; g.memory.huntFailures = 2;
  const cow = { id: 2, name: "cow", position: mp(45, 64, 2), isValid: true };
  g.bot.entities = { 2: cow }; surplusHerd(g.bot, cow);
  g.bot.pathfinder.goto = async () => { throw Error("noPath"); };
  assert.equal((await g._explorar()).ok, false);
  assert.ok(g.memory.foodSearchFailed[2] > Date.now() - 1000);
  g.memory.foodSearchFailed = {};
  const rescue = { name: "respirar" };
  g.bot.pathfinder.goto = async () => { g.current = rescue; };
  assert.equal(await g._explorar(), null);
  assert.equal(g.current, rescue);
  assert.deepEqual(g.memory.foodSearchFailed, {});
});

test("after failed hunts NYRA plants seeds by home, then resumes searching while wheat grows", async () => {
  const { g, items, put, at } = followupGame(); g.bot.food = 0; g.bot.health = 10;
  g.memory.huntFailures = 2; g.memory.house = { x: 20, y: 64, z: 0, done: true };
  items.push({ name: "wooden_hoe", count: 1 }, { name: "wheat_seeds", count: 4 });
  put(mp(29, 63, 2), "water"); put(mp(28, 63, 2), "dirt");
  g.bot.registry.blocksByName.water = { id: 9 };
  g.bot.findBlock = ({ point }) => { assert.equal(point.x, 20); return at(mp(29, 63, 2)); };
  assert.equal(nextAuto(g.bot, ["cazar"], g.memory), "granja");
  assert.equal((await g._granja()).ok, true);
  assert.equal(at(mp(28, 64, 2)).name, "wheat");
  assert.equal(nextAuto(g.bot, ["cazar", "granja"], g.memory), "explorar");
});

test("vehicle recovery still runs without physics ticks and its heartbeat ends on disconnect", async t => {
  let heartbeat, cleared;
  const timer = { unref() {} };
  t.mock.method(globalThis, "setInterval", fn => { heartbeat = fn; return timer; });
  t.mock.method(globalThis, "clearInterval", value => { cleared = value; });
  const { g, b, events } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [], isValid: true };
  b.entities[42] = boat; b.pathfinder.isMoving = () => true;
  let now = 10000; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  const inputs = [];
  b._client.write = (name, packet) => {
    inputs.push(packet.inputs);
    if (packet.inputs?.shift) b._client.emit("set_passengers", { entityId: 42, passengers: [] });
  };
  heartbeat(); now += 1600; heartbeat(); await g._vehicleEscapeTask;
  assert.equal(b.vehicle, null); assert.ok(inputs.some(p => p.shift));
  events.emit("end"); assert.equal(cleared, timer);
});

test("mount waits four seconds then recovers a server mount whose passengers were missed", async t => {
  const { g, b, events } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 63.5, 2), passengers: [], isValid: true };
  b.entities[42] = boat;
  let now = 10000, mounts = 0, physicsMounts = 0;
  events.on("mount", () => { physicsMounts++; });
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  b.mount = () => { mounts++; };
  assert.equal(await g._mountBoat(boat), true);
  assert.equal(now, 14000); assert.equal(mounts, 1);
  assert.equal(b.vehicle, boat); assert.equal(b.entity.vehicle, boat);
  assert.equal(physicsMounts, 1, "notify Mineflayer physics to stop simulating a walking player");
});

test("directed food travel uses reachable segments within the configured pathfinder radius", async () => {
  const { g } = followupGame(); g.current.name = "explorar"; g.bot.food = 0; g.memory.huntFailures = 2;
  g.bot.pathfinder.searchRadius = 32;
  const steps = [];
  g.bot.entities = { 1: { id: 1, name: "cow", position: mp(60, 64, 2), isValid: true } };
  surplusHerd(g.bot, ...Object.values(g.bot.entities));
  g._libs.pf.goals.GoalNear = class { constructor(x, y, z, range) { Object.assign(this, { x, y, z, range }); } };
  g.bot.pathfinder.goto = async goal => {
    assert.ok(Math.abs(goal.x - g.bot.entity.position.x) - goal.range <= 20);
    steps.push(goal.x);
    g.bot.entity.position = g.bot.entity.position.offset(20, 0, 0);
  };
  stubFoodHunt(g, g.bot.entities[1]);
  assert.equal((await g._explorar()).ok, true);
  assert.deepEqual(steps, [60, 60]);
  assert.equal(g.bot.entities[1].isValid, false);
  assert.equal(g.memory.huntFailures, 0);
  assert.equal(g.memory.foodSearchFailed?.[1], undefined, "progress is not a failed route");
});

test("a failed food route switches to another visible animal and respects the 64-block boundary", async () => {
  const { g } = followupGame(); g.current.name = "explorar"; g.bot.food = 0; g.memory.huntFailures = 2;
  g.bot.entities = {
    1: { id: 1, name: "cow", position: mp(40, 64, 2), isValid: true },
    2: { id: 2, name: "pig", position: mp(50, 64, 2), isValid: true },
    3: { id: 3, name: "sheep", position: mp(65, 64, 2), isValid: true },
    4: { id: 4, name: "chicken", position: mp(66, 64, 2), isValid: true },
  };
  surplusHerd(g.bot, ...Object.values(g.bot.entities));
  const goals = [];
  g.bot.pathfinder.goto = async goal => { goals.push(goal.x); throw Error("noPath"); };
  assert.equal((await g._explorar()).ok, false);
  assert.deepEqual(goals, [40, 50, 65], "all routes up to 64 blocks tried during the same action");
});

test("critical hunger cooks available food before making charcoal for the iron plan", async () => {
  const { g, windows } = furnaceGame([["raw_iron", 4], ["chicken", 1], ["oak_log", 8], ["oak_planks", 8], ["coal", 1]]);
  g.bot.food = 0; g.bot.health = 10;
  assert.equal(nextAuto(g.bot, [], g.memory), "fundir");
  assert.equal((await g._fundir()).ok, true);
  assert.equal([...windows.values()][0].slot.input.name, "chicken");
});

function lostBoatSailing(t, acknowledgeAt, loseMount = true) {
  const fixture = vehicleGame(t), { g, b, events } = fixture;
  b.off = events.off.bind(events);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 64, 2), passengers: [], isValid: true };
  boat.position.set = (x, y, z) => Object.assign(boat.position, { x, y, z });
  b.entities[42] = boat;
  b._client.emit("set_passengers", { entityId: 42, passengers: [7] });
  b.blockAt = p => ({ position: p.floored(), name: "water", boundingBox: "empty" });
  b.moveVehicle = () => {};
  let shifts = 0, recovered = 0, serverMounted = true, now = 10000;
  t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { now += ms; queueMicrotask(fn); return {}; });
  b._client.write = (name, packet) => {
    if (name === "vehicle_move") {
      b.entity.position = mp(packet.x, packet.y, packet.z);
      if (loseMount && packet.x >= 5.5) { // Paper still has RootVehicle; Mineflayer lost all mount references.
        b.vehicle = null; b.entity.vehicle = null; b.nyraVehicleId = null; boat.passengers = [];
      }
    }
    if (packet.inputs?.shift && ++shifts >= acknowledgeAt) {
      serverMounted = false;
      b._client.emit("set_passengers", { entityId: 42, passengers: [] });
    }
  };
  b.attack = async () => {
    assert.equal(serverMounted, false, "cannot recover the boat while Paper still has RootVehicle");
    recovered++; boat.isValid = false;
  };
  return { ...fixture, boat, state: () => ({ shifts, recovered, serverMounted }) };
}

test("rowing recovers a lost mount and retries shift until Paper confirms dismount", async t => {
  const { g, b, state } = lostBoatSailing(t, 4);
  assert.equal(await g._rowTo(mp(40, 64, 2)), true);
  assert.deepEqual(state(), { shifts: 4, recovered: 1, serverMounted: false });
  assert.equal(b.vehicle, null);
  assert.equal(g._rowing, false);
});

test("rowing refuses success and boat recovery when dismount remains unconfirmed", async t => {
  const { g, b, boat, state } = lostBoatSailing(t, Infinity);
  assert.equal(await g._rowTo(mp(40, 64, 2)), false);
  assert.equal(state().recovered, 0);
  assert.equal(state().serverMounted, true);
  assert.equal(b.vehicle, boat, "keep the inferred mount so later foot actions must dismount first");
  assert.equal(g._rowing, false);
  assert.equal(g._toShore, false);
});

test("rowing also refuses success when the visible mount rejects shift at the destination", async t => {
  const { g, b, boat, state } = lostBoatSailing(t, Infinity, false);
  assert.equal(await g._rowTo(mp(12, 64, 2)), false);
  assert.equal(state().recovered, 0);
  assert.equal(b.vehicle, boat);
  assert.equal(g._rowing, false);
});

test("dismount rechecks a mount dropped by Mineflayer while shift is pending", async t => {
  const { g, b } = vehicleGame(t);
  const boat = { id: 42, name: "oak_boat", position: mp(1, 64, 2), passengers: [], isValid: true };
  b.entities[42] = boat;
  b._client.emit("set_passengers", { entityId: 42, passengers: [7] });
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  let shifts = 0;
  b._client.write = (name, packet) => {
    if (!packet.inputs?.shift) return;
    if (++shifts === 4) b._client.emit("set_passengers", { entityId: 42, passengers: [] });
    else { b.vehicle = null; b.entity.vehicle = null; b.nyraVehicleId = null; boat.passengers = []; }
  };
  assert.equal(await g._leaveVehicle(), true);
  assert.equal(shifts, 4);
  assert.equal(b.vehicle, null);
});

test("post-row shift without a visible boat stops immediately when an air rescue replaces the job", async t => {
  const { g, b } = vehicleGame(t);
  g._rowing = true;
  const rescue = { name: "respirar" }, controls = [];
  b.setControlState = (key, value) => controls.push([key, value]);
  let shifts = 0;
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  b._client.write = (name, packet) => {
    assert.equal(packet.inputs?.shift, true, "do not release the new job's controls");
    shifts++; g.current = rescue;
  };
  assert.equal(await g._leaveVehicle(), false);
  assert.equal(shifts, 1);
  assert.deepEqual(controls, [["sneak", true]]);
  assert.equal(g.current, rescue);
});

function stationaryFootActions(t) {
  const fixture = vehicleGame(t), { g, b } = fixture;
  const boat = { id: 42, name: "oak_boat", position: mp(2, 64, 2), passengers: [], isValid: true };
  b.entities[42] = boat;
  g._retirar = async () => ({ ok: false });
  g._eat = g._equipArmor = async () => {};
  g._scheduleAuto = () => {};
  // Keep action timeouts inert while advancing only the bounded dismount waits.
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    if (ms <= 1000) queueMicrotask(fn);
    return { unref() {} };
  });
  let shifts = 0;
  b._client.write = (name, packet) => {
    if (packet.inputs?.shift) {
      shifts++;
      b._client.emit("set_passengers", { entityId: 42, passengers: [] });
    }
  };
  return { ...fixture, boat, shifts: () => shifts };
}

test("three stationary foot actions beside a boat dismount even without moving controls", async t => {
  const { g, b, shifts } = stationaryFootActions(t);
  for (let i = 0; i < 2; i++) { await g._run("retirar"); assert.equal(shifts(), 0); }
  await g._run("retirar");
  assert.equal(shifts(), 1);
  assert.equal(b.vehicle, null);
  for (let i = 0; i < 3; i++) await g._run("retirar");
  assert.equal(shifts(), 1, "confirmed detached boats must not trigger another inference");
});

test("walking progress between foot attempts resets the consecutive boat-stall count", async t => {
  const { g, b, boat, shifts } = stationaryFootActions(t);
  await g._run("retirar"); await g._run("retirar");
  b.entity.position = b.entity.position.offset(0, 0, 0.3);
  boat.position = b.entity.position.clone();
  await g._run("retirar"); await g._run("retirar");
  assert.equal(shifts(), 0);
  await g._run("retirar"); assert.equal(shifts(), 1);
});

test("movement during a foot action clears earlier stationary boat attempts", async t => {
  const { g, b, boat, shifts } = stationaryFootActions(t);
  await g._run("retirar"); await g._run("retirar");
  const withdraw = g._retirar;
  g._retirar = async () => {
    await g._walkTo(mp(2, 64, 2));
    return { ok: true };
  };
  await g._run("retirar");
  boat.position = b.entity.position.clone(); g._retirar = withdraw;
  await g._run("retirar"); await g._run("retirar");
  assert.equal(shifts(), 0);
  await g._run("retirar"); assert.equal(shifts(), 1);
});

test("stationary foot actions ignore distant, occupied and invalid boats", async t => {
  const { g, boat, shifts } = stationaryFootActions(t);
  for (const kind of ["distant", "occupied", "invalid"]) {
    boat.position = kind === "distant" ? mp(2.01, 64, 2) : mp(1, 64, 2);
    boat.passengers = kind === "occupied" ? [8] : [];
    boat.isValid = kind !== "invalid";
    for (let i = 0; i < 3; i++) await g._run("retirar");
    assert.equal(shifts(), 0, kind);
  }
});

test("a foot action that needs air clears boat-stall attempts before oxygen recovery", async t => {
  const { g, b, put, shifts } = stationaryFootActions(t);
  await g._run("retirar"); await g._run("retirar");
  b.entity.metadata = { 1: 15 }; b.entity.isInWater = true;
  put(mp(1, 65, 2), "water");
  await g._run("retirar");
  assert.equal(shifts(), 0, "leave oxygen recovery in control");
  b.entity.metadata[1] = 300; put(mp(1, 65, 2), "air");
  await g._run("retirar"); await g._run("retirar");
  assert.equal(shifts(), 0, "the pre-emergency attempts were cleared");
  await g._run("retirar"); assert.equal(shifts(), 1);
});

test("cancelled foot actions never infer a mount or send shift for their replacement", async t => {
  const { g, shifts } = stationaryFootActions(t);
  await g._run("retirar"); await g._run("retirar");
  const replacement = { name: "respirar" };
  g._retirar = async () => { g.current.cancelled = true; g.current = replacement; return null; };
  await g._run("retirar");
  assert.equal(shifts(), 0);
  assert.equal(g.current, replacement);
});

// Real installed physics and protocol encoding; no sockets or Minecraft server.
function vehiclePackets(t, version = "1.21.4") {
  const fixture = vehicleGame(t), { b, events } = fixture;
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const data = require("minecraft-data")(version), { Vec3 } = require("vec3");
  const serializer = require("minecraft-protocol").createSerializer({ state: "play", isServer: false, version });
  b.version = version; b.registry = data; b.supportFeature = data.supportFeature;
  Object.assign(b.entity, { position: new Vec3(1, 64, 2), velocity: new Vec3(0, 0, 0),
    yaw: 0, pitch: 0, onGround: true, effects: {} });
  b._client.state = "play";
  let now = 10000, physicsTimer, onTick = () => {}, onPacket = () => {};
  const packets = [];
  const clearInterval = globalThis.clearInterval;
  const physicsInterval = {};
  t.mock.method(Date, "now", () => now);
  t.mock.method(performance, "now", () => now);
  t.mock.method(globalThis, "setInterval", fn => { physicsTimer = fn; return physicsInterval; });
  t.mock.method(globalThis, "clearInterval", timer => { if (timer !== physicsInterval) clearInterval(timer); });
  b._client.write = (name, packet) => {
    const bytes = serializer.createPacketBuffer({ name, params: packet });
    packets.push({ name, packet: structuredClone(packet), bytes: bytes.toString("hex"), at: now });
    onPacket(name, packet);
  };
  require("./lib/plugins/physics.js")(b, { physicsEnabled: false });
  b.isAlive = true;
  events.emit("login");
  b._client.emit("position", { x: 1, y: 64, z: 2, yaw: 0, pitch: 0, flags: {}, teleportId: 1 });
  const advance = ms => {
    for (let elapsed = 0; elapsed < ms; elapsed += 50) {
      now += 50; physicsTimer(); onTick();
    }
  };
  t.mock.method(globalThis, "setTimeout", (fn, ms) => { advance(ms); queueMicrotask(fn); return {}; });
  const boat = { id: 42, name: "oak_boat", position: b.entity.position.clone(), passengers: [], isValid: true };
  b.entities[42] = boat;
  b._client.emit("set_passengers", { entityId: 42, passengers: [7] });
  packets.length = 0;
  return { ...fixture, boat, packets, advance, now: () => now,
    onTick: fn => { onTick = fn; }, onPacket: fn => { onPacket = fn; } };
}

test("installed mounted physics does not overwrite held shift with empty input", t => {
  const { b, packets, advance } = vehiclePackets(t);
  b.setControlState("sneak", true);
  advance(1000);
  assert.equal(b.getControlState("sneak"), true);
  assert.deepEqual(packets.map(p => [p.name, p.bytes]), [["player_input", "2920"]],
    "1.21.4's installed sneak route sends the input bit, but no legacy player command");
  b.setControlState("sneak", false);
  assert.equal(packets.at(-1).bytes, "2900");
});

test("Paper 1.21.4 dismount sends encoded shift commands and holds until the passenger ACK", async t => {
  const f = vehiclePackets(t), { g, b, packets } = f;
  let pressed = false, inputShift = false, ticks = 0, ackAt;
  f.onPacket((name, p) => {
    if (name === "entity_action") pressed = p.actionId === 0;
    if (name === "player_input") inputShift = !!p.inputs.shift;
  });
  f.onTick(() => {
    if (!pressed || !inputShift) return;
    assert.equal(b.getControlState("sneak"), true);
    if (++ticks === 3) {
      ackAt = f.now();
      b._client.emit("set_passengers", { entityId: 42, passengers: [] });
    }
  });
  assert.equal(await g._leaveVehicle(), true);
  assert.equal(b.vehicle, null);
  assert.equal(b.getControlState("sneak"), false);
  assert.deepEqual(packets.filter(p => p.name === "entity_action").map(p => p.bytes), ["28070000", "28070100"]);
  assert.ok(ackAt >= 10150);
  assert.ok(packets.filter(p => p.name === "player_input" && !p.packet.inputs.shift).every(p => p.at >= ackAt));
});

test("Paper dismount timeout holds both sneak routes for one second and keeps the mount", async t => {
  const { g, b, boat, packets, now, onTick } = vehiclePackets(t);
  let heldTicks = 0;
  onTick(() => { assert.equal(b.getControlState("sneak"), true); heldTicks++; });
  assert.equal(await g._leaveVehicle(), false);
  assert.equal(now(), 11000); assert.equal(heldTicks, 20);
  assert.equal(b.vehicle, boat);
  assert.equal(b.getControlState("sneak"), false);
  assert.deepEqual(packets.filter(p => p.name === "entity_action").map(p => [p.bytes, p.at]),
    [["28070000", 10000], ["28070100", 11000]]);
  assert.ok(packets.filter(p => p.name === "player_input" && !p.packet.inputs.shift).every(p => p.at === 11000));
});

test("cancelled Paper dismount sends no legacy release or input for the replacement job", async t => {
  const { g, b, packets, onTick } = vehiclePackets(t);
  const rescue = { name: "respirar" };
  onTick(() => { g.current = rescue; });
  assert.equal(await g._leaveVehicle(), false);
  assert.equal(g.current, rescue);
  assert.ok(packets.some(p => p.bytes === "28070000"));
  assert.ok(!packets.some(p => p.bytes === "28070100"));
  assert.ok(packets.every(p => p.at === 10000), "the cancelled wait must not release the new action's controls");
  assert.equal(b.getControlState("sneak"), true);
});

test("unrecognized mounting holds Paper shift for a second before retrying the interaction", async t => {
  const { g, b, boat, packets } = vehiclePackets(t);
  b._client.emit("set_passengers", { entityId: 42, passengers: [] });
  let mounts = 0;
  g._approachBoat = async () => true;
  b.mount = () => {
    assert.equal(b.getControlState("sneak"), false);
    mounts++; b.entity.position.x += 2; // No nearby boat to infer after the four-second mount wait.
  };
  assert.equal(await g._mountBoat(boat), false);
  assert.equal(mounts, 2);
  const commands = packets.filter(p => p.name === "entity_action");
  assert.deepEqual(commands.map(p => p.bytes), ["28070000", "28070100", "28070000", "28070100"]);
  for (let i = 0; i < commands.length; i += 2) assert.equal(commands[i + 1].at - commands[i].at, 1000);
  assert.equal(b.getControlState("sneak"), false);
});

test("unrecognized mount cancellation never releases sneak into an oxygen rescue", async t => {
  const { g, b, boat, packets, onTick } = vehiclePackets(t);
  b._client.emit("set_passengers", { entityId: 42, passengers: [] });
  g._approachBoat = async () => true;
  b.mount = () => { b.entity.position.x += 2; };
  const rescue = { name: "respirar" };
  onTick(() => { if (b.getControlState("sneak")) g.current = rescue; });
  assert.equal(await g._mountBoat(boat), false);
  assert.equal(g.current, rescue);
  assert.deepEqual(packets.filter(p => p.name === "entity_action").map(p => p.bytes), ["28070000"]);
});

test("legacy dismount command compatibility is limited to the affected Minecraft versions", async t => {
  for (const version of ["1.21.3", "1.21.5", "1.21.6"]) await t.test(version, async t => {
    const { g, b, packets, onPacket } = vehiclePackets(t, version);
    onPacket((name, p) => {
      if (name === "player_input" && p.inputs.shift) b._client.emit("set_passengers", { entityId: 42, passengers: [] });
    });
    assert.equal(await g._leaveVehicle(), true);
    const commands = packets.filter(p => p.name === "entity_action");
    assert.equal(commands.length, version === "1.21.6" ? 0 : 2);
    assert.equal(b.getControlState("sneak"), false);
  });
});

test("a boat stranded on the first shore blocks new boat trips for ten minutes", async t => {
  const { g, b, state } = lostBoatSailing(t, 1, false);
  b.blockAt = p => ({ position: p.floored(), name: "stone", boundingBox: "block" });
  assert.equal(await g._rowTo(mp(40, 64, 2)), false);
  assert.equal(state().serverMounted, false);
  assert.equal(b.nyraBoatBlockedUntil, 610000, "ten minutes from hitting shore, before the dismount/recovery waits");
});

test("the stranded-boat block survives the short retry cooldown and expires after ten minutes", async t => {
  const { g, b, items } = vehicleGame(t);
  let now = 10000, attempts = 0;
  t.mock.method(Date, "now", () => now);
  items.push({ name: "oak_boat", count: 1 });
  b.nyraBoatBlockedUntil = now + 600000; b.nyraBoatRetryAfter = now + 90000;
  g._waterAhead = () => true; g._waterRatio = () => 1;
  g._rowTo = async p => { attempts++; b.entity.position = p; return true; };
  b.pathfinder.goto = async goal => { b.entity.position = mp(goal.x, 64, goal.z); };
  for (now of [110000, 609999]) {
    b.entity.position = mp(1, 64, 2);
    assert.equal(await g._travel(mp(70, 64, 2)), true);
    assert.equal(attempts, 0);
  }
  now = 610000; b.entity.position = mp(1, 64, 2);
  assert.equal(await g._travel(mp(70, 64, 2)), true);
  assert.equal(attempts, 1);
});

function riverGame(depth = 1, width = 6) {
  const f = followupGame(), { g, put } = f;
  g.current.name = "explorar"; g.bot.entity.position = mp(1.5, 64, 2.5);
  g.bot.setControlState = () => {};
  for (let x = 0; x <= 45; x++) {
    put(mp(x, 63, 2), "stone");
    if (x >= 3 && x < 3 + width) {
      for (let y = 63; y > 63 - depth; y--) put(mp(x, y, 2), "water");
      put(mp(x, 63 - depth, 2), "stone");
    }
  }
  g.bot.pathfinder.goto = async goal => {
    g.bot.entity.position = mp(goal.x + 0.5, goal.y ?? 64, goal.z + 0.5);
  };
  // Edge physics are exercised separately; these worlds simulate a successful step.
  g._bridgeEdge = async (support, face) => {
    g.bot.entity.position = support.offset(0.5 + face.x * 0.65, 1, 0.5 + face.z * 0.65);
    return true;
  };
  return f;
}

test("water crossings inspect every column and require a loaded, clear far bank", () => {
  const { g, put } = riverGame();
  const crossing = () => mining.waterCrossing(p => g.bot.blockAt(p), g.bot.entity.position, mp(40, 64, 2));
  const shallow = crossing();
  assert.equal(shallow.shallow, true);
  assert.deepEqual(shallow.blocks.map(p => p.x), [3, 4, 5, 6, 7, 8]);
  assert.equal(shallow.start.x, 2); assert.equal(shallow.end.x, 9);
  put(mp(6, 62, 2), "water"); assert.equal(crossing().shallow, false, "one deep column requires a bridge");
  put(mp(9, 64, 2), "stone"); assert.equal(crossing(), null, "no headroom on arrival");
  put(mp(9, 64, 2), "air");
  const at = g.bot.blockAt; g.bot.blockAt = p => p.x === 7 ? null : at(p);
  assert.equal(crossing(), null, "unloaded water cannot be assumed shallow");
  const wide = riverGame(2, 38);
  assert.equal(mining.waterCrossing(p => wide.g.bot.blockAt(p), wide.g.bot.entity.position, mp(45, 64, 2)), null);
  const reverse = riverGame();
  const back = mining.waterCrossing(p => reverse.g.bot.blockAt(p), mp(15, 64, 2), mp(0, 64, 2));
  assert.deepEqual(back.blocks.map(p => p.x), [8, 7, 6, 5, 4, 3]);
  for (let x = 0; x <= 40; x++) for (let z = 0; z <= 20; z++) {
    reverse.put(mp(x, 63, z), x >= 3 && x <= 8 ? "water" : "stone");
    reverse.put(mp(x, 62, z), "stone");
  }
  const diagonal = mining.waterCrossing(p => reverse.g.bot.blockAt(p), mp(1, 64, 2), mp(25, 64, 15));
  assert.equal(diagonal.shallow, true);
  const steps = [diagonal.start.offset(0, -1, 0), ...diagonal.blocks, diagonal.end.offset(0, -1, 0)];
  for (let i = 1; i < steps.length; i++) assert.equal(steps[i].distanceTo(steps[i - 1]), 1, "diagonal bridges still attach face to face");
});

test("shallow travel wades without a boat or scaffolding, even within the last twenty blocks", async () => {
  for (const destination of [mp(40, 64, 2), mp(15, 64, 2)]) {
    const { g, items } = riverGame();
    items.push({ name: "oak_boat", count: 1 });
    g._rowTo = async () => assert.fail("one-block water does not need a boat");
    g.bot.placeBlock = async () => assert.fail("one-block water does not need a bridge");
    const mv = g.bot.pathfinder.movements;
    Object.assign(mv, { liquidCost: 100, scafoldingBlocks: [1, 2] });
    const goto = g.bot.pathfinder.goto; let settings;
    g.bot.pathfinder.goto = async goal => {
      if (goal.x === 9) {
        settings = { liquidCost: mv.liquidCost, scaffolding: mv.scafoldingBlocks, canDig: mv.canDig };
      }
      await goto(goal);
    };
    assert.equal(await g._travel(destination), true); assert.ok(settings);
    assert.ok(settings.liquidCost <= 2); assert.deepEqual(settings.scaffolding, []); assert.equal(settings.canDig, false);
    assert.equal(mv.liquidCost, 100); assert.deepEqual(mv.scafoldingBlocks, [1, 2]);
    assert.equal(mv.canDig, true);
  }
});

test("deep travel builds a confirmed chain from the bank, looking at each support face before advancing", async () => {
  const { g, items, at } = riverGame(3);
  items.push({ name: "dirt", count: 3 }, { name: "cobblestone", count: 3 });
  const placed = [], controls = new Map(); let looked;
  g.bot.setControlState = (key, value) => controls.set(key, value);
  g.bot.lookAt = async p => { looked = p; };
  const place = g.bot.placeBlock;
  g.bot.placeBlock = async (ref, face) => {
    assert.equal(controls.get("sneak"), true);
    assert.equal(ref.position.x, placed.length + 2, "each block attaches to the previous support");
    assert.deepEqual([face.x, face.y, face.z], [1, 0, 0]);
    assert.ok(looked.equals(ref.position.offset(1, 0.5, 0.5)));
    assert.ok(g.bot.entity.position.distanceTo(ref.position.offset(0.5, 1, 0.5)) < 1);
    await place(ref, face); placed.push(ref.position.x + 1);
  };
  const goto = g.bot.pathfinder.goto;
  g.bot.pathfinder.goto = async goal => {
    if (goal.x >= 3 && goal.x <= 8) assert.equal(at(mp(goal.x, 63, 2)).boundingBox, "block");
    await goto(goal);
  };
  assert.equal(await g._travel(mp(40, 64, 2)), true);
  assert.deepEqual(placed, [3, 4, 5, 6, 7, 8]);
  assert.equal(controls.get("sneak"), false);
});

test("deep travel never starts a partial bridge without enough stable blocks", async () => {
  const { g, items } = riverGame(3);
  items.push({ name: "dirt", count: 5 }, { name: "sand", count: 64 });
  g.bot.placeBlock = async () => assert.fail("cannot finish the six-block bridge");
  const mv = g.bot.pathfinder.movements; mv.scafoldingBlocks = [1, 2];
  const attempts = [];
  g.bot.pathfinder.goto = async () => {
    attempts.push([...mv.scafoldingBlocks]);
    throw Error("no dry detour");
  };
  assert.equal(await g._travel(mp(40, 64, 2)), false);
  assert.ok(attempts.length); assert.ok(attempts.every(a => a.length === 0), "no unplanned scaffolding");
  assert.deepEqual(mv.scafoldingBlocks, [1, 2]);
});

test("a short water route with no known far bank cannot delegate an unfinished bridge to walking", async () => {
  const { g, items } = riverGame(3, 38);
  items.push({ name: "dirt", count: 64 });
  const mv = g.bot.pathfinder.movements; mv.scafoldingBlocks = [1, 2];
  const attempts = [];
  g.bot.pathfinder.goto = async () => { attempts.push([...mv.scafoldingBlocks]); throw Error("no dry detour"); };
  assert.equal(await g._travel(mp(15, 64, 2)), false);
  assert.ok(attempts.length); assert.ok(attempts.every(a => a.length === 0));
});

test("bridge failures preserve the last support and yield after cancellation, reconnection or low oxygen", async () => {
  for (const reason of ["unconfirmed", "cancelled", "reconnected", "air", "house", "new house"]) {
    const { g, items, at, put } = riverGame(3);
    items.push({ name: "cobblestone", count: 8 });
    const plan = mining.waterCrossing(p => g.bot.blockAt(p), g.bot.entity.position, mp(40, 64, 2));
    const b = g.bot, oldJob = g.current; let placements = 0;
    if (reason === "house") g.memory.house = { x: 6, y: 64, z: 2 };
    const equip = b.equip;
    b.lookAt = async () => { if (reason === "new house") g.memory.house = { x: 3, y: 64, z: 2 }; };
    b.equip = async item => {
      await equip(item);
      if (reason === "cancelled") g.current = { name: "refugio" };
      if (reason === "reconnected") g.bot = { entity: { position: mp(50, 64, 2) } };
      if (reason === "air") { b.entity.metadata = { 1: 0 }; put(b.entity.position.offset(0, 1.62, 0).floored(), "water"); }
    };
    b.placeBlock = async () => { placements++; };
    g._waitBlock = async (p, predicate) => predicate(at(p));
    assert.equal(await g._crossWater(plan), false, reason);
    assert.equal(placements, reason === "unconfirmed" ? 1 : 0, reason);
    assert.equal(at(mp(2, 63, 2)).name, "stone");
    assert.equal(oldJob.cancelled, undefined);
  }
});

test("a fall near the far bank exits toward the destination instead of turning back", async t => {
  const { g, items } = riverGame(3);
  items.push({ name: "cobblestone", count: 8 });
  const plan = mining.waterCrossing(p => g.bot.blockAt(p), g.bot.entity.position, mp(40, 64, 2));
  const b = g.bot, looks = [];
  b.entity.position = mp(7.5, 63, 2.5); b.entity.isInWater = true;
  b.findBlock = () => b.blockAt(mp(2, 63, 2)); // old recovery chose the starting shore
  b.lookAt = async p => { looks.push(p); };
  t.mock.method(globalThis, "setTimeout", (fn) => {
    b.entity.position = mp(9.5, 64, 2.5); b.entity.isInWater = false; b.entity.onGround = true;
    queueMicrotask(fn); return {};
  });
  await g._swimToShore(Date.now() + 3000, plan);
  assert.ok(looks[0].x > 7.5); assert.equal(b.entity.position.x, 9.5);
  // The nearer starting bank remains a valid escape immediately after entering.
  b.entity.position = mp(3.2, 63, 2.5); b.entity.isInWater = true; looks.length = 0;
  await g._swimToShore(Date.now() + 3000, plan);
  assert.ok(looks[0].x < 3.2);
  b.entity.position = mp(5.8, 63, 2.5); b.entity.isInWater = true; looks.length = 0;
  await g._swimToShore(Date.now() + 3000, plan);
  assert.ok(looks[0].x < 5.8, "measure both shores from their actual landing centers");
});

test("falling during bridge traversal triggers shore recovery and stops placing underwater", async () => {
  const { g, items } = riverGame(3);
  items.push({ name: "dirt", count: 8 });
  const plan = mining.waterCrossing(p => g.bot.blockAt(p), g.bot.entity.position, mp(40, 64, 2));
  const b = g.bot, goto = b.pathfinder.goto; let recovered = 0, placements = 0;
  const place = b.placeBlock; b.placeBlock = async (...args) => { placements++; await place(...args); };
  b.pathfinder.goto = async goal => {
    if (goal.x === 6) { b.entity.position = mp(6.5, 63, 2.5); b.entity.isInWater = true; throw Error("fell"); }
    await goto(goal);
  };
  g._swimToShore = async (_end, crossing) => {
    assert.equal(crossing, plan); recovered++;
    b.entity.position = mp(9.5, 64, 2.5); b.entity.isInWater = false;
  };
  assert.equal(await g._crossWater(plan), true);
  assert.equal(recovered, 1); assert.equal(placements, 4);
});

test("bridge edge movement sneaks beyond the support face, stops if stuck and yields to air rescue", async t => {
  let tick;
  t.mock.method(globalThis, "setTimeout", fn => { tick(); queueMicrotask(fn); return {}; });
  for (const mode of ["moving", "stuck", "cancelled"]) {
    const { g } = riverGame(3); delete g._bridgeEdge;
    const b = g.bot, controls = new Map(), support = mp(2, 63, 2), face = mp(1, 0, 0);
    b.entity.position = mp(2.5, 64, 2.5);
    b.setControlState = (key, value) => controls.set(key, value);
    let ticks = 0;
    tick = () => {
      ticks++;
      if (mode === "cancelled") { g.current = { name: "respirar" }; controls.set("forward", "rescue"); }
      if (mode === "moving" && controls.get("forward")) {
        assert.equal(controls.get("sneak"), true);
        b.entity.position = b.entity.position.offset(0.15, 0, 0);
      }
    };
    const job = g.current;
    assert.equal(await g._bridgeEdge(support, face, () => g.current === job), mode === "moving");
    assert.ok(ticks > 0 && ticks <= 30);
    if (mode === "moving") assert.ok(b.entity.position.x > 3, "the side face is visible from beyond the edge");
    if (mode === "cancelled") assert.equal(controls.get("forward"), "rescue");
    else assert.equal(controls.get("forward"), false);
  }
});

test("swimming toward the destination owns water recovery even without a boat cooldown", async t => {
  let b, looked;
  let now = 10000; t.mock.method(Date, "now", () => now);
  t.mock.method(globalThis, "setTimeout", (fn, ms) => {
    if (ms !== 200) return {}; // only the swim's physics tick moves this simulated bot
    now += ms; b.entity.position = mp(12, 64, 2); b.entity.isInWater = false;
    queueMicrotask(fn); return {};
  });
  for (const x of [15, 40]) {
    const { g } = riverGame(3); b = g.bot; looked = false;
    b.entity.position = mp(6, 63, 2); b.entity.isInWater = true;
    g._crossWater = async () => assert.fail("already swimming");
    b.lookAt = async p => { looked = true; assert.equal(g._toShore, true); assert.ok(p.x > b.entity.position.x); };
    assert.equal(await g._travel(mp(x, 64, 2)), true);
    assert.equal(looked, true, "short trips must also exit the water toward the destination");
    assert.equal(!!g._toShore, false);
  }
});

test("wading movements permit shallow steps but forbid a shortcut through adjacent deep water", async () => {
  const { default: pf } = await import("mineflayer-pathfinder");
  const require = createRequire(createRequire(import.meta.url).resolve("mineflayer"));
  const registry = require("minecraft-data")("1.21.4"), Block = require("prismarine-block")(registry);
  const { g, put, at } = riverGame(); const b = g.bot;
  b.registry = registry; b.game = { minY: -64 }; b.entity.effects = {};
  b.pathfinder.bestHarvestTool = () => null;
  b.blockAt = p => {
    const blk = Block.fromStateId(registry.blocksByName[at(mp(p.x, p.y, p.z)).name].defaultState, 0);
    blk.position = p.floored(); return blk;
  };
  for (const y of [63, 62]) put(mp(4, y, 3), "water"); put(mp(4, 61, 3), "stone");
  const mv = b.pathfinder.movements = new pf.Movements(b);
  mining.protectHouseMovements(mv, b, g.memory);
  const neighbors = mv.getNeighbors, goto = b.pathfinder.goto; let wetSteps;
  b.pathfinder.goto = async goal => {
    wetSteps = mv.getNeighbors(Object.assign(mp(4, 63, 2), { remainingBlocks: 0 }));
    await goto(goal);
  };
  assert.equal(await g._travel(mp(15, 64, 2)), true);
  assert.ok(wetSteps.some(p => p.x === 5 && p.y === 63 && p.z === 2), JSON.stringify(wetSteps));
  assert.equal(wetSteps.some(p => p.x === 4 && p.z === 3), false);
  assert.equal(mv.getNeighbors, neighbors, "restore the existing house guard after wading");
});

test("swimming pose with dry standing eyes still needs air when feet and body are submerged", () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.position = mp(70, 38.8, 189); b.entity.metadata = { 1: 150 }; b.oxygenLevel = 20;
  put(mp(70, 38, 189), "water"); put(mp(70, 39, 189), "water");
  assert.equal(mining.ACTIONS.respirar.can(b), true);
  assert.notEqual(mining.airEscapeDecision(b).kind, "safe");
});

test("respirar never reports recovered air at a dry-looking head without oxygen recovery or dry land", async t => {
  for (const recovered of [false, true]) {
    const { g } = followupGame(), b = g.bot;
    g.current.name = "respirar"; b.entity.metadata = { 1: 150 }; b.oxygenLevel = 20;
    b.setControlState = () => {};
    let now = 1000, waits = 0;
    t.mock.method(Date, "now", () => now);
    t.mock.method(globalThis, "setTimeout", (fn, ms) => {
      now += ms; waits++;
      if (recovered && waits === 3) b.entity.metadata[1] = 270;
      queueMicrotask(fn); return {};
    });
    assert.equal((await g._respirar()).ok, recovered);
    assert.ok(waits >= 3, "dry-looking eyes at 10/20 cannot declare success");
    assert.equal(!!b.nyraAirSafe, recovered);
    assert.equal(b.nyraAirRecovery, !recovered);
    if (!recovered) assert.ok(now >= 21000 && now <= 21100);
    t.mock.restoreAll();
  }
});

test("air guard rearms after a finished rescue while own air keeps falling with dry-looking eyes", async () => {
  const { g, put } = followupGame(), b = g.bot, emitter = new EventEmitter();
  b.on = emitter.on.bind(emitter); b.setControlState = () => {};
  b.entity.position = mp(70, 38.8, 189); b.entity.metadata = { 1: 150 }; b.oxygenLevel = 20;
  put(mp(70, 38, 189), "water"); put(mp(70, 39, 189), "water");
  let rescues = 0;
  g._run = async () => { rescues++; g.current = null; };
  g._installAirGuard(b); emitter.emit("physicsTick"); await g._airTask;
  assert.equal(rescues, 1);
  put(mp(70, 39, 189), "air"); b.entity.metadata[1] = 135;
  const returning = g.current = { name: "ir_casa" };
  emitter.emit("physicsTick"); await g._airTask;
  assert.equal(rescues, 2); assert.equal(returning.cancelled, true);
  b.entity.metadata[1] = 270; g.current = { name: "ir_casa" };
  emitter.emit("physicsTick"); await g._airTask;
  assert.equal(rescues, 2); assert.equal(b.nyraAirRecovery, false);
});

test("surface travel keeps the original depth floor through segments and the final exact goal", async () => {
  const { g } = followupGame(), b = g.bot;
  b.entity.position = mp(96, 66, 191);
  g.memory.house = { x: 0, y: 66, z: 0 };
  const allowed = { x: 80, y: 62, z: 191, toBreak: [] };
  const mv = b.pathfinder.movements;
  Object.assign(mv, { exclusionAreasBreak: [], exclusionAreasPlace: [], blocksCantBreak: new Set(),
    getNeighbors: () => [allowed, { x: 77, y: 45, z: 189 }, { x: 74, y: 61, z: 189 },
      { x: 0, y: 66, z: 1, toBreak: [mp(0, 67, 1)] }] });
  mining.protectHouseMovements(mv, b, g.memory);
  const houseGuard = mv.getNeighbors, goals = [];
  b.pathfinder.goto = async goal => {
    goals.push(goal);
    assert.deepEqual(mv.getNeighbors({}), [allowed], "reject caves and retain the house veto");
    b.entity.position = mp(goal.x, goal.y ?? 68, goal.z);
  };
  assert.equal(await g._goto(mp(51, 66, 191), 1000), true);
  assert.ok(goals.length >= 3); assert.equal(goals.at(-1).y, 66);
  assert.equal(mv.getNeighbors, houseGuard);
});

test("intentional underground goals and trips starting in caves keep their vertical routes", async () => {
  for (const fromCave of [false, true]) {
    const { g, put } = followupGame(), b = g.bot;
    if (fromCave) {
      put(mp(1, 65, 2), "air"); b.blockAt(mp(1, 65, 2)).skyLight = 0;
      put(mp(1, 68, 2), "stone");
    }
    const nodes = [{ x: 2, y: 43, z: 2 }], mv = b.pathfinder.movements;
    mv.getNeighbors = () => nodes;
    b.pathfinder.goto = async () => { assert.deepEqual(mv.getNeighbors({}), nodes); };
    assert.equal(await g._walkTo(mp(3, fromCave ? 64 : 35, 2), 1000), true);
  }
});

test("low-air travel rejects wet neighbor nodes and never starts a route while submerged", async () => {
  for (const oxygen of [14, 18]) {
    const { g, put } = followupGame(), b = g.bot, mv = b.pathfinder.movements;
    b.entity.metadata = { 1: oxygen * 15 }; b.oxygenLevel = 20;
    const dry = { x: 2, y: 64, z: 2 }, wet = { x: 3, y: 64, z: 2 };
    put(mp(3, 64, 2), "water"); mv.getNeighbors = () => [dry, wet];
    const original = mv.getNeighbors;
    b.pathfinder.goto = async () => { assert.deepEqual(mv.getNeighbors({}), oxygen < 18 ? [dry] : [dry, wet]); };
    assert.equal(await g._walkTo(mp(4, 64, 2), 1000), true);
    assert.equal(mv.getNeighbors, original);
  }
  const { g, put } = followupGame(), b = g.bot;
  b.entity.metadata = { 1: 210 }; put(mp(1, 65, 2), "water");
  b.pathfinder.goto = async () => assert.fail("recover air before travel, including the short final leg");
  assert.equal(await g._goto(mp(5, 64, 2), 1000), false);
  assert.equal(b.nyraAirRecovery, true);
});

test("failed surface routes fall back to short dry steps without descending into cave landings", async () => {
  const { g, put, events } = followupGame(), b = g.bot;
  for (let x = -8; x <= 50; x++) for (let z = -8; z <= 12; z++) put(mp(x, 65, z), "stone");
  b.entity.position = mp(1, 66, 2);
  const goals = [];
  b.pathfinder.goto = async goal => {
    if (goal.y == null) throw new Error("no surface path to distant goal");
    assert.ok(goal.y >= 62); assert.ok(b.entity.position.distanceTo(goal) <= 9);
    goals.push(goal); b.entity.position = mp(goal.x, goal.y, goal.z);
  };
  assert.equal(await g._goto(mp(46, 66, 2), 1000), true);
  assert.ok(goals.length > 4);
  assert.ok(events.some(s => /superficie/.test(s)));
});

test("surface route failure stays bounded without loaded dry land and restores movements on cancellation", async () => {
  const { g } = followupGame(), b = g.bot, mv = b.pathfinder.movements;
  const original = mv.getNeighbors = () => [{ x: 2, y: 40, z: 2 }];
  let attempts = 0;
  b.pathfinder.goto = async () => { attempts++; throw new Error("no path"); };
  assert.equal(await g._goto(mp(46, 64, 2), 1000), false);
  assert.ok(attempts <= 3); assert.equal(mv.getNeighbors, original);
  const rescue = { name: "respirar" }; let cleared = 0;
  b.pathfinder.setGoal = () => { cleared++; };
  b.pathfinder.goto = async () => { g.current = rescue; };
  assert.equal(await g._walkTo(mp(3, 64, 2), 1000), false);
  assert.equal(g.current, rescue); assert.equal(cleared, 0); assert.equal(mv.getNeighbors, original);
});

test("surface fallback does not start the last leg after travel yields to a new rescue", async () => {
  const { g } = followupGame();
  const rescue = { name: "respirar" };
  g._travel = async () => { g.current = rescue; return true; };
  g.bot.pathfinder.goto = async () => assert.fail("the old trip must leave the new action alone");
  assert.equal(await g._goto(mp(10, 64, 2), 1000), false);
  assert.equal(g.current, rescue);
});

test("returning through the house door preserves the surface floor from before the approach", async () => {
  const { g, put } = followupGame(), b = g.bot;
  g.memory.house = { x: 0, y: 66, z: 0 };
  b.entity.position = mp(-25, 66, 2); put(mp(0, 66, 2), "oak_door", { open: false });
  const nodes = [{ x: -2, y: 62, z: 2 }, { x: -2, y: 60, z: 2 }];
  b.pathfinder.movements.getNeighbors = () => nodes;
  g._travel = async (pos, minY) => {
    assert.equal(minY, 62);
    b.entity.position = mp(-5, 62, 2); return true;
  };
  b.pathfinder.goto = async goal => {
    assert.deepEqual(b.pathfinder.movements.getNeighbors({}), [nodes[0]]);
    b.entity.position = mp(goal.x, goal.y, goal.z);
  };
  assert.equal(await g._crossHouse(true, 62), true);
});

test("surface steps bypass roofed cave landings and keep to loaded open dry ground", async () => {
  const { g, put } = followupGame(), b = g.bot;
  b.entity.position = mp(1, 66, 2);
  put(mp(7, 65, 2), "stone");
  put(mp(7, 67, 2), "air"); b.blockAt(mp(7, 67, 2)).skyLight = 0;
  put(mp(7, 70, 2), "stone"); // tempting dry landing inside a cave
  put(mp(5, 65, 6), "stone"); // open diagonal detour
  b.pathfinder.goto = async goal => {
    assert.deepEqual([goal.x, goal.y, goal.z], [5, 66, 6]);
    b.entity.position = mp(goal.x, goal.y, goal.z);
  };
  assert.equal(await g._surfaceStep(mp(40, 66, 2), 62), true);
});

test('respawn: avoids punching even a lone close zombie', () => {
  const { g } = followupGame(), b = g.bot;
  b.nyraDeath = { at: Date.now(), pos: b.entity.position.clone() };
  const z = { name: 'zombie', position: b.entity.position.offset(1, 0, 0), isValid: true }; b.entities = { z };
  b.health = 10; assert.equal(g._shouldFlee(z), true);
  b.health = 9; assert.equal(g._shouldFlee(z), true);
  b.health = 20; b.entities.other = { ...z, position: b.entity.position.offset(2, 0, 0) }; assert.equal(g._shouldFlee(z), true);
  delete b.entities.other; b.nyraDeath.at -= 61000; assert.equal(g._shouldFlee(z), true);
});

test('respawn: two deaths in under two minutes lock movement until protected and safe', () => {
  const { g } = followupGame(), b = g.bot; b.time.timeOfDay = 14000;
  for (const at of [1000, 31000]) mining.recordLocalDeath(g.memory, b.entity.position, at);
  assert.equal(g._spawnCampLocked(), true);
  b.time.timeOfDay = 6000; assert.equal(g._spawnCampLocked(), true);
  delete g.memory.spawnCamp.pending; assert.equal(g._spawnCampLocked(), false);
  b.time.timeOfDay = 14000; assert.equal(g._spawnCampLocked(), false);
  const m = {}; for (const at of [0, 120000]) mining.recordLocalDeath(m, b.entity.position, at);
  assert.equal(m.spawnCamp, undefined);
  mining.recordLocalDeath(m, b.entity.position.offset(20, 0, 0), 239999); assert.ok(m.spawnCamp);
});

test('spawn shelter closes the door without traveling and guards in place', async () => {
  const { g, put, at } = followupGame(), b = g.bot;
  g.memory.house = { x: 0, y: 64, z: 0 }; put(mp(0,64,2), 'oak_door', { open: true });
  g._goto = async () => assert.fail('must stay at spawn');
  g._guardShelter = async () => { assert.equal(at(mp(0,64,2)).getProperties().open, false); g.current.cancelled = true; };
  await g._spawnShelter();
});

test('mine descent fills an air floor before clearing and confirms support', async () => {
  const { g, put } = followupGame(); const p = mp(2,63,2); let placed = 0;
  g._fillAt = async q => { placed++; put(q, 'dirt'); return true; };
  assert.equal(await g._clearMineStep(p, Date.now()+1000), true); assert.equal(placed, 1);
});

test('failed air floor repair pauses that step across jobs but permits another route', async () => {
  const { g } = followupGame(); let attempts = 0;
  g._fillAt = async () => { attempts++; return false; };
  const p = mp(2,63,2);
  assert.equal(await g._clearMineStep(p, Date.now()+1000), false);
  g.current = { name: 'escapar' };
  assert.equal(await g._clearMineStep(p, Date.now()+1000), false);
  assert.equal(await g._repairMineStep(p, Date.now()+1000, () => true), false);
  assert.equal(attempts, 1);
  assert.equal(await g._clearMineStep(mp(1,63,3), Date.now()+1000), false);
  assert.equal(attempts, 2);
});

test('unarmed respawn escape uses stationary shelter instead of cave stairs', async () => {
  const { g } = followupGame(), b = g.bot;
  b.nyraDeath = { at: Date.now(), pos: b.entity.position.clone() }; b.health = 8;
  g._exitCave = g._goto = async () => assert.fail('no broken escape route');
  let sheltered = 0; g._spawnShelter = async () => { sheltered++; return { ok: true }; };
  assert.equal((await g._escapar({ name: 'zombie' })).ok, true); assert.equal(sheltered, 1);
});

test('spawn shelter places walls and roof without filling its body', async () => {
  const { g, put } = followupGame(), b = g.bot, p = b.entity.position.floored(), placed = [];
  g._placeAt = async q => { assert.equal(q.equals(p) || q.equals(p.offset(0,1,0)), false); placed.push(q); put(q, 'dirt'); return true; };
  g._guardShelter = async () => { g.current.cancelled = true; };
  await g._spawnShelter(); assert.equal(placed.length, 9); assert.ok(placed.some(q => q.equals(p.offset(0,2,0))));
});


test("followup door: a server refusal to open never permits destructive replacement", async () => {
  const { g, put, door, events } = doorRecoveryGame();
  put(door, "birch_door", { half: "lower", open: false });
  put(door.offset(0, 1, 0), "birch_door", { half: "upper" });
  g.bot.activateBlock = async () => {};
  g._waitBlock = async (p, predicate) => predicate(g.bot.blockAt(p));
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
  assert.equal(events.some(s => s.startsWith("dig:")), false);
});

test("followup door: a door arriving during replacement preparation cannot be excavated", async () => {
  const { g, put, door, events } = doorRecoveryGame();
  let checks = 0;
  const at = g.bot.blockAt;
  g.bot.blockAt = p => {
    // Install it only after the initial doorway validation and replacement check.
    if (g._doorRepair && p.equals(door.offset(0, 1, 0)) && ++checks === 1)
      put(p, "birch_door", { half: "upper" });
    return at(p);
  };
  assert.equal(await g._repairHouseDoor({ x: 8, y: 68, z: -175 }), false);
  assert.equal(events.some(s => s.startsWith("dig:")), false);
});

test("survival regression: surface combat flees at LOW_HP before another hit", async t => {
  const { g, items } = followupGame(), b = g.bot;
  g.current.name = "pelear"; items.push({ name: "stone_sword", count: 1 });
  const z = { name: "zombie", isValid: true, height: 1.8, position: b.entity.position.offset(2, 0, 0) };
  let hits = 0, fled = 0;
  g._equipArmor = async () => {};
  b.attack = () => { hits++; b.health = 8; };
  g._escapar = async target => { assert.equal(target, z); fled++; };
  t.mock.method(globalThis, "setTimeout", fn => { queueMicrotask(fn); return {}; });
  await g._pelear(z);
  assert.equal(hits, 1); assert.equal(fled, 1);
});

test("survival regression: axe combat yields before the first blow even against one hostile", async t => {
  const { g, items } = followupGame(), b = g.bot;
  g.current.name = "pelear"; items.push({ name: "stone_axe", count: 1 });
  const z = { name: "zombie", isValid: true, height: 1.8, position: b.entity.position.offset(2, 0, 0) };
  b.entities.z = z;
  let hits = 0, fled = 0;
  g._equipArmor = async () => {};
  b.attack = () => { hits++; b.entities.other = { ...z, position: b.entity.position.offset(6, 0, 0) }; };
  g._escapar = async () => { fled++; };
  t.mock.method(globalThis, "setTimeout", fn => { if (hits > 2) z.isValid = false; queueMicrotask(fn); return {}; });
  await g._pelear(z);
  assert.equal(hits, 0); assert.equal(fled, 1);
});

test("survival regression: no eating with a live zombie at three blocks, even after combat", async () => {
  const { g, items } = followupGame(), b = g.bot;
  b.food = 15; b.health = 8; items.push({ name: "bread", count: 1 }); b.registry.foodsByName.bread = {};
  const z = { name: "zombie", isValid: true, position: b.entity.position.offset(3, 0, 0) };
  b.entities.z = z; b.nearestEntity = f => Object.values(b.entities).find(f);
  let meals = 0; b.consume = async () => { meals++; };
  g.current = null; await g._eat(); assert.equal(meals, 0);
  z.isValid = false; await g._eat(); assert.equal(meals, 1);
});

test("survival regression: respawning beside the last killer cannot restart the punching exception", () => {
  const { g } = followupGame(), b = g.bot;
  const z = { name: "zombie", isValid: true, position: b.entity.position.offset(1, 0, 0) };
  b.entities.z = z; b.nyraDeath = { at: Date.now() - 30000, pos: b.entity.position.clone(), by: "zombie" };
  assert.equal(g._shouldFlee(z), true);
});

test("survival regression: daylight refuge request hunts nearby food at hunger fifteen to seventeen", async t => {
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  for (const hunger of [15, 16, 17]) {
    const { g } = followupGame(), b = g.bot;
    b.health = 2; b.food = hunger;
    const cow = { id: 9, name: "cow", isValid: true, position: b.entity.position.offset(3, 0, 0) };
    b.entities[9] = cow; b.nearestEntity = f => Object.values(b.entities).find(f);
    assert.equal(nextAuto(b, ["cazar"], g.memory), "cazar");
    let hunts = 0;
    g._cazar = async () => { hunts++; return { ok: true }; };
    g._refugio = async () => assert.fail("daylight food must take priority over another refuge");
    g._unstuck = g._eat = g._equipArmor = g._checkFootProgress = async () => true;
    g._scheduleAuto = () => {};
    await g._run("refugio"); assert.equal(hunts, 1);
  }
});

test("survival regression: critical health eats safe raw meat despite a nearby furnace", async () => {
  const { g, items } = followupGame(), b = g.bot;
  b.health = 2; b.food = 15; items.push({ name: "beef", count: 1 }); b.registry.foodsByName.beef = {};
  b.findBlock = () => ({ name: "furnace" });
  let meals = 0; b.consume = async () => { meals++; b.food = 18; };
  await g._eat(); assert.equal(meals, 1); assert.equal(b.food, 18);
});

test("survival regression: repeated nighttime refuge jobs preserve existing cover and pending roof", async () => {
  const { g, zombie } = coveredFollowupGame(), b = g.bot;
  b.health = 2; b.food = 16; b.time.timeOfDay = 14000; zombie.isValid = false;
  g.memory.shelterPit = { entrance: [1, 67, 2] };
  b.waitForChunksToLoad = async () => {};
  g._capShelterRoof = g._shelterGround = g._climbOut = g._climbUp = async () => assert.fail("keep the existing enclosure");
  let holds = 0; g._holdShelter = async () => { holds++; return { ok: false }; };
  for (let k = 0; k < 4; k++) { g.current = { name: "refugio" }; await g._refugio(); }
  assert.equal(holds, 4); assert.deepEqual(g.memory.shelterPit.entrance, [1, 67, 2]);
});

test("survival regression: damage while aiming aborts the imminent attack", async () => {
  const { g, items } = followupGame(), b = g.bot;
  g.current.name = "pelear"; items.push({ name: "stone_sword", count: 1 });
  const z = { name: "zombie", isValid: true, height: 1.8, position: b.entity.position.offset(2, 0, 0) };
  let hits = 0, fled = 0;
  g._equipArmor = async () => {};
  b.lookAt = async () => { b.health = 8; };
  b.attack = () => { hits++; z.isValid = false; };
  g._escapar = async () => { fled++; };
  await g._fight(z); assert.equal(hits, 0); assert.equal(fled, 1);
});

test("survival regression: shelter walls permit eating only while the zombie stays outside", async () => {
  const { g, zombie, items } = coveredFollowupGame(), b = g.bot;
  b.food = 15; items.push({ name: "bread", count: 2 }); b.registry.foodsByName.bread = {};
  let meals = 0; b.consume = async () => { meals++; };
  await g._eat(); assert.equal(meals, 1, "solid wall separates the zombie");
  zombie.position = b.entity.position.offset(0.2, 0, 0);
  await g._eat(); assert.equal(meals, 1, "a roof does not protect against a zombie inside");
});

test("survival regression: emergency hunt collects and eats a lone cow before resuming work", async t => {
  const { g, items } = followupGame(), b = g.bot;
  b.health = 2; b.food = 15; b.registry.foodsByName.beef = {};
  const cow = { id: 9, name: "cow", isValid: true, position: b.entity.position.offset(2, 0, 0) };
  b.entities[9] = cow; b.nearestEntity = f => Object.values(b.entities).find(f);
  g._huntPath = () => true; g._fight = async e => { assert.equal(e, cow); e.isValid = false; };
  g._pickup = async () => { items.push({ name: "beef", count: 1 }); return "1 beef"; };
  g._unstuck = g._equipArmor = g._checkFootProgress = async () => true; g._scheduleAuto = () => {};
  b.consume = async () => { b.food = 18; };
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  await g._run("refugio"); assert.equal(cow.isValid, false); assert.equal(b.food, 18);
});

test("survival regression: a starving shelter pit can select surface food after dawn", () => {
  const { g, zombie, put } = coveredFollowupGame(), b = g.bot;
  zombie.isValid = false; b.health = 2; b.food = 16;
  put(b.entity.position.offset(0, 1, 0), "air");
  b.blockAt(b.entity.position.offset(0, 1, 0)).skyLight = 0;
  g.memory.shelterPit = { entrance: [1, 67, 2] };
  const cow = { id: 9, name: "cow", isValid: true, position: b.entity.position.offset(5, 3, 0) };
  put(cow.position.offset(0, 1, 0), "air"); b.blockAt(cow.position.offset(0, 1, 0)).skyLight = 15;
  b.entities[9] = cow; b.nearestEntity = f => Object.values(b.entities).find(f);
  assert.equal(nextAuto(b, [], g.memory), "cazar");
  b.time.timeOfDay = 14000; assert.equal(mining.ACTIONS.cazar.can(b), false);
  b.time.timeOfDay = 6000; delete g.memory.shelterPit;
  assert.equal(mining.ACTIONS.cazar.can(b), false, "ordinary cave hunting still rejects surface prey");
});

test("NYRA: un pozo sin registro tiene prioridad sobre la casa y la cama de noche", async () => {
  const { g, put, zombie } = coveredFollowupGame(), b = g.bot;
  b.health = 20; b.time.timeOfDay = 23500;
  g.memory.house = { x: 40, y: 64, z: 0, done: true };
  g.memory.bed = [42, 64, 1];
  put(b.entity.position.offset(0,-1,0), "dirt");
  b.waitForChunksToLoad = async () => {};
  g._goto = g._climbOut = g._tryRepairHouseDoor = async () => assert.fail("no salir");
  g._waitShelterNight = async () => false;
  g._event = () => {};
  assert.equal(g._defendShelter(), false);
  assert.equal(await g._refugio(), null);
  assert.deepEqual(g.memory.shelterPit.entrance, [1,67,2]);
  zombie.isValid = false;
  assert.equal(await g._repairHouseDoor({ x:40, y:64, z:2 }), false);
  assert.equal(await g._dormirEnCama(), null);
});

test("NYRA: con pico y vida completa escapa del zombi incluso tras reaparecer", () => {
  const { g, items } = followupGame(), b = g.bot;
  items.push({ name: "wooden_pickaxe", count: 1 });
  g.current.name = "refugio";
  const z = { name: "zombie", isValid: true, position: b.entity.position.offset(2.7,0,0) };
  b.nearestEntity = f => [z].find(f);
  b.entities = { z };
  const actions = [];
  g._run = name => actions.push(name);
  assert.equal(g._defendShelter(), true);
  assert.deepEqual(actions, ["escapar"]);
  b.nyraDeath = { at: Date.now(), pos: b.entity.position.clone(), by: "skeleton" };
  assert.equal(g._shouldFlee(z), true);
});

test("NYRA: dos muertes distantes priorizan cobertura local sobre la puerta y el inventario", async () => {
  const { g } = doorRecoveryGame(), b = g.bot;
  mining.recordLocalDeath(g.memory, mp(-23,68,-164), 0);
  mining.recordLocalDeath(g.memory, mp(13,67,-182), 61000);
  b.entity.position = mp(13.5,67,-182.5);
  b.time.timeOfDay = 14000;
  b.inventory.emptySlotCount = () => 0;
  const order = [];
  g._organizeInventory = g._ir_casa = g._tryRepairHouseDoor = async () => order.push("viaje");
  g._scheduleAuto = g._eat = g._equipArmor = () => {};
  g._placeAt = async () => order.push("tapa");
  g._guardShelter = async () => { order.push("guardia"); g.current.cancelled = true; };
  await g._run("ir_casa");
  assert.equal(order[0], "tapa"); assert.equal(order.at(-1), "guardia");
  assert.ok(!order.includes("viaje"));
  b.time.timeOfDay = 6000;
  b.nearestEntity = f => [{ name:"zombie", position:b.entity.position.offset(16,0,0) }].find(f);
  assert.equal(g._spawnCampLocked(), true);
  b.nearestEntity = () => null;
  assert.equal(g._spawnCampLocked(), false);
});

test("NYRA: sin bloques de respawn cava tierra en el lugar y tapa el pozo", async () => {
  const { g, put, items, at } = followupGame(), b = g.bot, p = b.entity.position.clone();
  for (let y = 1; y <= 4; y++) for (const x of [0,1,-1]) put(p.offset(x,-y,0), "dirt");
  b.dig = async block => {
    put(block.position, "air"); b.entity.position = block.position;
    items.push({ name:"dirt", count:1 });
  };
  g._guardShelter = async () => { g.current.cancelled = true; };
  await g._spawnShelter();
  assert.ok(b.entity.position.equals(p.offset(0,-3,0)));
  assert.equal(at(p.offset(0,-1,0)).name, "dirt");
  assert.deepEqual(g.memory.shelterPit.entrance, [1,64,2]);
});

test("NYRA: NoPath desde la cama suspende la reparación y permite sólo un acceso diurno seguro", async () => {
  const { g, door, put } = doorRecoveryGame(), b = g.bot;
  b.entity.position = mp(13.5,67,-182.5);
  g.memory.bed = [14,67,-182];
  b.time.timeOfDay = 14000;
  g._travel = async () => true; g._waterAhead = () => false;
  b.pathfinder.goto = async () => { throw Object.assign(Error("NoPath"), { name:"NoPath" }); };
  let repairs = 0;
  g._tryRepairHouseDoor = async () => { repairs++; return false; };
  assert.equal(await g._crossHouse(true), false);
  assert.deepEqual(g.memory.bedRoute.door, [8,68,-175]);
  b.time.timeOfDay = 6000;
  b.nearestEntity = f => [{ name:"zombie", position:b.entity.position.offset(10,0,0) }].find(f);
  assert.equal(await g._repairHouseDoor(door), false);
  assert.equal(repairs, 0);
  b.nearestEntity = () => null;
  const mv = b.pathfinder.movements, dirt = mp(7,68,-176);
  put(dirt, "dirt"); put(door, "oak_door");
  const neighbors = mv.getNeighbors = () => [dirt, door].map(q => ({ ...q, toBreak:[q] }));
  b.pathfinder.goto = async goal => {
    assert.deepEqual(mv.getNeighbors({}).map(n => n.toBreak[0]), [dirt]);
    await b.dig(b.blockAt(dirt));
    b.entity.position = mp(goal.x,goal.y,goal.z);
  };
  assert.equal((await g._ir_casa()).ok, true);
  assert.equal(g.memory.bedRoute, undefined);
  assert.equal(mv.getNeighbors, neighbors);
  assert.equal(b.blockAt(door).name, "oak_door");
});

async function survivalEvents(t, overrides = {}) {
  const { default: mineflayer } = await import("mineflayer");
  const { g, items } = followupGame();
  const b = Object.assign(new EventEmitter(), g.bot, {
    loadPlugin() {}, quit() { this.emit("end"); },
    nearestEntity(filter) { return Object.values(this.entities).find(filter); },
  });
  Object.assign(b, overrides);
  t.mock.method(mineflayer, "createBot", () => b);
  g.bot = null; g.current = null; g.viewerPort = 0;
  await g.start();
  t.after(() => g.stop());
  const actions = [];
  g._run = (name, target) => { actions.push([name, target]); g.current = { name }; };
  items.push({ name: "stone_sword", count: 1 }, { name: "bread", count: 3 });
  b.registry.foodsByName.bread = {};
  b.food = 13;
  const zombie = b.entities[1] = { name: "zombie", isValid: true, position: b.entity.position.offset(8, 0, 0) };
  return { g, b, zombie, actions };
}

test("NYRA: enderman neutral, golpe a cuatro bloques y caducidad a los 30 segundos", async t => {
  const { g, b, zombie: mob, actions } = await survivalEvents(t);
  let now = Date.now();
  t.mock.method(Date, "now", () => now);
  mob.name = "enderman";
  mob.position = b.entity.position.offset(2, 0, 0);
  g.current = { name: "minar" };
  b.emit("physicsTick");
  assert.deepEqual(actions, []);
  mob.position = b.entity.position.offset(4.01, 0, 0);
  b.emit("entityHurt", b.entity);
  assert.deepEqual(actions, []);
  mob.position = b.entity.position.offset(4, 0, 0);
  b.emit("entityHurt", b.entity);
  assert.deepEqual(actions, [["escapar", mob]]);
  assert.equal(b.nyraLastHitBy, "enderman");
  g.current = null;
  now += 29999;
  b.emit("physicsTick");
  assert.equal(actions.length, 2);
  g.current = null;
  mob.position = b.entity.position.offset(2, 0, 0);
  now += 1001;
  b.emit("physicsTick");
  assert.equal(actions.length, 2);
  assert.equal(g._mealUnsafe(), false);
});

test("NYRA: reconoce al enderman que Mineflayer informó incluso tras teletransportarse", async t => {
  const { g, b, zombie: mob, actions } = await survivalEvents(t);
  mob.name = "enderman";
  b.entities[2] = { name: "enderman", position: b.entity.position.offset(1, 0, 0) };
  b.emit("entityHurt", b.entity, mob);
  assert.deepEqual(actions, [["escapar", mob]]);
  mob.isValid = false;
  b.nyraDamageAt -= 3100;
  assert.equal(g._mealUnsafe(), false);
});

test("NYRA: un zombi identificado no provoca al enderman vecino al actualizar la vida", async t => {
  const { b, zombie, actions } = await survivalEvents(t);
  zombie.position = b.entity.position.offset(2, 0, 0);
  b.entities[2] = { name: "enderman", position: b.entity.position.offset(1, 0, 0) };
  b.emit("entityHurt", b.entity, zombie);
  b.health -= 2;
  b.emit("health");
  assert.deepEqual(actions, [["pelear", zombie]]);
  assert.equal(b.nyraEnderman, undefined);
});

test("NYRA: la pérdida de vida al minar activa la huida del enderman sin entityHurt", async t => {
  const { g, b, zombie: mob, actions } = await survivalEvents(t);
  mob.name = "enderman";
  mob.position = b.entity.position.offset(3, 0, 0);
  b.inventory.items = () => [{ name: "wooden_pickaxe", count: 1 }];
  g.current = { name: "minar" };
  g._mineRoute = { bot: b, job: g.current };
  b.health = 14;
  b.emit("health");
  assert.deepEqual(actions, [["escapar", mob]]);
});

for (const kind of ["agua", "techo"]) test(`NYRA: escapa del enderman hacia ${kind} a ocho bloques`, async () => {
  const { g, put } = followupGame(), b = g.bot, p = b.entity.position, dest = p.offset(8, 0, 0);
  put(dest.offset(0, -1, 0), "stone");
  if (kind === "agua") put(dest, "water");
  else put(dest.offset(0, 2, 0), "stone");
  put(p.offset(1, -1, 0), "stone");
  put(p.offset(1, 3, 0), "stone");
  g._walkTo = async q => { assert.ok(q.equals(dest)); b.entity.position = q; return true; };
  assert.equal((await g._escapar({ name: "enderman" })).ok, true);
  assert.ok(b.entity.position.equals(dest));
});

test("NYRA: sin agua ni techo cava un solo bloque y construye el apoyo y la tapa", async () => {
  const { g, put, items, at, events } = followupGame(), b = g.bot, p = b.entity.position;
  items.push({ name: "dirt", count: 3 });
  for (const x of [0, 1]) for (const y of [-1, -2]) put(p.offset(x, y, 0), "dirt");
  put(p.offset(9, 0, 0), "water");
  b.waitForTicks = async () => { b.entity.position = p.offset(0, -1, 0); };
  assert.equal((await g._escapar({ name: "enderman" })).ok, true);
  assert.deepEqual(events.filter(e => e.startsWith("dig:")), ["dig:dirt"]);
  assert.equal(at(p.offset(0, 1, 0)).name, "dirt");
});

test("NYRA: con sólo un pico de madera obtiene adoquín sin profundizar el refugio del enderman", async () => {
  const { g, put, items, at } = followupGame(), b = g.bot, p = b.entity.position;
  items.push({ name: "wooden_pickaxe", count: 1 });
  for (const [x, z] of [[0, 0], [1, 0], [-1, 0], [0, 1]]) {
    for (const y of [-1, -2]) put(p.offset(x, y, z), "stone");
  }
  const dig = b.dig;
  const drops = { name: "cobblestone", count: 0 };
  b.dig = async block => {
    assert.equal(block.position.y, p.y - 1);
    assert.equal(b.heldItem.name, "wooden_pickaxe");
    await dig(block);
    if (!drops.count++) items.push(drops);
    b.entity.position = p.offset(0, -1, 0);
  };
  assert.equal((await g._escapar({ name: "enderman" })).ok, true);
  assert.equal(at(p.offset(0, 1, 0)).name, "cobblestone");
});

test("NYRA: desvía la mirada a la cara del enderman incluso si apunta detrás", async t => {
  const aims = [], turns = [], plugins = [];
  const { b, zombie: mob } = await survivalEvents(t, {
    lookAt: undefined, loadPlugin(plugin) { plugins.push(plugin); },
  });
  b.lookAt = async p => aims.push(p);
  b.look = async (yaw, pitch) => turns.push(pitch);
  plugins.find(fn => fn.name === "guardEndermanGaze")(b);
  const p = b.entity.position;
  mob.name = "enderman";
  mob.position = p.offset(16, 0, 0);
  await b.lookAt(p.offset(32, 3.48, 0), true);
  assert.ok(aims[0].y < p.y);
  await b.lookAt(mob.position, true);
  assert.ok(aims[1].equals(mob.position));
  await b.look(-Math.PI / 2, Math.atan2(0.93, 16));
  assert.ok(turns[0] < 0);
  mob.position = p.offset(16.1, 0, 0);
  const face = mob.position.offset(0, 2.55, 0);
  await b.lookAt(face);
  assert.ok(aims[2].equals(face));
});

test("NYRA: health y el fin de tarea frenan la comida a 8 bloques y tras daño repetido", async t => {
  const { g, b, zombie } = await survivalEvents(t);
  let meals = 0;
  b.consume = async () => { meals++; };
  const eat = t.mock.method(g, "_eat");
  b.emit("health");
  assert.equal(eat.mock.callCount(), 0);
  await g._eat();
  assert.equal(meals, 0);
  zombie.position = b.entity.position.offset(8.1, 0, 0);
  await g._eat();
  assert.equal(meals, 1);
  zombie.isValid = false;
  for (const hp of [18, 16, 14]) { b.health = hp; b.emit("health"); await g._eat(); }
  assert.equal(meals, 1);
  b.food = 0; b.health--; b.emit("health");
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(meals, 2);
});

test("NYRA: daño tras descartar otro piso provoca huida sin perseguir a través del techo", async t => {
  const { g, b, zombie, actions } = await survivalEvents(t);
  zombie.position = b.entity.position.offset(0, 7, 0);
  assert.match((await g._pelear(zombie)).text, /otro nivel/);
  b.emit("entityHurt", b.entity);
  assert.deepEqual(actions, [["escapar", zombie]]);
});

test("NYRA: tras descartar otro piso reacciona a 3 bloques sin esperar otro golpe", async t => {
  const { g, b, zombie, actions } = await survivalEvents(t);
  zombie.position = b.entity.position.offset(0, 7, 0);
  assert.match((await g._pelear(zombie)).text, /otro nivel/);
  zombie.position = b.entity.position.offset(3, 0, 0);
  b.emit("physicsTick");
  assert.deepEqual(actions, [["pelear", zombie]]);
});

test("NYRA: 40 ticks con escapar en cooldown no cancelan la tarea", async t => {
  const { g, b, zombie, actions } = await survivalEvents(t);
  zombie.position = b.entity.position.offset(2, 0, 0);
  g._shouldFlee = () => true;
  b.nyraActionBlockedUntil = { escapar: Date.now() + 5000 };
  const cancel = t.mock.method(g, "_cancel");
  for (let i = 0; i < 40; i++) g._reactToThreat(false);
  assert.equal(cancel.mock.callCount(), 0);
  assert.deepEqual(actions, []);
});

test("NYRA: si _run tarda en fijar current, solo otro golpe adelanta el reintento", async t => {
  const { g, b, zombie } = await survivalEvents(t);
  zombie.position = b.entity.position.offset(2, 0, 0);
  let now = Date.now();
  t.mock.method(Date, "now", () => now);
  const cancel = t.mock.method(g, "_cancel");
  const run = t.mock.method(g, "_run", () => {});
  for (let i = 0; i < 40; i++) b.emit("physicsTick");
  assert.equal(cancel.mock.callCount(), 1);
  assert.equal(run.mock.callCount(), 1);
  now += 500;
  g._reactToThreat(true);
  assert.equal(run.mock.callCount(), 2);
  now += 999;
  b.emit("physicsTick");
  assert.equal(run.mock.callCount(), 2);
  now++;
  b.emit("physicsTick");
  assert.equal(run.mock.callCount(), 3);
});

test("NYRA: en cueva con 10 de vida interrumpe la pelea y sale aunque el hostil esté a 16", async t => {
  const { g, b, zombie, actions } = await survivalEvents(t);
  b.entity.position = mp(-63, 61, -171);
  b.blockAt = p => ({ skyLight: 0, boundingBox: p.y >= 65 ? "block" : "empty", name: p.y >= 65 ? "stone" : "air" });
  zombie.position = b.entity.position.offset(16, 0, 0);
  const fight = g.current = { name: "pelear" };
  b.health = 10; b.emit("health");
  assert.equal(fight.cancelled, true);
  assert.deepEqual(actions, [["escapar", zombie]]);
  b.consume = async () => assert.fail("no comer durante la retirada");
  await g._eat();
  b.pathfinder = {};
  const exit = t.mock.method(g, "_exitCave", async () => true);
  await g._escapar(zombie);
  assert.deepEqual(exit.mock.calls[0].arguments, [true]);
});

test("NYRA: health antes de spawn no inicia comida y spawn activa refugio sin esperar el auto", async t => {
  const { default: mineflayer } = await import("mineflayer");
  const { g } = followupGame(), b = Object.assign(new EventEmitter(), g.bot, { loadPlugin() {}, quit() { this.emit("end"); } });
  t.mock.method(mineflayer, "createBot", () => b);
  const actions = [];
  g._eat = () => actions.push("comer");
  g._run = name => actions.push(name);
  g.bot = null; g.current = null; g.viewerPort = 0;
  await g.start();
  t.after(() => g.stop());
  mining.recordLocalDeath(g.memory, mp(-23,68,-164), 0);
  mining.recordLocalDeath(g.memory, mp(13,67,-182), 32000);
  b.time.timeOfDay = 14000;
  b.emit("health");
  assert.deepEqual(actions, []);
  // En una reaparición ya se consumieron los listeners once del primer login.
  for (const listener of b.rawListeners("spawn")) if (listener.listener) b.removeListener("spawn", listener);
  t.mock.method(globalThis, "setTimeout", () => ({ unref() {} }));
  b.emit("spawn");
  assert.deepEqual(actions, ["refugio"]);
});

test("NYRA: sin espada intenta huir y sólo devuelve el golpe cuando no avanza", async t => {
  const { g } = followupGame(), b = g.bot, z = { name: "zombie", position: mp(3,64,2), isValid: true };
  b.entities = { z }; b.nearestEntity = f => [z].find(f);
  g.current.name = "escapar";
  Object.assign(g._libs.pf.goals, { GoalFollow: class {}, GoalInvert: class {} });
  let ticks = 0, guard = 0;
  t.mock.method(globalThis, "setTimeout", fn => { ticks++; queueMicrotask(fn); return {}; });
  g._guardShelter = async mob => { assert.equal(mob, z); assert.equal(ticks, 4); guard++; z.isValid = false; };
  await g._escapar(z);
  assert.equal(guard, 1);
});

function stubFoodHunt(g, prey) {
  g.bot.nearestEntity = filter => filter(prey) ? prey : null;
  g._huntPath = () => true;
  g._fight = async mob => {
    assert.equal(mob, prey);
    assert.equal(g.bot.pathfinder.movements.canDig, true);
    mob.isValid = false;
  };
}

test("critical hunt follows a recent sighting at exactly 64 blocks and reacquires live prey", async () => {
  const { g } = followupGame(); g.bot.food = 6; g.current.name = "cazar";
  const pig = { id: 12, name: "pig", position: mp(65, 64, 2), isValid: true };
  g.bot.entities[12] = pig; surplusHerd(g.bot, pig);
  available(g.bot);
  delete g.bot.entities[12];
  const goals = [];
  g.bot.pathfinder.goto = async goal => {
    goals.push(goal.x);
    g.bot.entity.position = g.bot.entity.position.offset(20, 0, 0);
    g.bot.entities[12] = pig;
    stubFoodHunt(g, pig);
  };
  assert.equal((await g._cazar()).ok, true);
  assert.deepEqual(goals, [65, 65]);
  assert.equal(pig.isValid, false);
});

test("critical hunt ignores stale sightings", async t => {
  const { g } = followupGame(); g.bot.food = 5; g.current.name = "cazar";
  let now = 100000; t.mock.method(Date, "now", () => now);
  const pig = { id: 12, name: "pig", position: mp(43, 64, 2), isValid: true };
  g.bot.entities[12] = pig; surplusHerd(g.bot, pig);
  available(g.bot); g.bot.entities = {}; now += 16000;
  g._travelPath = async () => assert.fail("expired sighting");
  assert.equal((await g._cazar()).ok, false);
});

test("food search switches to a reachable pig and picks up loot without another decision", async () => {
  const { g } = followupGame(); g.bot.food = 8; g.current.name = "explorar";
  const pig = { id: 2, name: "pig", position: mp(45, 64, 2), isValid: true };
  g.bot.entities = { 1: { id: 1, name: "cow", position: mp(37, 64, 2), isValid: true }, 2: pig };
  surplusHerd(g.bot, ...Object.values(g.bot.entities)); stubFoodHunt(g, pig);
  g._travelPath = async goal => {
    if (goal.x === 37) return false;
    g.bot.entity.position = mp(20, 64, 2);
    return false; // timeout with useful progress
  };
  g._pickup = async () => "porkchop";
  assert.match((await g._explorar()).text, /porkchop/);
  assert.ok(g.memory.foodSearchFailed[1]);
  assert.equal(pig.isValid, false);
});

test("urgent collection checks unregistered output after a failed load and eats after closing", async () => {
  const { g, windows } = furnaceGame([]);
  g.bot.food = 6; g.current.name = "recoger_horno";
  const { slot } = [...windows.values()][0];
  slot.output = { name: "cooked_porkchop", count: 1 };
  g._furnaceLoadFailed();
  assert.equal(nextAuto(g.bot, [], g.memory), "recoger_horno");
  g.bot.registry.foodsByName = { cooked_porkchop: {} };
  g.bot.consume = async () => { if (slot.closed) g.bot.food += 8; };
  g._event = () => {};
  assert.equal((await g._recoger_horno()).ok, true);
  assert.equal(g.bot.food, 14);
  assert.equal(slot.output, null);
});

test("hunger checks an untracked nearby furnace once and resumes searching if empty", async () => {
  const { g } = furnaceGame([]);
  g.bot.food = 6; g.current.name = "recoger_horno";
  assert.equal(nextAuto(g.bot, [], g.memory), "recoger_horno");
  await g._recoger_horno();
  assert.equal(nextAuto(g.bot, [], g.memory), "explorar");
});

test("urgent collection returns for the first chop while the rest of the batch cooks", async t => {
  const { g, windows } = furnaceGame([]);
  let now = 100000; t.mock.method(Date, "now", () => now);
  g.bot.food = 4; g.current.name = "recoger_horno";
  const { slot } = [...windows.values()][0];
  slot.input = { name: "porkchop", count: 5 };
  g.memory.furnaces = [{ pos: mp(1), input: "porkchop", out: "cooked_porkchop", n: 5, at: now }];
  g._furnaceLoadFailed();
  assert.equal(nextAuto(g.bot, [], g.memory), "recoger_horno");
  await g._recoger_horno();
  assert.equal(nextAuto(g.bot, [], g.memory), undefined);
  now += 10000;
  slot.input.count--; slot.output = { name: "cooked_porkchop", count: 1 };
  assert.equal(nextAuto(g.bot, [], g.memory), "recoger_horno");
  g._eat = async () => { g.bot.food = 12; };
  assert.equal((await g._recoger_horno()).ok, true);
  assert.equal(g.bot.food, 12);
  assert.equal(g.memory.furnaces[0].n, 4);
});
