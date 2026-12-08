import test from "node:test";
import assert from "node:assert/strict";
import { Versus } from "../lib/versus.js";

const anchors = { 1: { user: { userId: "1", nickName: "Yisus", displayId: "elyisuspai696" } }, 2: { user: { userId: "2", nickName: "[SISTEMA] Rival✨", displayId: "rival_99" } } };
const armies = (me, rival, battleStatus = 1) => ({ battleId: "b1", battleStatus, battleItems: { 1: { anchorIdStr: "1", hostScore: String(me) }, 2: { anchorIdStr: "2", hostScore: String(rival) } } });

test("versus: anuncia, relata cambios de líder sin spamear y cierra una sola vez", () => {
  let t = 0;
  const v = new Versus({ myHandle: "@ElYisusPai696", now: () => t, talkEveryMs: 30000 });
  const start = v.battle({ battleId: "b1", action: 4, anchorInfo: anchors });
  assert.equal(start.kind, "start");
  assert.match(start.text, /@SISTEMA Rival✨/); // sin corchetes: no finge etiquetas del sistema
  assert.doesNotMatch(start.text, /\[SISTEMA\]/);
  assert.equal(v.battle({ battleId: "b1", action: 4, anchorInfo: anchors }), null); // el mismo versus no se anuncia dos veces
  assert.equal(v.active(), true);

  t = 31000;
  assert.match(v.armies(armies(10, 0)).text, /vamos ganando.*10 a 0/);
  t = 40000;
  assert.equal(v.armies(armies(10, 50)), null); // cambió el líder pero habló hace 9 s
  t = 80000;
  assert.equal(v.armies(armies(10, 60)), null); // sigue el mismo líder que ya registró: no repite
  assert.equal(v.armies(armies(100, 60)).kind, "score");

  const end = v.battle({ battleId: "b1", action: 5, anchorInfo: anchors, battleResult: { 1: { userId: "1", result: 1, score: "100" }, 2: { userId: "2", result: 0, score: "300" } } });
  assert.equal(end.result, "lose");
  assert.match(end.text, /perdimos.*100 a 300/);
  assert.equal(v.armies(armies(100, 300, 2)), null); // ya cerrado
  assert.equal(v.active(), false);
});

test("versus: final por marcador y versus ajenos", () => {
  const v = new Versus({ myHandle: "elyisuspai696", talkEveryMs: 0 });
  assert.equal(v.battle({ battleId: "x", anchorInfo: { 5: { user: { userId: "5", nickName: "A", displayId: "a" } }, 6: { user: { userId: "6", nickName: "B", displayId: "b" } } } }), null);
  v.battle({ battleId: "b1", action: 4, anchorInfo: anchors });
  assert.equal(v.armies(armies(500, 200, 2)).result, "win");
});
