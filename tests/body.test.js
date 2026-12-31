// El cuerpo de Cero reaccionando a cada gesto (public/avatar3d/vrm.js) y las manos al hablar (talk-hands.js), sin navegador: el esqueleto real en huesos sueltos
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as THREE from "three";
import { POSES, createTalkHands, planGestures } from "../public/avatar3d/talk-hands.js";

const src = readFileSync(new URL("../public/avatar3d/vrm.js", import.meta.url), "utf8").replaceAll("\r\n", "\n");
const saca = re => src.match(re)[0];
const { createBody, GROOVE } = new Function("THREE", `const LEFT_FINGERS = [], RIGHT_FINGERS = [];
${saca(/const smooth = .*/)}\n${saca(/const band = .*/)}\n${saca(/function walkOff[\s\S]*?\n}\n/)}
${saca(/const MASSES[\s\S]*?(?=\nconst CODE_GESTURES)/)}\nreturn { createBody, GROOVE };`)(THREE);

const PADRE = { spine: 'hips', chest: 'spine', upperChest: 'chest', neck: 'upperChest', head: 'neck' };
const EN = { hips: [0, 0.9081, 0.0036], spine: [0, 0.052, 0.0125], chest: [0, 0.1131, 0.003], upperChest: [0, 0.1076, -0.0146], neck: [0, 0.1323, -0.0384], head: [0, 0.0732, 0.0092] };
for (const [s, x] of [['left', 1], ['right', -1]]) for (const [n, up, p] of [['Shoulder', 'upperChest', [0.0224, 0.1057, -0.03]], ['UpperArm', `${s}Shoulder`, [0.0862, -0.0123, 0]], ['LowerArm', `${s}UpperArm`, [0.2198, 0, 0]], ['Hand', `${s}LowerArm`, [0.2147, 0, 0]],
  ['UpperLeg', 'hips', [0.0772, -0.0398, -0.0037]], ['LowerLeg', `${s}UpperLeg`, [0, -0.3529, -0.0074]], ['Foot', `${s}LowerLeg`, [0, -0.4147, -0.0249]], ['Toes', `${s}Foot`, [0, -0.0631, 0.1107]]]) { PADRE[s + n] = up; EN[s + n] = [x * p[0], p[1], p[2]]; }

function nyra() {
  const B = {};
  for (const [n, p] of Object.entries(EN)) { B[n] = new THREE.Object3D(); B[n].position.set(...p); if (PADRE[n]) B[PADRE[n]].add(B[n]); }
  const poner = pose => {
    for (const n in B) B[n].rotation.set(0, 0, 0);
    B.hips.position.set(...EN.hips); B.leftUpperArm.rotation.z = -1.25; B.rightUpperArm.rotation.z = 1.25;
    for (const [n, r] of Object.entries(pose)) B[n].rotation.set(...r);
  };
  poner({});
  const vrm = { humanoid: { getNormalizedBoneNode: n => B[n] } }, cuerpo = createBody(vrm);
  const donde = n => { B.hips.updateMatrixWorld(true); return B[n].getWorldPosition(new THREE.Vector3()); };
  return { B, vrm, donde, paso: (pose = {}, dt = 1 / 60, ...a) => { poner(pose); cuerpo(dt, ...a); }, cuadros: (n, pose, ...a) => { for (let i = 0; i < n; i++) { poner(typeof pose === 'function' ? pose(i / 60) : pose); cuerpo(1 / 60, ...a); } } };
}
const PIES = ['leftFoot', 'rightFoot', 'leftToes', 'rightToes'], finito = v => Number.isFinite(v.x + v.y + v.z);

test('los pies no se mueven del lugar aunque agite los brazos o cambie de pierna; a lo sumo se levanta el talón', () => {
  const m = nyra(), antes = PIES.map(m.donde);
  for (let i = 0; i < 400; i++) {
    m.paso({ rightUpperArm: [0, 0.4, 0.4 * Math.sin(i / 5)], leftLowerArm: [0, -1.5 * Math.abs(Math.sin(i / 9)), 0], chest: [0, 0, 0.15 * Math.sin(i / 30)] }, 1 / 60, i < 200 ? 1 : -1);
    PIES.forEach((n, j) => {
      const d = m.donde(n).sub(antes[j]), mm = `${n} se corrió ${d.toArray().map(v => (v * 1000).toFixed(1))} mm en el cuadro ${i}`;
      if (n.endsWith('Toes')) assert.ok(d.length() < 0.001, mm); else { assert.ok(Math.abs(d.x) < 0.001 && d.y > -0.001 && d.y < 0.03, mm); assert.ok(Math.abs(d.z) < 0.02, mm); }
    });
  }
});

test('si el torso se inclina a un lado, la cadera se va al otro y una rodilla afloja', () => {
  const m = nyra();
  m.cuadros(180, { spine: [0, 0, -0.08], chest: [0, 0, -0.08] }); // hacia su izquierda (+x)
  assert.ok(m.donde('hips').x < -0.012, `cadera en ${m.donde('hips').x}`);
  assert.ok(m.donde('head').x > 0, 'y la cabeza sigue del lado al que se inclinó');
  assert.ok(m.B.leftLowerLeg.rotation.x > 0.1, 'dobla la rodilla que quedó sin peso');
});

test('con una mano en la cara, la cabeza no se le despega', () => {
  const pose = { rightUpperArm: [-0.18, 0.62, 1.18], rightLowerArm: [0, 2.6, 0], spine: [0, 0, 0.06], head: [0.05, 0.1, 0] };
  const cara = m => m.B.head.worldToLocal(m.donde('rightHand')), quieta = nyra(), m = nyra();
  quieta.B.rightUpperArm.rotation.set(...pose.rightUpperArm); quieta.B.rightLowerArm.rotation.set(...pose.rightLowerArm); quieta.B.head.rotation.set(...pose.head);
  const lejos = quieta.donde('rightHand').distanceTo(quieta.donde('head').add(new THREE.Vector3(0, 0.06, 0.03))); assert.ok(lejos < 0.25, `la mano de la prueba tiene que estar en la cara: ${lejos}`);
  for (let i = 0; i < 200; i++) { m.paso(pose, 1 / 60, i % 100 < 50 ? 1 : -1); if (i > 40) assert.ok(cara(m).distanceTo(cara(quieta)) < 0.0005, `cuadro ${i}`); }
});

test('festejar sube en puntas de pie: se levanta el talón y los dedos quedan apoyados', () => {
  const m = nyra(), piso = m.donde('leftToes').y; let talon = 0, rodilla = 0;
  for (let i = 0; i < 100; i++) { m.paso({}, 1 / 60, 0, 1, GROOVE.festejar(i / 60)); talon = Math.max(talon, m.donde('leftFoot').y - 0.1007); rodilla = Math.max(rodilla, m.B.leftLowerLeg.rotation.x); assert.ok(Math.abs(m.donde('leftToes').y - piso) < 0.012); }
  assert.ok(talon > 0.02, `talón ${talon}`); assert.ok(rodilla > 0.4, `rodilla ${rodilla}`);
});

test('aguanta cuadros perdidos y al terminar vuelve a quedarse quieta', () => {
  const m = nyra(), ms = [0.008, 0.1, 0.016, 0.06, 0, 0.1];
  for (let i = 0; i < 300; i++) { m.paso({ rightUpperArm: [0, 0, i % 7 ? 1.25 : -1], leftUpperArm: [0, i % 5 ? -1.4 : 0, 0], head: [0, i % 3 ? 0.5 : -0.5, 0] }, ms[i % 6]); for (const n in m.B) assert.ok(finito(m.donde(n)), n); }
  m.cuadros(400, {}); const a = m.donde('head'); m.cuadros(30, {});
  assert.ok(m.donde('head').distanceTo(a) < 1e-4); assert.ok(Math.abs(m.donde('hips').x) < 1e-3);
});

test('los gestos que mueven las piernas por su cuenta las conservan', () => {
  const m = nyra(), pose = { leftUpperLeg: [-0.5, 0, 0], leftLowerLeg: [0.8, 0, 0] };
  m.cuadros(120, pose, 0, 0);
  assert.ok(Math.abs(m.B.leftUpperLeg.rotation.x + 0.5) < 1e-3); assert.ok(Math.abs(m.B.leftLowerLeg.rotation.x - 0.8) < 1e-3);
});

test('elige el gesto por lo que dice y lo pone en la sílaba acentuada', () => {
  const plan = t => planGestures(t).filter(g => g.move !== 'tap'), moves = t => plan(t).map(g => g.move);
  assert.equal(plan('Atención').at(0).move, 'up'); assert.equal(plan('Atención')[0].at, 6); // atenciÓn
  assert.equal(plan('Tranquilo')[0].at, 6); // tranquIlo: la u no suena
  assert.deepEqual([moves('No sé.'), moves('No se engancha')], [['shrug'], ['no']]);
  const [a, b] = plan('¿Mates o cafecito?'); assert.deepEqual([a.move, b.move], ['offer', 'offer']); assert.notEqual(a.side, b.side, 'una cosa en cada mano');
  const largo = planGestures('Buenas noches a todos, hoy vamos a jugar una partida complicada contra cinco jugadores que no conocen la derrota. ¿Cómo creen que termina?');
  largo.forEach((g, i) => assert.ok(!i || g.at - largo[i - 1].at >= 7, `muy seguidos: ${largo[i - 1]?.at} y ${g.at}`));
  assert.ok(largo.length > 8, `apenas ${largo.length} en una frase larga`);
  assert.deepEqual(planGestures('... ¡!'), []);
});

// Las manos diciendo un texto a 12 letras por segundo; «cada» recibe el tiempo y dónde están, vistas desde el pecho
function hablar(text, secs, cada, busy = () => false, ms = () => 1 / 60) {
  const { B, donde } = nyra(), manos = createTalkHands({ humanoid: { getNormalizedBoneNode: n => B[n] } }), suelta = [1, -1].map(s => new THREE.Quaternion().setFromEuler(new THREE.Euler(0, 0, -1.25 * s)));
  const letters = [...text].filter(c => /\p{L}/u.test(c)).length, said = { text, eta: l => l / 12 - t }; let t = 0;
  for (let i = 0; t < secs; i++) {
    for (const n in B) B[n].rotation.set(0, 0, 0); B.leftUpperArm.quaternion.copy(suelta[0]); B.rightUpperArm.quaternion.copy(suelta[1]);
    const dt = ms(i), habla = t < letters / 12; manos(dt, habla, busy(t), habla ? said : null); t += dt;
    cada(t, ['leftHand', 'rightHand'].map(donde), ['left', 'right'].map((s, k) => B[s + 'UpperArm'].quaternion.angleTo(suelta[k])), B);
  }
}

test('la mano llega al gesto justo en la sílaba, ni antes ni después', () => {
  const text = 'Esto que les cuento es importante para la partida', T = planGestures(text).find(g => g.move === 'up').at / 12;
  const lejos = new Map(); hablar(text, T + 0.3, (t, manos) => lejos.set(Math.round((t - T) * 60), Math.min(...manos.map(m => m.distanceTo(new THREE.Vector3(Math.sign(m.x) * POSES.up[0][0], ...POSES.up[0].slice(1)))))));
  assert.ok(lejos.get(-15) > 0.035, `un cuarto de segundo antes ya estaba a ${lejos.get(-15)}`); assert.ok(lejos.get(3) < 0.03, `en la sílaba le faltaban ${lejos.get(3)}`);
});

test('al callarse o al empezar otro gesto, las manos sueltan', () => {
  const text = 'Miren, esto es importante y lo digo para todos los que recién llegan'; let alto = 0, fin;
  hablar(text, 9, (t, _, g) => { alto = Math.max(alto, ...g); fin = Math.max(...g); }); assert.ok(alto > 0.3, `lo más alto: ${alto}`); assert.ok(fin < 0.01, `quedó en ${fin}`);
  hablar(text, 3, (t, _, g) => { if (t > 2.5) assert.ok(Math.max(...g) < 0.01, `a los ${t} s seguía en ${g}`); }, t => t > 2);
});

test('al terminar de hablar, las manos bajan por delante del cuerpo y no se abren para el costado', () => {
  for (let v = 0; v < 10; v++) hablar('Tranquilo', 4, (t, _, g, B) => { const x = Math.abs(B.leftHand.localToWorld(new THREE.Vector3(0.16, 0, 0)).x); assert.ok(x < 0.36, `a los ${t.toFixed(2)} s los dedos están a ${x.toFixed(3)} del centro (con el brazo colgando, 0.296)`); });
});

test('aguanta cuadros perdidos mientras habla', () => {
  const ms = [0.008, 0.1, 0.016, 0.06, 0, 0.1];
  hablar('Hola a todos, bienvenidos, quédense que hoy hay premios enormes y nadie se va con las manos vacías', 9, (t, manos) => manos.forEach(m => assert.ok(finito(m) && Math.abs(m.x) < 0.3 && m.y > 0.6 && m.y < 1.35, `a los ${t} s: ${m.toArray()}`)), undefined, i => ms[i % 6]);
});
