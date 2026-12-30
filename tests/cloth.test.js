// La mezcla de la tela del buzo y el cargo de Cero (public/avatar3d/vrm.js), sin navegador: huesos sueltos y una malla de mentira
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as THREE from "three";

const src = readFileSync(new URL("../public/avatar3d/vrm.js", import.meta.url), "utf8").replace(/\r\n/g, "\n"); // git lo baja con CRLF en Windows
const make = new Function("THREE", `${src.match(/const CLOTH_POSES[\s\S]*?\n}\n/)[0]}${src.match(/const smooth = .*/)[0]}\nreturn createCloth`)(THREE);

function pose({ arm = 0, fore = 0, armY = 0, leg = {}, sin = [] }) {
  const names = ['BrazoAbajo', 'BrazoArriba', 'BrazoAdelante', 'BrazoDiagonal', 'BrazoCostado', 'Codo', 'MusloAdelante', 'MusloAtras', 'MusloAfuera', 'Rodilla', 'Ruedo30', 'Ruedo60', 'Ruedo90'].filter(n => !sin.includes(n)).flatMap(n => [`${n}_L`, `${n}_R`]).concat('RuedoDos60', 'RuedoDos90');
  const mesh = Object.assign(new THREE.Object3D(), { morphTargetDictionary: Object.fromEntries(names.map((n, i) => [n, i])), morphTargetInfluences: names.map(() => 0) });
  const bones = {};
  for (const s of ['left', 'right']) for (const b of ['Shoulder', 'UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg']) bones[s + b] = new THREE.Object3D();
  for (const [b, r] of Object.entries(leg)) bones[b].rotation.set(...r);
  for (const [s, k] of [['left', 1], ['right', -1]]) { bones[`${s}UpperArm`].rotation.set(0, k * armY, k * arm); bones[`${s}LowerArm`].rotation.z = k * fore; }
  const dir = s => new THREE.Vector3(s === 'left' ? 1 : -1, 0, 0).applyQuaternion(bones[`${s}UpperArm`].quaternion).applyQuaternion(bones[`${s}Shoulder`].quaternion);
  const antes = { left: dir('left'), right: dir('right') };
  make({ scene: mesh, humanoid: { getNormalizedBoneNode: n => bones[n] } })();
  for (const s of ['left', 'right']) assert.ok(dir(s).distanceTo(antes[s]) < 1e-6, 'subir la clavícula no cambia hacia dónde apunta el brazo');
  return { w: n => mesh.morphTargetInfluences[mesh.morphTargetDictionary[n]], clavicula: THREE.MathUtils.radToDeg(bones.leftShoulder.rotation.z) };
}
const cerca = (a, b, m) => assert.ok(Math.abs(a - b) < 0.01, `${m}: ${a} en vez de ${b}`);

test('con los brazos abajo la tela queda en su forma de reposo', () => {
  const r = pose({ arm: -1.25, fore: -0.15 });
  for (const l of 'LR') { cerca(r.w(`BrazoAbajo_${l}`), 1, 'abajo'); cerca(r.w(`Codo_${l}`), 0, 'codo'); }
  cerca(r.clavicula, 0, 'clavícula');
});

test('con los brazos arriba usa esa forma y sube la clavícula', () => {
  const r = pose({ arm: Math.PI / 3 });
  for (const l of 'LR') { cerca(r.w(`BrazoArriba_${l}`), 1, 'arriba'); cerca(r.w(`BrazoAbajo_${l}`), 0, 'abajo'); }
  assert.ok(Math.abs(r.clavicula - 30.5) < 1, `clavícula a ${r.clavicula}°`);
});

test('hacia adelante y con el codo doblado, cada una con la suya', () => {
  const r = pose({ armY: -Math.PI / 2 });
  for (const l of 'LR') cerca(r.w(`BrazoAdelante_${l}`), 1, 'adelante');
  assert.ok(pose({ arm: -1.25, fore: -1.9 }).w('Codo_L') > 0.9);
  assert.ok(pose({ arm: -0.71, armY: -1.38 }).w('BrazoDiagonal_L') > 0.9, 'adelante y abajo, donde están casi todos los gestos');
});

test('a un modelo sin las formas intermedias no se le pierde peso', () => {
  const r = pose({ arm: -0.71, armY: -1.38, sin: ['BrazoDiagonal', 'BrazoCostado'] });
  assert.ok(r.w('BrazoAdelante_L') + r.w('BrazoAbajo_L') > 0.8);
});

test('cada pierna mueve solo su lado del cargo', () => {
  const g = Math.PI / 180;
  const r = pose({ leg: { leftUpperLeg: [-90 * g, 0, 0], leftLowerLeg: [120 * g, 0, 0], rightUpperLeg: [30 * g, 0, 0] } }); // rodilla izquierda arriba, pierna derecha atrás
  cerca(r.w('MusloAdelante_L'), 1, 'muslo adelante'); cerca(r.w('Rodilla_L'), 1, 'rodilla'); cerca(r.w('MusloAtras_L'), 0, 'no va atrás');
  cerca(r.w('MusloAtras_R'), 1, 'muslo atrás'); cerca(r.w('MusloAdelante_R'), 0, 'no va adelante'); cerca(r.w('Rodilla_R'), 0, 'rodilla derecha');
  const a = pose({ leg: { leftUpperLeg: [0, 0, 35 * g], rightUpperLeg: [0, 0, -35 * g] } });
  for (const l of 'LR') { cerca(a.w(`MusloAfuera_${l}`), 1, 'afuera'); cerca(a.w(`MusloAdelante_${l}`), 0, 'ni adelante'); }
  for (const n of ['MusloAdelante', 'MusloAtras', 'MusloAfuera', 'Rodilla']) cerca(pose({}).w(`${n}_L`), 0, 'parada');
});

test('el buzo se apoya en el muslo que sube', () => {
  const g = Math.PI / 180, una = pose({ leg: { leftUpperLeg: [-45 * g, 0, 0] } }), dos = pose({ leg: { leftUpperLeg: [-100 * g, 0, 0], rightUpperLeg: [-90 * g, 0, 0] } });
  cerca(una.w('Ruedo30_L'), .5, 'a 45°, mitad'); cerca(una.w('Ruedo60_L'), .5, 'y mitad'); cerca(una.w('Ruedo30_R'), 0, 'la otra quieta'); cerca(una.w('RuedoDos60'), 0, 'es una sola');
  for (const n of ['Ruedo90_L', 'Ruedo90_R', 'RuedoDos90']) cerca(dos.w(n), 1, n);
  for (const n of ['Ruedo30_L', 'Ruedo90_L', 'RuedoDos60', 'RuedoDos90']) cerca(pose({ leg: { leftUpperLeg: [20 * g, 0, 0] } }).w(n), 0, 'hacia atrás');
});

test('un modelo sin esas formas no se toca', () => {
  assert.strictEqual(make({ scene: new THREE.Object3D() }), null);
});
