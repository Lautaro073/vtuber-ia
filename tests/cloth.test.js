// La mezcla de la tela del buzo de Cero (public/avatar3d/vrm.js), sin navegador: huesos sueltos y una malla de mentira
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as THREE from "three";

const src = readFileSync(new URL("../public/avatar3d/vrm.js", import.meta.url), "utf8");
const make = new Function("THREE", `${src.match(/const CLOTH_POSES[\s\S]*?\n}\n/)[0]}${src.match(/const smooth = .*/)[0]}\nreturn createCloth`)(THREE);

function pose({ arm = 0, fore = 0, armY = 0 }) {
  const names = ['BrazoAbajo', 'BrazoArriba', 'BrazoAdelante', 'Codo'].flatMap(n => [`${n}_L`, `${n}_R`]);
  const mesh = Object.assign(new THREE.Object3D(), { morphTargetDictionary: Object.fromEntries(names.map((n, i) => [n, i])), morphTargetInfluences: names.map(() => 0) });
  const bones = {};
  for (const s of ['left', 'right']) for (const b of ['Shoulder', 'UpperArm', 'LowerArm']) bones[s + b] = new THREE.Object3D();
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
});

test('un modelo sin esas formas no se toca', () => {
  assert.strictEqual(make({ scene: new THREE.Object3D() }), null);
});
