// Avatar 3D (VRoid): lee la misma cara que el 2D (emoción + visema) y el estado (idle/speaking/thinking)
// y lo traduce a expresiones del VRM, más parpadeo, respiración, mirada a cámara y gestos.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils, VRMExpression, VRMExpressionMorphTargetBind, VRMSpringBoneCollider, VRMSpringBoneColliderShapeSphere } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
import { createTalkHands } from './talk-hands.js';

// Gestos animados en Blender (.vrma, ver scripts/blender/). Solo se toman estos huesos del archivo:
// el resto (respiración, el otro brazo, los dedos) sigue en código. Si el archivo no carga, queda el gesto en código
const RIGHT_FINGERS = ['Index', 'Middle', 'Ring', 'Little'].flatMap(f => ['Proximal', 'Intermediate', 'Distal'].map(j => `right${f}${j}`))
  .concat(['rightThumbMetacarpal', 'rightThumbProximal', 'rightThumbDistal']);
const LEFT_FINGERS = ['Index', 'Middle', 'Ring', 'Little'].flatMap(f => ['Proximal', 'Intermediate', 'Distal'].map(j => `left${f}${j}`))
  .concat(['leftThumbMetacarpal', 'leftThumbProximal', 'leftThumbDistal']);
const BODY = ['spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm']; // el cuerpo acompaña
const LEGS = ['hips', 'leftUpperLeg', 'rightUpperLeg', 'leftLowerLeg', 'rightLowerLeg', 'leftFoot', 'rightFoot', 'leftToes', 'rightToes'];
const BOTH_ARMS = ['rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand', ...RIGHT_FINGERS, ...BODY, 'leftHand', ...LEFT_FINGERS];
const CLIPS = {
  saludar: { file: 'avatar3d/saludo_agy.vrma', bones: BOTH_ARMS }, // el de agy: más contenido y hacia la cámara
  despedir: { file: 'avatar3d/despedida.vrma', bones: ['rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand', ...RIGHT_FINGERS, ...BODY] }, // más amplio: chau a quien se va
  tomar_te: { file: 'avatar3d/tomar_te.vrma', bones: ['rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand', ...RIGHT_FINGERS, ...BODY] }, // la taza y su inclinación siguen en código (tilt)
  six_seven: { file: 'avatar3d/six_seven.vrma', bones: BOTH_ARMS },
  six_seven_numeros: { file: 'avatar3d/six_seven.vrma', bones: BOTH_ARMS },
  cruzar_brazos: { file: 'avatar3d/cruzar_brazos.vrma', bones: BOTH_ARMS },
  pensativa: { file: 'avatar3d/pensativa.vrma', bones: BOTH_ARMS },
  suspirar: { file: 'avatar3d/suspirar.vrma', bones: BOTH_ARMS },
  encogerse_hombros: { file: 'avatar3d/encogerse_hombros.vrma', bones: BOTH_ARMS },
  scuba_dance: { file: 'avatar3d/scuba_dance.vrma', bones: BOTH_ARMS },
  mostrar_taza: { file: 'avatar3d/mostrar_taza.vrma', bones: BOTH_ARMS },
  senalar: { file: 'avatar3d/senalar.vrma', bones: BOTH_ARMS },
  shh: { file: 'avatar3d/shh.vrma', bones: BOTH_ARMS }, // silencio de Faker: índice a los labios
  acomodar_auriculares: { file: 'avatar3d/acomodar_auriculares.vrma', bones: BOTH_ARMS }, // ambas manos acomodando las copas al cuello
  proyectarse: { file: 'avatar3d/proyectarse.vrma', bones: [...BOTH_ARMS, ...LEGS] }, // se arrodilla: piernas + cadera que baja // meme del rayo de los ojos (el rayo lo dibuja createBeamFx)
};

const EMOTION = { happy: 'happy', sad: 'sad', angry: 'angry', surprised: 'surprised', thinking: 'relaxed' };
const VISEME = { a: ['aa', 0.9], ei: ['ee', 0.75], o: ['oh', 0.9], u: ['ou', 0.85], fv: ['ih', 0.4], l: ['ih', 0.5] };
const VISEME_SHAPES = ['aa', 'ee', 'ih', 'oh', 'ou'];
const BASE_EMOS = ['happy', 'sad', 'angry', 'surprised', 'relaxed'];
// Lo propio de cada versión de avatar-models.json: cómo se arma cada emoción con sus formas de cara, a qué altura encuadra
// (metros por debajo de la cabeza) y dónde tiene los iris. Una versión sin entrada acá usa la de la clásica.
// Ojos, cejas y boca van separados: al hablar mandan los visemas en la boca, y al parpadear los ojos sueltan su forma
// (si no, los párpados se pasaban de cerrados) pero las cejas no se mueven.
const FACES = {
  clasica: { aim: 0.18, iris: [0.042, 0.063, 0.08], expr: {
    happy: { eyes: [['Fcl_EYE_Joy', 0.3]], brows: [['Fcl_BRW_Joy', 0.6]], mouth: [['Fcl_MTH_Fun', 0.65]] },
    sad: { eyes: [['Fcl_EYE_Sorrow', 1]], brows: [['Fcl_BRW_Sorrow', 1]], mouth: [['Fcl_MTH_Sorrow', 0.8]] },
    angry: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 0.8]] },
    surprised: { eyes: [['Fcl_EYE_Surprised', 1]], brows: [['Fcl_BRW_Surprised', 1]], mouth: [['Fcl_MTH_Surprised', 0.7]] },
    relaxed: { eyes: [['Fcl_EYE_Fun', 1]], brows: [['Fcl_BRW_Fun', 1]], mouth: [['Fcl_MTH_Fun', 0.55]] },
    wink: { eyes: [['Fcl_EYE_Joy_R', 1]], brows: [['Fcl_BRW_Joy', 0.45]], mouth: [['Fcl_MTH_Fun', 0.45]] },
    smirk: { eyes: [['Fcl_EYE_Fun', 0.45], ['Fcl_EYE_Close_L', 0.34]], brows: [['Fcl_BRW_Joy', 0.72]], mouth: [['Fcl_MTH_Fun', 0.95], ['Fcl_MTH_Up', 0.35], ['Fcl_MTH_SkinFung_R', 1.0]] },
    sideeye: { eyes: [['Fcl_EYE_Angry', 0.55], ['Fcl_EYE_Close', 0.14]], brows: [['Fcl_BRW_Angry', 0.68]], mouth: [['Fcl_MTH_Down', 0.75], ['Fcl_MTH_Small', 0.30]] },
    sigh: { eyes: [['Fcl_EYE_Close', 0.78]], brows: [['Fcl_BRW_Sorrow', 0.45]], mouth: [['Fcl_MTH_Small', 0.25]] },
    shrug: { eyes: [['Fcl_EYE_Natural', 0.3]], brows: [['Fcl_BRW_Surprised', 0.58]], mouth: [['Fcl_MTH_Fun', 0.3]] },
    blast: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 0.7], ['Fcl_MTH_A', 0.55]] }, // grito del rayo
    shh: { eyes: [], brows: [['Fcl_BRW_Angry', 0.32]], mouth: [['Fcl_MTH_Small', 0.35]] }, // serena y canchera: cejas firmes, boca cerrada
    verdict: { eyes: [['Fcl_EYE_Angry', 0.44], ['Fcl_EYE_Close_L', 0.22]], brows: [['Fcl_BRW_Angry', 0.56]], mouth: [['Fcl_MTH_Fun', 0.45], ['Fcl_MTH_Up', 0.24], ['Fcl_MTH_SkinFung_R', 0.88]] },
    serious: { eyes: [['Fcl_EYE_Sorrow', 0.28], ['Fcl_EYE_Close', 0.08]], brows: [['Fcl_BRW_Sorrow', 0.65], ['Fcl_BRW_Angry', 0.30]], mouth: [['Fcl_MTH_Down', 0.55], ['Fcl_MTH_Small', 0.28]] }, // seria y preocupada al frente (empática, sin enojo)
  } },
  // estilo anime: párpados y boca de malla, y cejas que se ven a través del flequillo (scripts/blender/nyra_anime)
  tinta: { aim: 0.152, iris: [0.043, 0.066, 0.084], inkOverHair: true, expr: {
    happy: { eyes: [['Fcl_EYE_Fun', 1]], brows: [['Fcl_BRW_Joy', 0.8]], mouth: [['Fcl_MTH_Fun', 1]] },
    sad: { eyes: [['Fcl_EYE_Sorrow', 1]], brows: [['Fcl_BRW_Sorrow', 1]], mouth: [['Fcl_MTH_Sorrow', 1]] },
    angry: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 1]] },
    surprised: { eyes: [['Fcl_EYE_Surprised', 1]], brows: [['Fcl_BRW_Surprised', 1]], mouth: [['Fcl_MTH_Surprised', 1]] },
    relaxed: { eyes: [['Fcl_EYE_Fun', 0.45]], brows: [['Fcl_BRW_Fun', 1]], mouth: [['Fcl_MTH_Fun', 0.45]] },
    wink: { eyes: [['Fcl_EYE_Joy_R', 1], ['Fcl_EYE_Fun', 0.3]], brows: [['Fcl_BRW_Joy', 0.45]], mouth: [['Fcl_MTH_Fun', 0.9]] },
    smirk: { eyes: [['Fcl_EYE_Fun', 0.45], ['Fcl_EYE_Close_L', 0.3]], brows: [['Fcl_BRW_Joy', 0.6]], mouth: [['Fcl_MTH_SkinFung_R', 1]] },
    sideeye: { eyes: [['Fcl_EYE_Angry', 0.55], ['Fcl_EYE_Close', 0.14]], brows: [['Fcl_BRW_Angry', 0.68]], mouth: [['Fcl_MTH_Down', 0.9], ['Fcl_MTH_Small', 0.3]] },
    sigh: { eyes: [['Fcl_EYE_Close', 1]], brows: [['Fcl_BRW_Sorrow', 0.45]], mouth: [['Fcl_MTH_U', 0.5]] },
    shrug: { eyes: [['Fcl_EYE_Natural', 0.5]], brows: [['Fcl_BRW_Surprised', 0.58]], mouth: [['Fcl_MTH_Fun', 0.3]] },
    blast: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 0.4], ['Fcl_MTH_A', 0.8]] }, // grito del rayo
    shh: { eyes: [], brows: [['Fcl_BRW_Angry', 0.32]], mouth: [['Fcl_MTH_Small', 0.35]] }, // serena y canchera: cejas firmes, boca cerrada
    verdict: { eyes: [['Fcl_EYE_Angry', 0.44], ['Fcl_EYE_Close_L', 0.22]], brows: [['Fcl_BRW_Angry', 0.56]], mouth: [['Fcl_MTH_SkinFung_R', 0.75]] },
    serious: { eyes: [['Fcl_EYE_Sorrow', 0.28], ['Fcl_EYE_Close', 0.08]], brows: [['Fcl_BRW_Sorrow', 0.65], ['Fcl_BRW_Angry', 0.3]], mouth: [['Fcl_MTH_Down', 0.7], ['Fcl_MTH_Small', 0.28]] }, // seria y preocupada al frente (empática, sin enojo)
  } },
  // modelada desde cero (scripts/blender/nyra_cero). air: el buzo es grueso y con la respiración de las otras casi no se notaba.
  // eyeMax: tope en grados al mirar de reojo (adentro, afuera); con los 13 y 16 de las otras el iris se le iba del ojo.
  // glance: con qué frecuencia se le escapa la mirada a un costado (0.3 las otras). gaze: siempre a cámara. up: metros por
  // encima de la cámara, que está más abajo que sus ojos (mirándola justo quedaba con la vista caída); follow: cuánto acompaña
  // la mirada a la cabeza; calm: tamaño de los saltitos; aside: hasta dónde se le va cuando está quieta. lips: boca con inercia que abre según el
  // volumen de la voz; talk: lo que queda de la emoción en las comisuras mientras habla; body: todo el cuerpo reacciona a cada gesto (createBody)
  cero: { aim: 0.145, iris: [0.044, 0.064, 0.091], inkOverHair: true, air: 1.7, eyeMax: [8, 8], glance: 0.3, gaze: { up: 0.18, follow: 0.5, calm: 0.25, aside: 0.16 }, lips: true, body: true, expr: {
    happy: { eyes: [['Fcl_EYE_Fun', 1]], brows: [['Fcl_BRW_Joy', 0.9]], mouth: [['Fcl_MTH_Fun', 1]], talk: [['Fcl_MTH_Fun', 0.75]] }, // callada sonríe con la boca cerrada
    cheer: { eyes: [['Fcl_EYE_Fun', 1]], brows: [['Fcl_BRW_Joy', 1]], mouth: [['Fcl_MTH_Joy', 0.85]], talk: [['Fcl_MTH_Fun', 0.75]] },
    sad: { eyes: [['Fcl_EYE_Sorrow', 1]], brows: [['Fcl_BRW_Sorrow', 1]], mouth: [['Fcl_MTH_Sorrow', 1]], talk: [['Fcl_MTH_Sorrow', 0.7]] },
    angry: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 1]], talk: [['Fcl_MTH_Angry', 0.6]] },
    surprised: { eyes: [['Fcl_EYE_Surprised', 1]], brows: [['Fcl_BRW_Surprised', 1]], mouth: [['Fcl_MTH_Surprised', 1]] },
    relaxed: { eyes: [['Fcl_EYE_Natural', 0.8]], brows: [['Fcl_BRW_Fun', 1]], mouth: [['Fcl_MTH_Fun', 0.45]] },
    wink: { eyes: [['Fcl_EYE_Joy_R', 1]], brows: [['Fcl_BRW_Joy', 0.6]], mouth: [['Fcl_MTH_Joy', 0.8]] },
    smirk: { eyes: [['Fcl_EYE_Natural', 0.7], ['Fcl_EYE_Fun', 0.3]], brows: [['Fcl_BRW_Joy', 0.5]], mouth: [['Fcl_MTH_SkinFung_R', 1]] },
    sideeye: { eyes: [['Fcl_EYE_Angry', 0.5], ['Fcl_EYE_Natural', 0.6]], brows: [['Fcl_BRW_Angry', 0.7]], mouth: [['Fcl_MTH_Down', 0.9], ['Fcl_MTH_Small', 0.3]] },
    sigh: { eyes: [['Fcl_EYE_Close', 1]], brows: [['Fcl_BRW_Sorrow', 0.5]], mouth: [['Fcl_MTH_U', 0.5]] },
    shrug: { eyes: [['Fcl_EYE_Natural', 0.7]], brows: [['Fcl_BRW_Surprised', 0.6]], mouth: [['Fcl_MTH_Sorrow', 0.6]] },
    blast: { eyes: [['Fcl_EYE_Angry', 1]], brows: [['Fcl_BRW_Angry', 1]], mouth: [['Fcl_MTH_Angry', 0.4], ['Fcl_MTH_A', 0.9]] }, // grito del rayo
    shh: { eyes: [], brows: [['Fcl_BRW_Angry', 0.32]], mouth: [['Fcl_MTH_Small', 0.35]] },
    verdict: { eyes: [['Fcl_EYE_Angry', 0.5], ['Fcl_EYE_Natural', 0.3]], brows: [['Fcl_BRW_Angry', 0.6]], mouth: [['Fcl_MTH_SkinFung_R', 0.8]] },
    serious: { eyes: [['Fcl_EYE_Sorrow', 0.3], ['Fcl_EYE_Natural', 0.4]], brows: [['Fcl_BRW_Sorrow', 0.65], ['Fcl_BRW_Angry', 0.3]], mouth: [['Fcl_MTH_Down', 0.7], ['Fcl_MTH_Small', 0.28]] },
  } },
};
for (const f of Object.values(FACES)) f.expr.cheer ??= f.expr.happy; // festejar: los modelos sin una cara propia usan la feliz
const EMOS = Object.keys(FACES.clasica.expr);
const EMO_EYES = EMOS.map(k => `${k}Eyes`);
const EMO_BROWS = EMOS.map(k => `${k}Brows`);
const EMO_MOUTHS = EMOS.map(k => `${k}Mouth`);
const EMO_TALK = EMOS.map(k => `${k}Talk`);
const SHAPES = [...BASE_EMOS, ...EMO_EYES, ...EMO_BROWS, ...EMO_MOUTHS, ...EMO_TALK, ...VISEME_SHAPES, 'blink'];

// Dedos: curl 0 = mano abierta, ~1.2 = puño. En pose T la palma mira abajo: se cierran girando en z
function hand(side, curl, thumb = curl * 0.6, fingers = ['Index', 'Middle', 'Ring', 'Little']) {
  const s = side === 'right' ? 1 : -1, out = {};
  for (const f of fingers)
    for (const j of ['Proximal', 'Intermediate', 'Distal']) out[`${side}${f}${j}`] = [0, 0, s * curl];
  for (const j of ['Proximal', 'Distal']) out[`${side}Thumb${j}`] = [0, s * -thumb, 0];
  return out;
}

// Pose de reposo (los huesos normalizados arrancan en pose T): [x, y, z] en radianes
const REST = {
  leftUpperArm: [0, 0, -1.25], rightUpperArm: [0, 0, 1.25], leftLowerArm: [0, 0, -0.15], rightLowerArm: [0, 0, 0.15],
  leftHand: [0, 0, 0], rightHand: [0, 0, 0], leftShoulder: [0, 0, 0], rightShoulder: [0, 0, 0],
  leftUpperLeg: [0, 0, 0], rightUpperLeg: [0, 0, 0], leftLowerLeg: [0, 0, 0], rightLowerLeg: [0, 0, 0], leftFoot: [0, 0, 0], rightFoot: [0, 0, 0], leftToes: [0, 0, 0], rightToes: [0, 0, 0],
  ...hand('left', 0.25), ...hand('right', 0.25), // relajadas, un poco cerradas
};

// Taza de té agarrada del asa: el índice pasa por el asa, el pulgar acostado encima y el resto doblado debajo
const GRIP = { ...hand('right', 1.35, 0.35), ...hand('right', 0.95, 0.35, ['Index']), rightThumbProximal: [0.7, 0, 0], rightThumbDistal: [0.6, 0, 0] };

// Gestos: pose(p) devuelve rotaciones que se mezclan con el reposo (p = segundos desde que arrancó).
// Los nombres tienen que coincidir con GESTURES de server.js
const GESTURES = {
  // Saludo con anticipación y superposición: hombro y codo suben primero, el antebrazo después y la
  // muñeca última, que además va retrasada al agitar
  saludar: {
    dur: 2.6, ownEase: true, pose: (p, rest) => {
      const lead = inOut(p, 2.6, 0), mid = inOut(p, 2.6, 0.08), late = inOut(p, 2.6, 0.16);
      const dip = p < 0.25 ? Math.sin(p / 0.25 * Math.PI) * 0.12 : 0; // baja apenas antes de subir
      const w = 11 * (p - 0.35), amp = smooth((p - 0.35) / 0.3) * late;
      // pose buscada midiendo posiciones: mano al lado de la mejilla y 5 cm adelante, codo abajo y adelante del hombro
      const up = mix(rest('rightUpperArm'), [0, 0.45, 0.6], lead);
      up[2] += dip;
      return {
        rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.12], lead),
        rightUpperArm: up,
        rightLowerArm: via(rest('rightLowerArm'), [0, 1.2, -0.6], [0, -0.05, -2.2 + Math.sin(w) * 0.12 * amp], mid), // sube por adelante: directo, la mano se abría 40 cm al costado
        rightHand: mix(rest('rightHand'), [-1.2, Math.sin(w - 0.9) * 0.35 * amp, 0], late), // -1.2: palma a cámara y dedos arriba (medido)
        head: mix(rest('head'), [0.04, -0.06, 0.07], lead), // acompaña con la cabeza
        ...hand('right', 0.25 - 0.17 * late, 0.15 - 0.05 * late), // dedos sueltos, no tiesos
      };
    },
  },
  asentir: { dur: 1.3, pose: p => ({ head: [0.09 - Math.cos(p * 14) * 0.09, 0, 0] }) }, // baja y vuelve (un "sí" casi no sube la cabeza)
  negar: { dur: 1.4, pose: p => ({ head: [0, Math.sin(p * 12) * 0.3, 0] }) },
  festejar: {
    dur: 1.8, expr: 'cheer', pose: p => ({
      // codos al costado y puños arriba adelante del pecho (con los brazos arriba el buzo se rompía en las axilas;
      // con los codos adelante quedaban estirados como zombi). Revisado de frente, de costado y a 3/4
      leftUpperArm: [-0.3, 0, -1.2], rightUpperArm: [-0.3, 0, 1.2],
      leftLowerArm: [0, -1.9 - Math.sin(p * 12) * 0.25, 0], rightLowerArm: [0, 1.9 + Math.sin(p * 12) * 0.25, 0],
      ...hand('left', 1.3), ...hand('right', 1.3),
    }),
  },
  // Té: levanta la taza desde abajo (brazo primero, antebrazo después), la sostiene frente al pecho, la lleva
  // a los labios con el codo adelante mientras la cabeza baja a buscarla, la va inclinando al llegar y la baja.
  // Revisado cuadro por cuadro de frente, de costado y a 3/4
  tomar_te: {
    dur: 4.6, ownEase: true, cup: true, tilt: p => band(p, 1.55, 2.75, 0.6), pose: (p, rest) => {
      const up = inOut(p, 4.6, 0), fo = inOut(p, 4.6, 0.1);
      const su = band(p, 1.3, 2.75, 0.7), sf = band(p, 1.4, 2.85, 0.7), tl = band(p, 1.55, 2.75, 0.6);
      const fingers = Object.fromEntries(Object.entries(GRIP).map(([k, v]) => [k, mix(rest(k), v, fo)]));
      return {
        rightUpperArm: mix(rest('rightUpperArm'), mix([-0.2, 0.3, 1.2], [-0.7, 0.2, 1.12], su), up),
        rightLowerArm: mix(rest('rightLowerArm'), mix([0, 1.9, 0], [0, 2.35, 0], sf), fo),
        rightShoulder: [0, 0, -0.06 * su],
        head: mix(rest('head'), [0.08 * su - 0.1 * tl, 0, rest('head')[2]], up), // x+ = baja la cabeza
        ...fingers,
      };
    },
  },
  // Se da vuelta, sale caminando por la derecha, se queda afuera un rato y vuelve
  irse_enojada: { dur: 6.2, expr: 'angry', walk: true, pose: () => ({}) },
  // ¡Puf! se transforma en la NYRA padoru (imagen chibi 2D), rebota un rato y ¡puf! vuelve (createPadoruFx)
  padoru: { dur: 9.6, ownEase: true, padoru: true, pose: () => ({}) },
  // Meme de "proyectarse": se carga, explota con los brazos abiertos y la cabeza atrás y le sale un rayo de los ojos
  // (proyectarse.vrma + createBeamFx). Sin .vrma queda solo la cara y el rayo
  proyectarse: { dur: 5.0, ownEase: true, beam: true, camShot: p => band(p, 0.3, 4.55, 0.6), expr: 'blast', exprAt: p => band(p, 0.42, 4.3, 0.12), pose: () => ({}) },
  // Respaldo si no carga six_seven.vrma
  six_seven: {
    dur: 2.67, pose: p => {
      const s = Math.sin(p * 13);
      return {
        leftUpperArm: [-0.25, 0, -1.2], rightUpperArm: [-0.25, 0, 1.2],
        leftLowerArm: [0, -1.25 + 0.35 * s, 0], rightLowerArm: [0, 1.25 + 0.35 * s, 0],
        head: [0, 0, 0.1 * s],
      };
    },
  },
};
GESTURES.despedir = GESTURES.saludar; // respaldo si no carga despedida.vrma
GESTURES.six_seven_numeros = { ...GESTURES.six_seven, numbers: true }; // variante con números 6 y 7 flotando
// Respaldo si no cargan cruzar_brazos.vrma / pensativa.vrma (huesos normalizados: x negativo adelanta el brazo)
GESTURES.cruzar_brazos = {
  dur: 3.2, ownEase: true, pose: (p, rest) => {
    const k = band(p, 0.25, 2.35, 0.55);
    return {
      leftUpperArm: mix(rest('leftUpperArm'), [-0.25, -0.62, -1.25], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-0.38, 0.62, 1.24], k),
      leftLowerArm: mix(rest('leftLowerArm'), [0.0, -2.04, -0.12], k),
      rightLowerArm: mix(rest('rightLowerArm'), [0.0, 2.04, 0.12], k),
      head: mix(rest('head'), [-0.04, -0.04, -0.08], k),
      ...Object.fromEntries(Object.entries({ ...hand('left', 0.9, 0.45), ...hand('right', 0.32, 0.2) }).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
GESTURES.pensativa = {
  dur: 3.2, ownEase: true, pose: (p, rest) => {
    const k = band(p, 0.25, 2.35, 0.55);
    return {
      leftUpperArm: mix(rest('leftUpperArm'), [-0.26, -0.60, -1.24], k),
      leftLowerArm: mix(rest('leftLowerArm'), [0.0, -2.02, -0.12], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-0.48, 0.42, 1.24], k),
      rightLowerArm: mix(rest('rightLowerArm'), [0.0, 2.04, 0.0], k),
      rightHand: mix(rest('rightHand'), [0.10, -0.35, -0.10], k),
      head: mix(rest('head'), [0.04, 0.03, -0.18], k),
      ...Object.fromEntries(Object.entries({
        ...hand('left', 0.85, 0.45),
        ...hand('right', 0.95, 0.4),
        ...hand('right', 0.22, 0.4, ['Index']),
      }).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
// Gestos expresivos directos del visor (aprovechan Fcl_EYE_Joy_R, gaze y cabeza/pecho)
GESTURES.guinar = {
  dur: 1.65, ownEase: true, expr: 'wink',
  exprAt: p => band(p, 0.16, 0.96, 0.16),
  gazeAt: () => [0, 0, 0],
  pose: (p, rest) => {
    const k = band(p, 0.08, 1.15, 0.35);
    return {
      chest: mix(rest('chest'), [0.02, -0.04, -0.03], k),
      neck: mix(rest('neck'), [-0.02, -0.04, 0.05], k),
      head: mix(rest('head'), [-0.03, -0.07, 0.13], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.04], k),
    };
  },
};
GESTURES.sonreir_de_lado = {
  // Referencia: Hermione smug grin + Kristen Bell smirk (ladeo marcado de cabeza, hombro izquierdo alzado, mirada directa, boca asimétrica con colmillo/smirk)
  dur: 2.5, ownEase: true, expr: 'smirk',
  exprAt: p => band(p, 0.14, 1.92, 0.28),
  gazeAt: () => [0, 0.04, 0],
  pose: (p, rest) => {
    const k = band(p, 0.10, 1.85, 0.42);
    const nod = Math.sin(smooth((p - 0.35) / 0.7) * Math.PI) * 0.035 * k;
    return {
      spine: mix(rest('spine'), [-0.025, 0.04, 0.025], k),
      chest: mix(rest('chest'), [-0.03, 0.08, 0.045], k),
      upperChest: mix(rest('upperChest'), [-0.02, 0.05, 0.03], k),
      neck: mix(rest('neck'), [-0.02, 0.06, -0.07], k),
      head: mix(rest('head'), [-0.06 + nod, 0.14, -0.24], k),
      leftShoulder: mix(rest('leftShoulder'), [0, 0, 0.05], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.025], k),
      leftUpperArm: mix(rest('leftUpperArm'), [-0.04, 0.04, -1.27], k),
      rightUpperArm: mix(rest('rightUpperArm'), [0.03, -0.03, 1.27], k),
    };
  },
};
GESTURES.mirar_reojo = {
  // Referencia: Popeyes Kid + Red Mug side-eye (torso y cabeza girados ~20° hacia afuera con mentón bajo, ceño chato, boca seria y pupilas clavadas al costado mirando a cámara)
  dur: 2.6, ownEase: true, expr: 'sideeye',
  exprAt: p => band(p, 0.14, 2.02, 0.24),
  eyeBoost: p => band(p, 0.14, 2.00, 0.22),
  gazeAt: p => {
    const k = band(p, 0.14, 2.00, 0.20);
    // micro-doble mirada tipo Popeyes Kid: breve amague al medio y vuelve a clavar el reojo
    const dip = band(p, 1.05, 1.28, 0.10);
    const side = k * (1 - 0.38 * dip);
    return [4.5 * side, -0.06 * k, 0];
  },
  pose: (p, rest) => {
    const k = band(p, 0.08, 1.98, 0.38);
    return {
      spine: mix(rest('spine'), [0.01, -0.03, -0.005], k),
      chest: mix(rest('chest'), [0.02, -0.06, -0.01], k),
      upperChest: mix(rest('upperChest'), [0.01, -0.04, -0.005], k),
      neck: mix(rest('neck'), [0.02, -0.06, 0.01], k),
      head: mix(rest('head'), [0.06, -0.18, 0.02], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.03], k),
      leftShoulder: mix(rest('leftShoulder'), [0, 0, -0.015], k),
    };
  },
};
// Respaldos procedurales si no cargan suspirar.vrma / encogerse_hombros.vrma / scuba_dance.vrma
GESTURES.suspirar = {
  dur: 2.5, ownEase: true, expr: 'sigh',
  exprAt: p => band(p, 0.62, 1.88, 0.26),
  gazeAt: p => { const k = band(p, 0.65, 1.85, 0.25); return [0.42 * k, -0.32 * k, 0]; },
  pose: (p, rest) => {
    const inh = band(p, 0.05, 0.45, 0.28);
    const exh = band(p, 0.65, 1.80, 0.42);
    return {
      spine: mix(rest('spine'), [0.04 * exh - 0.02 * inh, 0, 0.02 * exh], Math.max(inh, exh)),
      chest: mix(rest('chest'), [0.05 * exh - 0.025 * inh, 0, 0.02 * exh], Math.max(inh, exh)),
      leftShoulder: mix(rest('leftShoulder'), [0, 0, 0.06 * inh - 0.06 * exh], Math.max(inh, exh)),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.06 * inh + 0.06 * exh], Math.max(inh, exh)),
      head: mix(rest('head'), [0.11 * exh - 0.04 * inh, -0.07 * exh, 0.11 * exh], Math.max(inh, exh)),
    };
  },
};
GESTURES.encogerse_hombros = {
  dur: 2.2, ownEase: true, expr: 'shrug',
  exprAt: p => band(p, 0.22, 1.55, 0.22),
  pose: (p, rest) => {
    const k = band(p, 0.12, 1.48, 0.34);
    return {
      leftShoulder: mix(rest('leftShoulder'), [0, 0, 0.14], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.16], k),
      leftUpperArm: mix(rest('leftUpperArm'), [-0.16, 0.15, -1.08], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-0.16, -0.15, 1.06], k),
      leftLowerArm: mix(rest('leftLowerArm'), [-0.20, -1.55, -0.25], k),
      rightLowerArm: mix(rest('rightLowerArm'), [-0.20, 1.55, 0.25], k),
      head: mix(rest('head'), [0.04, 0.06, -0.12], k),
      ...Object.fromEntries(Object.entries({ ...hand('left', 0.14), ...hand('right', 0.14) }).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
GESTURES.scuba_dance = {
  dur: 3.73, ownEase: true,
  pose: (p, rest) => {
    const k = band(p, 0.12, 3.20, 0.35);
    const s = Math.sin((p - 0.47) * Math.PI / 0.233);
    return {
      leftUpperArm: mix(rest('leftUpperArm'), [-0.88, -0.35, -0.98], k),
      leftLowerArm: mix(rest('leftLowerArm'), [0, -1.95, 0.20], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-1.08, 0.08 + 0.28 * s, 1.24], k),
      rightLowerArm: mix(rest('rightLowerArm'), [0, 0.14, 0.08], k),
      rightHand: mix(rest('rightHand'), [0, 0.16 * s, 0], k),
      head: mix(rest('head'), [0.02, 0, 0.04 * Math.sin((p - 0.47) * Math.PI / 0.467)], k),
      ...Object.fromEntries(Object.entries({ ...hand('left', 0.14), ...hand('right', 0.08) }).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
// Respaldos procedurales si no cargan mostrar_taza.vrma / senalar.vrma
GESTURES.mostrar_taza = {
  dur: 2.5, ownEase: true, cup: true, expr: 'happy',
  cupAt: p => p >= 0.18 && p <= 2.32,
  exprAt: p => band(p, 0.32, 1.88, 0.28),
  gazeAt: () => [0, 0.02, 0],
  pose: (p, rest) => {
    const up = band(p, 0.10, 2.02, 0.42);
    const push = band(p, 0.48, 1.82, 0.32);
    const fingersR = Object.fromEntries(Object.entries(GRIP).map(([b, v]) => [b, mix(rest(b), v, up)]));
    const fingersL = Object.fromEntries(Object.entries(hand('left', 0.46, 0.32)).map(([b, v]) => [b, mix(rest(b), v, up)]));
    return {
      spine: mix(rest('spine'), [0.03 * push, 0, 0], up),
      chest: mix(rest('chest'), [0.04 * push, 0, 0], up),
      rightUpperArm: mix(rest('rightUpperArm'), mix([-0.32, 0.36, 1.20], [-0.58, 0.42, 1.18], push), up),
      rightLowerArm: mix(rest('rightLowerArm'), mix([0, 1.75, 0], [0, 1.62, 0], push), up),
      leftUpperArm: mix(rest('leftUpperArm'), mix([-0.32, -0.36, -1.20], [-0.58, -0.45, -1.18], push), up),
      leftLowerArm: mix(rest('leftLowerArm'), mix([0, -1.75, 0], [0, -1.65, 0], push), up),
      head: mix(rest('head'), [-0.04 * push, 0.02 * push, -0.14 * push], up),
      ...fingersR,
      ...fingersL,
    };
  },
};
GESTURES.senalar = {
  dur: 2.0, ownEase: true, expr: 'verdict',
  exprAt: p => band(p, 0.24, 1.48, 0.20),
  gazeAt: () => [0, 0.02, 0],
  pose: (p, rest) => {
    const k = band(p, 0.10, 1.40, 0.34);
    const pointFingers = {
      ...hand('right', 1.42, 0.52, ['Middle', 'Ring', 'Little']),
      ...hand('right', 0.0, 0.52, ['Index']),
    };
    return {
      chest: mix(rest('chest'), [0.04, 0.08, -0.02], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.05], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-1.18, 0.16, 1.24], k),
      rightLowerArm: mix(rest('rightLowerArm'), [0, 0.28, 0.08], k),
      rightHand: mix(rest('rightHand'), [-0.06, 0.18, -0.08], k),
      head: mix(rest('head'), [0.05, -0.08, -0.16], k),
      ...Object.fromEntries(Object.entries(pointFingers).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
// Respaldo si no carga shh.vrma: mano derecha al mentón con el índice recto hacia arriba, sobre los labios
GESTURES.shh = {
  dur: 2.6, ownEase: true, expr: 'shh',
  exprAt: p => band(p, 0.30, 1.75, 0.25),
  gazeAt: () => [0, 0.02, 0],
  pose: (p, rest) => {
    const k = band(p, 0.12, 1.75, 0.32);
    const fingers = { ...hand('right', 1.42, 0.52, ['Middle', 'Ring', 'Little']), ...hand('right', 0.0, 0.52, ['Index']) };
    return {
      rightUpperArm: mix(rest('rightUpperArm'), [-0.18, 0.62, 1.18], k), // medido en el visor: índice en los labios
      rightLowerArm: mix(rest('rightLowerArm'), [0.0, 2.6, 0.0], k),
      rightHand: mix(rest('rightHand'), [0.0, -0.2, 0.0], k),
      head: mix(rest('head'), [0.07, 0.0, -0.03], k),
      ...Object.fromEntries(Object.entries(fingers).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
// Respaldo si no carga acomodar_auriculares.vrma: ambas manos suben a las copas de los auriculares al cuello y las acomodan
GESTURES.acomodar_auriculares = {
  dur: 3.0, ownEase: true,
  pose: (p, rest) => {
    const k = band(p, 0.14, 2.05, 0.46);
    const adj = band(p, 0.72, 1.32, 0.24);
    const fingers = { ...hand('right', 0.48, 0.42), ...hand('left', 0.44, 0.38) };
    return {
      chest: mix(rest('chest'), [0.015, 0.025, 0.012], k),
      rightShoulder: mix(rest('rightShoulder'), [0, 0, -0.03 - 0.02 * adj], k),
      leftShoulder: mix(rest('leftShoulder'), [0, 0, 0.025 + 0.018 * adj], k),
      rightUpperArm: mix(rest('rightUpperArm'), [-0.22 - 0.04 * adj, 0.22, 1.12], k), // medido en el visor: manos sobre las copas (x ≈ ±0.07, y ≈ 1.34)
      rightLowerArm: mix(rest('rightLowerArm'), [0.0, 2.48 + 0.06 * adj, -0.10], k),
      rightHand: mix(rest('rightHand'), [0.10, -0.18, -0.10], k),
      leftUpperArm: mix(rest('leftUpperArm'), [-0.20 - 0.04 * adj, -0.22, -1.12], k),
      leftLowerArm: mix(rest('leftLowerArm'), [0.0, -2.44 - 0.06 * adj, 0.10], k),
      leftHand: mix(rest('leftHand'), [0.10, 0.18, 0.10], k),
      head: mix(rest('head'), [0.055 - 0.03 * adj, -0.025, -0.075 - 0.025 * adj], k),
      ...Object.fromEntries(Object.entries(fingers).map(([b, v]) => [b, mix(rest(b), v, k)])),
    };
  },
};
// Expresión seria y preocupada al frente (directo en visor: ceño serio/empático, mirada firme a cámara y leve inclinación atenta)
GESTURES.mirar_seria = {
  // Referencia: Tom Hiddleston worried look + Dumisani Mbebe concerned look (mirada fija al frente, cejas juntas/preocupadas, boca cerrada seria, torso levemente hacia adelante escuchando)
  dur: 2.8, ownEase: true, expr: 'serious',
  exprAt: p => band(p, 0.16, 2.15, 0.32),
  gazeAt: () => [0, 0.02, 0],
  pose: (p, rest) => {
    const k = band(p, 0.10, 2.12, 0.42);
    const breath = Math.sin(smooth((p - 0.45) / 1.5) * Math.PI) * 0.018 * k;
    return {
      spine: mix(rest('spine'), [0.028 + breath * 0.4, 0, 0.008], k),
      chest: mix(rest('chest'), [0.038 + breath * 0.6, 0, 0.012], k),
      upperChest: mix(rest('upperChest'), [0.024, 0, 0.008], k),
      neck: mix(rest('neck'), [0.025, 0, -0.015], k),
      head: mix(rest('head'), [0.055 + breath, 0, -0.048], k),
      leftShoulder: mix(rest('leftShoulder'), [0.02, 0, -0.028], k),
      rightShoulder: mix(rest('rightShoulder'), [0.02, 0, 0.028], k),
    };
  },
};
const smooth = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);
const mix = (a, b, k) => a.map((v, i) => v + (b[i] - v) * k);
// 0 → 1 entre a y a+r, 1 hasta b, y 1 → 0 entre b y b+r
const band = (p, a, b, r) => smooth((p - a) / r) * (1 - smooth((p - b) / r));
// de a hasta c pasando por b (un arco en vez de una línea recta)
const via = (a, b, c, k) => k < 0.5 ? mix(a, b, smooth(k * 2)) : mix(b, c, smooth(k * 2 - 1));
// sube con retraso d y baja en orden inverso (el que subió último termina de bajar último)
const inOut = (p, dur, d) => smooth((p - d) / 0.45) * smooth((dur - 0.16 + d - p) / 0.5);
// Pasos mientras se traslada: piernas alternadas, rodilla que se dobla al llevar la pierna adelante y brazos
// al revés que las piernas. En pose T x+ lleva la pierna (o el brazo colgando) hacia atrás. Sin esto se deslizaba
function walkPose(p) {
  const a = band(p, 0.6, 1.85, 0.2) + band(p, 4, 5.25, 0.2); // solo mientras camina
  if (!a) return {};
  const s = Math.sin(p * 7) * a, kneeL = Math.max(0, Math.sin(p * 7 + 1.2)) * a, kneeR = Math.max(0, -Math.sin(p * 7 + 1.2)) * a;
  return {
    leftUpperLeg: [-0.45 * s, 0, 0], rightUpperLeg: [0.45 * s, 0, 0],
    leftLowerLeg: [0.7 * kneeL, 0, 0], rightLowerLeg: [0.7 * kneeR, 0, 0],
    leftUpperArm: [0.35 * s, 0, -1.25], rightUpperArm: [-0.35 * s, 0, 1.25],
  };
}
function walkOff(p) {
  if (p < 0.6) return { turn: smooth(p / 0.6) * Math.PI / 2, x: 0 };
  if (p < 2) return { turn: Math.PI / 2, x: smooth((p - 0.6) / 1.4) * 1.2 };
  if (p < 4) return { turn: -Math.PI / 2, x: 1.2 }; // afuera: ya mira para volver
  if (p < 5.4) return { turn: -Math.PI / 2, x: (1 - smooth((p - 4) / 1.4)) * 1.2 };
  return { turn: -Math.PI / 2 * (1 - smooth((p - 5.4) / 0.6)), x: 0 };
}

function createSixSevenFx(scene) {
  const makeTex = (size, draw) => {
    const c = document.createElement('canvas');
    c.width = c.height = size;
    draw(c.getContext('2d'), size);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };
  const digitTex = (text, rotRad) => makeTex(512, (ctx, s) => {
    const mid = s / 2;
    const halo = ctx.createRadialGradient(mid, mid, 24, mid, mid, 215);
    halo.addColorStop(0, 'rgba(255, 75, 220, 0.55)');
    halo.addColorStop(0.45, 'rgba(185, 55, 255, 0.22)');
    halo.addColorStop(1, 'rgba(185, 55, 255, 0)');
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, s, s);

    ctx.save();
    ctx.translate(mid, mid + 10);
    ctx.rotate(rotRad);
    ctx.transform(1, 0, -0.18, 1, 0, 0);
    ctx.font = '900 320px "Arial Black", "Impact", "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.miterLimit = 2;

    ctx.shadowColor = 'rgba(255, 42, 200, 0.95)';
    ctx.shadowBlur = 44;
    ctx.strokeStyle = '#ff38c8';
    ctx.lineWidth = 56;
    ctx.strokeText(text, 0, 0);

    ctx.shadowColor = 'rgba(255, 255, 255, 0.75)';
    ctx.shadowBlur = 10;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 28;
    ctx.strokeText(text, 0, 0);

    ctx.shadowBlur = 0;
    const grad = ctx.createLinearGradient(0, -145, 0, 145);
    grad.addColorStop(0, '#fff96b');
    grad.addColorStop(0.55, '#ffda29');
    grad.addColorStop(1, '#ff9800');
    ctx.fillStyle = grad;
    ctx.fillText(text, 0, 0);
    ctx.restore();
  });
  const puffTex = makeTex(256, (ctx, s) => {
    const mid = s / 2;
    const g = ctx.createRadialGradient(mid, mid, 8, mid, mid, mid - 8);
    g.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
    g.addColorStop(0.45, 'rgba(225, 240, 255, 0.55)');
    g.addColorStop(0.75, 'rgba(255, 165, 235, 0.18)');
    g.addColorStop(1, 'rgba(255, 255, 255, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, s, s);
  });
  const sparkleTex = makeTex(128, (ctx, s) => {
    const m = s / 2;
    const g = ctx.createRadialGradient(m, m, 2, m, m, 36);
    g.addColorStop(0, 'rgba(255, 255, 255, 1)');
    g.addColorStop(0.45, 'rgba(255, 245, 175, 0.45)');
    g.addColorStop(1, 'rgba(255, 255, 255, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, s, s);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.moveTo(m, 8); ctx.quadraticCurveTo(m + 6, m - 6, s - 8, m);
    ctx.quadraticCurveTo(m + 6, m + 6, m, s - 8);
    ctx.quadraticCurveTo(m - 6, m + 6, 8, m);
    ctx.quadraticCurveTo(m - 6, m - 6, m, 8);
    ctx.fill();
  });

  const fxGroup = new THREE.Group();
  fxGroup.visible = false;
  scene.add(fxGroup);

  const sparkleDirs = [[-0.85, 0.65], [0.85, 0.72], [-0.95, -0.35], [0.92, -0.42], [0.10, 0.96]];
  const makeSprite = (map, renderOrder) => {
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, opacity: 0, depthWrite: false }));
    sp.renderOrder = renderOrder;
    fxGroup.add(sp);
    return sp;
  };
  const items = [
    { digit: digitTex('6', -0.05), sideX: -0.232, lag: 0.00, slant: 0.04, handKey: 'right' },
    { digit: digitTex('7', 0.04), sideX: 0.232, lag: 0.07, slant: -0.04, handKey: 'left' },
  ].map(cfg => ({
    ...cfg,
    puff: makeSprite(puffTex, 10),
    num: makeSprite(cfg.digit, 11),
    sparks: sparkleDirs.map(([dx, dy], i) => ({ sp: makeSprite(sparkleTex, 12), dx, dy, phase: i * 1.25 })),
  }));

  const hPos = new THREE.Vector3(), rPos = new THREE.Vector3(), lPos = new THREE.Vector3();
  return {
    group: fxGroup,
    update(active, p, dur, headBone, rHandBone, lHandBone) {
      fxGroup.visible = !!active;
      if (!active || !headBone) return;
      headBone.getWorldPosition(hPos);
      const hasR = !!rHandBone, hasL = !!lHandBone;
      if (hasR) rHandBone.getWorldPosition(rPos);
      if (hasL) lHandBone.getWorldPosition(lPos);
      const restHandY = hPos.y - 0.30;

      for (const it of items) {
        const handPos = it.handKey === 'right' ? (hasR ? rPos : null) : (hasL ? lPos : null);
        const lift = handPos ? Math.max(-0.11, Math.min(0.11, handPos.y - restHandY)) : Math.sin(p * 13 + it.lag * 20) * 0.06;
        const xFollow = handPos ? Math.max(-0.018, Math.min(0.018, (handPos.x - (hPos.x + it.sideX)) * 0.14)) : 0;
        const px = hPos.x + it.sideX + xFollow;
        const py = hPos.y + 0.045 + lift * 0.44;
        const pz = hPos.z + 0.025;

        const tIn = Math.max(0, Math.min(1, (p - (0.04 + it.lag)) / 0.20));
        const tOut = Math.max(0, Math.min(1, (dur - p - (0.08 - it.lag * 0.5)) / 0.32));
        const sIn = tIn <= 0 ? 0 : tIn >= 1 ? 1 : (1 - Math.pow(1 - tIn, 3)) * (1 + 0.18 * Math.sin(tIn * Math.PI));
        const sOut = smooth(tOut);
        const digitAlpha = Math.min(1, tIn / 0.35) * sOut;
        const numScale = 0.205 * Math.min(sIn, 1.18) * sOut * (1 + lift * 0.95);

        it.num.visible = digitAlpha > 0.01;
        it.num.position.set(px, py, pz);
        it.num.scale.set(numScale, numScale, 1);
        it.num.material.opacity = digitAlpha;
        it.num.material.rotation = it.slant + lift * (it.handKey === 'right' ? -0.50 : 0.50);

        const inPuff = tIn > 0 && tIn < 1 ? Math.sin(tIn * Math.PI) : 0;
        const outPuff = tOut > 0 && tOut < 1 ? Math.sin(tOut * Math.PI) : 0;
        const puffA = Math.max(inPuff, outPuff) * 0.85;
        const puffProg = inPuff >= outPuff ? tIn : 1 - tOut;
        const puffS = 0.16 + 0.22 * puffProg;
        it.puff.visible = puffA > 0.01;
        it.puff.position.set(px, py, pz - 0.01);
        it.puff.scale.set(puffS, puffS, 1);
        it.puff.material.opacity = puffA;

        const burst = Math.max(inPuff, outPuff);
        for (const { sp, dx, dy, phase } of it.sparks) {
          const sa = burst > 0.02 ? Math.min(1, burst * 0.95) : 0;
          const dist = 0.04 + 0.095 * puffProg;
          const sc = (0.032 + 0.020 * Math.sin(p * 11 + phase)) * 1.15;
          sp.visible = sa > 0.02;
          sp.position.set(px + dx * dist, py + dy * dist, pz + 0.01);
          sp.scale.set(sc, sc, 1);
          sp.material.opacity = sa;
          sp.material.rotation = p * 1.6 + phase;
        }
      }
    },
  };
}

// Rayo de los ojos del meme "proyectarse", verde lima como las puntas del pelo (genérico: sin visor ni arte ajeno)
const BEAM_ON = [0.47, 4.25]; // segundos: sale con la explosión (f=14) / se corta
function createBeamFx(scene) {
  const group = new THREE.Group();
  group.visible = false;
  scene.add(group);
  const grad = (w, h, stops, vertical) => {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    const g = vertical ? ctx.createLinearGradient(0, 0, w, 0) : ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
    for (const [o, col] of stops) g.addColorStop(o, col);
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  };
  // perfil del rayo de lado a lado (centro casi blanco, borde lima) y a lo largo (fuerte en los ojos, se apaga lejos)
  const beamTex = grad(128, 128, [[0, 'rgba(160,240,60,0)'], [0.25, 'rgba(170,245,70,0.5)'], [0.5, 'rgba(245,255,215,1)'], [0.75, 'rgba(170,245,70,0.5)'], [1, 'rgba(160,240,60,0)']], true);
  {
    const ctx = beamTex.image.getContext('2d');
    const fade = ctx.createLinearGradient(0, 128, 0, 0); // v=0 (ojos) abajo del canvas
    fade.addColorStop(0, 'rgba(0,0,0,1)'); fade.addColorStop(0.55, 'rgba(0,0,0,0.75)'); fade.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.globalCompositeOperation = 'destination-in'; ctx.fillStyle = fade; ctx.fillRect(0, 0, 128, 128);
  }
  const glowTex = grad(128, 128, [[0, 'rgba(230,255,180,0.9)'], [0.3, 'rgba(180,248,80,0.6)'], [1, 'rgba(160,240,60,0)']]);
  const mat = map => ({ map, transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  // Abanico como en la referencia: angosto en el ojo (W0) y se abre en V (W1 al final). Uno por ojo: arriba se funden en
  // una sola V y abajo la base va de ojo a ojo (\____/). Tres planos cruzados para que tenga volumen desde cualquier
  // lado; el largo va en +Y y se gira hacia donde miran los ojos
  const LEN = 3, W0 = 0.035, W1 = 2.6;
  const geo = new THREE.PlaneGeometry(1, LEN, 1, 12).translate(0, LEN / 2, 0);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) pos.setX(i, pos.getX(i) * (W0 + (W1 - W0) * Math.pow(pos.getY(i) / LEN, 0.8)));
  const beamMat = new THREE.MeshBasicMaterial(mat(beamTex));
  const beams = [0, 1].map(() => {
    const b = new THREE.Group();
    for (const ry of [0, Math.PI / 3, (2 * Math.PI) / 3]) {
      const m = new THREE.Mesh(geo, beamMat);
      m.rotation.y = ry;
      m.renderOrder = 40;
      b.add(m);
    }
    group.add(b);
    return b;
  });
  const glows = [0, 1].map(() => {
    const sp = new THREE.Sprite(new THREE.SpriteMaterial(mat(glowTex)));
    sp.renderOrder = 41;
    group.add(sp);
    return sp;
  });
  const UPV = new THREE.Vector3(0, 1, 0), hq = new THREE.Quaternion(), fwd = new THREE.Vector3();
  let fwdLocal = null;
  // Canción del meme ("California", Los Vaguens): archivo local opcional, en .gitignore. Es el tema entero: arranca
  // SONG_AMOR - BEAM_ON[0] para que el "amor" caiga justo cuando sale el rayo
  const SONG_AMOR = 38.44; // primer estribillo; "cariño" termina a los 42,5 s
  const song = new Audio('avatar3d/proyectarse.mp3');
  return {
    update(active, p, head, eyes) {
      if (active && song.paused && p < 0.3) { song.currentTime = Math.max(0, SONG_AMOR - BEAM_ON[0] - p); song.volume = 0.8; song.play().catch(() => {}); }
      if (!active && !song.paused) song.pause();
      if (active && p > BEAM_ON[1]) song.volume = 0.8 * Math.max(0, Math.min(1, (5.0 - p) / 0.75));
      group.visible = !!active && p > BEAM_ON[0] - 0.05 && p < BEAM_ON[1] + 0.3;
      if (!head) return;
      head.getWorldQuaternion(hq);
      if (!fwdLocal) fwdLocal = new THREE.Vector3(0, 0, 1).applyQuaternion(hq.clone().invert()); // en reposo mira a cámara (+Z)
      if (!group.visible) return;
      const k = Math.min(1, (p - BEAM_ON[0] + 0.05) / 0.12) * Math.max(0, Math.min(1, (BEAM_ON[1] + 0.3 - p) / 0.3));
      const flick = 0.85 + 0.15 * Math.sin(p * 47) * Math.sin(p * 23);
      fwd.copy(fwdLocal).applyQuaternion(hq).normalize();
      eyes.forEach((e, i) => {
        glows[i].position.copy(e);
        glows[i].scale.setScalar(0.06 * k * flick);
        beams[i].position.copy(glows[i].position);
        beams[i].quaternion.setFromUnitVectors(UPV, fwd);
        beams[i].scale.set(k * flick, 0.4 + 0.6 * k, k * flick); // al salir crece de golpe
      });
      beamMat.opacity = 0.6 * k; // los dos se suman donde se cruzan
    },
  };
}

// Transformación padoru: dos nubes de humo tapan el cambio modelo 3D ↔ imagen chibi (avatar3d/padoru.webp)
const PADORU_SWAP = [0.28, 9.0]; // segundos: se esconde el modelo / vuelve (como en el video: ~8,9 s de padoru)
function createPadoruFx(scene) {
  const group = new THREE.Group();
  group.visible = false;
  scene.add(group);
  const canvasTex = (w, h, draw) => {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    draw(c.getContext('2d'), w, h);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };
  const sprite = (map, order) => {
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false, depthTest: false }));
    sp.renderOrder = order;
    group.add(sp);
    return sp;
  };
  const chibiTex = new THREE.TextureLoader().load('avatar3d/padoru.webp');
  chibiTex.colorSpace = THREE.SRGBColorSpace;
  const chibi = sprite(chibiTex, 20);
  const title = sprite(canvasTex(1024, 160, (ctx, w, h) => {
    ctx.font = '900 92px "Arial Black", "Segoe UI", sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
    ctx.lineWidth = 22; ctx.strokeStyle = '#ffffff'; ctx.strokeText('♪ PADORU PADORU ♪', w / 2, h / 2);
    ctx.fillStyle = '#e8102a'; ctx.fillText('♪ PADORU PADORU ♪', w / 2, h / 2);
  }), 21);
  const smokeTex = canvasTex(256, 256, (ctx, w) => {
    const g = ctx.createRadialGradient(w / 2, w / 2, 10, w / 2, w / 2, w / 2 - 4);
    g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.55, 'rgba(242,242,250,0.95)'); g.addColorStop(1, 'rgba(235,235,245,0)');
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, w);
  });
  // nubes fijas (semilla propia): crecen, tapan y se disipan abriéndose, como puf.py de los videos
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const blobs = Array.from({ length: 22 }, () => ({ sp: sprite(smokeTex, 30), x: rnd() * 2 - 1, y: rnd() * 1.6 - 0.8, r: 0.35 + rnd() * 0.35, rot: rnd() * 6 }));
  const PUFF = 0.6;
  // Canción del meme: archivo local fuera de git (public/avatar3d/padoru.mp3); si no está, el gesto sigue mudo
  const song = new Audio('avatar3d/padoru.mp3');
  song.volume = 0.8;
  return {
    update(active, p, model, center) {
      group.visible = !!active;
      const singing = active && p > PADORU_SWAP[0] && p < PADORU_SWAP[1] + 0.2;
      if (singing && song.paused && p < PADORU_SWAP[0] + 0.3) { song.currentTime = 0; song.play().catch(() => {}); }
      if (!singing && !song.paused) song.pause();
      if (singing) song.volume = 0.8 * Math.max(0, Math.min(1, (PADORU_SWAP[1] + 0.2 - p) / 0.6)); // se apaga con el segundo puf
      model.visible = !(active && p > PADORU_SWAP[0] && p < PADORU_SWAP[1]);
      if (!active) return;
      // nube: 0-42 % crece y tapa, después se abre y desaparece
      const puffAt = PADORU_SWAP.map(s => s - PUFF * 0.45).map(t0 => (p - t0) / PUFF).find(q => q >= 0 && q <= 1);
      for (const b of blobs) {
        b.sp.visible = puffAt !== undefined;
        if (!b.sp.visible) continue;
        const grow = Math.min(1, puffAt / 0.42) ** 0.6, spread = 1 + Math.max(0, puffAt - 0.42) * 1.6;
        const a = puffAt < 0.45 ? 1 : Math.max(0, 1 - (puffAt - 0.45) / 0.55);
        const r = b.r * 0.40 * grow;
        b.sp.position.set(center.x + b.x * 0.18 * grow * spread, center.y + 0.04 + b.y * 0.34 * grow * spread, center.z + 0.25); // tapa de la cabeza a la cintura
        b.sp.scale.set(r * 2, r * 2, 1);
        b.sp.material.opacity = a;
        b.sp.material.rotation = b.rot;
      }
      // chibi: aparece con rebote de escala y salta al ritmo (dos saltos por segundo), meneándose
      const on = p > PADORU_SWAP[0] && p < PADORU_SWAP[1];
      chibi.visible = title.visible = on;
      if (!on) return;
      const k = p - PADORU_SWAP[0];
      const pop = Math.min(1, k / 0.25), s = (1 - (1 - pop) ** 3) * (1 + 0.15 * Math.sin(pop * Math.PI));
      const hop = Math.abs(Math.sin(k * Math.PI * 2));
      const H = 0.53 * s, W = H * 1122 / 1402;
      chibi.scale.set(W * (1 + (1 - hop) * 0.04), H * (1 - (1 - hop) * 0.04), 1);
      chibi.position.set(center.x + Math.sin(k * 2.4) * 0.03, center.y + 0.04 + hop * 0.035, center.z + 0.15);
      chibi.material.rotation = Math.sin(k * Math.PI * 2) * 0.06;
      title.scale.set(0.46 * s, 0.072 * s, 1);
      title.position.set(center.x, center.y + 0.37 + Math.sin(k * Math.PI * 4) * 0.006, center.z + 0.2);
    },
  };
}

// Cejas y delineado que se adivinan a través del flequillo, como en el anime: se redibujan suaves solo donde lo que se ve
// adelante es pelo (stencil), y se apagan cuando ella no mira a cámara (si no, se verían a través de la nuca)
function createInkOverHair(vrm) {
  const mat = new THREE.MeshBasicMaterial({ color: 0x4a2f55, transparent: true, opacity: 0, depthFunc: THREE.GreaterDepth, depthWrite: false, side: THREE.DoubleSide,
    stencilWrite: true, stencilFunc: THREE.EqualStencilFunc, stencilRef: 1 });
  const ink = [];
  vrm.scene.traverse(o => {
    if (!o.isMesh) return;
    const mats = [].concat(o.material);
    for (const m of mats) Object.assign(m, { stencilWrite: true, stencilRef: /HAIR/i.test(m.name) ? 1 : 0, stencilZPass: THREE.ReplaceStencilOp });
    if (o.isSkinnedMesh && mats.some(m => /FaceBrow|FaceEyeline/.test(m.name))) ink.push(o);
  });
  for (const o of ink) {
    const c = new THREE.SkinnedMesh(o.geometry, mat);
    c.bind(o.skeleton, o.bindMatrix);
    c.morphTargetInfluences = o.morphTargetInfluences; // el mismo arreglo: sigue las expresiones sola
    c.frustumCulled = false;
    c.renderOrder = 5;
    o.parent.add(c);
  }
  const head = vrm.humanoid.getNormalizedBoneNode('head');
  const fwd = new THREE.Vector3(), at = new THREE.Vector3(), to = new THREE.Vector3(), q = new THREE.Quaternion();
  return camera => {
    fwd.set(0, 0, 1).applyQuaternion(head.getWorldQuaternion(q));
    to.copy(camera.position).sub(head.getWorldPosition(at)).normalize();
    mat.opacity = 0.5 * smooth((fwd.dot(to) - 0.5) / 0.35);
  };
}

// Inercia: cada hueso persigue la pose del cuadro con un resorte (segundo orden): los movimientos bruscos se pasan apenas y
// vuelven, y una pose sostenida se alcanza exacta. Si un gesto corta a otro, cut() mezcla desde donde estaba en vez de saltar.
// f: rapidez en Hz; z: freno (1 = sin rebote)
const CUT = 0.42;
function createFollow(f, z) {
  const w = 2 * Math.PI * f, k1 = 2 * z / w, k2 = 1 / (w * w), k3 = z / w;
  const y = new THREE.Quaternion(), last = new THREE.Quaternion(), step = new THREE.Quaternion();
  const vel = new THREE.Vector3(), err = new THREE.Vector3(), rate = new THREE.Vector3(), axis = new THREE.Vector3();
  const from = new THREE.Quaternion();
  let on = false, since = CUT;
  const log = (to, start, out) => { // giro de start a to como vector (eje por ángulo), por el camino corto
    step.copy(start).invert().premultiply(to);
    if (step.w < 0) step.set(-step.x, -step.y, -step.z, -step.w);
    const s = Math.hypot(step.x, step.y, step.z);
    return out.set(step.x, step.y, step.z).multiplyScalar(s < 1e-6 ? 2 : 2 * Math.atan2(s, step.w) / s);
  };
  const run = (node, dt) => {
    const to = node.quaternion;
    if (!on) { y.copy(to); last.copy(to); on = true; }
    if (dt <= 0) { to.copy(y); return; }
    if (since < CUT) { since += dt; step.copy(to); to.copy(from).slerp(step, smooth(since / CUT)); }
    log(to, last, rate).divideScalar(dt).clampLength(0, 14); // tope: un salto de pose no se adelanta
    last.copy(to);
    log(to, y, err);
    const k = Math.max(k2, dt * dt / 2 + dt * k1 / 2, dt * k1); // estable aunque se pierdan cuadros
    vel.addScaledVector(err.addScaledVector(rate, k3).addScaledVector(vel, -k1), dt / k);
    const a = vel.length() * dt;
    if (a > 1e-7) y.premultiply(step.setFromAxisAngle(axis.copy(vel).normalize(), a)).normalize();
    to.copy(y);
  };
  run.cut = () => { from.copy(y); since = 0; };
  return run;
}
// Torso y cabeza más pesados, brazos y manos más ligeros, dedos casi al instante
const FOLLOW = name => /Index|Middle|Ring|Little|Thumb/.test(name) ? [5, 0.9] : /Arm|Hand/.test(name) ? [3.4, 0.8] : /Leg|Foot|Toes|hips/.test(name) ? [3.6, 1] : [2.8, 0.85];

// Buzo y cargo simulados como tela (Cero): cada shape key es cómo queda la tela en una pose del brazo o de la pierna y acá se
// mezclan según hacia dónde apunta. Direcciones respecto del pecho: x hacia afuera, y hacia arriba, z hacia adelante. La cuenta es la misma de
// scripts/blender/nyra_cero/pulir_buzo.py
const CLOTH_POSES = { BrazoAbajo: [0.3157, -0.9489, 0], BrazoArriba: [0.5, 0.866, 0], BrazoAdelante: [0, 0, 1], BrazoDiagonal: [0.14, -0.65, 0.75], BrazoCostado: [0.72, -0.51, 0.47] };
function createCloth(vrm) {
  const meshes = [];
  vrm.scene.traverse(o => { if (['BrazoAbajo_L', 'Rodilla_L'].some(n => o.morphTargetDictionary?.[n] !== undefined)) meshes.push(o); });
  if (!meshes.length) return null;
  // en los pliegues que quedan del revés el contorno se dibujaba por delante de la tela, como una mancha negra: va unos mm más atrás
  for (const m of meshes.flatMap(o => o.material || [])) if (m.isOutline) { m.polygonOffset = true; m.polygonOffsetUnits = 2000; }
  const poses = Object.entries(CLOTH_POSES).filter(([name]) => meshes.some(o => `${name}_L` in o.morphTargetDictionary)).map(([name, d]) => [name, new THREE.Vector3(...d)]);
  const T = new THREE.Vector3(1, 0, 0), Z = new THREE.Vector3(0, 0, 1), deg = 180 / Math.PI, { clamp } = THREE.MathUtils;
  const limbs = names => [['left', 'L', 1], ['right', 'R', -1]].map(([n, l, side]) => ({ l, side, bones: names.map(b => vrm.humanoid.getNormalizedBoneNode(n + b)) }));
  const arms = limbs(['Shoulder', 'UpperArm', 'LowerArm']), legs = limbs(['UpperLeg', 'LowerLeg']);
  const up = new THREE.Vector3(), low = new THREE.Vector3(), lift = new THREE.Vector3(), was = new THREE.Quaternion(), q = new THREE.Quaternion();
  const lap = (front, a) => clamp(1 - Math.abs(Math.min(front, 90) - a) / 30, 0, 1);
  const set = (name, w) => { for (const o of meshes) if (o.morphTargetDictionary[name] !== undefined) o.morphTargetInfluences[o.morphTargetDictionary[name]] = w; };
  return () => {
    for (const { l, side, bones: [sh, ua, la] } of arms) {
      up.set(side, 0, 0).applyQuaternion(ua.quaternion).applyQuaternion(sh.quaternion);
      low.set(side, 0, 0).applyQuaternion(la.quaternion).applyQuaternion(ua.quaternion).applyQuaternion(sh.quaternion);
      // la clavícula sube con el brazo (12° en horizontal, 30° bien arriba) y el brazo conserva su dirección
      const k = smooth((Math.asin(clamp(up.y, -1, 1)) * deg + 60) / 150) * 34 / deg;
      const extra = k - Math.max(0, Math.asin(clamp(lift.set(side, 0, 0).applyQuaternion(sh.quaternion).y, -1, 1))); // lo que el gesto ya la subió cuenta
      if (extra > 0) {
        was.copy(sh.quaternion);
        sh.quaternion.premultiply(q.setFromAxisAngle(Z, side * extra));
        ua.quaternion.premultiply(was).premultiply(q.copy(sh.quaternion).invert());
      }
      up.x *= side; low.x *= side;
      const near = d => 1 / Math.max(up.angleTo(d) * deg, 0.01) ** 3;
      const w = poses.map(([, d]) => near(d)), sum = w.reduce((a, b) => a + b, near(T));
      poses.forEach(([name], i) => set(`${name}_${l}`, w[i] / sum));
      set(`Codo_${l}`, clamp((up.angleTo(low) * deg - 8.6) / 101.4, 0, 1.15));
    }
    // piernas, respecto de la cadera: 1 es la pose con que se simuló (90° adelante, 30° atrás, 35° afuera, rodilla a 120°)
    let both = 180;
    for (const leg of legs) {
      const { l, side, bones: [ul, ll] } = leg;
      up.set(0, -1, 0).applyQuaternion(ul.quaternion);
      low.set(0, -1, 0).applyQuaternion(ll.quaternion).applyQuaternion(ul.quaternion);
      const front = leg.front = Math.atan2(up.z, -up.y) * deg;
      set(`MusloAdelante_${l}`, clamp(front / 90, 0, 1.2));
      set(`MusloAtras_${l}`, clamp(-front / 30, 0, 1.2));
      set(`MusloAfuera_${l}`, clamp(Math.asin(clamp(side * up.x, -1, 1)) * deg / 35, 0, 1.1));
      set(`Rodilla_${l}`, clamp(up.angleTo(low) * deg / 120, 0, 1.15));
      // y el buzo apoyado en el muslo: está simulado a 30, 60 y 90° y entre medio pasa de una forma a la otra
      for (const a of [30, 60, 90]) set(`Ruedo${a}_${l}`, lap(front, a));
      both = Math.min(both, front);
    }
    for (const a of [60, 90]) set(`RuedoDos${a}`, lap(both, a)); // las dos piernas arriba no son la suma de cada una
    for (const { l, front } of legs) set(`Ruedo30_${l}`, lap(front, 30) * (1 - 0.5 * lap(both, 30))); // agachada con las dos el ruedo sacaba un pico adelante
  };
}

// Lengua de Cero (scripts/blender/nyra_cero/boca3d.py): la de cada vocal ya va con su boca y acá se suma la de cada letra.
// Entra y sale más rápido que los labios: entre una vocal y otra apenas llega a tocar los dientes
const TONGUE = { tip: 'Lengua_Punta', back: 'Lengua_Atras', high: 'Lengua_Alta' };
function createTongue(vrm) {
  const parts = [], now = { tip: 0, back: 0, high: 0 };
  vrm.scene.traverse(o => { if (o.morphTargetDictionary?.[TONGUE.tip] !== undefined) parts.push(o); });
  return parts.length ? (where, dt) => {
    for (const k in now) {
      now[k] += ((k === where ? 1 : 0) - now[k]) * (1 - Math.exp(-dt * (k === where ? 34 : 24)));
      for (const o of parts) o.morphTargetInfluences[o.morphTargetDictionary[TONGUE[k]]] = now[k];
    }
  } : null;
}

// Cuerpo de Cero: ningún gesto mueve una sola parte. El gesto ya dejó su pose y acá se calcula qué le pasa al resto:
// - equilibrio: lo que se va para un lado corre la cadera al otro, así el peso queda sobre los pies
// - inercia: lo que se mueve rápido empuja al cuerpo al revés (agitar la mano sacude los hombros, subir los brazos hunde las rodillas)
// - arrastre: el torso sigue a la cabeza y a los brazos, y la cadera al torso, cada uno más tarde
// - péndulo: el brazo que no hace nada cuelga y se hamaca
// Las piernas se doblan solas para que los pies no se muevan del lugar; si no alcanzan, se levanta el talón y recién después despegan.
// El pecho queda como lo dejó el gesto salvo unos grados, y si una mano toca la cara la cabeza va con él: el dedo no se despega de los labios.
// Masas: fracción del peso de cada parte y en qué punto del hueso está (de Leva 1996, mujeres; la cabeza lleva un poco más por el pelo)
const MASSES = [['chest', [0, 0, 0], 0.1465], ['upperChest', [0, 0.05, 0], 0.1545], ['head', [0, 0.07, 0.08], 0.025], ['head', [0, 0.07, -0.08], 0.025], ['head', [0, 0.16, 0], 0.025],
  ...[['left', 1], ['right', -1]].flatMap(([s, x]) => [[`${s}UpperArm`, [x * 0.126, 0, 0], 0.0255], [`${s}LowerArm`, [x * 0.098, 0, 0], 0.0138], [`${s}Hand`, [x * 0.06, 0, 0], 0.0056]])];
const BODY_K = {
  balance: 1.8, push: 2.6, spin: [50, 60, 50], // spin: cuánto tuerce el torso cada empujón (cabeceo, giro, ladeo)
  roll: 2, soft: [0.004, 0.012], steady: 0.4, // roll: cuánto se ladea la cadera por metro que se corre; soft: rodillas flojas quieta y lo que se suma moviendo los brazos; steady: qué parte del vaivén le llega a la cabeza
  drag: [0.16, 0.24, 0.16], arms: [0.18, -0.135], hips: [0.2, 0.35, 0], // arms: giro y ladeo del pecho por metro que una mano está más adelante o más alta que la otra
  stance: 0.023, tilt: 0.065, // stance: metros al descansar en una pierna; tilt: los hombros caen al revés que la cadera
};
// Los que se bailan con todo el cuerpo: metros de la cadera (x al costado, y agachada o en puntas de pie), y giros de más del pecho, la cabeza y la
// cadera. Los compases salen de medir las manos en cada .vrma
const BEAT = 2 * Math.PI / 0.4667;
const six = p => { // el hombro sube con la mano de su lado y la cadera se va al otro
  const up = Math.cos(BEAT * (p - 0.3)), late = Math.cos(BEAT * (p - 0.36));
  return { x: -0.014 * up + 0.012 * Math.sin(BEAT / 2 * p), y: -0.011 + 0.01 * Math.cos(BEAT * (p - 0.42)), chest: [0, 0.03 * late, -0.055 * up], head: [0.02 * late, 0, 0.02 * late], hips: [0, 0, 0] };
};
const GROOVE = {
  // saltitos: se agacha, sube en puntas de pie hasta despegar apenas, abre el pecho arriba y vuelve a caer con las rodillas flojas
  festejar: p => {
    const s = Math.sin(p * 12), late = Math.sin(p * 12 - 0.9), way = Math.sin(p * 6 + 0.4);
    return { x: 0.012 * way, y: 0.006 + 0.046 * s, chest: [-0.06 * late, 0.05 * way, -0.035 * way], head: [0.07 * Math.sin(p * 12 - 1.6), 0, -0.05 * way], hips: [0, 0, 0] };
  },
  six_seven: six, six_seven_numeros: six,
  // bucea: baja y sube despacio mientras pasa el peso de una pierna a la otra
  scuba_dance: p => {
    const way = Math.sin(BEAT / 2 * (p - 0.2)), arm = Math.cos(BEAT * (p - 0.67)), dive = Math.sin(Math.PI * Math.min(1, p / 3));
    return { x: 0.028 * way, y: -0.010 - 0.026 * dive - 0.011 * Math.cos(BEAT * (p - 0.55)), chest: [0.03 * dive, -0.05 * arm, -0.035 * way], head: [0, 0, 0], hips: [0, 0.05 * arm, 0] };
  },
  // al caminar la cadera va con las piernas y los hombros al revés; al darse vuelta la cabeza sale primero, después el pecho y al final los pies
  irse_enojada: p => {
    const a = band(p, 0.6, 1.85, 0.2) + band(p, 4, 5.25, 0.2), s = Math.sin(p * 7) * a, c = Math.cos(p * 7) * a;
    const lead = d => { const e = walkOff(p + d).turn - walkOff(p).turn; return Math.abs(e) < 2 ? e : 0; };
    return { x: -0.016 * c, y: 0, chest: [0.06 * a, 0.13 * s + lead(0.07), 0.025 * c], head: [0.02 * a, lead(0.16), 0], hips: [0.03 * a, -0.12 * s, -0.06 * c] };
  },
};
function createBody(vrm) {
  const V = (...a) => new THREE.Vector3(...a), Q = () => new THREE.Quaternion(), { clamp } = THREE.MathUtils;
  const J = {}; // cada hueso con su posición y su giro en el marco del modelo
  const add = (n, up) => { J[n] = { b: vrm.humanoid.getNormalizedBoneNode(n), up: J[up], p: V(), q: Q() }; };
  [['hips'], ['spine', 'hips'], ['chest', 'spine'], ['upperChest', 'chest'], ['neck', 'upperChest'], ['head', 'neck']].forEach(a => add(...a));
  const sides = [['left', 1], ['right', -1]].map(([s, x]) => {
    [['Shoulder', 'upperChest'], ['UpperArm', `${s}Shoulder`], ['LowerArm', `${s}UpperArm`], ['Hand', `${s}LowerArm`], ['UpperLeg', 'hips'], ['LowerLeg', `${s}UpperLeg`], ['Foot', `${s}LowerLeg`], ['Toes', `${s}Foot`]].forEach(([n, up]) => add(s + n, up));
    const o = { x, toe: `${s}Toes`, free: 1 };
    for (const n of ['Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'UpperLeg', 'LowerLeg', 'Foot']) o[n] = J[s + n];
    return o;
  });
  const all = Object.values(J), { hips, upperChest, neck, head } = J;
  const solve = () => {
    for (const j of all) {
      if (!j.up) { j.q.copy(j.b.quaternion); j.p.copy(j.b.position); continue; }
      j.q.multiplyQuaternions(j.up.q, j.b.quaternion);
      j.p.copy(j.b.position).applyQuaternion(j.up.q).add(j.up.p);
    }
  };
  // resorte que no explota aunque se pierdan cuadros. f: rapidez en Hz; z: freno (1 = sin rebote)
  const spring = (x, v, to, f, z, dt) => {
    const w = 2 * Math.PI * f, d = 1 + 2 * z * w * dt + w * w * dt * dt;
    v.addScaledVector(to, w * w * dt).addScaledVector(x, -w * w * dt).divideScalar(d);
    x.addScaledVector(v, dt);
  };
  const vecOf = (q, out) => { // giro como vector (eje por ángulo)
    const k = q.w < 0 ? -1 : 1, s = Math.hypot(q.x, q.y, q.z);
    return out.set(q.x, q.y, q.z).multiplyScalar(s < 1e-6 ? 2 * k : 2 * Math.atan2(s, k * q.w) / s * k);
  };
  const quatOf = (v, out) => { const a = v.length(); return a < 1e-7 ? out.identity() : out.setFromAxisAngle(tmp.copy(v).divideScalar(a), a); };
  const tmp = V(), at = V(), was = V(), turn = V(), q = Q(), q2 = Q(), tmpQ = Q(), Y = V(0, 1, 0), Z = V(0, 0, 1);
  const place = m => at.copy(m.o).applyQuaternion(m.j.q).add(m.j.p).sub(hips.p);

  // se arma con los brazos en REST: ese es el peso en equilibrio, y donde están los tobillos es donde quedan plantados
  solve();
  const parts = MASSES.map(([n, o, w]) => ({ j: J[n], o: V(...o), w, was: V() })), C0 = V(), C = V(), P = V(), P0 = V(), L = V(), L0 = V();
  for (const m of parts) { m.was.copy(place(m)); C0.addScaledVector(at, m.w); }
  const upper = parts.reduce((a, m) => a + m.w, 0);
  for (const s of sides) {
    s.hang = V(s.x, 0, 0).applyQuaternion(s.UpperArm.q); // hacia dónde apunta el brazo colgando
    s.lengths = [s.LowerArm.b.position.length(), s.Hand.b.position.length()];
    s.ball = [s.LowerArm.p.clone(), s.Hand.p.clone()]; s.ballV = [V(), V()];
    s.ankle = s.Foot.p.clone(); s.toes = J[s.toe].b.position.clone(); s.thigh = s.LowerLeg.b.position.clone(); s.shin = s.Foot.b.position.clone();
  }
  const pull = V(), pullV = V(), pos = V(), vel = V(), sway = V(), swayV = V(), drag = V(), dragV = V(), pelvis = V(), pelvisV = V(), side = V(), sideV = V(), to = V(), zero = V();
  const dHips = V(), dChest = V(), dHead = V(), d = V(), rigid = V(), aim = V(), swing = V(), goal = V(), pole = V(), dir = V();
  const X1 = V(), Y1 = V(), Z1 = V(), m4 = new THREE.Matrix4();
  // giro que lleva el hueso de su dirección en reposo a la nueva, con la rodilla siempre para adelante
  const frame = (dirTo, poleTo, out) => {
    Y1.copy(dirTo).negate().normalize(); Z1.copy(poleTo).addScaledVector(Y1, -poleTo.dot(Y1)).normalize(); X1.crossVectors(Y1, Z1);
    return out.setFromRotationMatrix(m4.makeBasis(X1, Y1, Z1));
  };
  for (const s of sides) { s.thighQ = frame(s.thigh, Z, Q()).invert(); s.shinQ = frame(s.shin, Z, Q()).invert(); }
  let planted = 1, effort = 0;

  // stance: -1 a 1, en qué pierna descansa; plant: 0 si el gesto mueve las piernas por su cuenta; groove: lo de GROOVE, ya con su entrada y salida
  const run = (dt, stance = 0, plant = 1, groove = { x: 0, y: 0, chest: [0, 0, 0], head: [0, 0, 0], hips: [0, 0, 0] }) => {
    solve();
    C.copy(C0).negate(); P.set(0, 0, 0); L.set(0, 0, 0);
    for (const m of parts) {
      place(m); C.addScaledVector(at, m.w);
      if (dt > 0) { was.copy(at).sub(m.was).divideScalar(dt); m.speed = was.length(); P.addScaledVector(was, m.w); L.addScaledVector(tmp.crossVectors(at, was), m.w); }
      m.was.copy(at);
    }
    const [l, rt] = sides.map(s => s.Hand);
    if (dt > 0) {
      // los brazos tiran del tronco: el hombro va con la mano que sube o que se adelanta
      spring(pull, pullV, to.set(0, (rt.p.z - l.p.z) * BODY_K.arms[0], (rt.p.y - l.p.y) * BODY_K.arms[1] * (1 - smooth(Math.abs(upperChest.q.z) / 0.11))), 1.5, 0.7, dt); // si el gesto ya lo ladeó, menos
      const fast = parts.reduce((a, m) => m.j === l || m.j === rt ? a + m.speed : a, 0);
      effort += (Math.min(1, fast / 2.5) - effort) * Math.min(1, dt * 5);
      planted += (plant - planted) * Math.min(1, dt * 9);
      vel.addScaledVector(to.copy(P0).sub(P).clampLength(0, 0.06), BODY_K.push / (1 - upper));
      to.copy(L0).sub(L).clampLength(0, 0.02); swayV.add(to.set(to.x * BODY_K.spin[0], to.y * BODY_K.spin[1], to.z * BODY_K.spin[2]));
      P0.copy(P); L0.copy(L);
      spring(side, sideV, to.set(stance, 0, 0), 0.5, 1, dt);
      const k = -BODY_K.balance / (1 - 0.42 / 2); // las piernas (42 % del peso) acompañan a la mitad
      to.set(clamp(C.x * k, -0.045, 0.045) + side.x * BODY_K.stance + pull.z * 0.2, 0, clamp(C.z * k, -0.03, 0.03));
      to.y = -BODY_K.soft[0] - BODY_K.soft[1] * effort - Math.abs(pos.x * BODY_K.roll) * sides[0].ankle.x;
      spring(pos, vel, to, 1.35, 0.6, dt);
      spring(sway, swayV, zero, 1.7, 0.45, dt);
    }
    sway.clampLength(0, 0.07);

    // una mano en la cara: la cabeza y el pecho van juntos
    tmp.set(0, 0.06, 0.03).applyQuaternion(head.q).add(head.p); goal.copy(tmp);
    const touch = 1 - smooth((Math.min(...sides.map(s => s.Hand.p.distanceTo(goal))) - 0.25) / 0.06);
    vecOf(q.copy(upperChest.q).invert().multiply(head.q), to);
    to.set(to.x * BODY_K.drag[0], to.y * BODY_K.drag[1], to.z * BODY_K.drag[2]).multiplyScalar(1 - touch);
    if (dt > 0) spring(drag, dragV, to, 1, 0.9, dt);
    vecOf(upperChest.q, to);
    if (dt > 0) spring(pelvis, pelvisV, tmp.set(to.x * BODY_K.hips[0], to.y * BODY_K.hips[1], 0), 1.2, 0.8, dt);

    dHips.set(pelvis.x, pelvis.y, (pos.x + groove.x) * BODY_K.roll).multiplyScalar(planted);
    dHead.copy(sway).add(pull); dHead.z -= side.x * BODY_K.tilt;
    dChest.copy(dHead).add(drag);
    dHead.multiplyScalar(BODY_K.steady);
    dHips.add(tmp.set(...groove.hips)); dChest.add(tmp.set(...groove.chest)); dHead.add(tmp.set(...groove.head));
    dHead.lerp(dChest, touch);
    for (const [j, a, b, k] of [[hips, dHips, dHips, 0], [J.spine, dHips, dChest, 0.33], [J.chest, dHips, dChest, 0.67], [upperChest, dChest, dChest, 0], [neck, dChest, dHead, 0.5], [head, dHead, dHead, 0]])
      j.to = quatOf(d.lerpVectors(a, b, k), j.to || Q()).multiply(j.q);
    for (const j of [head, neck, upperChest, J.chest, J.spine]) j.b.quaternion.copy(q.copy(j.up.to).invert()).multiply(j.to);
    hips.b.quaternion.copy(hips.to);
    hips.b.position.addScaledVector(pos, planted).add(tmp.set(groove.x, groove.y, 0));
    solve();

    // el brazo libre cuelga derecho aunque el torso se incline, y llega tarde: primero el codo, después la mano
    vecOf(upperChest.q, turn);
    q2.setFromAxisAngle(Y, turn.y);
    for (const s of sides) {
      rigid.set(s.x, 0, 0).applyQuaternion(s.UpperArm.b.quaternion).applyQuaternion(s.Shoulder.b.quaternion);
      const hangs = smooth((rigid.dot(s.hang) - 0.93) / 0.05);
      const free = s.free += (hangs - s.free) * Math.min(1, dt * (hangs > s.free ? 4 : 16)); // al bajar el brazo se suelta de a poco
      aim.copy(rigid).applyQuaternion(q2);
      for (const [i, j, next] of [[0, s.UpperArm, s.LowerArm], [1, s.LowerArm, s.Hand]]) {
        rigid.set(s.x, 0, 0).applyQuaternion(j.q);
        if (i) aim.copy(rigid); else aim.lerp(rigid, 1 - free).normalize();
        if (dt > 0) spring(s.ball[i], s.ballV[i], goal.copy(j.p).addScaledVector(aim, s.lengths[i]), i ? 1.7 : 1.2, 0.34, dt);
        swing.copy(s.ball[i]).sub(j.p).normalize().sub(aim).clampLength(0, 0.2).add(aim);
        swing.x = s.x * Math.max(s.x * swing.x, s.x * aim.x - 0.06); // que no se meta en el cuerpo
        if (i) swing.z = Math.max(swing.z, aim.z - 0.02); // el codo no dobla para atrás
        q.setFromUnitVectors(rigid, swing.normalize());
        j.q.premultiply(tmpQ.identity().slerp(q, free));
        j.b.quaternion.copy(q.copy(j.up.q).invert()).multiply(j.q);
        next.q.multiplyQuaternions(j.q, next.b.quaternion);
        next.p.copy(next.b.position).applyQuaternion(j.q).add(j.p);
      }
    }

    // piernas: de la cadera nueva al tobillo de siempre
    if (planted > 0.001) for (const s of sides) {
      const a = s.thigh.length(), b = s.shin.length(), far = (a + b) * 0.9995, foot = Math.hypot(s.toes.y, s.toes.z), flat = Math.asin(-s.toes.y / foot);
      dir.copy(s.ankle).sub(s.UpperLeg.p);
      // lo que falta para llegar al piso con la pierna estirada: gira el pie sobre los dedos y, si no alcanza, despega
      const miss = -dir.y - Math.sqrt(far * far - dir.x * dir.x - dir.z * dir.z), lift = 0.0015 * Math.log1p(Math.exp(Math.min(miss / 0.0015, 60)));
      const heel = Math.asin(Math.min((lift - s.toes.y) / foot, Math.sin(flat + 0.55))) - flat;
      dir.y += lift; dir.z += s.toes.z - foot * Math.cos(flat + heel);
      const l = Math.min(dir.length(), far); dir.normalize();
      pole.copy(Z).applyQuaternion(q.setFromAxisAngle(Y, dHips.y * 0.5)).addScaledVector(dir, -pole.dot(dir)).normalize();
      const c = clamp((a * a + l * l - b * b) / (2 * a * l), -1, 1);
      goal.copy(dir).multiplyScalar(c).addScaledVector(pole, Math.sqrt(1 - c * c)); // hacia dónde va el muslo
      const thigh = frame(goal, pole, Q()).multiply(s.thighQ);
      goal.multiplyScalar(-a).addScaledVector(dir, l);
      const shin = frame(goal, pole, Q()).multiply(s.shinQ);
      s.UpperLeg.b.quaternion.slerp(q.copy(hips.q).invert().multiply(thigh), planted);
      s.LowerLeg.b.quaternion.slerp(q.copy(thigh).invert().multiply(shin), planted);
      s.Foot.b.quaternion.slerp(q.copy(shin).invert().multiply(q2.setFromAxisAngle(tmp.set(1, 0, 0), heel)), planted);
      J[s.toe].b.quaternion.slerp(q2.invert(), planted);
    }
  };
  run.ready = () => { vel.y -= 0.05; }; // antes de moverse el cuerpo se afirma: baja apenas las rodillas
  return run;
}

// Guardia cinemático de Cero: evita que manos, muñecas, codos y dedos entren en el buzo, los auriculares, la cara,
// el cargo o el antebrazo opuesto (en todos los .vrma, talk-hands.js y createBody). Solo usa huesos normalizados.
const GUARD_FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Little'];
function createCollisionGuard(vrm) {
  const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), Q = () => new THREE.Quaternion();
  const { clamp } = THREE.MathUtils;
  const bone = n => vrm.humanoid.getNormalizedBoneNode(n);
  const J = {};
  const add = (n, up) => {
    const b = bone(n);
    if (!b) return null;
    J[n] = { b, up: up ? J[up] : null, p: V(), q: Q() };
    return J[n];
  };
  [['hips'], ['spine', 'hips'], ['chest', 'spine'], ['upperChest', 'chest'], ['neck', 'upperChest'], ['head', 'neck']].forEach(a => add(...a));
  const sides = [['left', 1], ['right', -1]].map(([s, x]) => {
    [['Shoulder', 'upperChest'], ['UpperArm', `${s}Shoulder`], ['LowerArm', `${s}UpperArm`], ['Hand', `${s}LowerArm`], ['UpperLeg', 'hips'], ['LowerLeg', `${s}UpperLeg`]].forEach(([n, up]) => add(s + n, up));
    const fingers = [];
    for (const f of GUARD_FINGERS) {
      const segs = f === 'Thumb' ? ['Metacarpal', 'Proximal', 'Distal'] : ['Proximal', 'Intermediate', 'Distal'];
      const chain = [];
      let prev = `${s}Hand`;
      for (const seg of segs) {
        const nm = `${s}${f}${seg}`;
        const jn = add(nm, prev);
        if (jn) { chain.push(jn); prev = nm; }
      }
      if (chain.length) fingers.push({ name: f, chain });
    }
    const ua = J[`${s}UpperArm`], la = J[`${s}LowerArm`], ha = J[`${s}Hand`];
    return {
      s, x, Shoulder: J[`${s}Shoulder`], UpperArm: ua, LowerArm: la, Hand: ha,
      UpperLeg: J[`${s}UpperLeg`], LowerLeg: J[`${s}LowerLeg`], fingers,
      lengths: ua && la && ha ? [la.b.position.length(), ha.b.position.length()] : [0, 0],
      smoothPush: V(), smoothElbow: V(),
    };
  });
  const all = Object.values(J);
  const solve = () => {
    for (const j of all) {
      if (!j.up) { j.q.copy(j.b.quaternion); j.p.copy(j.b.position); continue; }
      j.q.multiplyQuaternions(j.up.q, j.b.quaternion);
      j.p.copy(j.b.position).applyQuaternion(j.up.q).add(j.up.p);
    }
  };
  const ELLIPSOIDS = [
    { bone: 'hips', c: V(0, -0.048, -0.014), r: V(0.162, 0.085, 0.155), torso: true },
    { bone: 'spine', c: V(0, 0.015, -0.025), r: V(0.153, 0.090, 0.152), torso: true },
    { bone: 'chest', c: V(0, 0.022, -0.028), r: V(0.138, 0.090, 0.130), torso: true },
    { bone: 'upperChest', c: V(0, 0.029, -0.003), r: V(0.150, 0.085, 0.114), torso: true },
    { bone: 'upperChest', c: V(0.0445, 0.112, 0.0535), r: V(0.049, 0.049, 0.049), hp: true },
    { bone: 'upperChest', c: V(-0.0425, 0.113, 0.0525), r: V(0.049, 0.049, 0.049), hp: true },
    { bone: 'head', c: V(0, 0.082, 0.002), r: V(0.086, 0.110, 0.094), face: true },
  ];
  const THIGHS = [
    { bone: 'leftUpperLeg', a: V(0.018, -0.04, -0.015), b: V(0.022, -0.34, -0.024), r: 0.082 },
    { bone: 'rightUpperLeg', a: V(-0.018, -0.04, -0.015), b: V(-0.022, -0.34, -0.024), r: 0.082 },
  ];
  const CONTACT_FACE = new Set(['shh', 'pensativa', 'tomar_te', 'mostrar_taza']);
  const loc = V(), invQ = Q(), outV = V(), bestPush = V(), rawPush = V(), rawElbow = V();
  const capA = V(), capB = V(), seg = V(), rel = V(), handDir = V(), probe = V();
  const curU = V(), curL = V(), to = V(), u = V(), perp = V(), newU = V(), newElbow = V(), newL = V();
  const savedHandQ = Q(), origHandLocal = Q(), qTmp = Q(), qTmp2 = Q(), newUpperQ = Q(), midLowerQ = Q(), newLowerQ = Q();
  const midLowerDir = V(), tip = V(), fDir = V(), fAxis = V(), fTarget = V();
  const segLen0 = V();

  const pushEllipsoid = (pt, pr, e, sideX, gestureName, target) => {
    const jb = J[e.bone];
    if (!jb) return 0;
    invQ.copy(jb.q).invert();
    loc.copy(pt).sub(jb.p).applyQuaternion(invQ).sub(e.c);
    let rx = e.r.x, ry = e.r.y, rz = e.r.z;
    if (e.hp) {
      if (gestureName === 'acomodar_auriculares') rx = ry = rz = 0.036;
      else if (gestureName === 'shh' || gestureName === 'tomar_te' || gestureName === 'mostrar_taza') rx = ry = rz = 0.044;
    }
    if (e.face && CONTACT_FACE.has(gestureName)) rz = 0.080;
    const erx = rx + pr, ery = ry + pr, erz = rz + pr;
    const qx = loc.x / erx, qy = loc.y / ery, qz = loc.z / erz;
    const m = Math.hypot(qx, qy, qz);
    if (m >= 1) return 0;
    if (m < 1e-5) {
      target.set(0, 0, erz).applyQuaternion(jb.q);
      return erz;
    }
    target.set((qx / m - qx) * erx, (qy / m - qy) * ery, (qz / m - qz) * erz);
    const mag = target.length();
    if (e.torso && qz > -0.15 && m < 0.85 && mag > 1e-5) {
      // Frente del torso: sesga suavemente hacia adelante/afuera para nunca empujar la mano a través de la espalda
      const k = 0.45;
      target.divideScalar(mag);
      target.set(target.x + sideX * 0.25 * k, target.y * (1 - 0.3 * k), target.z + 0.92 * k).normalize().multiplyScalar(mag);
    }
    target.applyQuaternion(jb.q);
    return mag;
  };

  const pushCapsulePts = (pt, pr, a, b, rad, target) => {
    seg.subVectors(b, a);
    const l2 = seg.lengthSq();
    const tt = l2 > 1e-10 ? clamp(rel.subVectors(pt, a).dot(seg) / l2, 0, 1) : 0;
    rel.copy(a).addScaledVector(seg, tt);
    target.subVectors(pt, rel);
    const dist = target.length();
    const pen = rad + pr - dist;
    if (pen <= 0) return 0;
    if (dist < 1e-5) target.set(0, 0, pen);
    else target.multiplyScalar(pen / dist);
    return pen;
  };

  const evalPoint = (pt, pr, sideX, oppSide, includeUpper, gestureName, out) => {
    let bestPen = 0;
    bestPush.set(0, 0, 0);
    for (const e of ELLIPSOIDS) {
      if (!includeUpper && (e.hp || e.face)) continue;
      const pen = pushEllipsoid(pt, pr, e, sideX, gestureName, outV);
      if (pen > bestPen) { bestPen = pen; bestPush.copy(outV); }
    }
    for (const th of THIGHS) {
      const jt = J[th.bone];
      if (!jt) continue;
      capA.copy(th.a).applyQuaternion(jt.q).add(jt.p);
      capB.copy(th.b).applyQuaternion(jt.q).add(jt.p);
      const pen = pushCapsulePts(pt, pr, capA, capB, th.r, outV);
      if (pen > bestPen) { bestPen = pen; bestPush.copy(outV); }
    }
    if (includeUpper && oppSide?.LowerArm && oppSide?.Hand) {
      const pen = pushCapsulePts(pt, pr, oppSide.LowerArm.p, oppSide.Hand.p, 0.060, outV);
      if (pen > bestPen) { bestPen = pen; bestPush.copy(outV); }
    }
    out.copy(bestPush);
    return bestPen;
  };

  const guard = (dt = 0, gestureName = '') => {
    const kUp = dt > 0 ? 1 - Math.exp(-dt * 45) : 1;
    const kDown = dt > 0 ? 1 - Math.exp(-dt * 12) : 1;
    for (let pass = 0; pass < 2; pass++) {
      solve();
      for (let si = 0; si < sides.length; si++) {
        const s = sides[si], opp = sides[1 - si];
        if (!s.Shoulder || !s.UpperArm || !s.LowerArm || !s.Hand) continue;

        // 1. Codo (radio interno 24 mm para no disparar "alas de pollo" en reposo)
        const elPen = evalPoint(s.LowerArm.p, 0.024, s.x, null, false, gestureName, rawElbow);
        if (elPen <= 0) rawElbow.set(0, 0, 0);
        // 2. Muñeca, palma y nudillos
        handDir.set(s.x, 0, 0).applyQuaternion(s.Hand.q).normalize();
        rawPush.set(0, 0, 0);
        let maxPen = 0;
        for (const off of [0, 0.045, 0.075]) {
          probe.copy(s.Hand.p).addScaledVector(handDir, off);
          const pen = evalPoint(probe, 0.018, s.x, opp, true, gestureName, fTarget);
          if (pen > maxPen) { maxPen = pen; rawPush.copy(fTarget); }
        }
        if (rawPush.lengthSq() > 0.085 * 0.085) rawPush.setLength(0.085);
        if (pass === 0) {
          const kp = rawPush.lengthSq() > s.smoothPush.lengthSq() ? kUp : kDown;
          const ke = rawElbow.lengthSq() > s.smoothElbow.lengthSq() ? kUp : kDown;
          s.smoothPush.lerp(rawPush, kp);
          s.smoothElbow.lerp(rawElbow, ke);
        }
        const pushUse = pass === 0 ? s.smoothPush : rawPush;
        const elbowUse = pass === 0 ? s.smoothElbow : rawElbow;

        if (pushUse.lengthSq() > 1e-8 || elbowUse.lengthSq() > 1e-8) {
          const [a, b] = s.lengths;
          if (a > 1e-4 && b > 1e-4) {
            savedHandQ.copy(s.Hand.q);
            origHandLocal.copy(s.Hand.b.quaternion);
            curU.subVectors(s.LowerArm.p, s.UpperArm.p).normalize();
            to.copy(s.Hand.p).add(pushUse).sub(s.UpperArm.p);
            const far = clamp(to.length(), Math.abs(a - b) + 0.01, (a + b) * 0.995);
            u.copy(to).normalize();
            perp.copy(s.LowerArm.p).sub(s.UpperArm.p).add(elbowUse);
            perp.addScaledVector(u, -perp.dot(u));
            if (perp.lengthSq() < 1e-8) {
              perp.set(s.x * 0.5, -0.5, -0.7).addScaledVector(u, -perp.dot(u));
              if (perp.lengthSq() < 1e-8) perp.set(0, -1, 0);
            }
            perp.normalize();
            const c = clamp((a * a + far * far - b * b) / (2 * a * far), -1, 1);
            const h = Math.sqrt(Math.max(0, 1 - c * c));
            newU.copy(u).multiplyScalar(c).addScaledVector(perp, h).normalize();
            newElbow.copy(s.UpperArm.p).addScaledVector(newU, a);
            newL.copy(s.UpperArm.p).addScaledVector(u, far).sub(newElbow).normalize();

            qTmp.setFromUnitVectors(curU, newU);
            newUpperQ.multiplyQuaternions(qTmp, s.UpperArm.q);
            s.UpperArm.b.quaternion.copy(qTmp2.copy(s.Shoulder.q).invert()).multiply(newUpperQ);

            midLowerQ.multiplyQuaternions(newUpperQ, s.LowerArm.b.quaternion);
            midLowerDir.copy(s.Hand.b.position).applyQuaternion(midLowerQ).normalize();
            qTmp.setFromUnitVectors(midLowerDir, newL);
            newLowerQ.multiplyQuaternions(qTmp, midLowerQ);
            s.LowerArm.b.quaternion.copy(qTmp2.copy(newUpperQ).invert()).multiply(newLowerQ);

            // Mantiene orientación de mano estable sin quebrar la muñeca
            qTmp.copy(newLowerQ).invert().multiply(savedHandQ);
            const angW = origHandLocal.angleTo(qTmp);
            if (angW > 0.35) qTmp.copy(origHandLocal).slerp(qTmp, 0.35 / angW);
            s.Hand.b.quaternion.copy(origHandLocal).slerp(qTmp, 0.65);
          }
        }
      }
    }

    // 3. Puntas de dedos: si alguna sigue entrando después del IK, abre sus falanges suavemente
    solve();
    for (let si = 0; si < sides.length; si++) {
      const s = sides[si], opp = sides[1 - si];
      for (const fg of s.fingers) {
        const last = fg.chain[fg.chain.length - 1];
        if (!last.up) continue;
        fDir.subVectors(last.p, last.up.p);
        const fl = fDir.length();
        if (fl > 1e-5) fDir.divideScalar(fl); else fDir.set(s.x, 0, 0).applyQuaternion(last.q).normalize();
        tip.copy(last.p).addScaledVector(fDir, 0.024);
        const pen = evalPoint(tip, 0.008, s.x, opp, true, gestureName, fTarget);
        if (pen <= 0.0005) continue;
        const rotAng = clamp(pen * 18, 0.04, 0.65);
        for (const jn of fg.chain) {
          if (!jn.up) continue;
          segLen0.copy(tip).sub(jn.p);
          if (segLen0.lengthSq() < 1e-6) continue;
          fAxis.crossVectors(segLen0, fTarget);
          if (fAxis.lengthSq() < 1e-10) continue;
          fAxis.normalize();
          const step = rotAng / fg.chain.length;
          qTmp.setFromAxisAngle(fAxis, step).multiply(jn.q);
          jn.b.quaternion.copy(qTmp2.copy(jn.up.q).invert()).multiply(qTmp);
        }
      }
    }
  };
  return guard;
}

// Capa 3 (Cero): colisión y compresión tela-contra-tela en GPU (MToonMaterial + su contorno MToon).
// Desplaza `transformed` tras <skinning_vertex> usando 14 cápsulas en espacio local de vrm.scene.
const CLOTH_GLSL_DECL = `
attribute vec4 aClothW;
uniform vec4 uColA[14];
uniform vec4 uColB[14];
uniform float uClothKind;
vec4 ceroPushCap(vec3 p, vec4 A, vec4 B) {
  if (A.w <= 0.0) return vec4(0.0);
  vec3 ab = B.xyz - A.xyz;
  float l2 = dot(ab, ab);
  float t = l2 > 1e-8 ? clamp(dot(p - A.xyz, ab) / l2, 0.0, 1.0) : 0.0;
  vec3 c = A.xyz + ab * t;
  vec3 d = p - c;
  float dist = length(d);
  float pen = A.w - dist;
  if (pen <= 0.0) return vec4(0.0);
  vec3 dir = dist > 1e-5 ? d / dist : vec3(0.0, 0.0, 1.0);
  float ramp = smoothstep(0.0, 0.012, pen);
  return vec4(dir, pen * ramp);
}
vec3 ceroPushOut(vec3 p, vec4 A, vec4 B, float maxP) {
  vec4 h = ceroPushCap(p, A, B);
  return h.xyz * min(h.w, maxP);
}
vec3 ceroIndentTorso(vec3 p, vec4 A, vec4 B, vec4 C0A, vec4 C0B, vec4 C1A, vec4 C1B, float maxInd) {
  vec4 h = ceroPushCap(p, A, B);
  if (h.w <= 0.0) return vec3(0.0);
  vec3 ab0 = C0B.xyz - C0A.xyz;
  float t0 = clamp(dot(p - C0A.xyz, ab0) / max(dot(ab0, ab0), 1e-8), 0.0, 1.0);
  vec3 c0 = C0A.xyz + ab0 * t0;
  vec3 ab1 = C1B.xyz - C1A.xyz;
  float t1 = clamp(dot(p - C1A.xyz, ab1) / max(dot(ab1, ab1), 1e-8), 0.0, 1.0);
  vec3 c1 = C1A.xyz + ab1 * t1;
  float d0 = length(p - c0) - C0A.w;
  float d1 = length(p - c1) - C1A.w;
  vec3 corePt = d0 < d1 ? c0 : c1;
  float coreR = d0 < d1 ? C0A.w : C1A.w;
  vec3 rad = p - corePt;
  float dCore = length(rad);
  if (dCore < 1e-4) return vec3(0.0);
  float room = max(0.0, dCore - (coreR + 0.008));
  float amt = min(min(h.w, maxInd), room);
  return -(rad / dCore) * amt;
}
`;
const CLOTH_GLSL_BODY = `
  vec3 ceroDelta = vec3(0.0);
  if (uClothKind > 0.5 && uClothKind < 1.5) {
    // Buzo: torso compresible ante brazos/manos/taza; mangas fuera del núcleo interno y brazo opuesto
    if (aClothW.x > 0.001) {
      vec3 ind = vec3(0.0);
      ind += ceroIndentTorso(transformed, uColA[2], uColB[2], uColA[0], uColB[0], uColA[1], uColB[1], 0.018);
      ind += ceroIndentTorso(transformed, uColA[3], uColB[3], uColA[0], uColB[0], uColA[1], uColB[1], 0.018);
      ind += ceroIndentTorso(transformed, uColA[13], uColB[13], uColA[0], uColB[0], uColA[1], uColB[1], 0.016);
      ceroDelta += ind * aClothW.x;
    }
    if (aClothW.z > 0.001) {
      vec3 ml = vec3(0.0);
      ml += ceroPushOut(transformed, uColA[0], uColB[0], 0.035);
      ml += ceroPushOut(transformed, uColA[1], uColB[1], 0.035);
      ml += ceroPushOut(transformed, uColA[3], uColB[3], 0.035);
      ceroDelta += ml * aClothW.z;
    }
    if (aClothW.w > 0.001) {
      vec3 mr = vec3(0.0);
      mr += ceroPushOut(transformed, uColA[0], uColB[0], 0.035);
      mr += ceroPushOut(transformed, uColA[1], uColB[1], 0.035);
      mr += ceroPushOut(transformed, uColA[2], uColB[2], 0.035);
      ceroDelta += mr * aClothW.w;
    }
  } else if (uClothKind > 1.5 && uClothKind < 2.5) {
    // Cargo: piernas separadas entre sí y tobillos fuera de zapatillas
    vec3 dc = vec3(0.0);
    if (aClothW.x > 0.001) {
      dc += (ceroPushOut(transformed, uColA[5], uColB[5], 0.030) + ceroPushOut(transformed, uColA[7], uColB[7], 0.030)) * aClothW.x;
    }
    if (aClothW.y > 0.001) {
      dc += (ceroPushOut(transformed, uColA[4], uColB[4], 0.030) + ceroPushOut(transformed, uColA[6], uColB[6], 0.030)) * aClothW.y;
    }
    if (aClothW.z > 0.001) dc += ceroPushOut(transformed, uColA[8], uColB[8], 0.030) * aClothW.z;
    if (aClothW.w > 0.001) dc += ceroPushOut(transformed, uColA[9], uColB[9], 0.030) * aClothW.w;
    ceroDelta += dc;
  } else if (uClothKind > 2.5) {
    // Pelo (incluidas capas rígidas sin SpringBone): fuera de capucha, auriculares, antebrazos y taza
    if (aClothW.x > 0.001) {
      vec3 hp = vec3(0.0);
      hp += ceroPushOut(transformed, uColA[10], uColB[10], 0.045);
      hp += ceroPushOut(transformed, uColA[11], uColB[11], 0.035);
      hp += ceroPushOut(transformed, uColA[12], uColB[12], 0.035);
      hp += ceroPushOut(transformed, uColA[2], uColB[2], 0.040);
      hp += ceroPushOut(transformed, uColA[3], uColB[3], 0.040);
      hp += ceroPushOut(transformed, uColA[13], uColB[13], 0.045);
      ceroDelta += hp * aClothW.x;
    }
  }
  transformed += ceroDelta;
`;
function createClothShaderCollision(vrm) {
  const NCOL = 14;
  const uColA = Array.from({ length: NCOL }, () => new THREE.Vector4(0, 0, 0, 0));
  const uColB = Array.from({ length: NCOL }, () => new THREE.Vector4(0, 0, 0, 0));
  const smoothstep = (e0, e1, x) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  let patched = 0;
  vrm.scene.traverse(o => {
    if (!o.isSkinnedMesh || !o.geometry || !o.skeleton) return;
    const nm = o.name || '';
    const kind = /^Buzo/.test(nm) ? 1 : /^Cargo/.test(nm) ? 2 : /^Pelo/.test(nm) ? 3 : 0;
    if (!kind) return;
    if (!o.geometry.attributes.aClothW) {
      const pos = o.geometry.attributes.position;
      const si = o.geometry.attributes.skinIndex;
      const sw = o.geometry.attributes.skinWeight;
      const bones = o.skeleton.bones;
      const data = new Float32Array(pos.count * 4);
      for (let i = 0; i < pos.count; i++) {
        const y = pos.getY(i);
        let wArmL = 0, wArmR = 0, wCap = 0, wCord = 0, wLegL = 0, wLegR = 0;
        if (si && sw) {
          for (let c = 0; c < 4; c++) {
            const w = sw.getComponent(i, c);
            if (w <= 0) continue;
            const bn = bones[si.getComponent(i, c)]?.name || '';
            if (/_L_(UpperArm|LowerArm|Hand)|Manga_L/.test(bn)) wArmL += w;
            else if (/_R_(UpperArm|LowerArm|Hand)|Manga_R/.test(bn)) wArmR += w;
            if (bn.includes('Capucha')) wCap += w;
            if (bn.includes('Cordon')) wCord += w;
            if (/_L_(UpperLeg|LowerLeg|Foot|Toe)|Pata_L|Bolsillo_L|Muslo_L/.test(bn)) wLegL += w;
            else if (/_R_(UpperLeg|LowerLeg|Foot|Toe)|Pata_R|Bolsillo_R|Muslo_R/.test(bn)) wLegR += w;
          }
        }
        if (kind === 1) {
          const wArm = wArmL + wArmR;
          const x = pos.getX(i);
          data[i * 4 + 0] = smoothstep(0.85, 0.93, y) * (1 - smoothstep(0.25, 0.60, wArm)) * (1 - smoothstep(0.05, 0.25, wCap + wCord));
          data[i * 4 + 1] = 0;
          data[i * 4 + 2] = smoothstep(0.55, 0.88, wArmL) * smoothstep(0.20, 0.30, x);
          data[i * 4 + 3] = smoothstep(0.55, 0.88, wArmR) * smoothstep(0.20, 0.30, -x);
        } else if (kind === 2) {
          data[i * 4 + 0] = wLegL;
          data[i * 4 + 1] = wLegR;
          data[i * 4 + 2] = wLegL * smoothstep(0.24, 0.13, y);
          data[i * 4 + 3] = wLegR * smoothstep(0.24, 0.13, y);
        } else {
          data[i * 4 + 0] = smoothstep(1.46, 1.35, y);
        }
      }
      o.geometry.setAttribute('aClothW', new THREE.BufferAttribute(data, 4));
    }
    for (const m of [].concat(o.material || [])) {
      if (!m || !m.vertexShader || m.userData.__ceroClothPatched) continue;
      if (!m.vertexShader.includes('#include <skinning_vertex>')) continue;
      m.uniforms.uColA = { value: uColA };
      m.uniforms.uColB = { value: uColB };
      m.uniforms.uClothKind = { value: kind };
      m.vertexShader = m.vertexShader
        .replace('void main() {', `${CLOTH_GLSL_DECL}\nvoid main() {`)
        .replace('#include <skinning_vertex>', `#include <skinning_vertex>\n${CLOTH_GLSL_BODY}`);
      m.customProgramCacheKey = () => `mtoon_cero_cloth_col_${kind}${m.isOutline ? '_out' : ''}`;
      m.userData.__ceroClothPatched = true;
      m.needsUpdate = true;
      patched++;
    }
  });
  if (!patched) return null;

  const norm = n => vrm.humanoid.getNormalizedBoneNode(n);
  const invScene = new THREE.Matrix4(), tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3(), tmpD = new THREE.Vector3();
  const toLocal = (b, ox, oy, oz, out) => {
    out.set(ox, oy, oz).applyMatrix4(b.matrixWorld).applyMatrix4(invScene);
    return out;
  };
  const setCap = (idx, a, b, r) => { uColA[idx].set(a.x, a.y, a.z, r); uColB[idx].set(b.x, b.y, b.z, 0); };
  const setWorldBone = (idx, b1, b2, r) => {
    if (!b1 || !b2) { uColA[idx].w = 0; return; }
    tmpA.setFromMatrixPosition(b1.matrixWorld).applyMatrix4(invScene);
    tmpB.setFromMatrixPosition(b2.matrixWorld).applyMatrix4(invScene);
    setCap(idx, tmpA, tmpB, r);
  };
  const hips = norm('hips'), spine = norm('spine'), chest = norm('chest'), uc = norm('upperChest');
  const lLa = norm('leftLowerArm'), lHa = norm('leftHand'), rLa = norm('rightLowerArm'), rHa = norm('rightHand');
  const lUl = norm('leftUpperLeg'), lLl = norm('leftLowerLeg'), lFt = norm('leftFoot');
  const rUl = norm('rightUpperLeg'), rLl = norm('rightLowerLeg'), rFt = norm('rightFoot');

  return cup => {
    vrm.scene.updateMatrixWorld(true);
    invScene.copy(vrm.scene.matrixWorld).invert();
    setWorldBone(0, chest, uc, 0.092);
    setWorldBone(1, hips, spine, 0.096);
    if (lLa && lHa) {
      tmpA.setFromMatrixPosition(lLa.matrixWorld).applyMatrix4(invScene);
      tmpB.setFromMatrixPosition(lHa.matrixWorld).applyMatrix4(invScene);
      tmpD.subVectors(tmpB, tmpA).normalize();
      tmpB.addScaledVector(tmpD, 0.065);
      setCap(2, tmpA, tmpB, 0.048);
    }
    if (rLa && rHa) {
      tmpA.setFromMatrixPosition(rLa.matrixWorld).applyMatrix4(invScene);
      tmpB.setFromMatrixPosition(rHa.matrixWorld).applyMatrix4(invScene);
      tmpD.subVectors(tmpB, tmpA).normalize();
      tmpB.addScaledVector(tmpD, 0.065);
      setCap(3, tmpA, tmpB, 0.048);
    }
    if (lUl && lLl) {
      setCap(4, toLocal(lUl, 0.018, -0.02, -0.018, tmpA), toLocal(lLl, 0.018, 0.02, -0.022, tmpB), 0.086);
    }
    if (rUl && rLl) {
      setCap(5, toLocal(rUl, -0.018, -0.02, -0.018, tmpA), toLocal(rLl, -0.018, 0.02, -0.022, tmpB), 0.086);
    }
    setWorldBone(6, lLl, lFt, 0.066);
    setWorldBone(7, rLl, rFt, 0.066);
    if (lFt) setCap(8, toLocal(lFt, 0.008, -0.046, -0.023, tmpA), toLocal(lFt, 0.012, -0.046, 0.127, tmpB), 0.052);
    if (rFt) setCap(9, toLocal(rFt, -0.008, -0.046, -0.023, tmpA), toLocal(rFt, -0.012, -0.046, 0.127, tmpB), 0.052);
    if (uc) {
      setCap(10, toLocal(uc, -0.08, -0.015, -0.135, tmpA), toLocal(uc, 0.08, -0.015, -0.135, tmpB), 0.072);
      toLocal(uc, 0.0445, 0.112, 0.0535, tmpA); setCap(11, tmpA, tmpA, 0.044);
      toLocal(uc, -0.0425, 0.113, 0.0525, tmpA); setCap(12, tmpA, tmpA, 0.044);
    }
    if (cup?.visible && cup.userData.ready) {
      cup.updateMatrixWorld(true);
      tmpA.set(0, 0.045, 0).applyMatrix4(cup.matrixWorld).applyMatrix4(invScene);
      setCap(13, tmpA, tmpA, 0.052);
    } else {
      uColA[13].w = 0;
    }
  };
}

const CODE_GESTURES = { ...GESTURES }; // como están escritos acá, sin los .vrma

// modelId: versión de avatar-models.json. Devuelve gesture(nombre) para animarla y stop() para sacarla cuando entra otra
export async function start(container, url, face, getState, modelId) {
  const look = FACES[modelId] || FACES.clasica;
  // Centro de cada iris en el marco del hueso crudo de la cabeza (J_Bip_C_Head), medido con un raycast a la malla
  // EyeIris. No sirven los huesos de los ojos: quedan 2,5 cm hacia adentro y 6 cm atrás, y el rayo salía de entre los ojos
  const irisLocal = [1, -1].map(side => new THREE.Vector3(side * look.iris[0], look.iris[1], look.iris[2]));
  // Los .vrma quedan atados a los huesos del modelo que los cargó: al entrar otro, sus gestos arrancan de nuevo en código
  for (const name in CLIPS) if (CODE_GESTURES[name]) GESTURES[name] = CODE_GESTURES[name]; else delete GESTURES[name];
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, stencil: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const light = new THREE.DirectionalLight(0xffffff, Math.PI);
  light.position.set(1, 1, 1);
  scene.add(light);
  const camera = new THREE.PerspectiveCamera(20, 1, 0.1, 20);

  const loader = new GLTFLoader();
  loader.register(parser => new VRMLoaderPlugin(parser));
  const gltf = await loader.loadAsync(url);
  const vrm = gltf.userData.vrm;
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  VRMUtils.rotateVRM0(vrm); // VRM 0.x mira para el otro lado; en 1.0 no hace nada
  vrm.scene.traverse(o => { o.frustumCulled = false; });
  // Los trazos dibujados en las texturas se ven de costado casi siempre: sin anisotropía quedaban borrosos
  vrm.scene.traverse(o => { for (const m of [].concat(o.material || [])) for (const k of ['map', 'shadeMultiplyTexture']) if (m[k]) m[k].anisotropy = 8; });
  scene.add(vrm.scene);

  // Separar ojos/cejas de la boca en cada emoción (al hablar solo los visemas mueven los labios; en silencio queda el gesto completo)
  const registerSplitExpr = (name, pairs) => {
    const expr = new VRMExpression(name);
    let binds = 0;
    vrm.scene.traverse(o => {
      const d = o.morphTargetDictionary;
      if (!o.isMesh || !d) return;
      for (const [n, w] of pairs) {
        if (d[n] === undefined) continue;
        expr.addBind(new VRMExpressionMorphTargetBind({ primitives: [o], index: d[n], weight: w }));
        binds++;
      }
    });
    if (!binds) return false;
    vrm.scene.add(expr);
    vrm.expressionManager.registerExpression(expr);
    return true;
  };
  const splitReady = new Set();
  for (const [emo, { eyes, brows, mouth, talk = [] }] of Object.entries(look.expr)) {
    if (registerSplitExpr(`${emo}Brows`, brows)) {
      splitReady.add(emo);
      registerSplitExpr(`${emo}Eyes`, eyes);
      registerSplitExpr(`${emo}Mouth`, mouth);
      registerSplitExpr(`${emo}Talk`, talk);
    }
  }

  const talkHands = look.body && createTalkHands(vrm);
  const clipLoader = new GLTFLoader();
  clipLoader.register(parser => new VRMAnimationLoaderPlugin(parser));
  for (const [name, { file, bones }] of Object.entries(CLIPS)) {
    clipLoader.loadAsync(file).then(c => {
      const clip = createVRMAnimationClip(c.userData.vrmAnimations[0], vrm);
      const nodes = new Map(bones.map(b => [vrm.humanoid.getNormalizedBoneNode(b)?.name, vrm.humanoid.getNormalizedBoneNode(b)]));
      const tracks = clip.tracks.filter(t => t.name.endsWith('.quaternion') && nodes.has(t.name.split('.')[0]))
        .map(t => ({ node: nodes.get(t.name.split('.')[0]), interp: t.createInterpolant() }));
      // la cadera también se traslada (arrodillarse); solo si el gesto la pide
      const hipsNode = bones.includes('hips') ? vrm.humanoid.getNormalizedBoneNode('hips') : null; // null, no false: false?.x() tira error
      const hipsTrack = hipsNode && clip.tracks.find(t => t.name === `${hipsNode.name}.position`);
      const hipsInterp = hipsTrack?.createInterpolant();
      const q = new THREE.Quaternion(), v = new THREE.Vector3();
      GESTURES[name] = { ...GESTURES[name], dur: clip.duration, legs: !!hipsNode, clip: (t, k) => {
        const tt = Math.min(t, clip.duration);
        for (const { node, interp } of tracks) node.quaternion.slerp(q.fromArray(interp.evaluate(tt)), k);
        if (hipsInterp) hipsNode.position.lerp(v.fromArray(hipsInterp.evaluate(tt)), k);
      } };
    }).catch(err => console.warn(`No cargó ${file}, sigue el gesto en código:`, err));
  }
  const inkOverHair = look.inkOverHair && createInkOverHair(vrm);
  const cloth = createCloth(vrm), tongue = createTongue(vrm);
  // en los dedos doblados de Cero el contorno también asomaba del revés; va menos atrás que en la ropa: con más se pierde la línea entre dedo y dedo
  vrm.scene.traverse(o => { for (const m of [].concat(o.material || [])) if (m.isOutline && m.name.startsWith('Manos')) { m.polygonOffset = true; m.polygonOffsetUnits = 700; } });
  const baseTurn = vrm.scene.rotation.y;
  const hipsHome = vrm.humanoid.getNormalizedBoneNode('hips').position.clone();

  const bone = name => vrm.humanoid.getNormalizedBoneNode(name);
  for (const [name, r] of Object.entries(REST)) bone(name)?.rotation.set(...r); // un modelo sin algún dedo no rompe
  const body = look.body && createBody(vrm);
  const collisionGuard = look.body && createCollisionGuard(vrm);
  const clothShader = look.body && createClothShaderCollision(vrm);

  // Taza: "Tea Set 01" de Poly Haven (CC0), solo la taza. Va en la escena, no en la mano: cada cuadro se
  // ubica con el asa entre los dedos y se orienta sola (derecha al sostenerla, hacia los labios en el sorbo)
  const cup = new THREE.Group();
  cup.visible = false;
  cup.scale.setScalar(0.8); // la original mide 10,6 cm: grande para la cara de NYRA
  scene.add(cup);
  // Colisionador dinámico de la taza para que el pelo y los cordones la esquiven mientras se ve
  let cupColHost = null;
  if (look.body && vrm.springBoneManager) {
    cupColHost = new THREE.Object3D();
    cupColHost.position.set(0, -10, 0);
    scene.add(cupColHost);
    const cupCol = new VRMSpringBoneCollider(new VRMSpringBoneColliderShapeSphere({ radius: 0.052, offset: new THREE.Vector3(0, 0.045, 0) }));
    cupColHost.add(cupCol);
    const cupGroup = { name: 'Taza', colliders: [cupCol] };
    for (const j of vrm.springBoneManager.joints) {
      const nm = j.bone?.name || '';
      if (nm.includes('Hair') || nm.includes('Cordon')) j.colliderGroups.push(cupGroup);
    }
    vrm.springBoneManager.setInitState();
  }
  loader.loadAsync('avatar3d/taza.glb').then(t => {
    const tea = new THREE.Mesh(new THREE.CircleGeometry(0.046, 32), new THREE.MeshStandardMaterial({ color: 0x8a4b1e, roughness: 0.2 }));
    tea.rotation.x = -Math.PI / 2;
    tea.position.y = 0.058;
    // con la luz de un solo lado la cerámica quedaba negra de perfil: un poco de luz propia
    t.scene.traverse(o => { if (o.isMesh && o.material.map) { o.material.emissive.set(0xffffff); o.material.emissiveMap = o.material.map; o.material.emissiveIntensity = 0.35; } });
    cup.add(t.scene, tea);
  }).catch(err => console.warn('No cargó la taza:', err));
  // el asa se engancha en la segunda falange del índice (antes quedaba apoyada en los nudillos o encima del puño)
  const raw = name => vrm.humanoid.getRawBoneNode(name);
  const pinch = [raw('rightIndexIntermediate'), raw('rightIndexDistal')].filter(Boolean);
  const pinchB = new THREE.Vector3();
  const HANDLE = new THREE.Vector3(0, 0.048, -0.066).multiplyScalar(0.8); // centro del hueco del asa (medido: y 0,030-0,067, z -0,056/-0,080)
  const cupDir = new THREE.Vector3(), cupQ = new THREE.Quaternion(), gripPos = new THREE.Vector3();
  const UP = new THREE.Vector3(0, 1, 0);
  const HANDLE_OUT = new THREE.Quaternion().setFromAxisAngle(UP, Math.PI / 2); // asa (-Z) hacia la mano, afuera a la derecha
  const handF = [raw('rightHand'), raw('rightIndexProximal'), raw('rightLittleProximal')].filter(Boolean);
  const leftHandBone = raw('leftHand');
  const sixSevenFx = createSixSevenFx(scene);
  const padoruFx = createPadoruFx(scene);
  const beamFx = createBeamFx(scene);
  const rawHead = raw('head');
  const eyePos = [new THREE.Vector3(), new THREE.Vector3()];
  const padoruCenter = new THREE.Vector3();
  // Encuadre de busto, como el sprite 2D
  vrm.update(0);
  const head = new THREE.Vector3();
  bone('head').getWorldPosition(head);
  const aim = new THREE.Vector3(0, head.y - look.aim, 0);
  camera.position.set(0, aim.y + 0.03, 2.4);
  camera.lookAt(aim);
  // Plano de cámara de algunos gestos (proyectarse): se aleja y gira hasta quedar de perfil, y vuelve al encuadre de busto
  const camHome = camera.position.clone(), camTarget = new THREE.Vector3();
  let camShotPrev = 0;
  const headNow = new THREE.Vector3();
  const camShot = c => {
    // si se arrodilla, el encuadre baja con la cabeza (drop) para no perderla
    const drop = Math.max(0, head.y - bone('head').getWorldPosition(headNow).y - 0.03); // 3 cm: lo que baja sola al aflojar las rodillas
    const th = c * Math.PI / 2, r = 2.4 + c * 5.0;
    camera.position.set(Math.sin(th) * r, aim.y + 0.03 + c * 0.2 - drop, Math.cos(th) * r);
    camera.lookAt(camTarget.set(0, aim.y + c * 0.22 - drop, c * 0.35)); // corrido hacia donde va el rayo
  };
  const gaze = new THREE.Object3D(), headAim = new THREE.Vector3(), gazeTo = new THREE.Vector3(), glance = new THREE.Vector3(), dart = new THREE.Vector3();
  gaze.position.copy(camera.position);
  scene.add(gaze);
  vrm.lookAt.target = gaze;
  const lookApplier = vrm.lookAt?.applier;
  const innerEyeScale = lookApplier?.rangeMapHorizontalInner?.outputScale ?? 8;
  const outerEyeScale = lookApplier?.rangeMapHorizontalOuter?.outputScale ?? 12;
  const [innerEyeMax, outerEyeMax] = look.eyeMax ?? [13, 16];

  // Micro-brisa asíncrona por mechón sobre SpringBones de pelo (como en anime 2D / Live2D: nunca queda congelado en 0)
  const hairJoints = [];
  for (const j of vrm.springBoneManager?.joints || []) {
    const nm = j.bone?.name || '';
    if (!nm.includes('Hair')) continue;
    let h = 0;
    for (let i = 0; i < nm.length; i++) h = (h * 31 + nm.charCodeAt(i)) | 0;
    const phase = (Math.abs(h) % 628) / 100;
    hairJoints.push({
      j, phase,
      baseGrav: j.settings.gravityPower || 0.025,
      amp: nm.includes('Ahoge') ? 0.068 : 0.038,
      freqA: 1.15 + ((Math.abs(h >> 4) % 9) * 0.09),
      freqB: 1.95 + ((Math.abs(h >> 8) % 7) * 0.11),
      // Cero: la ráfaga le llega más tarde cuanto más a su izquierda y atrás está; cede según lo flojo que es, y los finos (Hair_h…) más
      soft: look.body && j.settings.stiffness * (nm.includes('Hair_h') ? 1.7 : 1), late: look.body && j.bone.getWorldPosition(new THREE.Vector3()).dot(new THREE.Vector3(1.5, 0, -0.9)),
    });
  }
  const bustJoints = [], bustTips = [], resetJoints = [], clampJoints = [];
  const bustUc = look.body ? raw('upperChest') : null, bustTmp = new THREE.Vector3(), bustQ = new THREE.Quaternion();
  if (look.body && vrm.springBoneManager) {
    if (bustUc) bustUc.updateWorldMatrix(true, false);
    for (const j of vrm.springBoneManager.joints) {
      const nm = j.bone?.name || '';
      const isBusto = nm.startsWith('J_Sec_Busto_');
      const isSoft = nm.startsWith('J_Sec_Nalga_') || nm.startsWith('J_Sec_Muslo_');
      const isCordon = nm.startsWith('J_Sec_Cordon_');
      if (isBusto || isSoft || isCordon) resetJoints.push(j);
      if (isBusto || isSoft) {
        const maxDeg = isBusto ? (nm.endsWith('_1') ? 22 : 28) : 12;
        clampJoints.push({ j, initQ: j.bone.quaternion.clone(), maxRad: maxDeg * Math.PI / 180 });
      }
      if (!isBusto) continue;
      bustJoints.push({ j, baseStiff: j.settings.stiffness, baseDrag: j.settings.dragForce });
      if (nm.endsWith('_2') && j.child && bustUc) {
        j.child.getWorldPosition(bustTmp);
        bustUc.worldToLocal(bustTmp);
        bustTips.push({ bone: j.bone, end: j.child, restY: bustTmp.y });
      }
    }
    const byBoneName = (a, b) => ((a.bone?.name || '') > (b.bone?.name || '') ? 1 : -1);
    resetJoints.sort(byBoneName);
    clampJoints.sort((a, b) => byBoneName(a.j, b.j));
  }
  let prevSceneX = vrm.scene.position.x, prevSceneRotY = vrm.scene.rotation.y;

  const resize = () => {
    const { clientWidth: w, clientHeight: h } = container;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const sizing = new ResizeObserver(resize);
  sizing.observe(container);
  resize();

  const weights = Object.fromEntries(SHAPES.map(s => [s, 0]));
  let nextBlink = 2, blinkUntil = 0, nextGlance = 3, nextDart = 0, voice = 0;
  // Labios: cada sonido entra y sale con un resorte sin rebote (nunca salta de una forma a otra) y no se repite igual
  face.lips = Boolean(look.lips); // obs.html prepara el volumen solo si este modelo lo usa
  const lipVel = Object.fromEntries(VISEME_SHAPES.map(s => [s, 0]));
  let lipWas = '', lipK = 1, loud = 0.9;
  const lip = (s, to, dt) => {
    const w = to > weights[s] ? 32 : 38, e = Math.exp(-w * dt), d = weights[s] - to, c = lipVel[s] + w * d;
    weights[s] = to + (d + c * dt) * e;
    lipVel[s] = (lipVel[s] - w * c * dt) * e;
  };
  const wob = (t, a, b) => Math.sin(t * a) * 0.6 + Math.sin(t * b + 1.3) * 0.4; // ruido suave: dos senos que no se repiten igual
  let current = null; // { g, t0 }
  const follow = Object.fromEntries([...Object.keys(REST), 'hips', 'spine', 'chest', 'upperChest', 'neck', 'head'].map(n => [n, createFollow(...FOLLOW(n))]));
  const hipsCut = new THREE.Vector3();
  let stance = 0.7, nextStance = 4, nextLean = 0, quiet = true, nextBeat = 0, nod = 0, nodV = 0, punch = 0;
  const lean = [0, 0, 0], leanV = [0, 0, 0], leanTo = [0, 0, 0];
  let sinceCut = CUT, beat = 0, voiceFast = 0, nextAccent = 0, talked = false;
  const accent = [0, 0, 0]; // pose de la cabeza al hablar: cambia cada frase corta, no oscila pareja
  const clock = new THREE.Clock();

  renderer.setAnimationLoop(() => {
    const dt = Math.min(clock.getDelta(), 0.1), t = clock.elapsedTime;
    if (!document.body.classList.contains('mode3d')) return; // en 2D no gasta GPU
    const state = getState();
    const still = document.body.classList.contains('no-float');

    const p = current ? t - current.t0 : 0;
    if (current && p > current.g.dur) current = null;
    const g = current?.g;
    // ownEase: el gesto hace su propia entrada/salida por hueso (uno detrás del otro); si no, todo junto
    const env = g ? (g.ownEase ? 1 : Math.max(0, Math.min(1, p / 0.3, (g.dur - p) / 0.3))) : 0;

    // Expresiones: suavizadas para que no salten de un frame al otro
    const fxP = g?.fxT ? g.fxT(p) : p;
    const target = Object.fromEntries(SHAPES.map(s => [s, 0]));
    const emo = g?.expr || EMOTION[face.emo];
    const emoWeight = g?.expr ? (g.exprAt ? g.exprAt(fxP) : 1) : (face.emo === 'thinking' ? 0.4 : 1);
    const talking = state.includes('speaking');
    const heard = look.lips ? face.voice?.() : null; // obs.html: qué forma y con cuánto volumen (1 = fuerte) está sonando
    const mouth = heard ? heard.mouth : face.mouth, v = VISEME[mouth];
    if (v) target[v[0]] = v[1];
    if (look.lips) {
      if (mouth !== lipWas) { lipWas = mouth; lipK = 0.85 + Math.random() * 0.25; }
      loud += ((heard ? Math.min(1.2, 0.4 + heard.level * 0.8) : 0.9) - loud) * Math.min(1, dt * 24);
      const at = heard?.tongue ?? (mouth === 'l' ? 'tip' : ''); // por streaming no se sabe la letra, solo la forma de la boca
      if (v) target[v[0]] *= loud * lipK * (at === 'tip' || at === 'back' ? 0.78 : 1); // en la consonante la boca se junta un poco
      tongue?.(talking ? at : '', dt);
    }
    if (emo) {
      if (splitReady.has(emo)) {
        target[`${emo}Eyes`] = target[`${emo}Brows`] = emoWeight;
        if (!talking && !v) target[`${emo}Mouth`] = emoWeight; // boca emocional solo en reposo; al hablar mandan los visemas
        else target[`${emo}Talk`] = emoWeight;
      } else if (BASE_EMOS.includes(emo)) {
        target[emo] = emoWeight;
      }
    }
    if (t > nextBlink) { blinkUntil = t + 0.13; nextBlink = t + 2.8 + Math.random() * 3.2; }
    // el guiño y el suspiro ya cierran los ojos (y la cara feliz completa, si el modelo no trae las formas sueltas)
    target.blink = t < blinkUntil && weights.happy < 0.3 && target.winkEyes < 0.1 && target.sighEyes < 0.1 ? 1 : 0;
    for (const s of SHAPES) {
      if (look.lips && s in lipVel) { lip(s, target[s], dt); continue; }
      const speed = s === 'blink' ? (target.blink ? 42 : 17) // cierra de golpe y abre más lento
        : (s.length === 2 || s === 'winkEyes') ? 25 : s.endsWith('Mouth') ? 14 : s.endsWith('Brows') ? 11 : 8; // boca y guiño rápidos; las cejas se adelantan a los ojos
      weights[s] += (target[s] - weights[s]) * Math.min(1, dt * speed);
    }
    // Tope de apertura total: evitar que dos visemas en transición o una emoción residual sumen más de 1.0 y rompan la boca
    let visemeSum = VISEME_SHAPES.reduce((acc, s) => acc + weights[s], 0);
    if (visemeSum > 1) {
      const k = 1 / visemeSum;
      for (const s of VISEME_SHAPES) weights[s] *= k;
      visemeSum = 1;
    }
    const mouthBudget = Math.max(0, 1 - visemeSum);
    for (const s of EMO_MOUTHS) weights[s] = Math.min(weights[s], mouthBudget);
    for (const s of BASE_EMOS) weights[s] = splitReady.has(s) ? 0 : Math.min(weights[s], mouthBudget);
    for (const s of SHAPES) vrm.expressionManager.setValue(s, s.endsWith('Eyes') ? weights[s] * (1 - weights.blink) : weights[s]);

    // Cuerpo vivo sin animaciones: respira, se reparte el peso, la cabeza deriva y sigue la voz, la mirada se escapa
    const k = still ? 0 : 1;
    const talk = state.includes('speaking'), think = state.includes('thinking');
    voice += ((talk ? visemeSum : 0) - voice) * Math.min(1, dt * 6); // apertura de boca suavizada = energía de la voz
    // golpe de voz: cuánto sube de repente la apertura de la boca; marca el acento con la cabeza y los hombros
    voiceFast += ((talk ? visemeSum : 0) - voiceFast) * Math.min(1, dt * 16);
    beat += (Math.max(0, voiceFast - voice) - beat) * Math.min(1, dt * 10);
    if (t > nextAccent || talk !== talked) {
      talked = talk;
      accent[0] = talk ? (Math.random() - 0.35) * 0.07 : 0; accent[1] = talk ? (Math.random() - 0.5) * 0.17 : 0; accent[2] = talk ? (Math.random() - 0.5) * 0.12 : 0;
      nextAccent = t + 0.7 + Math.random() * 1.5;
    }
    // respiración: entra más rápido de lo que sale y sube del pecho a los hombros
    const br = (t * 0.26) % 1, air = c => { const q = (c + 1) % 1; return q < 0.4 ? smooth(q / 0.4) : 1 - smooth((q - 0.4) / 0.6); };
    const kAir = k * (look.air ?? 1), breath = kAir * air(br), breathLate = kAir * air(br - 0.07), say = k * voice, hit = k * beat;
    // peso de una pierna a la otra: el torso compensa y los brazos llegan un poco después
    const sway = k * wob(t, 0.31, 0.47), swayLate = k * wob(t - 0.45, 0.31, 0.47), drift = k * wob(t, 0.19, 0.29);
    const spineRest = [-0.010 * breath + 0.02 * say, drift * 0.022, -sway * 0.020];
    const chestRest = [-0.016 * breath + 0.03 * hit, drift * 0.012, -sway * 0.012];
    const uchestRest = [-0.016 * breathLate, 0, -swayLate * 0.008];
    const neckRest = [0.05 * say + 0.012 * breathLate, 0, 0];
    const hipZ = sway * 0.020, hipX = sway * 0.014; // las piernas giran al revés para no patinar
    bone('hips').rotation.set(0, 0, hipZ);
    bone('hips').position.copy(hipsHome); // un gesto que la bajó (arrodillarse) no la deja abajo si se corta
    bone('hips').position.x += hipX;
    const legRest = [0, 0, -hipZ - hipX / 0.86];
    const shrug = 0.040 * breathLate + 0.05 * hit;
    const alive = { // brazos colgando que respiran y se balancean, nunca clavados
      leftShoulder: [0, 0, shrug], rightShoulder: [0, 0, -shrug],
      leftUpperArm: [REST.leftUpperArm[0] + drift * 0.03, 0, REST.leftUpperArm[2] + swayLate * 0.028 + 0.012 * breath],
      rightUpperArm: [REST.rightUpperArm[0] - drift * 0.03, 0, REST.rightUpperArm[2] + swayLate * 0.028 - 0.012 * breath],
      leftLowerArm: [0, -0.05 - 0.03 * swayLate - 0.05 * say, REST.leftLowerArm[2]], rightLowerArm: [0, 0.05 - 0.03 * swayLate + 0.05 * say, REST.rightLowerArm[2]],
      leftHand: [0, 0, k * wob(t - 0.6, 0.37, 0.53) * 0.05], rightHand: [0, 0, k * wob(t - 0.8, 0.41, 0.59) * 0.05],
      leftUpperLeg: legRest, rightUpperLeg: legRest,
    };
    const headRest = bone('head').userData.rest ??= [0, 0, 0];
    const headTo = [
      k * (wob(t, 0.41, 0.67) * 0.030 + (think ? -0.06 : 0) + accent[0] + beat * 0.16),
      k * (wob(t, 0.29, 0.53) * 0.065 + accent[1]),
      think ? 0.14 : k * (Math.sin(t * 0.5) * 0.030 + sway * 0.018 + accent[2]),
    ];
    for (let i = 0; i < 3; i++) headRest[i] += (headTo[i] - headRest[i]) * Math.min(1, dt * 7);
    // Mirada: casi siempre a cámara, con escapes cortos; pensando mira arriba a un costado; un gesto puede fijarla
    if (t > nextGlance) {
      const steady = look.gaze; // este modelo mira siempre a cámara y se distrae apenas, solo si está quieta
      const away = think || (!(steady && (talk || g)) && Math.random() < (look.glance ?? 0.3));
      if (steady && away && !think) glance.set((Math.random() < 0.5 ? -1 : 1) * steady.aside * (0.6 + 0.4 * Math.random()), (Math.random() - 0.35) * 0.08, 0);
      else glance.set(away ? (Math.random() - 0.5) * (think ? 1.2 : 0.5) : 0, away ? (think ? 0.45 - (steady?.up ?? 0) : (Math.random() - 0.5) * 0.25) : 0, 0);
      nextGlance = t + (away ? 0.6 + Math.random() * 0.9 : 1.5 + Math.random() * 3);
      if (away && Math.random() < 0.4 && t > blinkUntil + 0.5) { blinkUntil = t + 0.13; nextBlink = t + 2.8 + Math.random() * 3.2; } // se parpadea al mover los ojos
    }
    // los ojos nunca quedan clavados: saltitos de un par de grados alrededor de lo que miran
    if (t > nextDart) { dart.set((Math.random() - 0.5) * 0.18, (Math.random() - 0.5) * 0.10, 0); nextDart = t + 0.35 + Math.random() * 1.1; }
    const gOff = g?.gazeAt?.(fxP);
    if (look.gaze && (talk || g) && !think) glance.set(0, 0, 0); // habla o hace un gesto: vuelve a cámara
    gazeTo.copy(camHome).add(gOff ? new THREE.Vector3(...gOff) : glance).addScaledVector(dart, gOff || still ? 0 : look.gaze?.calm ?? 1);
    if (look.gaze) {
      gazeTo.y += look.gaze.up;
      const f = bone('head').getWorldDirection(headAim); // sin esto, con la cabeza apenas girada los ojos se le iban al rincón
      if (f.z > 0.5) {
        if (!gOff) gazeTo.x += f.x / f.z * camHome.z * look.gaze.follow; // un gesto que mira de reojo sí los quiere al costado
        gazeTo.y += f.y / f.z * camHome.z * look.gaze.follow;
      }
    }
    gaze.position.lerp(gazeTo, Math.min(1, dt * 18)); // los ojos saltan rápido
    const eyeBoost = g?.eyeBoost ? g.eyeBoost(fxP) : 0;
    if (lookApplier?.rangeMapHorizontalInner && lookApplier?.rangeMapHorizontalOuter) {
      lookApplier.rangeMapHorizontalInner.outputScale = innerEyeScale + (innerEyeMax - innerEyeScale) * eyeBoost;
      lookApplier.rangeMapHorizontalOuter.outputScale = outerEyeScale + (outerEyeMax - outerEyeScale) * eyeBoost;
    }

    // Gesto encima del reposo
    const base = { ...REST, ...alive, spine: spineRest, chest: chestRest, upperChest: uchestRest, neck: neckRest, head: headRest };
    const pose = g && !g.clip ? { ...g.pose(fxP, name => base[name]), ...(g.walk ? walkPose(p) : {}) } : {};
    for (const [name, rest] of Object.entries(base)) {
      const to = pose[name] || rest;
      bone(name)?.rotation.set(...rest.map((r, i) => r + (to[i] - r) * env));
    }
    // sílaba fuerte: el volumen vuelve a subir después de haber bajado (por streaming no hay volumen y se usa la apertura de la boca)
    const loudNow = heard ? heard.level : hit * 8, strong = talk && !still && quiet && loudNow > 0.75 && t > nextBeat;
    if (strong) { quiet = false; nextBeat = t + 0.26; punch = 0.7 + Math.random() * 0.6; } else if (loudNow < 0.6) quiet = true;
    punch *= Math.exp(-dt * 13);
    if (g?.clip) g.clip(p, smooth(Math.min(p / 0.35, (g.dur - p) / 0.35))); // entra y sale suave sobre la pose en código
    for (const n in follow) { const b = bone(n); if (b) follow[n](b, dt); }
    const handsHead = talkHands?.(dt, talk && !still, !!g, face.speech);
    if (sinceCut < CUT) { sinceCut += dt; bone('hips').position.lerpVectors(hipsCut, bone('hips').position, smooth(sinceCut / CUT)); }
    if (body) {
      // parada se descansa en una pierna y cada tanto se cambia; hablando, más seguido
      if (t > nextStance && !g) { stance = -Math.sign(stance) * (0.6 + Math.random() * 0.4); nextStance = t + (talk ? 3 : 5) + Math.random() * (talk ? 4 : 7); }
      // hablando el torso también acentúa: se inclina hacia la cámara, gira apenas y afloja las rodillas en cada sílaba fuerte
      if (t > nextLean || !talk) { for (let i = 0; i < 3; i++) leanTo[i] = talk && !g && !still ? (Math.random() - (i ? 0.5 : 0.25)) * [0.09, 0.16, 0.08][i] : 0; nextLean = t + 1.4 + Math.random() * 2.4; }
      nodV = (nodV + punch * 15 * dt - nod * 160 * dt) / (1 + 16 * dt + 160 * dt * dt); nod += nodV * dt;
      for (let i = 0; i < 3; i++) { leanV[i] = (leanV[i] + 36 * dt * (leanTo[i] - lean[i])) / (1 + 12 * dt + 36 * dt * dt); lean[i] += leanV[i] * dt; }
      const groove = { x: 0, y: -0.16 * nod, chest: [lean[0] + nod, lean[1], lean[2]], head: lean.map((v, i) => v * 0.35 + handsHead[i]), hips: [0, lean[1] * 0.35, 0] };
      if (GROOVE[current?.name]) {
        const k = smooth(Math.min(p / 0.3, (g.dur - p) / 0.3));
        for (const [n, v] of Object.entries(GROOVE[current.name](p))) groove[n] = Array.isArray(v) ? v.map((e, i) => groove[n][i] + e * k) : groove[n] + v * k;
      }
      body(dt, still ? 0 : stance * (g ? 0.5 : 1), g?.walk || g?.legs ? 0 : 1, groove);
    }
    cup.visible = !!g?.cup && (g.cupAt ? g.cupAt(fxP) : env > 0.5);
    const walk = g?.walk ? walkOff(p) : { turn: 0, x: 0 };
    vrm.scene.rotation.y = baseTurn + walk.turn;
    vrm.scene.position.x = walk.x;
    vrm.scene.position.y = g?.walk ? Math.abs(Math.sin(p * 7)) * 0.015 * (band(p, 0.6, 1.85, 0.2) + band(p, 4, 5.25, 0.2)) : 0; // sube y baja con cada paso

    const breezeK = still ? 0 : (1 + voice * 0.6);
    for (const { j, phase, baseGrav, amp, freqA, freqB, soft, late } of hairJoints) {
      if (!breezeK) {
        j.settings.gravityDir.set(0, -1, 0);
        j.settings.gravityPower = baseGrav;
        continue;
      }
      if (soft) {
        // ráfagas que cruzan la cabeza: suben, aflojan y cambian de rumbo despacio, con un temblor apenas distinto en cada hueso
        const at = t - late, gust = (0.35 + 0.65 * Math.max(0, wob(at, 0.62, 1.07))) * 0.085 + 0.016 * Math.sin(t * freqA + phase), way = 0.7 * wob(at, 0.17, 0.29);
        j.settings.gravityDir.set(Math.cos(way) * gust * soft * breezeK, -baseGrav, Math.sin(way) * gust * soft * breezeK);
        j.settings.gravityPower = j.settings.gravityDir.length();
        j.settings.gravityDir.divideScalar(j.settings.gravityPower || 1);
        continue;
      }
      const wx = Math.sin(t * freqA + phase) * 0.65 + Math.sin(t * freqB + phase * 1.7) * 0.35;
      const wz = Math.cos(t * (freqA * 0.83) + phase * 1.3) * 0.45;
      j.settings.gravityDir.set(wx * 0.58, -1, wz * 0.35).normalize();
      j.settings.gravityPower = baseGrav + amp * breezeK * (0.55 + 0.45 * Math.sin(t * 0.9 + phase));
    }

    collisionGuard?.(dt, current?.name);
    cloth?.();
    if (cupColHost) {
      if (cup.visible) {
        if (cup.userData.ready) {
          cupColHost.position.copy(cup.position);
          cupColHost.quaternion.copy(cup.quaternion);
        } else if (handF[0]) {
          handF[0].getWorldPosition(cupColHost.position);
        }
      } else {
        cup.userData.ready = false;
        cupColHost.position.set(0, -10, 0);
      }
      cupColHost.updateMatrixWorld(true);
    }
    for (const bt of bustTips) { bt.bone.scale.set(1, 1, 1); bt.bone.updateMatrix(); bt.bone.updateMatrixWorld(true); }
    if (resetJoints.length && (Math.abs(vrm.scene.position.x - prevSceneX) > 0.15 || Math.abs(vrm.scene.rotation.y - prevSceneRotY) > 0.5)) {
      vrm.scene.updateMatrixWorld(true);
      for (const j of resetJoints) j.reset();
    }
    prevSceneX = vrm.scene.position.x; prevSceneRotY = vrm.scene.rotation.y;
    if (dt > 0 && bustJoints.length) {
      const s = THREE.MathUtils.clamp(dt * 60, 0.35, 1.15);
      for (const b of bustJoints) {
        b.j.settings.dragForce = 1 - Math.pow(1 - b.baseDrag, s);
        b.j.settings.stiffness = Math.min(b.baseStiff * s, 0.045 / dt);
      }
    }
    vrm.update(dt);
    if (cup.visible && g.clip && handF[0]) {
      // Con animación de Blender la taza va fija a la mano: la inclinan el brazo y la muñeca, no la taza sola.
      // Como en el agarre real: el eje de la taza sigue la fila de nudillos (meñique → índice) y el asa queda del lado
      // de la palma (scripts/blender/tomar_te.py hace la misma cuenta para llevar el borde a la boca)
      const [h, i1, l1] = handF.map(b => b.getWorldPosition(new THREE.Vector3()));
      const cz = i1.clone().sub(h).cross(l1.clone().sub(h)).normalize(); // palma; el asa está en -Z de la taza
      const cy = i1.sub(l1); cy.sub(cz.clone().multiplyScalar(cy.dot(cz))).normalize();
      cupQ.setFromRotationMatrix(new THREE.Matrix4().makeBasis(cy.clone().cross(cz), cy, cz));
      cup.quaternion.copy(cupQ);
      gripPos.set(0, 0, 0);
      for (const b of pinch) gripPos.add(b.getWorldPosition(pinchB));
      cup.position.copy(gripPos.divideScalar(pinch.length)).sub(HANDLE.clone().applyQuaternion(cupQ));
      cup.userData.ready = true;
    } else if (cup.visible) {
      const k = g.tilt?.(p) || 0;
      cupDir.set(0, 1 - 0.55 * k, -0.9 * k).normalize(); // el modelo mira a +Z: -Z es hacia su cara
      cupQ.setFromUnitVectors(UP, cupDir).multiply(HANDLE_OUT).premultiply(vrm.scene.quaternion);
      cup.quaternion.copy(cupQ);
      gripPos.set(0, 0, 0);
      for (const b of pinch) { b.updateWorldMatrix(true, false); gripPos.add(b.getWorldPosition(pinchB)); }
      cup.position.copy(gripPos.divideScalar(pinch.length)).sub(HANDLE.clone().applyQuaternion(cupQ));
      cup.userData.ready = true;
    }
    // Tope angular compartido (busto 22°/28°, nalgas y muslos 12°).
    // _currentTail/_prevTail/_center son campos internos de @pixiv/three-vrm 3.5.5: revisar al actualizar la librería.
    for (const b of clampJoints) {
      const ang = b.j.bone.quaternion.angleTo(b.initQ);
      if (ang > b.maxRad) {
        bustQ.copy(b.j.bone.quaternion);
        b.j.bone.quaternion.copy(b.initQ).slerp(bustQ, b.maxRad / ang);
        b.j.bone.updateMatrix();
        b.j.bone.updateMatrixWorld(true);
        if (b.j.child && b.j._currentTail && b.j._prevTail) {
          b.j.child.getWorldPosition(bustTmp);
          if (b.j._center?.userData?.inverseCacheProxy) bustTmp.applyMatrix4(b.j._center.userData.inverseCacheProxy.inverse);
          b.j._currentTail.copy(bustTmp);
          b.j._prevTail.lerp(bustTmp, 0.5);
        }
      }
    }
    if (bustTips.length && bustUc) {
      bustUc.updateWorldMatrix(true, false);
      for (const bt of bustTips) {
        bt.end.getWorldPosition(bustTmp);
        bustUc.worldToLocal(bustTmp);
        const dy = bustTmp.y - bt.restY;
        const dir = THREE.MathUtils.clamp(dy / 0.032, -1, 1);
        const drop = Math.max(0, -dir), lift = Math.max(0, dir);
        const brFull = still ? 0 : breath * 0.018;
        const sy = 1 + 0.045 * drop + 0.060 * lift + brFull;
        const sr = 1 + 0.050 * drop - 0.028 * lift + brFull * 0.55;
        bt.bone.scale.set(sr, sy, sr);
        bt.bone.updateMatrix();
        bt.bone.updateMatrixWorld(true);
      }
    }
    clothShader?.(cup);
    sixSevenFx.update(!!g?.numbers, g?.fxT ? g.fxT(p) : p, g?.fxDur || g?.dur || 2.67, bone('head'), handF[0], leftHandBone);
    if (g?.padoru) bone('upperChest').getWorldPosition(padoruCenter);
    padoruFx.update(!!g?.padoru, p, vrm.scene, padoruCenter);
    if (g?.beam && rawHead) {
      rawHead.updateWorldMatrix(true, false);
      irisLocal.forEach((v, i) => eyePos[i].copy(v).applyMatrix4(rawHead.matrixWorld));
    }
    beamFx.update(!!g?.beam && !!rawHead, p, bone('head'), eyePos);
    const cs = g?.camShot ? g.camShot(p) : Math.max(0, camShotPrev - dt / CUT); // si lo cortan, la cámara vuelve andando
    if (cs || camShotPrev) camShot(cs);
    camShotPrev = cs;
    if (inkOverHair) inkOverHair(camera);
    renderer.render(scene, camera);
  });

  return {
    gestures: Object.keys(GESTURES),
    gesture(name) {
      if (!GESTURES[name]) return;
      if (current) { // venía haciendo otro: sigue desde esa pose
        for (const n in follow) follow[n].cut();
        hipsCut.copy(bone('hips').position);
        sinceCut = 0;
      }
      body?.ready();
      current = { name, g: GESTURES[name], t0: clock.elapsedTime };
    },
    stop() {
      renderer.setAnimationLoop(null);
      sizing.disconnect();
      padoruFx.update(false, 0, vrm.scene, padoruCenter); // si estaba en medio de un meme, que no siga la canción
      beamFx.update(false, 0, bone('head'), eyePos);
      VRMUtils.deepDispose(vrm.scene);
      renderer.dispose();
      renderer.forceContextLoss(); // libera la memoria de video ya, sin esperar al recolector
      renderer.domElement.remove();
    },
  };
}
