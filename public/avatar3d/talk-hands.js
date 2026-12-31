// Manos de Cero al hablar. De lo que está diciendo sale qué gesto va con qué palabra («¿qué…?» → montoncito, «no sé» → encogerse de hombros,
// «dato curioso» → índice arriba…) y cae justo en su sílaba acentuada. Como en la gente, cada gesto se prepara, golpea y se sostiene marcando las
// sílabas fuertes, y se encadena con el siguiente sin bajar el brazo (Kipp, Neff y otros: www.cs.ucdavis.edu/~neff/papers/GestureSynthesisIVA07.pdf).
import * as THREE from 'three';

// Dedos: nudillo de índice, mayor, anular y meñique; segunda articulación de cada uno (la tercera la acompaña); abanico; giro del pulgar (x, y, z) y sus
// dos articulaciones. Donde las yemas se tocan, los ángulos se buscaron con los huesos y el grosor de los dedos de Cero.
const SHAPES = {
  relax: [0.50, 0.64, 0.76, 0.86, 0.74, 0.88, 0.94, 0.88, 0.02, 0.28, 0.14, -0.06, 0.22, 0.32],
  open: [0.04, 0.08, 0.13, 0.18, 0.12, 0.15, 0.19, 0.22, 0.13, 0.08, -0.04, -0.10, 0.02, 0.05],
  soft: [0.10, 0.16, 0.22, 0.28, 0.24, 0.28, 0.32, 0.34, 0.05, 0.12, 0.02, -0.16, 0.10, 0.16],
  wide: [-0.10, -0.06, -0.03, 0.02, 0.05, 0.06, 0.08, 0.12, 0.25, 0.02, -0.26, -0.04, -0.05, -0.05],
  ball: [0.30, 0.34, 0.36, 0.36, 0.46, 0.50, 0.50, 0.46, 0.17, 0.34, -0.08, -0.36, 0.10, 0.22],
  ring: [0.71, 0.20, 0.10, 0.02, 0.56, 0.30, 0.22, 0.18, 0.12, 0.95, 0.22, 0.01, 0.22, -0.13],
  pinch: [0.50, 1.20, 1.30, 1.35, 0.56, 1.50, 1.55, 1.50, 0, 0.95, 0.22, 0.01, 0.22, -0.13],
  bunch: [0.57, 0.65, 0.87, 0.97, 0.85, 0.86, 0.57, 0.31, -0.31, 0.62, 0.42, -0.25, 0.23, 0.14],
  fist: [1.42, 1.48, 1.50, 1.50, 1.65, 1.70, 1.70, 1.65, 0, 0.70, -0.06, 0.27, 1, 1.25],
  point: [0.04, 1.40, 1.48, 1.50, 0.10, 1.65, 1.70, 1.65, 0, 1.08, -0.06, 0.19, 1, 0.78],
  two: [0, 0.04, 1.42, 1.46, 0.08, 0.08, 1.65, 1.62, 0.17, 1.20, 0.15, 0.13, 1, 0.44],
  three: [0, 0.03, 0.06, 1.46, 0.08, 0.08, 0.10, 1.62, 0.17, 1.20, 0.15, 0.13, 1, 0.44],
};

// Poses de la mano izquierda (la derecha es el espejo): dónde está la muñeca, en metros y con ella parada (x hacia afuera, y altura, z hacia la
// cámara), hacia dónde apuntan los dedos, hacia dónde mira la palma, la forma de la mano y cuánto sube el hombro
const POSES = {
  ready: [[0.14, 1.04, 0.175], [-0.48, 0, 0.87], [-0.80, -0.38, -0.45], 'relax'], // descanso: las dos delante de la panza
  near: [[0.12, 1.10, 0.19], [-0.25, 0.30, 0.90], [-0.80, -0.55, 0.05], 'relax'],
  offer: [[0.135, 1.10, 0.23], [0.42, 0.22, 0.85], [-0.60, 0.68, 0.40], 'open'],
  welcome: [[0.155, 1.13, 0.20], [0.50, 0.50, 0.71], [-0.25, 0.40, 0.88], 'wide'],
  shrug: [[0.15, 1.12, 0.20], [0.52, 0.28, 0.75], [-0.35, 0.82, 0.45], 'open', 0.28],
  bunch: [[0.15, 1.10, 0.23], [0.40, 0.28, 0.87], [-0.25, 0.93, -0.25], 'bunch'],
  bunchUp: [[0.145, 1.135, 0.20], [0.32, 0.62, 0.72], [-0.25, 0.75, -0.60], 'bunch'],
  sweepIn: [[0.07, 1.13, 0.23], [-0.62, 0.30, 0.72], [-0.10, -0.70, 0.70], 'open'],
  cross: [[0.125, 1.12, 0.23], [-0.42, 0.35, 0.79], [-0.10, -0.70, 0.70], 'open'], // con las dos, sin que se toquen
  sweepOut: [[0.165, 1.12, 0.23], [0.22, 0.68, 0.70], [0.10, -0.65, 0.75], 'open'],
  wag: [[0.155, 1.17, 0.21], [0.24, 0.95, 0.18], [-0.15, -0.20, 0.97], 'point'],
  wagIn: [[0.135, 1.17, 0.21], [-0.24, 0.95, 0.18], [-0.15, -0.20, 0.97], 'point'],
  up: [[0.16, 1.16, 0.20], [0, 0.98, 0.20], [-0.60, 0, 0.80], 'point'],
  ring: [[0.14, 1.14, 0.24], [0.10, 0.80, 0.60], [-0.70, -0.20, 0.68], 'ring'],
  chest: [[0.06, 1.165, 0.165], [-0.93, 0.32, -0.04], [0.06, 0, -1], 'soft'],
  you: [[0.13, 1.13, 0.27], [0.05, 0.10, 0.99], [-0.25, 0.90, 0.10], 'open'],
  wideIn: [[0.06, 1.12, 0.23], [-0.10, 0.40, 0.91], [-0.98, 0, 0], 'open'],
  wide: [[0.165, 1.17, 0.20], [0.22, 0.55, 0.78], [-0.85, 0.10, 0.50], 'wide'],
  pinch: [[0.14, 1.17, 0.23], [0.05, 0.85, 0.50], [-0.60, -0.25, 0.75], 'pinch'],
  one: [[0.15, 1.17, 0.21], [0, 1, 0.10], [0, -0.10, 1], 'point'],
  two: [[0.15, 1.17, 0.21], [0, 1, 0.10], [0, -0.10, 1], 'two'],
  three: [[0.15, 1.17, 0.21], [0, 1, 0.10], [0, -0.10, 1], 'three'],
  roll: [[0.13, 1.09, 0.22], [-0.30, 0.10, 0.95], [-0.70, -0.60, 0], 'relax'],
  rollUp: [[0.12, 1.16, 0.20], [-0.40, 0.55, 0.74], [-0.75, -0.50, 0.10], 'relax'],
  rollOut: [[0.155, 1.10, 0.25], [-0.05, 0.15, 0.98], [-0.70, -0.60, 0], 'open'],
  flickIn: [[0.13, 1.17, 0.19], [-0.20, -0.20, 0.95], [-0.10, -0.95, -0.20], 'relax'],
  flick: [[0.16, 1.15, 0.24], [0.35, 0.45, 0.80], [0, -0.55, 0.83], 'wide'],
  maybe: [[0.15, 1.12, 0.24], [-0.50, 0.15, 0.85], [0.42, -0.86, 0.30], 'open'],
  maybeIn: [[0.14, 1.12, 0.24], [-0.50, 0.15, 0.85], [-0.55, -0.78, 0.30], 'open'],
  calmUp: [[0.16, 1.16, 0.21], [-0.62, 0.25, 0.74], [0.05, -0.90, 0.42], 'open'],
  calm: [[0.16, 1.08, 0.23], [-0.62, 0.08, 0.78], [0.05, -0.95, 0.30], 'open'],
  stop: [[0.14, 1.15, 0.25], [0, 0.95, 0.30], [0, -0.30, 0.95], 'open'],
  fistUp: [[0.16, 1.18, 0.18], [-0.10, 0.90, 0.40], [0, 0.40, -0.90], 'fist'],
  fist: [[0.16, 1.10, 0.23], [-0.10, 0.85, 0.50], [0, 0.50, -0.86], 'fist'],
  ballUp: [[0.13, 1.15, 0.21], [-0.20, 0.40, 0.90], [-0.90, 0.10, -0.10], 'ball'],
  ball: [[0.13, 1.09, 0.23], [-0.25, 0.20, 0.94], [-0.93, 0.15, -0.20], 'ball'],
  chopUp: [[0.13, 1.17, 0.20], [-0.05, 0.75, 0.65], [-0.97, 0, 0.10], 'open'],
  chop: [[0.13, 1.10, 0.24], [-0.10, 0.20, 0.97], [-0.97, 0.05, 0.10], 'open'],
  wave: [[0.20, 1.255, 0.16], [0.30, 0.94, 0.12], [0, -0.10, 0.99], 'open'],
  waveIn: [[0.17, 1.265, 0.17], [-0.28, 0.95, 0.15], [0, -0.10, 0.99], 'open'],
  here: [[0.14, 1.12, 0.26], [-0.10, -0.70, 0.70], [0, -0.70, -0.70], 'point'],
};

// Gestos: cuántas manos, de qué pose sale, dónde golpea, el vaivén (hasta qué pose, veces por segundo, cuántas y, si es en redondo, por dónde) y la cabeza
const MOVES = {
  wave: { to: 'wave', sway: ['waveIn', 2.2, 3], head: [0, 0, 0.06] },
  welcome: { hands: 2, from: 'wideIn', to: 'welcome', head: [0.05, 0, 0] },
  shrug: { hands: 2, from: 'near', to: 'shrug', hold: 0.9, head: [0, 0, 0.10] },
  bunch: { from: 'near', to: 'bunch', sway: ['bunchUp', 2.4, 3], head: [0.04, 0, 0.05] },
  no: { from: 'sweepIn', to: 'sweepOut', stroke: 0.3, shake: 0.07 },
  none: { hands: 2, from: 'cross', to: 'sweepOut', stroke: 0.3, shake: 0.07 },
  wag: { to: 'wag', sway: ['wagIn', 2.6, 3], shake: 0.05 },
  up: { from: 'near', to: 'up', head: [-0.05, 0, 0] },
  ring: { from: 'near', to: 'ring', head: [0.05, 0, 0] },
  chest: { from: 'near', to: 'chest', stroke: 0.28, hold: 0.9, head: [0.05, 0, -0.04] },
  you: { from: 'near', to: 'you' },
  offer: { from: 'near', to: 'offer' },
  give: { hands: 2, from: 'near', to: 'offer' },
  wide: { hands: 2, from: 'wideIn', to: 'wide', stroke: 0.34 },
  pinch: { from: 'near', to: 'pinch', head: [0.04, 0, 0.06] },
  one: { from: 'near', to: 'one' },
  two: { from: 'near', to: 'two' },
  three: { from: 'near', to: 'three' },
  roll: { to: 'roll', sway: ['rollUp', 1.5, 2, 'rollOut'] },
  flick: { from: 'flickIn', to: 'flick', stroke: 0.17, head: [-0.03, 0.05, 0] },
  maybe: { to: 'maybe', sway: ['maybeIn', 1.9, 2], head: [0, 0, 0.08] },
  calm: { hands: 2, from: 'calmUp', to: 'calm', sway: ['calmUp', 1.9, 2] },
  stop: { from: 'near', to: 'stop', stroke: 0.2 },
  fist: { from: 'fistUp', to: 'fist', stroke: 0.18, head: [0.05, 0, 0] },
  ball: { hands: 2, from: 'ballUp', to: 'ball' },
  chop: { from: 'chopUp', to: 'chop', stroke: 0.18 },
  here: { from: 'near', to: 'here', stroke: 0.2, head: [0.05, 0, 0] },
};

// Qué dice → qué gesto. Primero lo que más se nota; cae en la última palabra de lo que coincide
const SAYS = Object.entries({
  shrug: 'no (?:lo )?sé|no (?:te |lo |la )?(?:entend[íi]|entiendo|cacé)|no tengo (?:ni )?idea|ni idea|quién sabe|qué sé yo|anda a saber|andá a saber|me da igual|da lo mismo',
  welcome: 'bienvenid[oa]s?',
  wave: 'hola|holis|buenas|chau|adiós|nos vemos|hasta (?:luego|mañana|pronto|la próxima)',
  calm: 'bajá un cambio|tranqui|tranquil[oa]s?|calma|calmate|cómod[oa]s?|silencio|relajá|relajate|despacio|paciencia',
  stop: 'pará|paren|frená|esperá|esperen|basta|ni se te ocurra|hasta ahí|cuidado',
  none: 'nada|nadie|nunca|jamás|ningun[oa]|ningún',
  up: 'dato|ojo|atención|importante|regla|en realidad|la verdad|fijate|fíjense|escuchá|escuchen|pero|igual|sentencia',
  wide: 'tod[oa]s?|much[oa]s?|muchísim[oa]s?|enormes?|gigantes?|siempre|mundo|mayoría|complet[oa]|un montón|bastante|universo|internet',
  pinch: 'poc[oa]s?|poquito|apenas|casi|cort[oa]|chiquit[oa]|mínimo|detalles?|un toque',
  chest: 'yo|a mí|para mí|me (?:parece|intriga|gusta|gustan|encanta|encantan|muero|quedo|importa|cuesta)|gracias|besos?|amor|corazón|extrañé|prometo|personalmente|mi (?:voto|opinión|casa|vida)',
  maybe: 'quizás?|tal vez|capaz|depende|más o menos|puede ser|supongo|creo que|medio',
  ring: 'exacto|exactamente|perfect[oa]|posta|justo|claro|técnicamente|precis[oa]|excelente|genial|obvio|correcto|hecho|tal cual',
  fist: 'dale|vamos|vamo|fuerza|ganar|ganamos|aguante|poder',
  flick: 'dejá|dejalo|olvidate|ya fue|bah|aburrid[oa]s?|chamuyo|cualquiera',
  you: 'vos|qu[eé]date|quédense|ustedes|te estaba esperando|querés|podés|pueden|quieras|quieran|contame|cuenten|escriban|escribime|escribirme|preguntame|preguntarme|mandame|mándenme|mandenme|voten|votá|chat|gente',
  roll: 'entonces|después|luego|mientras|otra vez|de nuevo|historia|proceso|cada|rebobinar|cambi(?:a|ar|o|ó)|sigue|o sea',
  one: 'uno|primero|primera',
  two: 'dos|segundo|segunda',
  three: 'tres|tercero|tercera',
  here: 'acá|aquí|ahora|hoy|en vivo|directa',
  no: 'no|tampoco|ni',
}).map(([move, says]) => [move, new RegExp(`^(?:${says})(?= |$)`)]);
const ASKS = /^(?:por qué|para qué|qué|cómo|quién|quiénes|cuándo|dónde|cuál|cuáles|cuánto|cuánta|cuántos|cuántas)(?= |$)/;
const PLAIN = /^(?:como|cuando|donde|porque|hasta|desde|sobre|entre|estas?|estos?|están?|estoy|estaba|tiene|tengo|también|todavía|tenerte|haciendo|siendo|quiere|puede|puedo|sería|aunque|algunas?|algunos?|mismo|misma|otras?|otros?)$/;
const ANY = ['offer', 'chop', 'ball', 'ring', 'give', 'you', 'roll']; // para las palabras fuertes que no están en la lista

// En qué letra está la vocal acentuada de una palabra
function stress(word) {
  const w = [...word], marked = w.findIndex(c => 'áéíóú'.includes(c));
  if (marked >= 0) return marked;
  const nuclei = []; // una vocal fuerte por sílaba; la i y la u se juntan con la de al lado
  w.forEach((c, i) => {
    if (!'aeiouü'.includes(c) || (c === 'u' && 'qg'.includes(w[i - 1] || ' ') && 'eiéí'.includes(w[i + 1] || ' '))) return;
    const last = nuclei[nuclei.length - 1], weak = 'iuü'.includes(c);
    if (last !== i - 1) nuclei.push(i); else if (!weak) { if ('iuü'.includes(w[last])) nuclei[nuclei.length - 1] = i; else nuclei.push(i); }
  });
  return nuclei[nuclei.length - (nuclei.length > 1 && /[aeiouns]$/.test(word) ? 2 : 1)] ?? 0;
}

// Reparte los gestos en lo que va a decir: [{ at: letra en la que golpea, move, side }], con golpecitos ('tap') en el medio. Casi siempre hay lugar para uno cada 2 segundos (habla a unas 12 letras por segundo)
export function planGestures(text, random = Math.random) {
  const words = []; let letters = 0, clause = 0;
  for (const part of text.toLowerCase().split(/(?<=[.!?…\n])|(?=¿)/)) {
    const asks = /[¿?]/.test(part);
    for (const [token] of part.matchAll(/\p{L}+|[.,;:!?¡¿…\n]+/gu)) {
      if (!/\p{L}/u.test(token)) { if (words.length) words[words.length - 1].last = true; clause++; continue; }
      words.push({ w: token, at: letters + stress(token), clause, asks });
      letters += [...token].length;
    }
  }
  const found = [], free = (at, gap) => found.every(f => abs(f.at - at) >= gap);
  const rest = i => words.slice(i, i + 5).filter(o => o.clause === words[i].clause).map(o => o.w).join(' ');
  const match = (i, re) => { const m = rest(i).match(re); return m && words[i + m[0].split(' ').length - 1]; };
  const add = (move, at, side) => found.push({ move, at, side });
  // «¿esto o aquello?»: una cosa en cada mano
  words.forEach((o, i) => {
    const b = words.slice(i + 1).find(x => x.clause === o.clause && x.w.length > 3), a = words.slice(0, i).reverse().find(x => x.clause === o.clause && x.w.length > 3);
    if (o.w === 'o' && a && b && b.at - a.at > 7 && free(a.at, 12) && free(b.at, 12)) { add('offer', a.at, 0); add('offer', b.at, 1); }
  });
  words.forEach((o, i) => { const to = o.asks && match(i, ASKS); if (to && free(to.at, 14)) add('bunch', to.at); });
  for (const [move, re] of SAYS) words.forEach((o, i) => {
    const to = !found.some(f => f.move === move) && match(i, re);
    if (to && free(to.at, 14)) add(move, to.at);
  });
  // y entre medio, las palabras con peso: largas o al final de la frase
  const heavy = words.filter(o => o.w.length > 4 && !PLAIN.test(o.w)).sort((a, b) => b.w.length + (b.last ? 4 : 0) - a.w.length - (a.last ? 4 : 0));
  for (const o of heavy) if (free(o.at, 15)) add(o.asks && o.last ? 'offer' : o.clause ? '' : 'you', o.at); // arranca nombrando a alguien: se lo dice con la mano
  found.sort((a, b) => a.at - b.at);
  let side = random() < 0.65 ? 1 : 0, clauseNow = 0;
  found.forEach((f, i) => {
    const near = found.slice(max(0, i - 2), i + 2).map(o => o.move), pool = ANY.filter(m => !near.includes(m));
    f.move ||= pool[Math.floor(random() * pool.length)];
    const c = words.findLast(o => o.at <= f.at).clause; // la misma mano sigue toda la frase; a veces cambia en la siguiente
    if (c !== clauseNow) { clauseNow = c; if (random() < 0.4) side = 1 - side; }
    f.side = f.side === undefined ? side : f.side ? 1 - side : side;
  });
  for (const o of words) if (o.w.length > 4 && !PLAIN.test(o.w) && free(o.at, 7)) add('tap', o.at); // entre gesto y gesto, un golpecito de la misma mano
  return found.sort((a, b) => a.at - b.at);
}

// --- Cuentas ---
const { sin, min, max, abs, sqrt, acos, atan2, hypot, PI, random } = Math;
const clamp = THREE.MathUtils.clamp, V = (...a) => new THREE.Vector3(...a), Q = () => new THREE.Quaternion();
const X = V(1, 0, 0), Y = V(0, 1, 0), Z = V(0, 0, 1);
// Los números de un brazo: 0-2 giro del hombro contando desde el descanso, codo, giro del antebrazo, muñeca (atrás y al costado), hombro arriba y dedos
const [ELBOW, ROLL, FLEX, SIDE, LIFT, FINGERS, N] = [3, 4, 5, 6, 7, 8, 22];
const HINGE = V(0.608, 0.403, -0.684).normalize(); // para dónde dobla el pulgar
const FAN = [-1, -0.25, 0.35, 1]; // qué parte del abanico le toca a cada dedo

function createArm(vrm, side) {
  const s = side === 'left' ? 1 : -1, bone = n => vrm.humanoid.getNormalizedBoneNode(side + n);
  const [shoulder, upper, lower, hand] = ['Shoulder', 'UpperArm', 'LowerArm', 'Hand'].map(bone);
  const fingers = ['Index', 'Middle', 'Ring', 'Little'].map(f => ['Proximal', 'Intermediate', 'Distal'].map(j => bone(f + j)));
  const thumb = ['Metacarpal', 'Proximal', 'Distal'].map(j => bone('Thumb' + j));
  const S = shoulder.position.clone().add(upper.position), L1 = lower.position.length(), L2 = hand.position.length(), chest = V();
  S.x *= s; // toda la cuenta va como brazo izquierdo y se espeja al escribir los huesos
  for (let o = vrm.humanoid.getNormalizedBoneNode('upperChest'); o; o = o.parent) chest.add(o.position);
  const m = new THREE.Matrix4(), basis = (a, b, c) => Q().setFromRotationMatrix(m.makeBasis(a, b, c));
  const turn = (axis, a, out = Q()) => out.setFromAxisAngle(axis, a);
  const spin = (x, y, z, out) => { const a = hypot(x, y, z), k = a < 1e-6 ? 0.5 : sin(a / 2) / a; return out.set(x * k, y * k, z * k, Math.cos(a / 2)); };
  const spinOf = q => { const n = hypot(q.x, q.y, q.z), k = n < 1e-6 ? 2 : 2 * atan2(n, abs(q.w)) / n; return V(q.x, q.y, q.z).multiplyScalar(q.w < 0 ? -k : k); };

  // De la pose a los ángulos. Con la mano en su lugar, el codo todavía puede ir más afuera o más adentro: va donde menos se fuerza la muñeca
  let home = null;
  const solve = ([at, dir, palm, shape, lift = 0]) => {
    const to = V(...at).sub(chest).sub(S), far = min(to.length(), (L1 + L2) * 0.985), u = to.normalize(), a = (L1 * L1 + far * far - L2 * L2) / (2 * far);
    const d = V(...dir).normalize(), n = V(...palm).addScaledVector(d, -V(...palm).dot(d)).normalize(), pole = V(0.35, -1, -0.35), facing = basis(d, n.clone().negate(), n.clone().cross(d));
    pole.addScaledVector(u, -pole.dot(u)).normalize();
    let best = null;
    for (let turned = -1; turned <= 1.001; turned += 0.05) {
      const x = u.clone().multiplyScalar(a).addScaledVector(pole.clone().applyAxisAngle(u, turned), sqrt(max(0, L1 * L1 - a * a))).divideScalar(L1); // del hombro al codo
      const f = u.clone().multiplyScalar(far).addScaledVector(x, -L1).normalize(), z = f.clone().addScaledVector(x, -f.dot(x)).normalize(); // del codo a la muñeca
      const arm = basis(x, z.clone().cross(x), z), bend = acos(clamp(x.dot(f), -1, 1));
      const rest = arm.clone().multiply(turn(Y, -bend)).invert().multiply(facing); // la mano vista desde el antebrazo sin girar
      let roll = 2 * atan2(rest.x, rest.w);
      roll -= Math.round(roll / (2 * PI)) * 2 * PI;
      const wrist = spinOf(turn(X, -roll).multiply(rest));
      const elbow = S.x + x.x * L1, forced = (roll / 1.35) ** 4 + (wrist.z / 0.95) ** 4 + (wrist.y / (wrist.y < 0 ? 0.3 : 0.45)) ** 4 + turned * turned + max(0, 0.15 - elbow) * 60 + max(0, -0.07 - x.z * L1) * 60;
      if (!best || forced < best.forced) best = { forced, arm, bend, roll, wrist };
    }
    const { arm, bend, roll, wrist } = best;
    home ??= arm.clone(); // la primera pose es el descanso
    const c = Float64Array.of(...spinOf(home.clone().invert().multiply(arm)), bend, clamp(roll, -1.45, 1.45), clamp(wrist.z, -1.05, 1), clamp(wrist.y, -0.35, 0.5), lift, ...SHAPES[shape]);
    c.raw = [roll, wrist.z, wrist.y];
    return c;
  };

  const hang = (bend, inward = 0) => Float64Array.of(...spinOf(home.clone().invert().multiply(turn(Z, -1.25)).multiply(turn(X, inward))), bend, 0, 0, 0, 0, ...SHAPES.relax); // el brazo colgando (REST en vrm.js)

  const arm = Q(), fore = Q(), wrist = Q(), q = Q(), r = Q(), at = V(), dir = V(), tip = V(), ball = V(), speed = V(), palm = V(), axis = V();
  const put = (node, to, w) => { if (node) node.quaternion.slerp(s < 0 ? r.set(to.x, -to.y, -to.z, to.w) : r.copy(to), w); };
  let loose = false;
  // De los ángulos a los huesos, con peso w sobre lo que ya tenían. La mano va suelta: se atrasa cuando el brazo arranca y se pasa cuando frena
  const write = (c, w, dt) => {
    if (w <= 0) { loose = false; return; }
    spin(c[0], c[1], c[2], arm).premultiply(home);
    fore.copy(arm).multiply(turn(Y, -c[ELBOW], q)).multiply(turn(X, c[ROLL], q));
    spin(0, c[SIDE], c[FLEX], wrist);
    q.multiplyQuaternions(fore, wrist);
    at.copy(X).applyQuaternion(arm).multiplyScalar(L1).addScaledVector(dir.copy(X).applyQuaternion(fore), L2);
    dir.copy(X).applyQuaternion(q); palm.copy(Y).applyQuaternion(q).negate(); tip.copy(at).addScaledVector(dir, 0.09);
    if (!loose) { ball.copy(tip); speed.set(0, 0, 0); loose = true; }
    if (dt > 0) {
      const f = 2 * PI * 7, d = 1 + 0.9 * f * dt + f * f * dt * dt;
      speed.addScaledVector(tip, f * f * dt).addScaledVector(ball, -f * f * dt).divideScalar(d);
      ball.addScaledVector(speed, dt);
    }
    const drag = clamp(tip.sub(ball).dot(palm) * -7, -0.15, 0.3); // los dedos también
    tip.copy(ball).sub(at).normalize();
    const a = min(dir.angleTo(tip), 0.35);
    if (a > 1e-5) { axis.crossVectors(dir, tip).normalize().applyQuaternion(q.invert()); wrist.multiply(turn(axis, a, q)); }

    shoulder.quaternion.premultiply(turn(Z, s * c[LIFT] * w, q));
    if (s < 0) arm.set(arm.x, -arm.y, -arm.z, arm.w); // el brazo conserva su dirección aunque suba el hombro
    arm.premultiply(q.copy(shoulder.quaternion).invert());
    upper.quaternion.slerp(arm, w);
    put(lower, turn(Y, -c[ELBOW], q).multiply(turn(X, c[ROLL], arm)), w);
    put(hand, wrist, w);
    fingers.forEach(([a, b, e], i) => {
      const k = c[FINGERS + i] + drag, p = c[FINGERS + 4 + i] + drag * 0.6;
      put(a, turn(Y, FAN[i] * c[FINGERS + 8], q).multiply(turn(Z, -k, arm)), w);
      put(b, turn(Z, -p, q), w);
      put(e, turn(Z, -0.65 * p, q), w); // la última falange se dobla con la del medio
    });
    put(thumb[0], spin(c[FINGERS + 9], c[FINGERS + 10], c[FINGERS + 11], q), w);
    put(thumb[1], turn(HINGE, c[FINGERS + 12], q), w);
    put(thumb[2], turn(HINGE, c[FINGERS + 13], q), w);
  };
  return { solve, write, hang };
}

const LAG = Array.from({ length: N }, (_, i) => i < ROLL || i === LIFT ? 0 : i === ROLL ? 0.02 : i < LIFT ? 0.04 : 0.06); // el movimiento sale del hombro y llega último a los dedos
const [HZ, DAMP] = [[5.5, 5.5, 5.5, 5, 4.5, 4, 4, 4], [0.9, 0.9, 0.9, 0.8, 0.75, 0.55, 0.6, 1]].map((a, k) => Array.from({ length: N }, (_, i) => a[i] ?? [4.5, 0.65][k]));
const TAP = Float64Array.from({ length: N }, (_, i) => i === ELBOW ? 0.45 : i === FLEX ? 0.7 : i >= FINGERS && i < FINGERS + 8 ? -0.25 : 0); // el golpecito desde el descanso: sube el antebrazo y la muñeca y los suelta
const AHEAD = 0.05; // lo que tardan esos resortes
const ease = u => { u = clamp(u, 0, 1); return u * u * u * (10 - 15 * u + 6 * u * u); }; // así acelera y frena una mano de verdad

// run(dt, hablando, otro gesto en marcha, { text, eta: letra → segundos que faltan }) → lo que acompaña la cabeza
export function createTalkHands(vrm) {
  const arms = ['left', 'right'].map(side => {
    const arm = createArm(vrm, side), ready = arm.solve(POSES.ready);
    return { ...arm, down: arm.hang(0.2), fold: arm.hang(1.3, 0.35), base: ready.slice(), keys: [], x: ready.slice(), v: new Float64Array(N), out: new Float64Array(N), up: [{ t0: -1, t1: 0, u: 0 }], tap: { T: -9, k: 0 }, lift: TAP, end: 0, idle: true, seed: random() * 9 };
  });
  const head = [0, 0, 0], headV = [0, 0, 0], none = [0, 0, 0];
  let now = 0, speech = null, queue = [], nod = none, shake = 0, nodAt = 0, nodEnd = 0, began = 0, quiet = 0, lead = [];
  const weight = a => a.up.reduce((u, k) => u + (k.u - u) * ease((now - k.t0) / (k.t1 - k.t0)), 0);
  const raise = (a, u, secs, wait = 0) => { if (a.up[a.up.length - 1].u !== u) a.up.push({ t0: now + wait, t1: now + wait + secs, u }); };
  // sube y baja por delante del cuerpo, doblando el codo: fundir directo con el brazo colgando lo abre para el costado
  const wake = a => { if (weight(a) < 0.02) { a.keys = [{ t0: now, t1: now + 0.35, c: a.fold }]; a.base = a.down; a.x.set(a.down); a.v.fill(0); } raise(a, 1, 0.3); a.idle = false; };
  const drop = a => { a.keys.push({ t0: now, t1: now + 0.5, c: a.fold }, { t0: now + 0.2, t1: now + 0.8, c: a.down }); raise(a, 0, 0.4, 0.6); a.idle = true; }; // primero cae el codo y después la mano
  const go = (a, pose, t0, t1, sway) => { const c = a.solve(pose); a.keys.push({ t0, t1, c, sway }); return c; };
  // nunca dos veces igual: la mano cae un poco más acá o más allá
  const vary = name => { const [at, dir, palm, ...rest] = POSES[name], r = k => v => v + (random() - 0.5) * k; return [at.map(r(0.018)), dir.map(r(0.14)), palm.map(r(0.14)), ...rest]; };
  const launch = ({ move, side }, left, fresh) => {
    const t = now + max(left, 0.3) - AHEAD;
    const echo = a => { if (!a.idle && a.rested) a.tap = { T: t + 0.05, k: 0.2 + random() * 0.2 }; }; // la mano que descansa acompaña cada golpe de la otra, más chico y apenas después
    if (move === 'tap') return arms.forEach(a => { if (!lead.includes(a)) return echo(a); if (a.idle) return; a.tap = { T: t, k: 0.3 + random() * 0.2 }; if (!a.rested) a.end = max(a.end, t + 0.35); });
    const { hands = 1, from, to, sway, stroke = 0.24, hold = 0.6, head: tilt = none, shake: no = 0 } = MOVES[move];
    lead = hands === 2 ? arms : [arms[side]];
    arms.forEach((a, i) => {
      if (hands === 1 && i !== side) { // la otra a veces acompaña desde la panza
        if (fresh && random() < 0.6) { wake(a); go(a, vary('ready'), now, t); a.lift = TAP; a.rested = true; a.end = t; } else if (!a.idle && a.rested && random() < 0.5) go(a, vary(random() < 0.6 ? 'ready' : 'near'), now, t + 0.1);
        return echo(a);
      }
      const late = i === side ? 0 : 0.03 + random() * 0.05, T = t + late; // la otra mano llega apenas después
      wake(a);
      const spot = vary(to), at = v => v.map((e, k) => e + (spot[0][k] - POSES[to][0][k]));
      const start = from && go(a, vary(from), now, T - stroke + 0.06);
      const s = sway && { to: [sway[0], sway[3]].map(n => n && a.solve([at(POSES[n][0]), ...POSES[n].slice(1)])), hz: sway[1], secs: sway[2] / sway[1], T };
      const end = go(a, spot, from ? T - stroke : now, T, s);
      a.lift = (start || s.to[0]).map((v, c) => v - end[c]); // los golpecitos que sigan repiten en chico este mismo golpe
      a.end = T + max(hold, s ? s.secs : 0); a.rested = false;
    });
    nod = tilt; shake = no; nodAt = t - 0.15; nodEnd = t + 0.7;
  };

  return (dt, talking, busy, said) => {
    now += dt;
    if (said !== speech) { speech = said; queue = said ? planGestures(said.text) : []; began = now; }
    const on = talking && !busy && speech;
    quiet = on ? 0 : quiet + dt;
    if (on) for (;;) {
      const next = queue[0], left = next ? speech.eta(next.at) : 9, fresh = arms.every(a => a.idle);
      if (left > (fresh ? 0.62 : 0.52)) break;
      queue.shift();
      if (left > 0.16 || (now - began < 0.5 && left > -0.35)) { launch(next, left, fresh); break; } // si ya pasó, no lo hace; «hola» recién empieza y puede llegar tarde
    }
    arms.forEach((a, i) => {
      const u = weight(a);
      while (a.up.length > 1 && now >= a.up[1].t1) a.up.shift();
      if (busy) { if (a.up[a.up.length - 1].u) { raise(a, 0, 0.45); a.idle = true; } } else if (!a.idle && now > a.end) {
        // ¿cuánto falta para que esta mano vuelva a hacer algo? Si es poco, espera en el aire; si no, baja a la panza, y si no hay nada más, cuelga
        const next = on && queue.find(q => q.side === i || MOVES[q.move]?.hands === 2), wait = next ? speech.eta(next.at) - 0.55 : 9;
        if (!on ? quiet > (lead.includes(a) ? 0.4 : 0.25) + a.seed * 0.04 : wait > 4 && now > a.end + 1.6) drop(a); // nunca las dos juntas
        else if (!a.rested && wait > 0.5) { go(a, vary(wait > 1.7 ? 'ready' : 'near'), now, now + 0.6); a.lift = TAP; a.rested = true; }
      }
      if (u <= 0) return a.write(a.x, 0, dt);
      // las poses se encadenan: cada una se funde sobre la anterior
      const last = a.keys.findLastIndex(k => now > k.t1 + 0.06 && !(k.sway && now < k.sway.T + k.sway.secs + 0.06));
      if (last >= 0) { a.base = a.keys[last].c; a.keys.splice(0, last + 1); }
      const busyHand = a.keys.length ? 0 : 1;
      a.hold = (a.hold ?? 0) + (busyHand - (a.hold ?? 0)) * min(1, dt * 8);
      for (let c = 0; c < N; c++) {
        let y = a.base[c];
        for (const k of a.keys) {
          let to = k.c[c];
          if (k.sway) {
            const s = now - LAG[c] - k.sway.T, w = 2 * PI * k.sway.hz * s;
            if (s > 0 && s < k.sway.secs) { to += (k.sway.to[0][c] - k.c[c]) * (1 - Math.cos(w)) / 2; if (k.sway.to[1]) to += (k.sway.to[1][c] - k.c[c]) * sin(w); }
          }
          y += (to - y) * ease((now - LAG[c] - k.t0) / (k.t1 - k.t0));
        }
        const t = now - LAG[c] - a.tap.T;
        if (t < 0.1) y += a.lift[c] * a.tap.k * ease((t + 0.34) / 0.19) * (1 - ease((t + 0.15) / 0.15));
        if (c >= ROLL && c !== LIFT) y += a.hold * 0.03 * (sin(now * (1.1 + 0.13 * (c % 5)) + a.seed + c) + sin(now * (1.9 + 0.11 * (c % 4)) + a.seed * 2 + c * 2)); // nadie sostiene la mano quieta del todo
        const w = 2 * PI * HZ[c];
        a.v[c] = (a.v[c] + w * w * dt * (y - a.x[c])) / (1 + 2 * DAMP[c] * w * dt + w * w * dt * dt);
        a.x[c] += a.v[c] * dt;
      }
      a.write(a.x, u, dt);
    });
    const live = !busy && now > nodAt && now < nodEnd;
    for (let i = 0; i < 3; i++) {
      const to = live ? nod[i] + (i === 1 ? shake * sin((now - nodAt) * 2 * PI * 2) : 0) : 0;
      headV[i] = (headV[i] + 170 * dt * (to - head[i])) / (1 + 20 * dt + 170 * dt * dt); head[i] += headV[i] * dt;
    }
    return head;
  };
}

export { POSES, createArm };
