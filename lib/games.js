// Juegos del directo: el azar y las respuestas los pone el server; NYRA solo los relata.
// (Si los decidiera el modelo, inventaría el número del dado o "acertaría" la trivia por su cuenta.)

const pick = a => a[Math.floor(Math.random() * a.length)];
const norm = s => ` ${String(s || "").toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-z0-9ñ]+/g, " ").trim()} `;

// ── Dados ─────────────────────────────────────────────────────────────────────
const DICE_RE = /(?<!\p{L})(?:tir[aá]|tirame|tirate|tiremos|lanz[aá]|revole[aá])(?!\p{L})[^.?!]{0,25}\bdados?\b|\bd(?:4|6|8|10|12|20|100)\b/iu; // \b no ve la á
export function diceNote(text) {
  const t = String(text || "");
  if (!DICE_RE.test(t)) return "";
  const sides = Number(t.match(/\bd(4|6|8|10|12|20|100)\b/i)?.[1] || 6);
  const count = /\b(?:dos|2)\s+dados\b/i.test(t) ? 2 : 1;
  const rolls = Array.from({ length: count }, () => 1 + Math.floor(Math.random() * sides));
  const got = count > 1 ? `${rolls.join(" y ")} (total ${rolls[0] + rolls[1]})` : `${rolls[0]}`;
  return ` Pidió tirar ${count > 1 ? "dos dados" : "un dado"} de ${sides} caras: el dado del directo ya lo tiraste y salió ${got}. Anunciá ese resultado exacto (no inventes otro) y no digas que no tirás dados: sí podés.`;
}

// ── Ruleta (sin apuestas: lo que sale lo hace NYRA) ─────────────────────────────
const ROULETTE_RE = /\bruleta\b(?!\s+rusa)/i;
const ROULETTE = [
  "tirá tu opinión más polémica sobre algo que se habló en el chat",
  "contá una anécdota vergonzosa tuya",
  "hacele un roast suave al viewer que pidió la ruleta (nada de físico, origen ni identidad)",
  "confesá qué viewer del chat te cae mejor hoy y por qué",
  "decile algo lindo al chat, de verdad y sin ironía (te cuesta, se tiene que notar)",
  "dictá sentencia como jueza sobre el último tema del chat",
  "elegí un lado sobre la pizza con ananá y defendelo a muerte",
  "contá qué harías si fueras humana por un día",
  "rankeá del 1 al 10 el nivel de caos del chat de hoy y explicá la nota",
  "inventá un apodo para el streamer y explicá por qué se lo merece",
];
export function rouletteNote(text) {
  if (!ROULETTE_RE.test(String(text || ""))) return "";
  return ` Pidió girar la ruleta: ya giró y salió «${pick(ROULETTE)}». Anunciá lo que salió y hacelo ahora mismo, con tu estilo (sí podés jugar a la ruleta).`;
}

// ── Trivia: pregunta al chat, gana el primero que escribe la respuesta ─────────
export const TRIVIA_RE = /\btrivia\b/i;
export const TRIVIA = [
  { q: "¿Cuántas patas tiene una araña?", a: ["8", "ocho"], lvl: 1 },
  { q: "¿Cuál es el planeta más grande del sistema solar?", a: ["Júpiter"], lvl: 1 },
  { q: "¿En qué país están las pirámides de Giza?", a: ["Egipto"], lvl: 1 },
  { q: "¿Cuál es el océano más grande del mundo?", a: ["Pacífico"], lvl: 1 },
  { q: "¿Cuántos jugadores tiene un equipo de fútbol en la cancha?", a: ["11", "once"], lvl: 1 },
  { q: "¿Qué gas respiran las plantas para hacer la fotosíntesis?", a: ["dióxido de carbono", "co2"], lvl: 2 },
  { q: "¿Cuál es el metal más caro entre oro, plata y cobre?", a: ["oro"], lvl: 1 },
  { q: "¿Cuántos lados tiene un hexágono?", a: ["6", "seis"], lvl: 1 },
  { q: "¿Cuál es la capital de Japón?", a: ["tokio", "tokyo"], lvl: 1 },
  { q: "¿Qué animal es Sonic?", a: ["erizo"], lvl: 1 },
  { q: "¿De qué color es el fantasma Blinky en Pac-Man?", a: ["rojo"], lvl: 2 },
  { q: "¿Cómo se llama el hermano de Mario?", a: ["luigi"], lvl: 1 },
  { q: "¿Qué juego tiene creepers, zombies y bloques?", a: ["minecraft"], lvl: 1 },
  { q: "¿Cuál es el Pokémon número 25 de la Pokédex?", a: ["pikachu"], lvl: 2 },
  { q: "En League of Legends, ¿cómo se llama el monstruo gigante del río de arriba que da el buff violeta?", a: ["Barón Nashor", "baron", "nashor"], lvl: 3 },
  { q: "¿Cuántas copas del mundo ganó Argentina?", a: ["3", "tres"], lvl: 2 },
  { q: "¿Cuál es el río más ancho del mundo, que separa Argentina de Uruguay?", a: ["Río de la Plata", "de la plata"], lvl: 2 },
  { q: "¿Cuál es la montaña más alta de América?", a: ["aconcagua"], lvl: 2 },
  { q: "¿Qué hueso es el más largo del cuerpo humano?", a: ["fémur"], lvl: 2 },
  { q: "¿Cuántos minutos tiene un día?", a: ["1440"], lvl: 3 },
  { q: "¿Qué instrumento tiene teclas blancas y negras?", a: ["piano"], lvl: 1 },
  { q: "¿Cuál es el animal terrestre más rápido?", a: ["guepardo", "chita"], lvl: 2 },
  { q: "¿En qué continente está Marruecos?", a: ["África"], lvl: 1 },
  { q: "¿Qué planeta es conocido como el planeta rojo?", a: ["marte"], lvl: 1 },
  { q: "¿Cuántos colores tiene el arcoíris?", a: ["7", "siete"], lvl: 1 },
];
let deck = [];
export function nextTrivia() {
  if (!deck.length) deck = [...TRIVIA].sort(() => Math.random() - 0.5); // mazo: no repite hasta agotar
  return deck.pop();
}
// Dificultad adaptativa (colectiva): 3 aciertos seguidos suben, 2 fallos seguidos con chat activo bajan.
// state {lvl, hits, misses}; event "hit" | "miss" | "ignored" (nadie escribió: sin cambios). Devuelve un estado nuevo
export function nextTriviaLevel(state, event) {
  let { lvl, hits, misses } = state;
  if (event === "hit") { hits++; misses = 0; if (hits >= 3) { lvl = Math.min(3, lvl + 1); hits = 0; } }
  else if (event === "miss") { misses++; hits = 0; if (misses >= 2) { lvl = Math.max(1, lvl - 1); misses = 0; } }
  return { lvl, hits, misses };
}
// ¿El mensaje trae la respuesta? (palabra o frase entera: "8 patas" sí, "18" no)
export function isTriviaAnswer(text, trivia) {
  const t = norm(text);
  return !!trivia && trivia.a.some(ans => t.includes(norm(ans)));
}
