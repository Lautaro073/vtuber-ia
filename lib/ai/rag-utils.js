// Utilidades puras para limpieza de nombres/prefijos, RAG relevante y protección del aprendizaje.

const STOPWORDS = new Set([
  "hola", "holaa", "holaaa", "buenas", "buenos", "dias", "tardes", "noches", "chau", "adios",
  "que", "como", "cuando", "donde", "quien", "cual", "cuales", "para", "por", "con", "sin",
  "una", "uno", "unos", "unas", "los", "las", "del", "eso", "esa", "ese", "esto", "esta", "este",
  "pero", "porque", "aunque", "sino", "entonces", "tambien", "ademas", "igual", "solo", "sola",
  "jaja", "jajaja", "jajajaja", "jeje", "jsjs", "lmao", "omg", "wtf", "bro", "che", "vos", "sos",
  "eres", "soy", "son", "esta", "estas", "estan", "estoy", "estamos", "hay", "ser", "era", "fue", "van", "voy", "ver", "dar", "decir", "dijo", "dice",
  "hace", "hacer", "hizo", "tiene", "tener", "tengo", "puede", "puedo", "puedes", "quiere", "quiero",
  "muy", "mas", "menos", "bien", "mal", "todo", "toda", "todos", "todas", "nada", "algo", "alguien",
  "aqui", "aca", "ahi", "alla", "hoy", "ayer", "ahora", "despues", "antes", "siempre", "nunca",
  "funciona", "sirve", "pasa", "paso", "cosa", "cosas", "tema", "algo", "nyra", "nira", "mira",
  // verbos de pregunta: "¿tenés novio?" traía "TENES QUE ODIAR A ITAMI", "¿te gusta el té?" cualquier "me gusta"
  "tenes", "tienes", "gusta", "gustan", "gusto", "opinas", "opinion", "pensas", "piensas", "sabes", "conoces", "jugas", "juegas",
  "queres", "quieres", "podes", "decis", "dices", "crees", "parece", "haces", "haciendo",
]);

export function normalizeText(text) {
  return String(text || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

export function tokenizeRelevant(text) {
  return normalizeText(text)
    .replace(/[^\w\s]/g, " ")
    .split(/\s+/)
    .filter(w => w.length > 2 && !STOPWORDS.has(w) && !/^\d+$/.test(w));
}

export function dropLeadingName(text, name) {
  let out = String(text || "").trim();
  if (!name) return out;
  const escaped = String(name).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const n = `(?<![\\p{L}@])@?${escaped}(?![\\p{L}\\d])`;
  const leadRe = new RegExp(`^\\s*${n}[\\s,:;!…-]+`, "iu");
  while (leadRe.test(out)) out = out.replace(leadRe, "");
  return out
    .replace(new RegExp(`,\\s*${n}\\s*,`, "giu"), ",")
    .replace(new RegExp(`,\\s*${n}(?![\\p{L}\\d])`, "giu"), "")
    .replace(new RegExp(`${n}\\s*,\\s*`, "giu"), "")
    .replace(/^[\s,;:-]+/, "")
    .replace(/,\s*,+/g, ",")
    .trim()
    .replace(/^\p{Ll}/u, c => c.toUpperCase());
}

const CONTAMINATED_RE = /<sys>|<\/sys>|\[(?:INVITACI[OÓ]N|META\s+CUMPLIDA|ALERTA|LIVE\s+TRANQUILO|ENCUESTA|AGENDA|MINECRAFT|TRIBUNAL|PERSONAJE|CONTEXTO|RESPOND[EÉ]\s+SOLO)|@\w+\s*\(chat\)\s*:|NYRA\s*\((?:al directo|al grupo)\)\s*:|,\s*,|como (?:una )?ia\b|modelo de lenguaje|blocked by gemini/i;
const SELF_HARM_RESP_RE = /(?<!\p{L})(?:ata[uú]d|disfrazar de muerto|matate|morite|suicid\p{L}*)(?!\p{L})/iu;
const SENSITIVE_QUERY_RE = /(?<!\p{L})(?:suicid\p{L}*|matarme|morirme|quitarme la vida|autolesi\p{L}*|cortarme|kurt cobain|no quiero vivir|jud[ií]os?|musulman\p{L}*|negros?|gays?|trans)(?!\p{L})/iu;
const FACTUAL_TECH_QUERY_RE = /(?<!\p{L})(?:c[oó]mo funciona|explic[aá]|demostr[aá]|teor[ií]a|f[ií]sica|matem[aá]tica|acelerador|part[ií]culas|0[,.]999|programaci[oó]n|algoritmo|c[oó]digo|ecuaci[oó]n|qu[eé] es un[ao]?)(?!\p{L})/iu;

export function isSensitiveQuery(query) {
  return SENSITIVE_QUERY_RE.test(String(query || ""));
}

export function isFactualOrTechnicalQuery(query) {
  return FACTUAL_TECH_QUERY_RE.test(String(query || ""));
}

export function isSafeToRetrieve(chunk, query = "", { isChatLearning = false } = {}) {
  const text = String(chunk?.text || "");
  if (!text) return false;
  const nyraPart = isChatLearning ? (text.split("\nNYRA:")[1] || "") : text;
  if (CONTAMINATED_RE.test(nyraPart) || CONTAMINATED_RE.test(text)) return false;
  if (isSensitiveQuery(query) && (SELF_HARM_RESP_RE.test(text) || isChatLearning)) return false;
  // Las charlas pasadas sirven para recordar preferencias/relaciones, no como autoridad factual/técnica
  if (isChatLearning && isFactualOrTechnicalQuery(query)) return false;
  return true;
}

export function searchRankedChunks(chunks, query, {
  topK = 3,
  minScore = 0.25,
  currentUsername = null,
  filterFn = null,
  isChatLearning = false,
} = {}) {
  if (!Array.isArray(chunks) || chunks.length === 0) return [];
  const qTokens = tokenizeRelevant(query);
  if (qTokens.length === 0) return [];

  const minMatched = qTokens.length >= 3 ? 2 : 1;
  const N = chunks.length;
  const normalizedChunks = chunks.map(c => ({
    chunk: c,
    tokens: tokenizeRelevant(c.text),
  }));
  const dfs = new Map(qTokens.map(qt => [
    qt,
    normalizedChunks.filter(x => x.tokens.includes(qt)).length,
  ]));

  const currentUserLower = currentUsername ? String(currentUsername).toLowerCase() : null;
  // BM25: antes el puntaje se dividía por el largo del texto y lo largo (una web, una guía) nunca aparecía
  const avgLen = normalizedChunks.reduce((s, x) => s + x.tokens.length, 0) / N || 1;
  const K1 = 1.2, B = 0.75;
  const scored = [];
  for (const { chunk, tokens } of normalizedChunks) {
    if (!isSafeToRetrieve(chunk, query, { isChatLearning })) continue;
    if (filterFn && !filterFn(chunk)) continue;
    if (tokens.length === 0) continue;
    const tf = {};
    for (const t of tokens) tf[t] = (tf[t] || 0) + 1;

    let score = 0;
    let matchedTerms = 0;
    for (const qt of qTokens) {
      if (tf[qt]) {
        matchedTerms++;
        const df = dfs.get(qt) || 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        score += idf * (tf[qt] * (K1 + 1)) / (tf[qt] + K1 * (1 - B + B * tokens.length / avgLen));
      }
    }
    if (matchedTerms < minMatched || score < minScore) continue;

    if (currentUserLower && chunk.username) {
      const u = String(chunk.username).toLowerCase();
      if (u === currentUserLower) score *= 1.6;
      else if (u !== "panel" && u !== "streamer") score *= 0.65;
    }
    if (score >= minScore) scored.push({ ...chunk, score });
  }

  scored.sort((a, b) => b.score - a.score);
  const seen = new Set();
  const out = [];
  for (const item of scored) {
    const sig = normalizeText(item.text).slice(0, 60);
    if (seen.has(sig)) continue;
    seen.add(sig);
    out.push(item);
    if (out.length >= topK) break;
  }
  return out;
}

export function formatChatLearningContext(chunks, currentUsername = null) {
  const cur = currentUsername ? String(currentUsername).toLowerCase() : null;
  return chunks.map(c => {
    const [uPart, ...nParts] = String(c.text || "").split("\nNYRA:");
    const asked = uPart.replace(/^@[^:]+:\s*/, "").trim();
    const replied = nParts.join(" ").replace(/^@[\w.-]+,\s*/i, "").trim();
    const isSame = cur && String(c.username || "").toLowerCase() === cur;
    if (!replied) return `- ${uPart.trim()}`;
    return isSame
      ? `- Antes, sobre "${asked}", le respondiste a este mismo viewer: "${replied}"`
      : `- Contexto de charla previa en el stream (con @${c.username} sobre "${asked}"): comentaste "${replied}"`;
  });
}

export function trimAtBoundary(text, maxLen = 220) {
  const s = String(text || "").replace(/\s+/g, " ").trim();
  if (s.length <= maxLen) return s;
  const slice = s.slice(0, maxLen);
  const lastStop = Math.max(slice.lastIndexOf(". "), slice.lastIndexOf("! "), slice.lastIndexOf("? "));
  if (lastStop >= Math.floor(maxLen * 0.55)) return slice.slice(0, lastStop + 1).trim();
  const lastSpace = slice.lastIndexOf(" ");
  return (lastSpace > 40 ? slice.slice(0, lastSpace) : slice).trim();
}

// Respuestas de modelos viejos que no son NYRA ("¿Cómo puedo asistirte hoy?", "como soy una inteligencia artificial...") o texto pegado sin espacios ("fufu~" sí es de ella)
export const STALE_REPLY_RE = /asistirte|ayudarte hoy|como asistente|programa asistente|como (?:una|soy una) (?:ia|inteligencia)|no tengo (?:emociones|opiniones|preferencias)|NYRA:\s*NYRA:|\p{L}{25,}/iu;
// Menús y pies de página que quedan al pegar una web entera
const WEB_JUNK_RE = /ir al contenido|men[uú] principal|navegaci[oó]n|alternar|ver historial|apariencia|jump to content|main menu|sidebar|edit links|view history|newsletter|ver todos los resultados|herramientas|iniciar sesi[oó]n|follow following/gi;

// Texto útil de una página: el <main>/<article> si hay, sin menús, entidades HTML ni marcas de cita "[ 12 ]"
export function cleanWebText(html) {
  const s = String(html || "");
  const main = s.match(/<(main|article)\b[\s\S]*?<\/\1>/i)?.[0] || s;
  return decodeEntities(main
    .replace(/<(script|style|noscript|nav|header|footer|aside|form|svg)\b[\s\S]*?<\/\1>/gi, " ")
    .replace(/<[^>]+>/g, " "))
    .replace(/\[\s*(?:\d+|editar|edit|cita requerida|page needed)\s*\]/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

function decodeEntities(t) {
  const named = { amp: "&", quot: '"', apos: "'", lt: "<", gt: ">", nbsp: " ", copy: "©" };
  return t.replace(/&(#x[\da-f]+|#\d+|\w+);/gi, (m, e) => {
    if (e[0] === "#") { const c = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : +e.slice(1); return c === 8203 ? "" : String.fromCodePoint(c); }
    return named[e.toLowerCase()] ?? m;
  });
}

// Un chunk de web que es casi todo menú, lista de idiomas o bibliografía no sirve como dato
export function isJunkWebChunk(text) {
  const t = String(text || "");
  if (t.length < 60) return true;
  if ((t.match(WEB_JUNK_RE) || []).length >= 3) return true;
  const letters = t.match(/\p{L}/gu) || [];
  const nonLatin = letters.filter(c => !/\p{Script=Latin}/u.test(c)).length;
  return letters.length > 0 && nonLatin / letters.length > 0.15;
}

export function isCleanForLearning(userMsg, nyraMsg) {
  const u = String(userMsg || "").trim();
  const n = String(nyraMsg || "").trim();
  if (!u || !n || n === "..." || !/\p{L}/u.test(n)) return false;
  if (CONTAMINATED_RE.test(n) || STALE_REPLY_RE.test(n)) return false;
  if (isSensitiveQuery(u) && SELF_HARM_RESP_RE.test(n)) return false;
  return true;
}
