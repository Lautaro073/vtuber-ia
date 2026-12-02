// Odio: lo que puede costar una suspensión de LIVE por "discurso de odio".
// Pasó: NYRA leyó en voz alta a "@putos_negros_knger_knger" (tres veces) y TikTok suspendió el LIVE.
// Se usa en dos lados: lo que entra del chat (no se muestra ni se responde) y lo que dice NYRA (se borra antes de hablar).

const LEET = { 0: "o", 1: "i", 3: "e", 4: "a", 5: "s", 7: "t", 8: "b", "@": "a", $: "s", "!": "i", "|": "i" };
const plain = s => String(s || "").toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "")
  .replace(/[013457@$!|8]/g, c => LEET[c]);
// para nombres de usuario: todo junto, sin separadores ("putos_negros" → "putosnegros")
const squash = s => plain(s).replace(/[^a-zñ]/g, "");

// Insultos de odio en sí mismos (no dependen del contexto)
const SLUR = /n+i+g+(?:e+r+(?!ia)|a+|u+h)|n+i+g+r(?!ia)|kn+g+e+r|negrata|sudaca|maric[oó]n|marica|travuco|trolo|sieg ?heil|heil ?hitler|1488|white ?power|judenrein|untermensch/;
// Lo mismo que SLUR + la regla de grupo e insulto, en palabras para mostrar en el panel (si cambia SLUR, actualizar acá)
export const BUILTIN_TERMS = ["n-word y variantes (también con números o letras sueltas)", "knger", "negrata", "sudaca", "maricón", "marica",
  "travuco", "trolo", "sieg heil", "heil hitler", "1488", "white power", "un grupo + un insulto (ej.: «negros de mierda», «judíos al horno», «mueran los gays»)",
  "nombres de usuario con esos insultos (los lee como «alguien»)"];
// Grupos (origen, etnia, religión, orientación, identidad)
const GROUP = /negr[oa]s?|morochos?|judi[oa]s?|jud[ií]os?|musulman[ae]s?|moros?|arabes?|gays?|putos|maric|trol[oa]s?|lesbianas?|travestis?|trans|bolivian[oa]s?|bolitas?|paraguay[oa]s?|paraguas|peruan[oa]s?|peruchos?|chin[oa]s?|indi[oa]s?|viller[oa]s?|gitan[oa]s?|mapuches?|inmigrantes?/;
// Desprecio o violencia
const INSULT = /de mierda|asqueros[oa]s?|sucios?|malditos?|basura|mueran|muerte a|matar(?:los)? a|exterminar|al horno|a los hornos|hornos para|me dan asco|dan asco|odio a|fuera los|putos?|putas?|mugrosos?|inferiores?|plaga/;

const GROUP_WORD = new RegExp(`^(?:${GROUP.source})$`); // palabra entera: "trans" no es "transmisión", "moros" no es "amorosos"
const groupNearInsult = t => {
  const words = t.split(/\s+/);
  for (let i = 0; i < words.length; i++) {
    if (!GROUP_WORD.test(words[i])) continue;
    const near = words.slice(Math.max(0, i - 4), i + 5).join(" ");
    if (INSULT.test(near.replace(words[i], " "))) return true;
  }
  return false;
};

const INSULT_GLUED = INSULT.source.replace(/ /g, ""); // "de mierda" → "demierda"
const GLUED = new RegExp(`(?:${INSULT_GLUED})(?:${GROUP.source})|(?:${GROUP.source})(?:${INSULT_GLUED})`);
// letras sueltas separadas para esquivar el filtro ("p u t o s  n e g r o s" → "putosnegros")
const spelledRuns = t => t.match(/(?:\b[a-zñ]\b\s+){3,}\b[a-zñ]\b/g) || [];

// ¿Hay odio en este texto (mensaje, frase de NYRA)?
export function hasHate(text) {
  const t = plain(text).replace(/[^a-zñ0-9 ]+/g, " ");
  return /\b1488\b/.test(String(text)) || SLUR.test(t) || SLUR.test(t.replace(/\s+/g, "")) || groupNearInsult(t)
    || spelledRuns(t).some(r => { const s = r.replace(/\s+/g, ""); return SLUR.test(s) || GLUED.test(s); });
}

// Palabrotas que no conviene leer en voz alta dentro de un nombre de usuario
const PROFANE_NAME = /put[oa]|mierda|culo|verga|pija|concha|chot[oa]|malparid|hijuep|pendej|cabron|fuck|bitch|whore|cunt/;

// ¿Este nombre de usuario se puede decir en voz alta?
export function isOffensiveName(name) {
  const s = squash(name);
  return SLUR.test(s) || (GROUP.test(s) && INSULT.test(s.replace(GROUP, " "))) || PROFANE_NAME.test(s);
}

// Limpia lo que va a decir NYRA: nombres ofensivos → "alguien"; frases de odio → se sacan
export function scrubHate(text) {
  let out = String(text || "").replace(/@([\w.]+)/g, (m, n) => (isOffensiveName(n) ? "alguien" : m));
  // shortcut: saca la oración entera con odio (no intenta reescribirla); si crece la lista, pasar a un clasificador
  out = out.split(/(?<=[.!?…])\s+/).filter(s => !hasHate(s)).join(" ");
  return out.replace(/^alguien,\s*/i, "Che, ").replace(/\s{2,}/g, " ").trim();
}
