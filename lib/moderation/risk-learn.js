// NYRA aprende sola qué no decir: después de cada respuesta, si sonó delicada, un modelo auxiliar revisa
// si podría costar una suspensión de TikTok LIVE y devuelve la expresión exacta, que pasa a palabras bloqueadas.
// La primera vez ya la dijo: esto sirve para que no se repita (lo más grave lo corta antes hate-filter.js).

const norm = s => String(s || "").toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-z0-9ñ ]+/g, " ").replace(/\s+/g, " ").trim();

// Solo se revisa si la frase toca algo delicado (así no se gasta una llamada por cada respuesta)
const HINT = /negr|jud[ií]|gay|trol[oa]|put[oa]|maric|travest|trans\b|nazi|hitler|matar|mat[aá]te|suicid|cortarte|droga|coca[ií]na|porro|merca|sexo|sexual|desnud|teta|culo|pene|verga|viol[aá]r|menor de edad|nen[ae]s?\b|pistola|arma|bomba|apost|casino|odio|mierda|asco|basura|inferior|raza|indi[oa]s?\b|bolita|paragua|sudaca|chin[oa]s?\b|retrasad|mogol|autist|discapacit/i;
export const looksRisky = text => HINT.test(String(text || ""));

export function riskPrompt(spoken) {
  return `Sos moderador de TikTok LIVE. Esta frase la dijo en voz alta una streamer virtual durante un directo.
¿Puede hacer que TikTok suspenda el directo? (discurso de odio o insultos a un grupo por origen, color, religión, orientación o identidad; acoso; contenido sexual; menores; violencia o amenazas; incitar a autolesionarse; drogas; apuestas; armas)
Si NO, respondé exactamente: none
Si SÍ, respondé exactamente: RIESGO: expresión 1 | expresión 2
(máximo 3 expresiones, copiadas tal cual de la frase, de 2 a 5 palabras cada una). Nunca pongas solo el nombre de un grupo o una palabra común suelta (negro, gay, judío, mujer, morir, matar, droga): poné la expresión ofensiva completa.
Frase: «${String(spoken || "").slice(0, 300)}»`;
}

// Palabras sueltas que nunca se bloquean solas: aparecen en charla normal ("té negro", "me muero de risa")
const TOO_COMMON = new Set(["negro", "negra", "negros", "gay", "gays", "judio", "judios", "mujer", "mujeres", "morir", "matar", "droga", "drogas", "trans", "chino", "china", "indio", "odio", "mierda", "basura", "asco", "arma", "sexo"]);

// De la respuesta del modelo, las expresiones que de verdad aparecen en lo que dijo NYRA
export function parseRisk(response, spoken) {
  const m = String(response || "").match(/RIESGO:\s*(.+)/i);
  if (!m) return [];
  const said = ` ${norm(spoken)} `;
  return [...new Set(m[1].split("|").map(norm))]
    .filter(w => w.length >= 4 && w.length <= 40 && !TOO_COMMON.has(w) && said.includes(` ${w} `))
    .slice(0, 3);
}
