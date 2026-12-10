// Encuesta "¿qué hacemos ahora?": votos !1 / !2 / !3 (durante la encuesta también "1", "2", "3" sueltos)

// → índice 0..n-1 o null. "!2", "!2 dale", "2", "voto 3", "opcion 1"
export function parsePollVote(text, n = 3) {
  const t = String(text || "").trim();
  // el número suelto solo cuenta solo; con "!" o "voto" admite charla detrás
  const m = t.match(/^([1-9])[!.]*$/) || t.match(/^(?:!+\s*|(?:mi\s+)?(?:voto|opci[oó]n)\s+(?:(?:por|a)\s+)*(?:la\s+)?)([1-9])(?![\p{L}\p{N}])/iu);
  const i = m ? Number(m[1]) - 1 : -1;
  return i >= 0 && i < n ? i : null;
}

// votes: Map(usuario → índice). Gana el que más votos tiene; el empate lo resuelve el azar
export function pollWinner(votes, n = 3, rnd = Math.random) {
  const counts = Array(n).fill(0);
  for (const i of votes.values()) counts[i]++;
  const max = Math.max(...counts);
  if (!max) return null;
  const top = counts.flatMap((c, i) => (c === max ? [i] : []));
  return { index: top[Math.floor(rnd() * top.length)], votes: max, counts };
}
