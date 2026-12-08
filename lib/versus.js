// Versus (batallas / "match") de TikTok LIVE: arma lo que NYRA relata a partir de los eventos de tiktok-live-connector.
// linkMicBattle trae los anfitriones (inicio) y el resultado (final); linkMicArmies trae el marcador mientras dura.
// Devuelve { kind, text } con el pedido para NYRA, o null si no hay nada que decir.
const ACTION_FINISH = new Set([5, 6]); // BATTLE_ACTION_FINISH, BATTLE_ACTION_CUT_SHORT
const RESULT = { 0: "win", 1: "lose", 2: "draw" };
const STATUS_END = 2; // TriggerReason.TRIGGER_REASON_BATTLE_END
const NO_BEG = "No pidas regalos ni digas que manden nada: animá con tu estilo y agradecé a quien ya ayudó.";

export class Versus {
  constructor({ myHandle, now = () => Date.now(), talkEveryMs = 35000 } = {}) {
    this.myHandle = String(myHandle || "").replace(/^@/, "").toLowerCase();
    this.now = now;
    this.talkEveryMs = talkEveryMs;
    this.cur = null;
  }

  active() { return !!this.cur && !this.cur.ended; }

  battle(data) {
    const id = String(data?.battleId || "");
    if (!id) return null;
    const anchors = Object.entries(data.anchorInfo || {}).map(([uid, a]) => ({ uid: String(a?.user?.userId || uid), nick: safeNick(a?.user?.nickName || a?.user?.displayId), handle: String(a?.user?.displayId || "").toLowerCase() }));
    let out = null;
    if (!this.cur || this.cur.id !== id) {
      const me = anchors.find(a => a.handle === this.myHandle);
      const rivals = anchors.filter(a => a !== me && a.nick);
      if (!me || !rivals.length) return null; // sin saber quién es quién no se relata (puede ser el versus de otro)
      this.cur = { id, me: me.uid, rivals, ended: false, leader: null, lastTalk: this.now(), score: { me: 0, rival: 0 } };
      out = { kind: "start", text: `[VERSUS TIKTOK] Arranca un versus de TikTok LIVE contra ${names(rivals)}. Anuncialo con tu estilo, con onda competitiva y respetuosa con el rival. ${NO_BEG} 1-2 oraciones.` };
    }
    const results = Object.values(data.battleResult || {});
    const mine = results.find(r => String(r.userId) === this.cur.me);
    if (!this.cur.ended && (mine || ACTION_FINISH.has(data.action))) {
      const scores = results.length ? this._scoresFrom(results.map(r => [String(r.userId), Number(r.score) || 0])) : this.cur.score;
      return this._end(mine ? RESULT[mine.result] : null, scores) || out;
    }
    return out;
  }

  armies(data) {
    if (!this.active() || String(data?.battleId || "") !== this.cur.id) return null;
    const items = Object.entries(data.battleItems || {}).map(([uid, a]) => [String(a?.anchorIdStr || uid), Number(a?.hostScore) || 0]);
    if (!items.length) return null;
    const s = this.cur.score = this._scoresFrom(items);
    if (data.battleStatus === STATUS_END) return this._end(null, s);
    const leader = s.me > s.rival ? "me" : s.rival > s.me ? "rival" : null;
    const changed = leader && leader !== this.cur.leader;
    if (leader) this.cur.leader = leader;
    if (!changed || this.now() - this.cur.lastTalk < this.talkEveryMs) return null;
    this.cur.lastTalk = this.now();
    const how = leader === "me" ? "vamos ganando: pasamos adelante" : "nos pasaron: vamos perdiendo";
    return { kind: "score", text: `[VERSUS TIKTOK] En el versus contra ${names(this.cur.rivals)} ${how} (${s.me} a ${s.rival} puntos). Reaccioná con tu estilo, como relatora. ${NO_BEG} 1 oración.` };
  }

  _scoresFrom(pairs) {
    const me = pairs.find(([uid]) => uid === this.cur.me)?.[1] || 0;
    const rival = Math.max(0, ...pairs.filter(([uid]) => uid !== this.cur.me).map(([, v]) => v));
    return { me, rival };
  }

  _end(result, s) {
    if (this.cur.ended) return null;
    this.cur.ended = true;
    const r = result || (s.me > s.rival ? "win" : s.me < s.rival ? "lose" : "draw");
    const how = { win: "GANAMOS el versus", lose: "perdimos el versus", draw: "el versus terminó empatado" }[r];
    const tone = { win: "Festejalo con todo y agradecé al chat.", lose: "Tomalo con humor y dignidad, felicitá al rival y agradecé al chat igual.", draw: "Reaccioná con humor al empate y agradecé al chat." }[r];
    const score = s.me || s.rival ? ` (${s.me} a ${s.rival} puntos)` : "";
    return { kind: "end", result: r, text: `[VERSUS TIKTOK] Terminó: ${how} contra ${names(this.cur.rivals)}${score}. ${tone} Si hay castigo para quien perdió, no inventes cuál es. 2 oraciones.` };
  }
}

// El apodo lo elige cualquiera: sin corchetes ni saltos (no puede fingir etiquetas del sistema) y corto
const safeNick = n => String(n || "").replace(/[\u0000-\u001F\[\]<>{}|`«»]/g, "").trim().slice(0, 30);
const names = list => list.map(r => `@${r.nick}`).join(" y ");
