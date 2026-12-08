// Limpia el RAG de NYRA: respuestas de modelos viejos, menús de webs pegadas, duplicados y charlas sin contenido.
// Uso: node scripts/limpiar-rag.mjs            → muestra qué sacaría (no toca nada)
//      node scripts/limpiar-rag.mjs --aplicar  → copia los originales a backups/ y escribe (con el server APAGADO)
import { readFileSync, writeFileSync, mkdirSync, copyFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { STALE_REPLY_RE, isJunkWebChunk, tokenizeRelevant, normalizeText, cleanWebText } from "../lib/ai/rag-utils.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const KB = join(ROOT, "knowledge.json"), CHAT = join(ROOT, "nyra_chat_learning.json");
const apply = process.argv.includes("--aplicar");
const OLD_PERSONA_RE = /^Eres NYRA|PERSONALIDAD CORE|CUANDO RESPOND[EÉ]S:/;
const tokenize = t => t.toLowerCase().replace(/[^\w\sáéíóúüñ]/g, "").split(/\s+/).filter(w => w.length > 2); // el mismo que KnowledgeBase
const reply = t => (String(t).split("\nNYRA:")[1] ?? String(t).split(/NYRA:/)[1] ?? "");
const asked = t => String(t).split(/\n?NYRA:/)[0].replace(/^@[^:]+:\s*|^Usuario:\s*/, "").replace(/@\S+/g, "");

function clean(list, why) {
  const seen = new Set(), out = [], removed = {};
  for (const c of list) {
    const reason = why(c);
    const sig = normalizeText(c.text).replace(/\W+/g, " ").trim();
    const r = reason || (seen.has(sig) ? "duplicado" : null);
    if (r) { (removed[r] ??= []).push(c.text); continue; }
    seen.add(sig);
    out.push(c);
  }
  return { out, removed };
}

const kb = JSON.parse(readFileSync(KB, "utf8"));
for (const c of kb) if (/\./.test(c.source)) { const t = cleanWebText(c.text); if (t !== c.text) { c.text = t; c.tokens = tokenize(t); } }
const k = clean(kb, c => {
  if (c.source === "stream-chat") return "charla vieja del stream (modelo anterior)";
  if (c.source === "manual" && OLD_PERSONA_RE.test(c.text)) return "personalidad vieja (ya está la actual en el código)";
  if (/NYRA:/.test(c.text) && (STALE_REPLY_RE.test(reply(c.text)) || /videojornalista/i.test(c.text))) return "respuesta de modelo viejo";
  if (/\./.test(c.source) && isJunkWebChunk(c.text)) return "menú/idiomas/bibliografía de la web";
  return null;
});

const chat = JSON.parse(readFileSync(CHAT, "utf8"));
const ch = clean(chat, c => {
  if (STALE_REPLY_RE.test(reply(c.text))) return "respuesta de modelo viejo";
  if (tokenizeRelevant(asked(c.text)).length === 0) return "sin contenido (jaja, emojis, un 'no')";
  return null;
});

for (const [name, before, r] of [["knowledge.json", kb.length, k], ["nyra_chat_learning.json", chat.length, ch]]) {
  console.log(`\n### ${name}: ${before} → ${r.out.length}`);
  for (const [why, texts] of Object.entries(r.removed)) {
    console.log(`  - ${why}: ${texts.length}`);
    for (const t of texts.slice(0, 3)) console.log(`      «${t.replace(/\n/g, " ⏎ ").slice(0, 100)}»`);
  }
}

if (!apply) console.log("\nModo prueba: no se tocó nada. Con el server apagado: node scripts/limpiar-rag.mjs --aplicar");
else {
  const dir = join(ROOT, "backups", `rag-${new Date().toISOString().replace(/[:.]/g, "-")}`);
  mkdirSync(dir, { recursive: true });
  copyFileSync(KB, join(dir, "knowledge.json"));
  copyFileSync(CHAT, join(dir, "nyra_chat_learning.json"));
  writeFileSync(KB, JSON.stringify(k.out, null, 2));
  writeFileSync(CHAT, JSON.stringify(ch.out, null, 2));
  console.log(`\nListo. Originales en ${dir}`);
}
