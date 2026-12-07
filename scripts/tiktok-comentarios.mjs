// NYRA responde sola los comentarios de sus videos de TikTok, vía el TikTok Social MCP Server oficial.
// Uso: node scripts/tiktok-comentarios.mjs            → autoriza si hace falta y queda respondiendo
//      node scripts/tiktok-comentarios.mjs herramientas → lista las herramientas y sus parámetros
//      node scripts/tiktok-comentarios.mjs prueba       → arma respuestas pero NO publica nada
// Docs: business-api.tiktok.com/portal/docs/how-to-connect-a-custom-agent-to-tiktok-social-mcp-server-as-a-developer/v1.3
import { createServer } from "node:http";
import { createHash, randomBytes } from "node:crypto";
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { exec } from "node:child_process";
import { join, dirname } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { createClientFactory, withEffort } from "../lib/ai/cli-clients.js";
import { hasHate } from "../lib/moderation/hate-filter.js";
import { sanitizeModelResponse } from "../lib/moderation/response-sanitizer.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const MCP = "https://business-api.tiktok.com/open_mcp/tt-ads-mcp-organic-social";
const OAUTH = `${MCP}/oauth/tiktok`;
const REDIRECT = "http://127.0.0.1:3016/callback";
const STATE_FILE = join(ROOT, "tiktok_tokens.json"); // tokens + comentarios ya respondidos (en .gitignore)
const CADA_MS = 2 * 60 * 1000;
const MAX_POR_RONDA = 5; // que no conteste 50 de golpe: parece spam
const VIDEOS = 10; // solo los últimos videos
const modo = process.argv[2] || "correr";

const state = existsSync(STATE_FILE) ? JSON.parse(readFileSync(STATE_FILE, "utf8")) : { replied: [] };
const save = () => writeFileSync(STATE_FILE, JSON.stringify(state, null, 2));
const log = (...a) => console.log(new Date().toLocaleTimeString("es-AR"), ...a);

async function post(url, body, form = false) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": form ? "application/x-www-form-urlencoded" : "application/json" },
    body: form ? new URLSearchParams(body) : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.error) throw new Error(`${url.split("/").pop()}: ${res.status} ${data.error_description || data.error || ""}`);
  return data;
}

function keepTokens(t) {
  state.access_token = t.access_token;
  state.refresh_token = t.refresh_token;
  state.expires_at = Date.now() + (t.expires_in - 300) * 1000;
  save();
}

async function authorize() {
  if (!state.client_id) {
    const reg = await post(`${OAUTH}/register`, {
      client_name: "NYRA comentarios", redirect_uris: [REDIRECT], token_endpoint_auth_method: "none",
      grant_types: ["authorization_code", "refresh_token"], response_types: ["code"],
    });
    state.client_id = reg.client_id;
    save();
  }
  const verifier = randomBytes(48).toString("base64url");
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  const url = `${OAUTH}/authorize?` + new URLSearchParams({
    response_type: "code", resource: MCP, client_id: state.client_id, redirect_uri: REDIRECT,
    code_challenge: challenge, code_challenge_method: "S256",
  });
  const code = new Promise((resolve, reject) => {
    const srv = createServer((req, res) => {
      const q = new URL(req.url, REDIRECT).searchParams;
      if (!req.url.startsWith("/callback")) return res.end();
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(q.get("code") ? "<h2>Listo, NYRA quedó conectada. Podés cerrar esta pestaña.</h2>" : "<h2>No se autorizó.</h2>");
      srv.close();
      q.get("code") ? resolve(q.get("code")) : reject(new Error(`Autorización rechazada: ${q.get("error") || "sin código"}`));
    }).listen(3016, "127.0.0.1");
  });
  console.log("\nSe abre TikTok en el navegador: logueate con la cuenta de NYRA y tocá Autorizar.\n");
  exec(`start "" "${url}"`);
  keepTokens(await post(`${OAUTH}/token`, {
    grant_type: "authorization_code", code: await code, code_verifier: verifier, redirect_uri: REDIRECT, client_id: state.client_id,
  }, true));
  log("Autorizado.");
}

async function token() {
  if (!state.refresh_token) await authorize();
  else if (Date.now() > state.expires_at) {
    try {
      keepTokens(await post(`${OAUTH}/token`, { grant_type: "refresh_token", refresh_token: state.refresh_token, client_id: state.client_id }, true));
    } catch (e) {
      log("No se pudo renovar el token, hay que autorizar de nuevo:", e.message);
      await authorize();
    }
  }
  return state.access_token;
}

let rpcId = 0;
async function mcp(method, params = {}) {
  const res = await fetch(MCP, {
    method: "POST",
    headers: { Authorization: `Bearer ${await token()}`, "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
    body: JSON.stringify({ jsonrpc: "2.0", id: ++rpcId, method, params }),
  });
  const raw = await res.text();
  // shortcut: si contesta como SSE tomamos el último "data:"; alcanza para pedidos de una sola respuesta
  const body = raw.trimStart().startsWith("{") ? raw : raw.split("\n").filter(l => l.startsWith("data:")).pop()?.slice(5) || "{}";
  const msg = JSON.parse(body);
  if (msg.error) throw new Error(`${method}: ${msg.error.message}`);
  return msg.result;
}

async function tool(name, args) {
  const result = await mcp("tools/call", { name, arguments: args });
  const text = result?.content?.find(c => c.type === "text")?.text || "{}";
  const data = JSON.parse(text);
  if (result.isError || (data.code !== undefined && data.code !== 0)) throw new Error(`${name}: ${data.message || text.slice(0, 200)}`);
  return data.data ?? data;
}

// El mismo cerebro que el panel: el modelo que esté elegido en nyra_provider_settings.json
function makeLLM() {
  const settings = JSON.parse(readFileSync(join(ROOT, "nyra_provider_settings.json"), "utf8"));
  const [providerId, ...rest] = settings.currentModel.split(":");
  const model = rest.join(":");
  const workDir = join(tmpdir(), "nyra-agy");
  mkdirSync(workDir, { recursive: true });
  const factory = createClientFactory({
    agy: { path: process.env.AGY_PATH || join(process.env.LOCALAPPDATA || "", "agy", "bin", "agy.exe"), workDir },
    "claude-code": { path: process.env.CLAUDE_PATH || "claude", workDir, coldMs: 10000 },
    "codex-cli": { path: process.env.CODEX_PATH || "codex", workDir, timeoutMs: 120000 },
  });
  if (providerId === "opencode") throw new Error("OpenCode no está soportado acá: elegí otro modelo en el panel");
  const client = factory({ providerId, role: "tiktok", model: providerId === "claude-code" ? withEffort(model) : model });
  log(`Cerebro: ${providerId}:${model}`);
  return client;
}

const PERSONA = `Sos NYRA, VTuber argentina (@nyravtia). Contestás un comentario en uno de tus videos de TikTok.
Estilo: español rioplatense, misteriosa y elegante, humor seco, cálida con quien te habla. UNA oración corta (máximo dos), sin emojis salvo que encaje uno, sin hashtags, sin listas, sin empezar con tu nombre.
Límites: no insultás ni humillás a nadie, no te burlás de identidad, origen, orientación, cuerpo ni salud, no amenazás, no pedís datos personales, no prometés cosas.
Si el comentario es spam, una pregunta que no podés contestar bien o algo delicado, respondé solo: SALTEAR
Respondé solo con el texto del comentario.`;

async function replyFor(llm, video, comment) {
  let out = "";
  // la API trae vacío el texto de los comentarios con solo sticker/GIF: antes se salteaban para siempre (y con SALTEAR en el prompt el modelo los saltea igual)
  const sticker = !comment.text?.trim();
  const prompt = sticker
    ? `${PERSONA.replace(/^Si el comentario es spam.*\n/m, "")}\n\nVideo: ${(video.caption || video.title || "").slice(0, 200)}\n@${comment.username || "alguien"} comentó solo con un sticker o GIF (no ves cuál). Agradecele que pasó, con algo corto y simpático sobre el video.`
    : `${PERSONA}\n\nVideo: ${(video.caption || video.title || "").slice(0, 200)}\nComentario de @${comment.username || "alguien"}: ${comment.text}`;
  for await (const chunk of llm.stream(prompt)) out += chunk;
  out = sanitizeModelResponse(out.trim()).replace(/^["“]|["”]$/g, "").trim();
  if (!out || /SALTEAR/i.test(out) || hasHate(out)) return null;
  return out.slice(0, 150);
}

const ids = v => v.item_id || v.video_id || v.id;
const cid = c => c.comment_id || c.id;

async function round(llm, dry) {
  const me = await tool("account_user_get", { fields: ["username"] }).catch(() => ({}));
  const videos = (await tool("account_user_post_list_get", { fields: ["item_id", "caption"], max_count: VIDEOS })).videos || [];
  let sent = 0;
  for (const video of videos) {
    // un video que falla no frena a los demás (antes cortaba la ronda y los siguientes nunca se revisaban)
    const comments = (await tool("account_user_comment_list_get", { video_id: ids(video), max_count: 30 }).catch(e => (log(`Video ${ids(video)}:`, e.message), {}))).comments || [];
    const mark = c => { if (!dry) { state.replied.push(cid(c)); save(); } }; // la prueba no marca nada como respondido
    for (const c of comments) {
      if (sent >= MAX_POR_RONDA) return;
      if (state.replied.includes(cid(c)) || c.owner || (me.username && c.username === me.username)) continue;
      if (c.replies > 0) { // si ya hay respuestas, ver si alguna es nuestra (respondida a mano o por NYRA)
        const rl = await tool("account_user_comment_reply_list_get", { video_id: ids(video), comment_id: cid(c) }).catch(() => null);
        const list = rl && (rl.comments || rl.replies);
        if (!Array.isArray(list) || list.some(r => r.owner)) continue; // ante la duda, no contesta
      }
      if (c.text && hasHate(c.text)) { log(`Salteado (odio) @${c.username}`); mark(c); continue; }
      let text;
      try { text = await replyFor(llm, video, c); } catch (e) { log("LLM falló (se reintenta en la próxima ronda):", e.message); continue; }
      if (!text) { log(`Salteado por NYRA @${c.username}: "${c.text}"`); mark(c); continue; }
      if (dry) log(`[prueba] @${c.username}: "${c.text}" → ${text}`);
      else {
        try { await tool("account_user_comment_reply_create", { video_id: ids(video), comment_id: cid(c), text }); }
        catch (e) { log(`No se pudo responder a @${c.username}:`, e.message); continue; }
        log(`Respondí a @${c.username}: ${text}`);
      }
      sent++;
      mark(c);
    }
  }
}

if (modo === "herramientas") {
  const { tools } = await mcp("tools/list");
  for (const t of tools.filter(t => /comment|post_list|user_get/.test(t.name)))
    console.log(`\n## ${t.name}\n${JSON.stringify(t.inputSchema, null, 1)}`);
} else {
  const dry = modo === "prueba";
  await token();
  const llm = makeLLM();
  log(dry ? "Modo prueba: no publica nada." : `Respondiendo comentarios cada ${CADA_MS / 60000} min. Cerrá la ventana para apagar.`);
  for (;;) {
    await round(llm, dry).catch(e => log("Error en la ronda:", e.message));
    if (dry) break;
    await new Promise(r => setTimeout(r, CADA_MS));
  }
  process.exit(0);
}
