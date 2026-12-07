// Monta un video corto de NYRA: une tomas (Flow/Veo), pone la narración con su voz, subtítulos, @nyravtia y loudnorm -14 LUFS.
// Uso: node scripts/montar-video-nyra.mjs plan.json
// plan.json: { "salida": "videos-nyra/zombie-p1.mp4", "tomas": [{ "video": "toma1.mp4", "texto": "Día uno..." }, ...] }
// Cada texto arranca 0.4 s después del inicio de su toma. La toma conserva su sonido ambiente (bajado a 35%; "ambiente": 0 en el plan lo silencia).
import { readFileSync, mkdtempSync, writeFileSync, mkdirSync } from "node:fs";
import { join, dirname, resolve } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { MsEdgeTTS, OUTPUT_FORMAT } from "msedge-tts";
import { applyPhonetics } from "../piper-phonetics.js";

const ROOT = fileURLToPath(new URL("../", import.meta.url));
// Mismo clean() que TTSEngine en server.js ("NYRA"→"Nira", @usuarios, etc.), leído de ahí para no duplicarlo.
const cleanSrc = readFileSync(join(ROOT, "server.js"), "utf8").match(/^  clean\(text\) \{\r?\n([\s\S]*?)\r?\n  \}/m)[1];
const clean = new Function("text", cleanSrc);
const LEAD = 0.4;

const dur = f => Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]).toString().trim());
const ts = s => new Date(s * 1000).toISOString().slice(11, 23).replace(".", ",");

async function voz(texto, dir, i) {
  const tts = new MsEdgeTTS();
  await tts.setMetadata("es-AR-ElenaNeural", OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
  const out = join(dir, `voz${i}`);
  mkdirSync(out);
  await tts.toFile(out, applyPhonetics(clean(texto)));
  tts.close?.();
  return join(out, "audio.mp3");
}

const plan = JSON.parse(readFileSync(process.argv[2], "utf8"));
const base = dirname(resolve(process.argv[2]));
const dir = mkdtempSync(join(tmpdir(), "nyra-montaje-"));
const tomas = plan.tomas.map(t => ({ ...t, video: resolve(base, t.video) }));

let t0 = 0, srt = "", n = 0;
const voces = [];
for (const [i, t] of tomas.entries()) {
  t.dur = dur(t.video);
  if (t.texto) {
    const mp3 = await voz(t.texto, dir, i);
    const d = dur(mp3);
    if (d > t.dur - LEAD) console.warn(`⚠️ toma ${i + 1}: la voz (${d.toFixed(1)} s) se pasa de la toma (${t.dur.toFixed(1)} s)`);
    voces.push({ mp3, at: t0 + LEAD });
    srt += `${++n}\n${ts(t0 + LEAD)} --> ${ts(t0 + LEAD + d)}\n${t.texto}\n\n`;
  }
  t0 += t.dur;
}
writeFileSync(join(dir, "subs.srt"), srt);

// Filtro: tomas escaladas a 1080x1920 y unidas; ambiente de cada toma + voces con delay; subtítulos y handle quemados.
const ins = [...tomas.map(t => ["-i", t.video]), ...voces.map(v => ["-i", v.mp3])].flat();
const N = tomas.length;
const vs = tomas.map((_, i) => `[${i}:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1[v${i}]`);
const as = tomas.map((_, i) => `[${i}:a]aresample=48000,aformat=channel_layouts=stereo,volume=${plan.ambiente ?? 0.35}[a${i}]`);
const cat = `${tomas.map((_, i) => `[v${i}][a${i}]`).join("")}concat=n=${N}:v=1:a=1[vc][amb]`;
const vo = voces.map((v, j) => `[${N + j}:a]aresample=48000,aformat=channel_layouts=stereo,adelay=${Math.round(v.at * 1000)}:all=1[vo${j}]`);
const mix = `[amb]${voces.map((_, j) => `[vo${j}]`).join("")}amix=inputs=${voces.length + 1}:normalize=0:duration=first,loudnorm=I=-14:TP=-1.5:LRA=11[aout]`;
// subtitles/drawtext corren con cwd=dir para no pelear con el escape de rutas de Windows (C:\...) dentro del filtro.
const style = "FontName=Arial,FontSize=10,PrimaryColour=&H00FFFFFF,OutlineColour=&H00301040,BorderStyle=1,Outline=2,Shadow=0,Alignment=2,MarginV=70";
const txt = `[vc]${srt ? `subtitles=subs.srt:force_style='${style}',` : ""}drawtext=text='@nyravtia':fontfile='C\\:/Windows/Fonts/arialbd.ttf':fontsize=40:fontcolor=0xB6FF3B:borderw=3:bordercolor=0x2A0F40:x=w-tw-40:y=90[vout]`;
const filtro = [...vs, ...as, cat, ...vo, mix, txt].join(";");

const salida = resolve(ROOT, plan.salida);
mkdirSync(dirname(salida), { recursive: true });
execFileSync("ffmpeg", ["-y", "-v", "error", ...ins, "-filter_complex", filtro, "-map", "[vout]", "-map", "[aout]",
  "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", salida],
  { cwd: dir, stdio: "inherit" });

// loudnorm de una pasada se queda corto (-15,4 en vez de -14): medir y corregir la ganancia sin re-codificar el video.
const medir = f => Number(spawnSync("ffmpeg", ["-hide_banner", "-i", f, "-af", "ebur128", "-f", "null", "-"], { encoding: "utf8" }).stderr
  .match(/Integrated loudness:\s+I:\s+(-?[\d.]+)/)?.[1] ?? NaN);
let lufs = medir(salida);
const gain = -14 - lufs;
if (Math.abs(gain) > 0.5) {
  const tmp = join(dir, "gain.mp4");
  execFileSync("ffmpeg", ["-y", "-v", "error", "-i", salida, "-c:v", "copy", "-af", `volume=${gain.toFixed(2)}dB,alimiter=limit=0.89:level=false`,
    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", tmp], { stdio: "inherit" });
  execFileSync("ffmpeg", ["-y", "-v", "error", "-i", tmp, "-c", "copy", "-movflags", "+faststart", salida]);
  lufs = medir(salida);
}
console.log(`✅ ${salida} (${t0.toFixed(1)} s, ${lufs.toFixed(1)} LUFS)`);
