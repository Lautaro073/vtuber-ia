# Graba el visor 3D de la copia (puerto 3010) con Playwright headless y Chrome, moviendo la boca según la envolvente de la voz.
import sys, json, time, subprocess, array
from playwright.sync_api import sync_playwright
vrm, mp3, text, gesture, out = sys.argv[1:6]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp3, "-f", "s16le", "-ac", "1", "-ar", "8000", "-"], capture_output=True).stdout
pcm = array.array("h", raw)
step = 400  # 50 ms
env = [ (sum(x*x for x in pcm[i:i+step]) / step) ** 0.5 / 32768 for i in range(0, len(pcm), step)]
JS = """([env, text, gesture]) => {
  const chars = [...text]; const voiced = env.filter(e => e > 0.02).length || 1; let n = 0, i = 0, prev = 'closed';
  const map = c => 'aá'.includes(c) ? 'a' : 'eéií'.includes(c) ? 'ei' : 'oó'.includes(c) ? 'o' : 'uú'.includes(c) ? 'u' : 'mbp'.includes(c) ? 'mbp' : /[a-zñ]/.test(c) ? (prev === 'closed' ? 'ei' : prev) : prev;
  document.querySelector('.avatar').className = 'avatar speaking';
  if (gesture !== '-') __n3d().gesture(gesture);
  const id = setInterval(() => {
    if (i >= env.length) { clearInterval(id); document.querySelector('.avatar').className = 'avatar idle'; __setFace({ mouth: 'closed' }); return; }
    if (env[i] > 0.02) { prev = map(chars[Math.min(chars.length - 1, Math.floor(n / voiced * chars.length))].toLowerCase()); n++; __setFace({ mouth: prev === 'closed' ? 'ei' : prev }); }
    else __setFace({ mouth: 'closed' });
    i++;
  }, 50);
}"""
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": 1080, "height": 1920}, device_scale_factor=1, record_video_dir=out, record_video_size={"width": 1080, "height": 1920})
    pg = ctx.new_page(); t0 = time.monotonic()
    pg.goto(f"http://localhost:3010/obs?3d&vrm={vrm}")
    pg.evaluate("document.body.style.background = '#000 url(backgrounds/lofi-bedroom.png) center / cover no-repeat'")
    pg.wait_for_function("globalThis.__n3d && __n3d()", timeout=60000)
    pg.wait_for_timeout(2500)
    fps = pg.evaluate("new Promise(r => { let n = 0; const s = performance.now(); const f = () => { n++; performance.now() - s < 1000 ? requestAnimationFrame(f) : r(n); }; requestAnimationFrame(f); })")
    t_say = time.monotonic() - t0
    pg.evaluate(JS, [env, text, gesture])
    pg.wait_for_timeout(int(len(env) * 50) + 2500)
    path = pg.video.path(); ctx.close(); b.close()
print(json.dumps({"video": str(path), "t_say": round(t_say, 3), "raf_fps": fps, "gestos": None}))
