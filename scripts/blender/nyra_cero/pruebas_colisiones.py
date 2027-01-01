"""Graba pruebas de video y grillas de colisiones para NYRA Cero usando el visor real (public/avatar3d/vrm.js).

Uso:
  python scripts/blender/nyra_cero/pruebas_colisiones.py <vrm> <salida_dir> --modo <comparacion|completo> --etiqueta <ANTES|DESPUES>
"""
import argparse
import http.server
import io
import json
import os
import subprocess
import tempfile
import threading
from urllib.parse import parse_qs, urlparse
from PIL import Image, ImageDraw, ImageFont

AQUI = os.path.dirname(os.path.abspath(__file__))
PROYECTO = os.path.dirname(os.path.abspath(subprocess.check_output(
    ['git', '-C', AQUI, 'rev-parse', '--path-format=absolute', '--git-common-dir'], text=True
).strip()))
PUBLICO = os.path.join(AQUI, '..', '..', '..', 'public')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
TIPOS = {'.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json'}

HTML_TMPL = r"""<!doctype html><meta charset=utf-8><style>body{margin:0}#e{width:__W__px;height:__H__px}</style><body class="mode3d"><div id=e></div><img src="/espera" width=1 height=1>
<script>
let semilla = 7; Math.random = () => (semilla = semilla * 16807 % 2147483647) / 2147483647;
let T = 0; const cola = []; performance.now = () => T; Date.now = () => T;
window.requestAnimationFrame = f => cola.push(f);
const paso = ms => { T += ms; cola.splice(0).forEach(f => f(T)); };
const manda = (ruta, body) => fetch(ruta, { method: 'POST', body });
const errores = [];
const falla = m => { errores.push(String(m)); };
const origErr = console.error.bind(console);
console.error = (...args) => {
  origErr(...args);
  const msg = args.map(a => a?.stack || a?.message || String(a)).join(' ');
  if (!msg.includes('play()')) errores.push(msg);
};
addEventListener('error', e => falla(e.message || e));
addEventListener('unhandledrejection', e => falla(e.reason?.stack || e.reason || e));
</script>
<script type="importmap">{"imports":{"three":"/nm/three/build/three.module.js","three/addons/":"/nm/three/examples/jsm/","@pixiv/three-vrm":"/nm/@pixiv/three-vrm/lib/three-vrm.module.min.js","@pixiv/three-vrm-animation":"/nm/@pixiv/three-vrm-animation/lib/three-vrm-animation.module.min.js"}}</script>
<script type="module">
try {
  const plan = await (await fetch('/vistas')).json();
  const { start } = await import('/avatar3d/vrm.js');
  const face = { emo: 'neutral', mouth: 'closed' };
  const FRASE = ['a', 'l', 'ei', 'o', 'mbp', 'a', 'u', 'ei', 'fv', 'o', 'a', 'closed'];
  let estado = 'avatar idle';
  const obs = await (await fetch('/obs.html')).text();
  const saca = n => obs.match(new RegExp(`function ${n}[\\s\\S]*?\\n  }`))[0];
  const voiceTrack = new Function(`${saca('charToViseme')}\n${saca('voiceTrack')}\nreturn voiceTrack`)();
  void voiceTrack;

  const ctl = await start(document.getElementById('e'), '/modelo.vrm', face, () => estado, 'cero');
  await new Promise(r => setTimeout(r, 1500));
  __scene.background = new __THREE.Color('#b2abb7');
  globalThis.__lockCam = true;

  const lienzo = document.querySelector('canvas');
  const copia = Object.assign(document.createElement('canvas'), { width: lienzo.width, height: lienzo.height });
  const c2 = copia.getContext('2d');
  for (let i = 0; i < 45; i++) paso(33.3);

  const punto = new __THREE.Vector3(), q = new __THREE.Vector3(), qTail = new __THREE.Vector3(), seg = new __THREE.Vector3(), rel = new __THREE.Vector3();
  const allColliders = __vrm.springBoneManager ? [...__vrm.springBoneManager.colliders] : [];
  const headGroup = __vrm.springBoneManager ? [...__vrm.springBoneManager.colliderGroups][0]?.colliders || [] : [];
  const juntas = [...(__vrm.springBoneManager?.joints || [])];
  let peorHead = 1, quienHead = '', k = 0;

  for (let si = 0; si < plan.length; si++) {
    const e = plan[si];
    // Resetear un poco entre escenas para que cada una arranque limpia y reproducible
    for (let i = 0; i < (e.asienta ?? 18); i++) {
      face.emo = 'neutral'; face.mouth = 'closed'; face.speech = null; face.voice = null; estado = 'avatar idle';
      paso(33.3);
    }
    if (e.gesto) ctl.gesture(e.gesto);
    face.emo = e.emo || 'neutral';
    const t0 = T;
    if (e.hablaTexto) {
      estado = 'avatar speaking';
      face.speech = { text: e.hablaTexto, eta: l => l / 12 - (T - t0) / 1000 };
    } else {
      face.speech = null;
      estado = e.habla ? 'avatar speaking' : e.piensa ? 'avatar thinking' : 'avatar idle';
    }
    face.voice = null;

    for (let i = 0; i < e.cuadros; i++) {
      const p = e.cuadros > 1 ? i / (e.cuadros - 1) : 0;
      const yawDeg = (e.yaw || 0) + (e.gira || 0) * (e.cuadros > 1 ? i / e.cuadros : 0);
      const a = yawDeg * Math.PI / 180;
      const pitchDeg = e.pitch || 0;
      const h = pitchDeg * Math.PI / 180;
      const d = e.dist || 1.8;
      const y = e.alto ?? 1.2;
      const cz = e.cz ?? -0.02;
      const cx = e.seguirX ? __vrm.scene.position.x : 0;
      __cam.position.set(cx - Math.sin(a) * Math.cos(h) * d, y + Math.sin(h) * d, cz + Math.cos(a) * Math.cos(h) * d);
      __cam.lookAt(cx, y, cz);

      face.mouth = e.boca || ((e.habla || e.hablaTexto) ? FRASE[(i / 3.4 | 0) % FRASE.length] : 'closed');
      paso(33.3);

      // Asegurar que si algún efecto tocó cámara en el paso, la volvemos a sacar bien en el render actual ya salió bien por __lockCam
      c2.drawImage(lienzo, 0, 0);
      for (const j of juntas) {
        if (!j.child || !(j.bone?.name || '').includes('Hair')) continue;
        j.child.getWorldPosition(punto);
        for (const c of headGroup) {
          const sh = c.shape;
          const r = sh?.radius || 0;
          if (!r || sh.inside) continue;
          q.copy(sh.offset || { x: 0, y: 0, z: 0 });
          c.localToWorld(q);
          let dist;
          if (sh.tail) {
            qTail.copy(sh.tail);
            c.localToWorld(qTail);
            seg.subVectors(qTail, q);
            const lenSq = seg.lengthSq();
            const tt = lenSq > 1e-10 ? Math.max(0, Math.min(1, rel.subVectors(punto, q).dot(seg) / lenSq)) : 0;
            q.addScaledVector(seg, tt);
          }
          dist = punto.distanceTo(q) - r;
          if (dist < peorHead) { peorHead = dist; quienHead = j.bone.name; }
        }
      }

      const blob = await new Promise(r => copia.toBlob(r, 'image/jpeg', .92));
      const esPico = e.pico === i;
      await manda(`/imagen?n=${String(k++).padStart(4, '0')}&s=${si}&pico=${esPico ? 1 : 0}`, blob);
    }
  }

  // Verificar que los shaders y frames no acumularon errores
  await manda('/nota', `juntas=${juntas.length} colliders=${allColliders.length} peorPeloCabeza=${(peorHead * 1000).toFixed(1)}mm(${quienHead})`);
  if (errores.length) {
    await manda('/listo', 'ERROR ' + errores.join(' | ').slice(0, 1200));
  } else {
    await manda('/listo', 'ok');
  }
} catch (err) {
  await manda('/listo', 'ERROR ' + (err?.stack || err));
}
</script>
"""


def visor_js():
    with open(os.path.join(PUBLICO, 'avatar3d', 'vrm.js'), encoding='utf-8') as f:
        s = f.read()
    reemplazos = [
        (
            '  camera.lookAt(aim);\n',
            '  camera.lookAt(aim); globalThis.__cam = camera; globalThis.__THREE = THREE; globalThis.__scene = scene; globalThis.__vrm = vrm;\n',
        ),
        (
            '    if (cs || camShotPrev) camShot(cs);\n',
            '    if (!globalThis.__lockCam && (cs || camShotPrev)) camShot(cs);\n',
        ),
    ]
    for viejo, nuevo in reemplazos:
        assert viejo in s, f'No se encontró marcador en vrm.js: {viejo!r}'
        s = s.replace(viejo, nuevo, 1)
    return s.encode('utf-8')


def fuente(tam):
    for ruta in ('arialbd.ttf', 'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/segoeuib.ttf'):
        try:
            return ImageFont.truetype(ruta, tam)
        except OSError:
            pass
    return ImageFont.load_default()


def escenas_de(modo):
    habla_txt = 'Hola a todos, para mi en realidad no se nada de eso, ¿como puede ser tan enorme?'
    base = [
        dict(titulo='Cruzar brazos (frente)', gesto='cruzar_brazos', cuadros=45, pico=36, yaw=0, dist=1.85, alto=1.18, asienta=15),
        dict(titulo='Cruzar brazos (3/4)', gesto='cruzar_brazos', cuadros=40, pico=28, yaw=-35, dist=1.85, alto=1.18, asienta=25),
        dict(titulo='Pensativa (3/4)', gesto='pensativa', cuadros=85, pico=44, yaw=-32, dist=1.45, alto=1.28, asienta=25),
        dict(titulo='Suspirar (cuerpo entero)', gesto='suspirar', cuadros=70, pico=36, yaw=-15, dist=4.1, alto=0.84, asienta=25),
        dict(titulo='Tomar te (3/4)', gesto='tomar_te', cuadros=110, pico=60, yaw=-25, dist=1.55, alto=1.26, asienta=25),
        dict(titulo='Proyectarse (perfil/3/4)', gesto='proyectarse', cuadros=105, pico=58, yaw=-65, dist=3.7, alto=0.84, asienta=25),
        dict(titulo='Hablando talk-hands (frente)', hablaTexto=habla_txt, cuadros=65, pico=40, yaw=0, dist=1.9, alto=1.18, asienta=60),
        dict(titulo='Hablando talk-hands (3/4)', hablaTexto=habla_txt, cuadros=65, pico=46, yaw=-32, dist=1.9, alto=1.18, asienta=25),
        dict(titulo='Irse enojada (cuerpo entero)', gesto='irse_enojada', cuadros=95, pico=38, yaw=-22, dist=4.1, alto=0.84, asienta=25, seguirX=True),
    ]
    if modo == 'comparacion':
        return base
    extras = [
        dict(titulo='Mostrar taza (3/4)', gesto='mostrar_taza', cuadros=78, pico=40, yaw=-24, dist=1.55, alto=1.24, asienta=120),
        dict(titulo='Shh (frente/3/4)', gesto='shh', cuadros=75, pico=38, yaw=-18, dist=1.35, alto=1.34, asienta=25),
        dict(titulo='Acomodar auriculares', gesto='acomodar_auriculares', cuadros=85, pico=42, yaw=-28, dist=1.35, alto=1.32, asienta=25),
        dict(titulo='Saludar (3/4)', gesto='saludar', cuadros=75, pico=34, yaw=-16, dist=1.85, alto=1.22, asienta=25),
        dict(titulo='Scuba dance (cuerpo entero)', gesto='scuba_dance', cuadros=90, pico=45, yaw=-20, dist=4.0, alto=0.86, asienta=25),
        dict(titulo='Festejar (cuerpo entero)', gesto='festejar', cuadros=60, pico=30, yaw=-18, dist=4.0, alto=0.86, asienta=25),
        dict(titulo='Giro reposo 360 (cuerpo entero)', cuadros=120, pico=60, yaw=0, gira=360, dist=4.2, alto=0.84, asienta=25),
    ]
    return base + extras


def dibujar_etiqueta(im, titulo, etiqueta):
    out = im.copy()
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, out.width, 40), fill=(26, 22, 32))
    d.text((14, 20), titulo, fill=(242, 238, 248), font=fuente(20), anchor='lm')
    if etiqueta:
        col = (255, 118, 118) if etiqueta == 'ANTES' else (112, 240, 152)
        d.text((out.width - 14, 20), etiqueta, fill=col, font=fuente(20), anchor='rm')
    return out


def armar_grilla(picos, etiqueta, ruta_png, cols=3):
    if not picos:
        return
    w, h = picos[0][1].size
    tw, th = 420, round(420 * h / w)
    rows = (len(picos) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tw, rows * th), (24, 20, 30))
    for i, (titulo, im) in enumerate(picos):
        tile = dibujar_etiqueta(im, titulo, etiqueta).resize((tw, th), Image.LANCZOS)
        sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))
    sheet.save(ruta_png)


def ejecutar(vrm, salida_dir, modo, etiqueta):
    os.makedirs(salida_dir, exist_ok=True)
    w, h = (640, 800) if modo == 'comparacion' else (720, 900)
    plan = escenas_de(modo)
    esperadas = sum(e['cuadros'] for e in plan)
    html = HTML_TMPL.replace('__W__', str(w)).replace('__H__', str(h)).encode('utf-8')
    mp4_name = f"{etiqueta.lower()}.mp4" if modo == 'comparacion' else 'nyra_cero_colisiones_pruebas.mp4'
    mp4_path = os.path.join(salida_dir, mp4_name)
    png_name = f"grilla_{etiqueta}.png" if modo == 'comparacion' else 'grilla_verificacion.png'
    png_path = os.path.join(salida_dir, png_name)

    fotos_picos = []
    espera = threading.Event()
    fin = []
    recibidas = [0]
    ff = subprocess.Popen(
        [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '30', '-i', '-',
            '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-movflags', '+faststart', mp4_path,
        ],
        stdin=subprocess.PIPE,
    )
    ff_lock = threading.Lock()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def resp(self, datos, tipo='application/octet-stream'):
            self.send_response(200)
            self.send_header('content-type', tipo)
            self.end_headers()
            self.wfile.write(datos)

        def do_GET(self):
            r = urlparse(self.path).path
            if r == '/espera':
                espera.wait(360)
                return self.resp(b'')
            if r == '/vistas':
                return self.resp(json.dumps(plan).encode('utf-8'), 'application/json')
            if r == '/obs.html':
                return self.resp(open(os.path.join(PUBLICO, 'obs.html'), 'rb').read(), 'text/html')
            if r == '/avatar3d/vrm.js':
                return self.resp(visor_js(), 'text/javascript')
            if r.startswith('/avatar3d/') and '..' not in r:
                f = os.path.join(PUBLICO, r[1:])
                if os.path.isfile(f):
                    return self.resp(open(f, 'rb').read(), TIPOS.get(os.path.splitext(f)[1], 'application/octet-stream'))
                return self.send_error(404)
            if r == '/modelo.vrm':
                return self.resp(open(vrm, 'rb').read(), 'application/octet-stream')
            if r.startswith('/nm/') and '..' not in r:
                f = os.path.join(PROYECTO, 'node_modules', r[4:])
                if os.path.isfile(f):
                    return self.resp(open(f, 'rb').read(), TIPOS.get(os.path.splitext(f)[1], 'application/octet-stream'))
                return self.send_error(404)
            return self.resp(html, 'text/html; charset=utf-8')

        def do_POST(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            nbytes = int(self.headers.get('content-length', '0'))
            cuerpo = self.rfile.read(nbytes)
            if u.path == '/imagen':
                si = int(qs['s'][0])
                es_pico = qs.get('pico', ['0'])[0] == '1'
                im = Image.open(io.BytesIO(cuerpo)).convert('RGB')
                if im.size != (w, h):
                    im = im.resize((w, h), Image.LANCZOS)
                titulo = plan[si]['titulo']
                framed = dibujar_etiqueta(im, titulo, etiqueta)
                with ff_lock:
                    ff.stdin.write(framed.tobytes())
                    recibidas[0] += 1
                    if es_pico:
                        fotos_picos.append((si, titulo, im))
            elif u.path == '/nota':
                print(f'[{etiqueta}] {cuerpo.decode("utf-8", "replace")}')
            else:
                fin.append(cuerpo.decode('utf-8', 'replace'))
                espera.set()
            self.resp(b'ok')

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    plazo = 360
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            subprocess.run(
                [
                    CHROME, '--headless=new', '--use-angle=d3d11', '--no-first-run',
                    '--disable-extensions', '--mute-audio', f'--user-data-dir={t}',
                    f'--window-size={w + 40},{h + 80}',
                    f'--screenshot={t}/x.png', f'http://127.0.0.1:{srv.server_port}/',
                ],
                timeout=plazo,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    finally:
        srv.shutdown()
        ff.stdin.close()
        rc = ff.wait()

    assert rc == 0, f'ffmpeg falló con código {rc}'
    assert fin == ['ok'], f'Error en el visor: {fin}'
    assert recibidas[0] == esperadas, f'Cuadros incompletos: {recibidas[0]}/{esperadas}'
    fotos_picos.sort(key=lambda x: x[0])
    armar_grilla([(t, im) for _, t, im in fotos_picos], etiqueta, png_path, cols=3)
    print(f'OK {mp4_path} ({os.path.getsize(mp4_path) / 1e6:.2f} MB, {recibidas[0]} cuadros) + {png_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('vrm')
    ap.add_argument('salida_dir')
    ap.add_argument('--modo', choices=('comparacion', 'completo'), default='comparacion')
    ap.add_argument('--etiqueta', default='DESPUES')
    args = ap.parse_args()
    ejecutar(os.path.abspath(args.vrm), os.path.abspath(args.salida_dir), args.modo, args.etiqueta)
