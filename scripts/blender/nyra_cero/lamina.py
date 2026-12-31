"""Láminas del .vrm contra las hojas de referencia (Python del sistema: necesita PIL y Chrome).

python scripts/blender/nyra_cero/lamina.py modelo.vrm carpeta_de_salida
Deja lamina_cuerpo.png, lamina_cabeza_pelo.png, lamina_cara.png, giro_pelo.png y, con el vrm.js real, lamina_gestos.png,
lamina_expresiones.png, lamina_manos.png y movimiento_cuerpo.mp4 (necesita ffmpeg).
Abre un server propio en un puerto libre (no usa el 3000 ni el 3010) y un Chrome sin ventana que se cierra solo.
"""
import http.server
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse
from PIL import Image, ImageDraw, ImageFont

AQUI = os.path.dirname(os.path.abspath(__file__))
PROYECTO = os.path.dirname(os.path.abspath(subprocess.check_output(['git', '-C', AQUI, 'rev-parse', '--path-format=absolute', '--git-common-dir'], text=True).strip()))
REFS = os.path.join(PROYECTO, 'revision-sprites', 'referencias-nyra')  # no están versionadas: viven en la carpeta principal
PUBLICO = os.path.join(AQUI, '..', '..', '..', 'public')
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
CUPO = threading.Semaphore(3)  # cuántos Chrome a la vez: la PC puede estar transmitiendo
TIPOS = {'.js': 'text/javascript', '.html': 'text/html'}


def visor():
    """El vrm.js del proyecto, con accesos a la cámara y a la cabeza para poder filmarlo."""
    with open(os.path.join(PUBLICO, 'avatar3d', 'vrm.js'), encoding='utf-8') as a:
        s = a.read()
    for viejo, nuevo in (('  camera.lookAt(aim);\n', '  camera.lookAt(aim); globalThis.__cam = camera; globalThis.__THREE = THREE; globalThis.__scene = scene; globalThis.__vrm = vrm;\n'),
                         ('    vrm.update(dt);\n', "    if (globalThis.__cabeza) bone('head').rotation.set(...globalThis.__cabeza);\n    vrm.update(dt);\n")):
        assert viejo in s, viejo
        s = s.replace(viejo, nuevo, 1)
    return s.encode()


def dibujar(vrm, vistas, pagina='lamina.html', plazo=90):
    """Lista de vistas (dicts) → dict nombre → imagen PIL."""
    fotos, espera, fin = {}, threading.Event(), []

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
            if r == '/espera':  # Chrome saca su captura y se cierra recién cuando esta imagen termina de cargar
                espera.wait(plazo - 5)
                return self.resp(b'')
            if r == '/vistas':
                return self.resp(json.dumps(vistas).encode(), 'application/json')
            if r == '/obs.html':
                return self.resp(open(os.path.join(PUBLICO, 'obs.html'), 'rb').read(), 'text/html')
            if r == '/avatar3d/vrm.js':
                return self.resp(visor(), 'text/javascript')
            if r.startswith('/avatar3d/') and '..' not in r:
                f = os.path.join(PUBLICO, r[1:])
                return self.resp(open(f, 'rb').read(), TIPOS.get(os.path.splitext(f)[1], 'application/octet-stream')) if os.path.isfile(f) else self.send_error(404)
            f = vrm if r == '/modelo.vrm' else os.path.join(PROYECTO, 'node_modules', r[4:]) if r.startswith('/nm/') and '..' not in r else os.path.join(AQUI, pagina)
            if not os.path.isfile(f):
                return self.send_error(404)
            with open(f, 'rb') as a:
                self.resp(a.read(), TIPOS.get(os.path.splitext(f)[1], 'application/octet-stream'))

        def do_POST(self):
            u, cuerpo = urlparse(self.path), self.rfile.read(int(self.headers['content-length']))
            if u.path == '/imagen':
                fotos[parse_qs(u.query)['n'][0]] = Image.open(io.BytesIO(cuerpo)).convert('RGB')
            elif u.path == '/nota':
                print(cuerpo.decode())
            else:
                fin.append(cuerpo.decode())
                espera.set()
            self.resp(b'ok')
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with CUPO, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        subprocess.run([CHROME, '--headless=new', '--use-angle=d3d11', '--no-first-run', '--disable-extensions', '--mute-audio', f'--user-data-dir={t}', '--window-size=800,1000',
                        f'--screenshot={t}/x.png', f'http://127.0.0.1:{srv.server_port}/'], timeout=plazo, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    srv.shutdown()
    esperadas = sum(v.get('cuadros', 1) for v in vistas if v.get('graba', True))
    assert fin == ['ok'] and len(fotos) == esperadas, f'el modelo no se dibujó: {fin} ({len(fotos)}/{esperadas} imágenes)'
    return fotos


def hoja(n, yaw, hoja_, rec, esc, eje, chin_y, chin_z=1.3548):
    """Vista con el mismo encuadre que un recorte de la hoja: px por metro, x del eje del cuerpo e y del mentón en px."""
    x0, y0, x1, y1 = rec
    h, a = ((x0 + x1) / 2 - eje) / esc, math.radians(yaw)
    return dict(n=n, yaw=yaw, centro=[h * math.cos(a), chin_z + (chin_y - (y0 + y1) / 2) / esc, h * math.sin(a)], alto=(y1 - y0) / esc, w=int((x1 - x0) * 1000 / (y1 - y0)), h=1000), hoja_, rec


SEIS = 'cabeza_6_vistas.webp'
CABEZA = [
    ('FRENTE',) + hoja('frente', 0, 'retrato_frente.webp', (200, 0, 1070, 790), 2080, 650.5, 662.9),
    ('3/4 DERECHA',) + hoja('tresder', 38, SEIS, (430, 0, 840, 440), 1125, 678, 368),
    ('PERFIL DERECHO',) + hoja('perder', 90, SEIS, (825, 0, 1240, 440), 1125, 1099, 368),
    ('NUCA',) + hoja('nuca', 180, SEIS, (0, 600, 430, 1030), 1070, 219, 960.5),
    ('3/4 IZQUIERDA',) + hoja('tresizq', -38, SEIS, (425, 595, 840, 1035), 1090, 576, 950),
    ('PERFIL IZQUIERDO',) + hoja('perizq', -90, SEIS, (845, 595, 1254, 1035), 1090, 974, 950),
    ('DESDE ARRIBA', dict(n='arriba', yaw=0, pitch=24, fov=18.5, dist=1.25, centro=[0, 1.478, -0.02], w=1080, h=1000), 'cuerpo_arriba.webp', (190, 0, 810, 574)),
]


_c = lambda t, *a: (t,) + hoja(*a)
CUERPO = [_c('FRENTE', 'frente', 0, 'cuerpo_frente.webp', (222, -50, 798, 1536), 903, 510, 282), ('3/4', dict(hoja('tres', -38, '', (222, -50, 798, 1536), 903, 510, 282)[0], centro=[0, .823, -.03]), None, None),
          _c('PERFIL IZQUIERDO', 'izq', -90, 'cuerpo_perfil_izq.webp', (212, -50, 752, 1536), 919, 487, 259), _c('ESPALDA', 'espalda', 180, 'cuerpo_espalda.webp', (226, -50, 802, 1536), 903, 514, 281),
          _c('PERFIL DERECHO', 'der', 90, 'cuerpo_perfil_der.webp', (253, -50, 793, 1536), 919, 518, 259),
          ('DESDE ARRIBA', dict(n='arriba', yaw=0, pitch=40, fov=50, dist=1.75, centro=[0, .94, 0], w=640, h=1000), 'cuerpo_arriba.webp', (100, 0, 1024, 1536))]


def letra(t):
    return ImageFont.truetype('arialbd.ttf', t)


def armar(filas, titulos, alto, margen=150):
    """filas: [(nombre, [imágenes])]"""
    anchos = [max(int(f[1][k].width * alto / f[1][k].height) for f in filas) for k in range(len(titulos))]
    L = Image.new('RGB', (margen + sum(anchos), 40 + alto * len(filas)), (30, 27, 34))
    d = ImageDraw.Draw(L)
    x = margen
    for k, t in enumerate(titulos):
        d.text((x + anchos[k] / 2, 20), t, fill=(240, 236, 244), font=letra(20), anchor='mm')
        for j, (_, ims) in enumerate(filas):
            i = ims[k].resize((int(ims[k].width * alto / ims[k].height), alto), Image.LANCZOS)
            L.paste(i, (x + (anchos[k] - i.width) // 2, 40 + j * alto))
        x += anchos[k]
    for j, (nom, _) in enumerate(filas):
        d.multiline_text((margen / 2, 40 + alto * (j + .5)), nom, fill=(240, 236, 244), font=letra(18), anchor='mm', align='center')
    return L


def cabeza(vrm, salida):
    vistas = [v for _, v, _, _ in CABEZA]
    f = dibujar(vrm, vistas + [dict(v, n=v['n'] + '_yeso', yeso=1) for v in vistas])
    ref = [Image.open(os.path.join(REFS, h)).convert('RGB').crop(r) for _, _, h, r in CABEZA]
    armar([('TU HOJA', ref), ('MODELO', [f[v['n']] for v in vistas]), ('FORMA\nSIN PINTAR', [f[v['n'] + '_yeso'] for v in vistas])], [t for t, *_ in CABEZA], 520).save(os.path.join(salida, 'lamina_cabeza_pelo.png'))
    cara = (490, 380, 812, 700)
    v = hoja('cara', 0, 'retrato_frente.webp', cara, 2080, 650.5, 662.9)[0]
    f.update(dibujar(vrm, [v]))
    r = Image.open(os.path.join(REFS, 'retrato_frente.webp')).convert('RGB')
    armar([('TU HOJA', [r.crop(CABEZA[0][3]), r.crop(cara)]), ('MODELO', [f['frente'], f['cara']])], ['FRENTE', 'CARA'], 900).save(os.path.join(salida, 'lamina_cara.png'))


def recorte(archivo, r):
    """Recorte de una hoja; lo que se pasa del borde sigue con el color del fondo."""
    if not archivo:
        L = Image.new('RGB', (576, 1586), (178, 171, 183))
        ImageDraw.Draw(L).multiline_text((288, 793), 'no hay hoja\nde cuerpo en 3/4', fill=(90, 80, 98), font=letra(40), anchor='mm', align='center')
        return L
    im = Image.open(os.path.join(REFS, archivo)).convert('RGB')
    L = Image.new('RGB', (r[2] - r[0], r[3] - r[1]), im.getpixel((4, 4)))
    L.paste(im, (-r[0], -r[1]))
    return L


def cuerpo(vrm, salida):
    f = dibujar(vrm, [dict(v, w=int(v['w'] * 1.5), h=1500) for _, v, _, _ in CUERPO])
    ref = [recorte(h, r) for _, _, h, r in CUERPO]
    armar([('TU HOJA', ref), ('MODELO', [f[v['n']] for _, v, _, _ in CUERPO])], [t for t, *_ in CUERPO], 1150).save(os.path.join(salida, 'lamina_cuerpo.png'))


def giro(vrm, salida, px=640):
    """La vuelta completa, cada 30 grados."""
    f = dibujar(vrm, [dict(n=str(y), yaw=y, pitch=4, centro=[0, 1.475, -.045], fov=11, dist=2.35, w=px * 2, h=px * 2) for y in range(0, 360, 30)])
    L = Image.new('RGB', (px * 4, px * 3))
    for i in range(12):
        L.paste(f[str(i * 30)].resize((px, px), Image.LANCZOS), (i % 4 * px, i // 4 * px))
        ImageDraw.Draw(L).text((i % 4 * px + 12, i // 4 * px + 10), f'{i * 30}°', fill=(40, 30, 46), font=letra(24))
    L.save(os.path.join(salida, 'giro_pelo.png'))


BUSTO, CARA = dict(dist=2.4, alto=1.24), dict(dist=.95, alto=1.462)
_g = lambda titulo, n, cuadros, **k: (titulo, dict(gesto=n, cuadros=cuadros, **{**BUSTO, **k}))
TOMAS = [('Quieta: respira, parpadea y mira', dict(cuadros=240, dist=1.75, alto=1.34)), ('Hablando', dict(habla=1, cuadros=110, dist=1.3, alto=1.40)), ('Feliz', dict(emo='happy', cuadros=45, dist=1.3, alto=1.40)),
         ('Feliz, hablando', dict(emo='happy', habla=1, cuadros=50, dist=1.3, alto=1.40)), ('Triste', dict(emo='sad', cuadros=50, dist=1.3, alto=1.40)), ('Enojada', dict(emo='angry', cuadros=50, dist=1.3, alto=1.40)),
         ('Sorprendida', dict(emo='surprised', cuadros=45, dist=1.3, alto=1.40)), ('Pensando', dict(emo='thinking', piensa=1, cuadros=70, dist=1.3, alto=1.40)), _g('Guiño', 'guinar', 50, dist=1.3, alto=1.40), _g('Sonrisa de lado', 'sonreir_de_lado', 72, dist=1.3, alto=1.40),
         _g('Mirar de reojo', 'mirar_reojo', 66, dist=1.3, alto=1.40), _g('Saludar', 'saludar', 84), _g('Tomar el té', 'tomar_te', 110), _g('Brazos cruzados', 'cruzar_brazos', 85), _g('Encogerse de hombros', 'encogerse_hombros', 66),
         _g('Mostrar la taza', 'mostrar_taza', 80), _g('Scuba dance', 'scuba_dance', 80), _g('Acomodarse los auriculares', 'acomodar_auriculares', 80)]
GESTOS = [('reposo', 20), ('saludar', 30), ('tomar_te', 60), ('cruzar_brazos', 45), ('pensativa', 45), ('senalar', 40), ('shh', 40), ('six_seven', 30), ('encogerse_hombros', 25), ('acomodar_auriculares', 40)]
CARAS = [('neutral', {}), ('feliz', dict(emo='happy')), ('triste', dict(emo='sad')), ('enojada', dict(emo='angry')), ('sorprendida', dict(emo='surprised')), ('pensando', dict(emo='thinking', piensa=1)),
         *((f'habla: {b}', dict(boca=b, habla=1)) for b in ('a', 'ei', 'o', 'u', 'fv')), ('feliz + a', dict(emo='happy', boca='a', habla=1)), ('guiño', dict(gesto='guinar', c=18)), ('sonrisa de lado', dict(gesto='sonreir_de_lado')),
         ('de reojo', dict(gesto='mirar_reojo')), ('seria', dict(gesto='mirar_seria')), ('suspiro', dict(gesto='suspirar')), ('señalar', dict(gesto='senalar'))]
MANOS = [('reposo', 20, 'rightHand', 0), ('reposo', 20, 'rightHand', 90), ('saludar', 34, 'rightMiddleProximal', 0), ('festejar', 30, 'rightHand', 0), ('senalar', 40, 'rightHand', 30), ('tomar_te', 60, 'rightHand', -30),
         ('encogerse_hombros', 25, 'rightMiddleProximal', 0), ('shh', 40, 'rightHand', 0), ('cruzar_brazos', 45, 'leftHand', 0), ('pensativa', 50, 'leftHand', 0), ('six_seven', 30, 'leftMiddleProximal', 0), ('acomodar_auriculares', 40, 'leftHand', 0)]


def momento(vrm, cuadros, vista, **que):
    """Un solo cuadro, con el visor real: `cuadros` después de empezar `que` (un gesto, una emoción o un sonido)."""
    sigue = {k: v for k, v in que.items() if k != 'gesto'}
    return dibujar(vrm, [dict(cuadros=2, graba=False, **vista), dict(cuadros=cuadros, graba=False, **que, **vista), dict(cuadros=1, **sigue, **vista)], 'movimiento.html', 150)['0000']


def grilla(ims, titulos, cols, tam, archivo):
    w, h = tam
    L = Image.new('RGB', (cols * w, -(-len(ims) // cols) * h), (178, 171, 183))
    for i, (im, t) in enumerate(zip(ims, titulos)):
        q = im.height - round(im.width * h / w)  # recorta alto para que entre sin deformar
        im = im.crop((0, q // 2, im.width, im.height - (q - q // 2))).resize(tam, Image.LANCZOS)
        ImageDraw.Draw(im).text((12, 10), t, fill=(40, 30, 46), font=letra(22))
        L.paste(im, (i % cols * w, i // cols * h))
    L.save(archivo)


def gestos(vrm, salida):
    with ThreadPoolExecutor() as ex:
        ims = list(ex.map(lambda g: momento(vrm, g[1], BUSTO, **({} if g[0] == 'reposo' else dict(gesto=g[0]))), GESTOS))
    grilla(ims, [n.replace('_', ' ') for n, _ in GESTOS], 5, (480, 600), os.path.join(salida, 'lamina_gestos.png'))


def expresiones(vrm, salida):
    with ThreadPoolExecutor() as ex:
        ims = list(ex.map(lambda c: momento(vrm, c[1].get('c', 32 if 'gesto' in c[1] else 22), CARA, **{k: v for k, v in c[1].items() if k != 'c'}), CARAS))
    grilla(ims, [n for n, _ in CARAS], 6, (460, 460), os.path.join(salida, 'lamina_expresiones.png'))


def manos(vrm, salida):
    with ThreadPoolExecutor() as ex:
        ims = list(ex.map(lambda m: momento(vrm, m[1], dict(hueso=m[2], yaw=m[3], dist=.62), **({} if m[0] == 'reposo' else dict(gesto=m[0]))), MANOS))
    grilla(ims, [m[0].replace('_', ' ') for m in MANOS], 6, (460, 460), os.path.join(salida, 'lamina_manos.png'))


def video(vrm, salida):
    """Quieta, hablando, con cada emoción y con los gestos de siempre, en el visor real."""
    with ThreadPoolExecutor() as ex:
        tomas = list(ex.map(lambda t: dibujar(vrm, [t[1]], 'movimiento.html', 170), TOMAS))
    ancho, alto = tomas[0]['0000'].size
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ancho}x{alto}', '-r', '30', '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '17', '-movflags', '+faststart',
                           os.path.join(salida, 'movimiento_cuerpo.mp4')], stdin=subprocess.PIPE)
    for (titulo, _), f in zip(TOMAS, tomas):
        for k in sorted(f):
            ImageDraw.Draw(f[k]).text((22, 20), titulo, fill=(40, 30, 46), font=letra(26))
            ff.stdin.write(f[k].tobytes())
    ff.stdin.close()
    assert ff.wait() == 0, 'ffmpeg falló'


if __name__ == '__main__':
    os.makedirs(sys.argv[2], exist_ok=True)
    with ThreadPoolExecutor() as ex:
        for t in [ex.submit(f, os.path.abspath(sys.argv[1]), sys.argv[2]) for f in (cuerpo, gestos, expresiones, manos, cabeza, giro, video)]:
            t.result()
    print('láminas en', os.path.abspath(sys.argv[2]))
