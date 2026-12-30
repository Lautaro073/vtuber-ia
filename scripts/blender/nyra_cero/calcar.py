"""Saca de las hojas de cuerpo dónde van las sombras de los pliegues (Python del sistema: necesita PIL, scipy y cv2).

python scripts/blender/nyra_cero/calcar.py   → tonos.npz, que después usa ropa.py
Guarda un mapa de claridad por vista, al doble de la hoja y con el borde de cada pliegue nítido; el color lo pone ropa.py. Lo que
va modelado o pintado aparte (cordones, auriculares, manos, elásticos, costuras del hombro) se tapa con la tela de alrededor.
"""
import os
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from lamina import AQUI, REFS

ESCALA = 2
# vista: hoja y recorte (x0, y0, x1, y1) en px de la hoja
VISTAS = {'frente': ('cuerpo_frente', (240, 270, 780, 1480)), 'espalda': ('cuerpo_espalda', (240, 270, 780, 1480)), 'der': ('cuerpo_perfil_der', (330, 250, 670, 1480)), 'izq': ('cuerpo_perfil_izq', (350, 250, 690, 1480))}
# en px de la hoja: cordones, auriculares, bolsillos del cargo, elásticos, puños y manos
QUITAR = {'frente': [(465, 362, 485, 540), (525, 362, 545, 540), (434, 290, 586, 380), (333, 878, 438, 1062), (582, 878, 685, 1062), (376, 733, 645, 789), (296, 764, 384, 850), (634, 764, 720, 850)],
          'espalda': [(414, 250, 614, 328), (332, 832, 420, 1012), (598, 832, 690, 1012), (366, 709, 646, 759), (300, 736, 376, 832), (636, 736, 706, 832)],
          'der': [(523, 250, 604, 358), (428, 250, 530, 288), (575, 340, 612, 520), (428, 878, 575, 1060), (394, 733, 480, 806), (552, 730, 622, 785), (474, 768, 556, 895)],
          'izq': [(414, 250, 494, 358), (486, 250, 582, 290), (402, 352, 456, 512), (424, 832, 562, 1012), (388, 707, 458, 759), (566, 731, 602, 781), (448, 735, 542, 850)]}
# costura del hombro caído y la de arriba del hombro
COSTURAS = {'frente': [[(341, 427), (357, 432), (377, 445), (395, 465), (409, 487)], [(677, 432), (660, 436), (640, 447), (622, 470), (613, 485)]], 'espalda': [[(351, 404), (370, 415), (387, 430), (406, 449)], [(672, 405), (652, 416), (635, 431), (613, 451)]],
            'der': [[(486, 338), (486, 425)], [(432, 480), (455, 450), (485, 427), (515, 435), (538, 452)]], 'izq': [[(540, 325), (538, 409)], [(488, 442), (495, 434), (510, 420), (538, 410), (562, 420), (582, 440)]]}

# esquinas de la solapa y del bolsillo de abajo del cargo (arriba izq., arriba der., abajo der., abajo izq.) y su tamaño real en mm
BOLSILLOS = {'der': {'solapa': [(443, 884), (568, 887), (567, 936), (439, 933)], 'fuelle': [(439.5, 934), (567, 937), (568, 1049), (433, 1046)]},
             'izq': {'solapa': [(430, 846), (544, 841), (546, 891), (431, 896)], 'fuelle': [(431.5, 897), (546.5, 892), (556, 998), (435, 1004)]}}
MM = {'solapa': (150, 55), 'fuelle': (150, 124)}


def variacion_total(f, lam, n=80):
    """Chambolle: alisa la trama y deja nítido el borde de cada pliegue (un desenfoque los vuelve manchas)."""
    p, g = np.zeros((2,) + f.shape), np.zeros((2,) + f.shape)
    for _ in range(n):
        d = -p.sum(0)
        d[1:] += p[0, :-1]
        d[:, 1:] += p[1][:, :-1]
        g[0, :-1], g[1][:, :-1] = np.diff(f + d, axis=0), np.diff(f + d, axis=1)
        p = (p - .125 * g) / (1 + .125 * np.sqrt((g ** 2).sum(0)) / lam)
    return f + d


def rellenar(L, hay):
    """Tapa los huecos con lo que tienen alrededor, de lo más cercano a lo más lejano."""
    out, listo = np.where(hay, L, 0), hay.copy()
    for s in (2, 4, 8, 16, 32, 64, 128, 256):
        a, b = nd.gaussian_filter(L * hay, s), nd.gaussian_filter(hay.astype(np.float32), s)
        pone = ~listo & (b > .08)
        out[pone] = (a[pone] / b[pone])
        listo |= pone
    for _ in range(30):
        out = np.where(hay, L, nd.gaussian_filter(out, 2.5))
    return out


def afilar(f, n=7, dt=.20, s=1.2):
    """Filtro de choque: corre cada tono hacia el lado que le toca y el borde del pliegue queda como pintado."""
    menor = lambda a, b: np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0)
    for _ in range(n):
        gy, gx = np.gradient(nd.gaussian_filter(f, s))
        (gyy, _), (gxy, gxx) = np.gradient(gy), np.gradient(gx)
        lado = (gxx * gx * gx + 2 * gxy * gx * gy + gyy * gy * gy) / (np.hypot(gx, gy) ** 3 * .05 + .15)
        d = [menor(np.roll(f, -1, e) - f, f - np.roll(f, 1, e)) for e in (0, 1)]
        f = f - dt * np.tanh(lado) * np.hypot(*d)
    return f


def tono(vista):
    hoja, rec = VISTAS[vista]
    a = np.asarray(Image.open(os.path.join(REFS, hoja + '.webp')).convert('RGB').crop(rec)).astype(np.float32)
    mx, mn = a.max(2), a.min(2)
    tela = (a[..., 2] - a[..., 1] > 10) & (mx < 175) & (mx - mn > 12) & (a[..., 0] > a[..., 1])  # violetas: ni piel, ni pelo, ni fondo, ni auriculares
    tela = nd.binary_erosion(nd.binary_opening(nd.binary_closing(tela, iterations=2), iterations=2), iterations=3)
    tapa = np.zeros(tela.shape, np.uint8)
    for x0, y0, x1, y1 in QUITAR[vista]:
        tapa[max(y0 - rec[1], 0):y1 - rec[1], max(x0 - rec[0], 0):x1 - rec[0]] = 1
    for c in COSTURAS[vista]:
        cv2.polylines(tapa, [np.round((np.array(c) - rec[:2]) * 8).astype(np.int32)], False, 1, 9, cv2.LINE_8, 3)
    hay = tela & (tapa == 0)
    gris = a @ np.array([.299, .587, .114], np.float32)
    L = variacion_total(rellenar(gris, hay), 1.6)
    claro = lambda q: (np.interp(q, np.percentile(L[hay], [1, 5, 50, 95, 99.5]), [0, .1, .5, .9, 1]) * 255).astype(np.float32)
    listo = lambda t: np.clip(afilar(t), 0, 255).astype(np.uint8)
    grande = lambda q: cv2.resize(q.astype(np.float32), None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_CUBIC)
    dibujo = np.clip(nd.gaussian_filter(nd.binary_dilation(hay, iterations=2).astype(np.float32), 2), 0, 1)  # en lo rellenado, afilar dejaba escalones
    t = afilar(grande(claro(L)))
    t += (grande(claro(nd.gaussian_filter(L, 5))) - t) * (1 - grande(dibujo))
    out = {vista: np.clip(t, 0, 255).astype(np.uint8), vista + '_marco': np.array(rec[:2], float)}
    entero = claro(variacion_total(gris, 1.2))
    for k, p in BOLSILLOS.get(vista, {}).items():  # enderezados, a 2 px por mm
        w, h = np.array(MM[k]) * 2
        M = cv2.getPerspectiveTransform(np.float32(p) - np.float32(rec[:2]), np.float32([(0, 0), (w, 0), (w, h), (0, h)]))
        out[f'{k}_{vista}'] = listo(cv2.warpPerspective(entero, M, (int(w), int(h)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out, hay


if __name__ == '__main__':
    out = {'escala': ESCALA}
    for k in VISTAS:
        mapas, hay = tono(k)
        out.update(mapas)
        print(k, out[k].shape, f'tela {hay.mean():.0%}')
    np.savez_compressed(os.path.join(AQUI, 'tonos.npz'), **out)
    print('tonos.npz', os.path.getsize(os.path.join(AQUI, 'tonos.npz')) // 1024, 'KB')
