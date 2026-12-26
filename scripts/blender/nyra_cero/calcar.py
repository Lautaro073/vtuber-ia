"""Saca de las hojas de cuerpo dónde van las sombras de los pliegues (Python del sistema: necesita PIL, scipy y cv2).

python scripts/blender/nyra_cero/calcar.py   → tonos.npz, que después usa ropa.py
Guarda solo un mapa limpio de claridad por vista, sin líneas, costuras ni textura; el color lo pone ropa.py.
"""
import os
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from lamina import AQUI, REFS

# vista: hoja y recorte (x0, y0, x1, y1) en px de la hoja
VISTAS = {'frente': ('cuerpo_frente', (240, 270, 780, 1480)), 'espalda': ('cuerpo_espalda', (240, 270, 780, 1480)), 'der': ('cuerpo_perfil_der', (330, 250, 670, 1480)), 'izq': ('cuerpo_perfil_izq', (350, 250, 690, 1480))}
# lo que va modelado aparte: cordones, auriculares, bolsillos y manos
QUITAR = {'frente': [(458, 362, 490, 545), (522, 362, 554, 545), (434, 290, 586, 380), (333, 878, 438, 1062), (582, 878, 685, 1062)], 'espalda': [(414, 250, 614, 328), (332, 832, 420, 1012), (598, 832, 690, 1012)],
          'der': [(523, 250, 604, 358), (428, 250, 530, 288), (428, 878, 575, 1060), (468, 800, 560, 895)], 'izq': [(414, 250, 494, 358), (486, 250, 582, 290), (424, 832, 562, 1012), (448, 770, 530, 850)]}


def variacion_total(f, lam, n=120):
    """Chambolle: alisa la trama y deja nítido el borde de cada pliegue (un desenfoque los vuelve manchas)."""
    p, g = np.zeros((2,) + f.shape), np.zeros((2,) + f.shape)
    for _ in range(n):
        d = -p.sum(0)
        d[1:] += p[0, :-1]
        d[:, 1:] += p[1][:, :-1]
        g[0, :-1], g[1][:, :-1] = np.diff(f + d, axis=0), np.diff(f + d, axis=1)
        p = (p - .125 * g) / (1 + .125 * np.sqrt((g ** 2).sum(0)) / lam)
    return f + d


def tono(vista):
    hoja, rec = VISTAS[vista]
    a = np.asarray(Image.open(os.path.join(REFS, hoja + '.webp')).convert('RGB').crop(rec)).astype(np.float32)
    mx, mn = a.max(2), a.min(2)
    tela = (a[..., 2] - a[..., 1] > 10) & (mx < 175) & (mx - mn > 12) & (a[..., 0] > a[..., 1])  # violetas: ni piel, ni pelo, ni fondo, ni auriculares
    tela = nd.binary_opening(nd.binary_closing(tela, iterations=2), iterations=2)
    for x0, y0, x1, y1 in QUITAR[vista]:
        tela[max(y0 - rec[1], 0):y1 - rec[1], max(x0 - rec[0], 0):x1 - rec[0]] = False
    L = a @ np.array([.299, .587, .114], np.float32)
    for op, n in ((cv2.MORPH_CLOSE, 7), (cv2.MORPH_OPEN, 5)):  # líneas oscuras finas y costuras claras
        M = cv2.morphologyEx(L, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
        L = np.where(np.abs(M - L) > 4, M, L)
    adentro = nd.binary_erosion(tela, iterations=3)
    i = nd.distance_transform_edt(~adentro, return_distances=False, return_indices=True)
    L = np.where(adentro, L, cv2.GaussianBlur(L[tuple(i)], (0, 0), 3))  # fuera de la tela repite el borde
    L = variacion_total(cv2.GaussianBlur(L, (0, 0), .8), 6)
    return np.clip(np.interp(L, np.percentile(L[adentro], [1, 5, 50, 95, 99.5]), [0, .1, .5, .9, 1]) * 255, 0, 255).astype(np.uint8), tela


if __name__ == '__main__':
    out = {}
    for k, (_, rec) in VISTAS.items():
        out[k], tela = tono(k)
        out[k + '_marco'] = np.array(rec[:2], float)
        print(k, out[k].shape, f'tela {tela.mean():.0%}')
    np.savez_compressed(os.path.join(AQUI, 'tonos.npz'), **out)
    print('tonos.npz', os.path.getsize(os.path.join(AQUI, 'tonos.npz')) // 1024, 'KB')
