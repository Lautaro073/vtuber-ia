"""Dibuja la ropa que viene de afuera con el estilo de Tinta: conserva sus líneas (canalé, costuras, botones) y les suma luz, sombra y
núcleo de borde duro según los pliegues de la malla, más la sombra que una prenda tira sobre otra (prendas.npz, de vestir.py).

  python pintar_prendas.py <texturas originales> <carpeta de trabajo>
"""
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

N = 2048
PAL = {'Camisa': dict(luz=(226, 218, 236), base=(205, 195, 219), sombra=(165, 151, 187), nucleo=(134, 119, 160)), 'Chaleco': dict(luz=(74, 67, 89), base=(60, 54, 73), sombra=(45, 40, 57), nucleo=(39, 34, 50)),
       'Corbata': dict(luz=(68, 61, 82), base=(43, 38, 54), sombra=(31, 27, 41), nucleo=(24, 20, 32)), 'Pantalon': dict(luz=(61, 55, 74), base=(50, 45, 62), sombra=(38, 34, 49), nucleo=(30, 26, 39))}
CORTE = {'Camisa': (.13, -.10, -.27), 'Chaleco': (.085, -.06, -.22), 'Corbata': (.12, -.10, -.26), 'Pantalon': (.16, -.13, -.30)}  # luz, sombra, núcleo


def limpio(m, area=700):
    """Saca las manchitas sueltas: deja solo las sombras con tamaño de pliegue."""
    n, L, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8), connectivity=8); chica = np.nonzero(st[:, cv2.CC_STAT_AREA] < area)[0]; q = np.isin(L, chica[chica > 0]).astype(np.uint8); return m * (1 - cv2.dilate(q, np.ones((9, 9), np.uint8)))


def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


tex, obra = sys.argv[1:3]; D = np.load(f'{obra}/prendas.npz')
for n, pal in PAL.items():
    im = cv2.imread(f'{tex}/{n}.png')[..., ::-1].astype(np.float32); q = (im // 4).astype(np.int64); q = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]; v, c = np.unique(q, return_counts=True); fondo = np.median(im[q == v[c.argmax()]], 0)
    lin = np.clip(im / fondo, 0, 1.45)  # lo que dibujó el original, como multiplicador
    def mapa(k, s):
        a = D[f'{n}_{k}'].astype(np.float32); m = D[n + '_msk'] if a.shape[0] == 1024 else cv2.resize(D[n + '_msk'].astype(np.uint8), a.shape[:2][::-1], interpolation=cv2.INTER_NEAREST) > 0
        i = distance_transform_edt(~m, return_distances=False, return_indices=True); a = a[i[0], i[1]]; return cv2.resize(cv2.GaussianBlur(a, (0, 0), s), (N, N), interpolation=cv2.INTER_CUBIC)
    s = mapa('det', 2.2) + (.16 if n == 'Camisa' else .05) * mapa('hondo', 2.2); som = mapa('som', 1.4) * ss(mapa('cara', 1.4), .05, .20); L, S, K = CORTE[n]; e = .012; col = np.zeros((N, N, 3), np.float32) + np.array(pal['base'], np.float32)
    for m, k in ((ss(s, L - e, L + e), 'luz'), (1 - ss(s, S - e, S + e), 'sombra'), (ss(som, .42, .58), 'sombra'), (np.maximum(1 - ss(s, K - e, K + e), ss(som, .42, .58) * (1 - ss(s, S - e, S + e))), 'nucleo')): m = limpio(m)[..., None]; col = col * (1 - m) + np.array(pal[k], np.float32) * m
    cv2.imwrite(f'{obra}/{n}.png', np.clip(col * lin, 0, 255).astype(np.uint8)[..., ::-1])
    print(n, 'fondo', fondo.astype(int), 'sombra %.0f%% núcleo %.0f%% luz %.0f%%' % tuple(100 * (f[D[n + '_msk']]).mean() for f in (cv2.resize(s, (1024, 1024)) < S, cv2.resize(s, (1024, 1024)) < K, cv2.resize(s, (1024, 1024)) > L)))
