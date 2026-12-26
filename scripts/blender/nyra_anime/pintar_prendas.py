"""Dibuja la ropa que viene de afuera con el estilo de Tinta: conserva sus líneas (canalé, costuras, botones) y les suma luz, sombra y
núcleo de borde duro según los pliegues de la malla, más la sombra que una prenda tira sobre otra (prendas.npz, de vestir.py).

  python pintar_prendas.py <texturas originales> <carpeta de trabajo>
"""
import sys

import cv2
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt

N = 2048
PAL = {'Tapado': dict(luz=(169, 162, 177), base=(153, 146, 162), sombra=(119, 110, 133), nucleo=(94, 85, 109)), 'Sueter': dict(luz=(241, 235, 243), base=(225, 218, 228), sombra=(190, 180, 198), nucleo=(161, 149, 171)),
       'Camisa': dict(luz=(226, 218, 236), base=(205, 195, 219), sombra=(165, 151, 187), nucleo=(134, 119, 160)), 'Chaleco': dict(luz=(74, 67, 89), base=(60, 54, 73), sombra=(45, 40, 57), nucleo=(39, 34, 50)),
       'Corbata': dict(luz=(68, 61, 82), base=(43, 38, 54), sombra=(31, 27, 41), nucleo=(24, 20, 32)), 'Pantalon': dict(luz=(61, 55, 74), base=(50, 45, 62), sombra=(38, 34, 49), nucleo=(30, 26, 39))}
CORTE = {'Tapado': (.15, -.075, -.20), 'Sueter': (.10, -.07, -.20), 'Camisa': (.13, -.10, -.27), 'Chaleco': (.085, -.06, -.22), 'Corbata': (.12, -.10, -.26), 'Pantalon': (.16, -.13, -.30)}  # luz, sombra, núcleo

# Pliegues dibujados de frente con los brazos abajo, en metros: (dónde, tono, [(x, z, medio ancho), ...])
TRAZOS = {'Tapado': [
    ('cuerpo', 'sombra', [(-.113, 1.190, 0), (-.095, 1.120, .006), (-.070, 1.040, .009), (-.046, .965, .009), (-.036, .915, .005), (-.034, .87, 0)]),
    ('cuerpo', 'sombra', [(.115, 1.195, 0), (.098, 1.120, .005), (.073, 1.040, .008), (.048, .965, .008), (.038, .915, .005), (.036, .85, 0)]),
    ('cuerpo', 'sombra', [(-.108, 1.100, 0), (-.103, 1.000, .006), (-.094, .900, .010), (-.086, .800, .007), (-.088, .700, .003), (-.096, .570, 0)]),
    ('cuerpo', 'sombra', [(-.060, .930, .002), (-.066, .850, .005), (-.061, .750, .004), (-.064, .610, 0)]),
    ('cuerpo', 'sombra', [(.103, 1.070, 0), (.100, .980, .004), (.089, .870, .010), (.079, .770, .007), (.079, .680, .003), (.086, .540, 0)]),
    ('cuerpo', 'sombra', [(.122, 1.020, 0), (.120, .930, .004), (.113, .840, .005), (.112, .740, .002), (.116, .660, 0)]),
    ('cuerpo', 'sombra', [(-.112, .440, .011), (-.120, .530, .007), (-.114, .680, 0)]), ('cuerpo', 'sombra', [(-.166, .440, .009), (-.160, .560, .006), (-.150, .720, 0)]), ('cuerpo', 'sombra', [(-.056, .440, .006), (-.062, .510, .004), (-.058, .590, 0)]),
    ('cuerpo', 'sombra', [(.102, .440, .010), (.108, .520, .006), (.101, .640, 0)]), ('cuerpo', 'sombra', [(.160, .440, .010), (.153, .570, .006), (.146, .740, 0)]), ('cuerpo', 'sombra', [(.062, .440, .005), (.058, .500, .003), (.061, .570, 0)]),
    ('manga', 'sombra', [(.128, 1.240, 0), (.143, 1.180, .008), (.150, 1.110, .014), (.152, 1.050, .017), (.156, .980, .018), (.162, .920, .017), (.170, .850, .015)]),  # contra el cuerpo: del lado de la luz se perdía
    ('manga', 'sombra', [(-.144, 1.257, 0), (-.147, 1.199, .008), (-.140, 1.144, .006), (-.123, 1.081, 0)]), ('manga', 'sombra', [(-.196, 1.136, 0), (-.181, 1.093, .005), (-.156, 1.056, .006), (-.125, 1.035, 0)]), ('manga', 'sombra', [(-.226, .970, 0), (-.225, .930, .006), (-.228, .869, .01)]),
    ('manga', 'sombra', [(.182, 1.229, 0), (.183, 1.174, .006), (.169, 1.115, .005), (.147, 1.063, 0)]), ('manga', 'sombra', [(.214, 1.114, 0), (.194, 1.066, .006), (.167, 1.034, .005), (.136, 1.016, 0)]), ('manga', 'sombra', [(.230, .980, 0), (.229, .930, .007), (.233, .858, .012)]),
    ('espalda', 'sombra', [(-.050, 1.060, 0), (-.056, .930, .006), (-.050, .780, .007), (-.058, .600, 0)]), ('espalda', 'sombra', [(.058, 1.000, 0), (.060, .880, .006), (.052, .740, .007), (.058, .560, 0)]),
    ('espalda', 'sombra', [(-.112, .440, .011), (-.106, .560, .006), (-.114, .740, 0)]), ('espalda', 'sombra', [(.118, .440, .010), (.110, .550, .006), (.116, .700, 0)])],
    'Sueter': [('cuerpo', 'sombra', [(-.050, .978, .003), (-.014, 1.008, .007), (.018, 1.052, .004), (.042, 1.095, 0)]), ('cuerpo', 'sombra', [(-.050, .925, .004), (-.016, .938, .006), (.016, .962, .003), (.036, .990, 0)])]}


def trazos(n, D):
    """Los pliegues dibujados, llevados al molde: {(dónde, tono): máscara}, y la posición de cada píxel, que es con lo que mira en qué punto del dibujo cae."""
    m = D[n + '_msk']; i = distance_transform_edt(~m, return_distances=False, return_indices=True); g = lambda k: cv2.resize(D[f'{n}_{k}'][i[0], i[1]], (N, N), interpolation=cv2.INTER_LINEAR)
    pos = g('pos'); brazo = ss(g('brazo'), .35, .65); frente = ss(g('frente'), .05, .15); E = 2500; X0, Z0 = -.42, 1.40; r = {}
    for donde, tono, P in TRAZOS[n]:
        P = np.array(P); t = np.arange(len(P)); q = np.stack([CubicSpline(t, P[:, 0])(np.linspace(0, t[-1], 90)), CubicSpline(t, P[:, 1])(np.linspace(0, t[-1], 90)), np.maximum(PchipInterpolator(t, P[:, 2])(np.linspace(0, t[-1], 90)), 0)], 1)
        d = np.gradient(q[:, :2], axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; w = np.stack([-d[:, 1], d[:, 0]], 1) * q[:, 2:]; borde = np.vstack([q[:, :2] + w, (q[:, :2] - w)[::-1]])
        c = r.setdefault((donde, tono), np.zeros((2600, 2100), np.uint8)); cv2.fillPoly(c, [np.round((borde - [X0, Z0]) * [E, -E] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return ({k: cv2.remap(cv2.GaussianBlur(c, (0, 0), 1.2), (pos[..., 0] - X0) * E, (Z0 - pos[..., 2]) * E, cv2.INTER_LINEAR).astype(np.float32) / 255 * (1 - ss(g('frente'), -.15, -.05) if k[0] == 'espalda' else frente) * (brazo if k[0] == 'manga' else 1 - brazo) for k, c in r.items()}, pos)


def limpio(m, area=700, margen=9):
    """Saca las manchitas sueltas: deja solo las sombras con tamaño de pliegue."""
    n, L, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8), connectivity=8); chica = np.nonzero(st[:, cv2.CC_STAT_AREA] < area)[0]; q = np.isin(L, chica[chica > 0]).astype(np.uint8); return m * (1 - cv2.dilate(q, np.ones((margen, margen), np.uint8)))


def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


tex, obra = sys.argv[1:3]; D = np.load(f'{obra}/prendas.npz')
for n in [k[:-4] for k in D.files if k.endswith('_msk')]:
    pal = PAL[n]
    im = cv2.imread(f'{tex}/{n}.png')[..., ::-1].astype(np.float32); q = (im // 4).astype(np.int64); q = q[..., 0] * 4096 + q[..., 1] * 64 + q[..., 2]; v, c = np.unique(q, return_counts=True); fondo = np.median(im[q == v[c.argmax()]], 0)
    lin = np.clip(im / fondo, 0, 1.45)  # lo que dibujó el original, como multiplicador
    def mapa(k, s):
        a = D[f'{n}_{k}'].astype(np.float32); m = D[n + '_msk'] if a.shape[0] == 1024 else cv2.resize(D[n + '_msk'].astype(np.uint8), a.shape[:2][::-1], interpolation=cv2.INTER_NEAREST) > 0
        i = distance_transform_edt(~m, return_distances=False, return_indices=True); a = a[i[0], i[1]]; return cv2.resize(cv2.GaussianBlur(a, (0, 0), s), (N, N), interpolation=cv2.INTER_CUBIC)
    s = mapa('det', 2.2) + (.16 if n in ('Camisa', 'Tapado') else .05) * mapa('hondo', 2.2); som = mapa('som', 1.4) * ss(mapa('cara', 1.4), .05, .20); L, S, K = CORTE[n]; e = .012; dib = {}
    if n in TRAZOS:  # los pliegues de la malla quedan solo en las mangas; solapas y cuello, lisos y un tono más claros
        dib, pos = trazos(n, D); suelta = mapa('suelta', .8); s = s * ss(mapa('brazo', 1.2), .35, .75) * (1 - np.clip(suelta, 0, 1)); som = som * (1 - np.clip(suelta, 0, 1)) * (1 - ss(mapa('brazo', 1.2), .35, .75))
        if n == 'Sueter': lin = lin + (1 - lin) * (.65 * (np.abs(pos[..., 0]) < .003) * (pos[..., 1] < 0))[..., None]  # en el medio se juntan dos líneas del canalé
    col = np.zeros((N, N, 3), np.float32) + np.array(pal['base'], np.float32)
    for m, k in ((ss(s, L - e, L + e), 'luz'), (1 - ss(s, S - e, S + e), 'sombra'), (ss(som, .42, .58), 'sombra'), (np.maximum(1 - ss(s, K - e, K + e), ss(som, .42, .58) * (1 - ss(s, S - e, S + e))), 'nucleo')): m = limpio(m, *((2600, 31) if dib else ()))[..., None]; col = col * (1 - m) + np.array(pal[k], np.float32) * m
    for (_, tono), m in dib.items(): m = (m * (1 - np.clip(suelta, 0, 1)))[..., None]; col = np.minimum(col, col * (1 - m) + np.array(pal[tono], np.float32) * m)
    if n == 'Tapado': m = (np.clip(suelta, 0, 1) * (1 - np.clip(suelta - 1, 0, 1)))[..., None]; col = col * (1 - m) + (np.array(pal['base'], np.float32) * .35 + np.array(pal['luz'], np.float32) * .65) * m
    cv2.imwrite(f'{obra}/{n}.png', np.clip(col * lin, 0, 255).astype(np.uint8)[..., ::-1])
    print(n, 'fondo', fondo.astype(int), 'sombra %.0f%% núcleo %.0f%% luz %.0f%%' % tuple(100 * (f[D[n + '_msk']]).mean() for f in (cv2.resize(s, (1024, 1024)) < S, cv2.resize(s, (1024, 1024)) < K, cv2.resize(s, (1024, 1024)) > L)))
