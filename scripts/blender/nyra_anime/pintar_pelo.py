"""Dibuja las texturas del pelo de NYRA como mechones de anime: color plano, sombra de borde duro, pocas líneas que se
afinan en las puntas, brillo suave en la coronilla y lima que entra en picos.

  python pintar_pelo.py <carpeta> [outer|inner|streak|crown]

Cada textura es un atlas con columnas para mechones anchos, medianos y finos; estilo.py reparte los mechones. En y: 0 = raíz,
1 = punta; el brillo cae en y = 0.25. En x: el lado 1 es el de la sombra.
"""
import json
import sys

import cv2
import numpy as np

H, W, SS, PAD = 2048, 2048, 2, 6
COLS = [('ancho', 416, True), ('ancho', 416, True), ('ancho', 416, False), ('medio', 288, True), ('medio', 288, False), ('fino', 160, False), ('reverso', 64, False)]
LILA = dict(base=(219, 206, 225), raiz=(190, 172, 203), sombra=(187, 167, 201), luz=(235, 226, 240), brillo=(247, 241, 250), linea=(112, 88, 131))
LIMA = dict(base=(203, 236, 108), raiz=(203, 236, 108), sombra=(165, 204, 78), luz=(227, 247, 152), brillo=(239, 252, 188), linea=(108, 138, 52))
LILA_S = dict(base=(164, 141, 182), raiz=(140, 116, 159), sombra=(138, 114, 157), luz=(177, 155, 194), brillo=(188, 168, 204), linea=(86, 64, 107))
LIMA_S = dict(base=(154, 192, 74), raiz=(154, 192, 74), sombra=(121, 158, 54), luz=(175, 210, 96), brillo=(186, 218, 112), linea=(80, 106, 40))


def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Columna:
    """Máscaras de un mechón, dibujadas al doble de tamaño y reducidas al final."""

    def __init__(self, w):
        self.w = w
        self.m = {k: np.zeros((H * SS, w * SS), np.uint8) for k in ('sombra', 'linea', 'luz', 'brillo', 'medio', 'lima')}

    def forma(self, capa, y, x, g0, g1=None):
        """Trazo casi vertical: eje x(y) en 0..1 y medio ancho a cada lado (en 0..1 del mechón)."""
        g1 = g0 if g1 is None else g1
        u = self.w - 2 * PAD
        P = np.r_[np.c_[PAD + (x - g0) * u, y * H], np.c_[PAD + (x + g1) * u, y * H][::-1]] * SS
        cv2.fillPoly(self.m[capa], [np.round(P * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)

    def salida(self):
        r = {k: cv2.resize(v, (self.w, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 for k, v in self.m.items()}
        return r


def huso(n=40):
    t = np.linspace(0, 1, n)
    return t, np.sin(np.pi * t)


def mechon(tipo, w, brillo, lima, rng):
    c = Columna(w)
    if tipo == 'reverso':  # cara de abajo del mechón: solo sombra
        c.m['sombra'][:] = 255
        if lima is not None:
            c.m['lima'][int(lima * H * SS):] = 255
        return c.salida()
    cm = {'ancho': 4.0, 'medio': 2.0, 'fino': .8}[tipo]  # ancho real aproximado: para que las líneas pesen lo mismo en todos
    mm = .1 / cm
    t, s = huso()

    def curva(y, x0, x1, amp, f=1.0):
        fase = rng.uniform(0, 6.28)
        k = (y - y[0]) / max(1e-6, y[-1] - y[0])
        return x0 + (x1 - x0) * ss(k, 0, 1) + amp * np.sin(k * 6.28 * f + fase) * np.sin(np.pi * k)

    # sombra: husos largos y encimados contra el borde, como pinceladas
    for i in range({'ancho': 5, 'medio': 4, 'fino': 3}[tipo]):
        a = rng.uniform(.0, .62); b = min(1.02, a + rng.uniform(.30, .55)); y = a + (b - a) * t
        c.forma('sombra', y, np.full_like(t, 1.03), rng.uniform(.13, .27) * s ** .7 + .012 * np.sin(t * rng.uniform(9, 16) + rng.uniform(0, 6)) * s, .3 * np.ones_like(s))
    # raíz: cuñas que bajan desde la coronilla
    for i in range({'ancho': 5, 'medio': 3, 'fino': 1}[tipo]):
        x = rng.uniform(.05, .95); L = rng.uniform(.07, .20); y = L * t
        c.forma('sombra', y, curva(y, x, x + rng.uniform(-.04, .04), 0), rng.uniform(.03, .075) * (1 - t) ** 1.1)
    # líneas: pocas, con cuerpo al medio y puntas finas
    n = {'ancho': 3, 'medio': 1, 'fino': 0}[tipo]
    xs = (np.arange(n) + .5) / max(1, n) * .74 + .10 + rng.uniform(-.05, .05, n)
    for i, x in enumerate(xs):
        a = rng.choice([0, 0, .05, .16]); b = rng.uniform(.72, .99); y = a + (b - a) * t
        eje = curva(y, x, x + rng.uniform(-.07, .07), .012, rng.uniform(.6, 1.2))
        g = rng.uniform(1.0, 1.35) * mm * .5 * s ** .75 * (1 - .25 * t)
        c.forma('linea', y, eje, g)
        if rng.random() < .8:  # luz fina pegada a la línea, del lado iluminado
            j = slice(6, 34)
            c.forma('luz', y[j], eje[j] - mm * 1.5, mm * rng.uniform(.5, .9) * np.sin(np.pi * np.linspace(0, 1, 28)))
    # líneas cortas que suben desde la punta: el mechón se abre
    for i in range({'ancho': 3, 'medio': 2, 'fino': 1}[tipo]):
        a = rng.uniform(.66, .86); y = a + (1.0 - a) * t
        x = (i + rng.uniform(.3, .7)) / {'ancho': 3, 'medio': 2, 'fino': 1}[tipo]
        c.forma('linea', y, curva(y, .08 + .84 * x, .5 + (x - .5) * .55, .006), rng.uniform(.8, 1.2) * mm * .5 * (t ** .6) * (1 - .35 * t))
    # contorno: línea finita en los dos bordes, que nace recién pasada la coronilla
    y = np.linspace(.03, 1.0, 40); g = {'ancho': .42, 'medio': .40, 'fino': .30}[tipo] * mm * np.clip((y - .03) / .16, 0, 1) ** .7
    for x in (0, 1):
        c.forma('linea', y, np.full_like(y, x), g + (.02 if x == 0 else 0), g + (.02 if x == 1 else 0))
    # luces sueltas
    for i in range({'ancho': 3, 'medio': 1, 'fino': 1}[tipo]):
        a = rng.uniform(.34, .62); b = a + rng.uniform(.14, .30); y = a + (b - a) * t; x = rng.uniform(.08, .62)
        c.forma('luz', y, curva(y, x, x + rng.uniform(-.05, .05), .01), rng.uniform(.8, 1.8) * mm * s)
    # brillo de la coronilla: astillas verticales alrededor de y = .25
    if brillo:
        k = {'ancho': 6, 'medio': 3}[tipo]
        for i in range(k):
            x = .05 + (i + .5) / k * .70 + rng.uniform(-.02, .02); an = .70 / k * rng.uniform(.30, .52)
            m = .25 + rng.uniform(-.012, .012); y0, y1 = m - rng.uniform(.022, .060), m + rng.uniform(.022, .070)
            y = y0 + (y1 - y0) * t
            c.forma('luz', y0 - .018 + (y1 - y0 + .036) * t, np.full_like(t, x), an * 1.35 * s ** .8)
            c.forma('brillo', y, np.full_like(t, x), an * s ** .8)
    # lima: entra en picos, primero un tono intermedio y después el pleno
    if lima is not None:
        for capa, d, alto in (('medio', -.045, .085), ('lima', .0, .075)):
            c.forma(capa, np.linspace(lima + d + alto, 1.05, 4), np.full(4, .5), np.full(4, .8))
            k = {'ancho': 9, 'medio': 6, 'fino': 3}[tipo]
            for i in range(k):
                x = (i + .5) / k + rng.uniform(-.03, .03); y0 = lima + d + rng.uniform(-.05, .055); y = y0 + (lima + d + alto + .012 - y0) * t
                c.forma(capa, y, np.full_like(t, x), .66 / k * t ** 1.25)
    return c.salida()


def componer(m, P, Q, raiz):
    """P: paleta lila, Q: lima. raiz: oscurecido vertical suave cerca del nacimiento."""
    def pintar(p, kb=1.0):
        a = lambda k: np.array(p[k], np.float32)
        c = a('base') * (1 - raiz) + a('raiz') * raiz
        for k, f in (('sombra', 1), ('luz', .85), ('brillo', kb), ('linea', .92)):
            c = c * (1 - m[k] * f) + a(k) * m[k] * f
        return c
    li, lm = pintar(P, .80), pintar(Q, .6)
    out = li * (1 - m['medio'] * .5) + lm * m['medio'] * .5
    return out * (1 - m['lima']) + lm * m['lima']


def oscurecer(p, k):
    return {a: tuple(np.array(b) * np.array(k)) for a, b in p.items()}


def textura(nombre, out):
    lima = dict(outer=.74, inner=.54, streak=.20, crown=None)[nombre]
    osc = (.925, .905, .935) if nombre == 'inner' else (1, 1, 1)
    rng = np.random.default_rng(dict(outer=11, inner=23, streak=37, crown=5)[nombre])
    y = (np.arange(H) + .5) / H
    raiz = ((1 - ss(y, 0, .17)) * .75)[:, None, None].astype(np.float32)
    lit, sh = [], []
    for tipo, w, brillo in COLS:
        m = mechon(tipo, w, brillo and nombre != 'inner', lima, rng)
        lit.append(componer(m, oscurecer(LILA, osc), oscurecer(LIMA, osc), raiz)); sh.append(componer(m, oscurecer(LILA_S, osc), oscurecer(LIMA_S, osc), raiz))
    for n, c in (('lit', lit), ('shade', sh)):
        a = cv2.resize(np.clip(np.concatenate(c, 1), 0, 255).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA)  # 0,2 mm por píxel: sobra y no le come memoria al directo
        cv2.imwrite(f'{out}/hair_{nombre}_{n}.png', a[..., ::-1])


if __name__ == '__main__':
    out = sys.argv[1]
    assert sum(c[1] for c in COLS) == W
    m = np.full((8, W, 3), 255, np.uint8); m[:, W - COLS[-1][1]:] = 0  # el reverso no lleva contorno de malla: atravesaba el frente y se veía punteado
    cv2.imwrite(f'{out}/hair_contorno.png', m)
    json.dump({'cols': COLS, 'pad': PAD, 'w': W}, open(f'{out}/pelo_cols.json', 'w'))
    for n in sys.argv[2:] or ('outer', 'inner', 'streak', 'crown'):
        textura(n, out)
