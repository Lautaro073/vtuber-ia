"""Dibuja buzo, pantalón, zapatillas y auriculares de NYRA como en las hojas: color plano, pliegues de borde duro (sombra, luz y
línea) y costuras. Las UV de la ropa son moldes planos (v hacia abajo = hacia el puño o el dobladillo, u hacia la derecha de
quien mira), así que la luz de arriba a la derecha vale para todas las piezas.

  python pintar_ropa.py <carpeta> [tops|bottoms|accesorios]
"""
import sys

import cv2
import numpy as np

SS = 2
CAE = np.array([-.42, .91])  # hacia dónde cae la sombra en el molde (abajo a la izquierda)
LIT = dict(base=(80, 55, 88), sombra=(58, 38, 66), nucleo=(45, 28, 52), luz=(104, 76, 113), linea=(29, 16, 36), cordon=(150, 126, 160), cordon_s=(112, 88, 124), costura=(116, 88, 126))
SHA = dict(base=(53, 35, 61), sombra=(39, 24, 46), nucleo=(31, 18, 38), luz=(70, 48, 78), linea=(20, 10, 26), cordon=(104, 82, 116), cordon_s=(78, 58, 90), costura=(78, 56, 88))


def catmull(P, n=70):
    P = np.asarray(P, float); E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    q = np.linspace(0, len(P) - 1 - 1e-9, n); i = q.astype(int); t = (q - i)[:, None]
    a, b, c, d = E[i], E[i + 1], E[i + 2], E[i + 3]
    return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)


class Lienzo:
    def __init__(self, n):
        self.n = n
        self.m = {}

    def capa(self, k):
        return self.m.setdefault(k, np.zeros((self.n * SS, self.n * SS), np.uint8))

    def poli(self, k, P, v=255):
        """P en px de la textura final."""
        cv2.fillPoly(self.capa(k), [np.round(np.asarray(P) * SS * 16).astype(np.int32)], v, cv2.LINE_AA, 4)

    def trazo(self, k, pts, g, afina=True, n=70):
        """Línea de g px que se afina en las puntas; pts en 0..1."""
        C = catmull(pts, n) * self.n; t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
        s = np.linspace(0, 1, n); p = np.sin(np.pi * s) ** .6 if afina else np.ones(n)
        N = np.c_[-t[:, 1], t[:, 0]] * (g / 2 * p)[:, None]
        self.poli(k, np.r_[C + N, (C - N)[::-1]])

    def mancha(self, P, de, hasta, a0=1.0, a1=.15, capa='sombra', k=1.0):
        """Forma cerrada (px) con borde duro; la opacidad va de a0 en `de` a a1 en `hasta` (px)."""
        P = np.asarray(P, float); lo = np.floor(P.min(0) * SS).astype(int) - 2; hi = np.ceil(P.max(0) * SS).astype(int) + 3
        lo = np.clip(lo, 0, self.n * SS - 1); hi = np.clip(hi, 1, self.n * SS)
        m = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        cv2.fillPoly(m, [np.round((P * SS - lo) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        d = np.asarray(hasta, float) - de; L2 = (d @ d) + 1e-9
        y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32) / SS
        t = np.clip(((x - de[0]) * d[0] + (y - de[1]) * d[1]) / L2, 0, 1); t = t * t * (3 - 2 * t)
        c = self.capa(capa)[lo[1]:hi[1], lo[0]:hi[0]]; np.maximum(c, (m * (a0 + (a1 - a0) * t) * k).astype(np.uint8), out=c)

    def lomo(self, pts, r, alto=1.0, punta=.35):
        """Un pliegue: tubo de tela por pts (0..1) con radio r (px); en las puntas se afina hasta `punta`."""
        N = 1024; e = N / self.n; r = r * e
        if not hasattr(self, 'h'): self.h = np.zeros((N, N), np.float32)
        C = catmull(pts, 46) * N; q = np.linspace(0, 1, 46); f = punta + (1 - punta) * np.sin(np.pi * q) ** .7
        lo = np.clip(np.floor(C.min(0) - r - 2).astype(int), 0, N - 1); hi = np.clip(np.ceil(C.max(0) + r + 3).astype(int), 1, N)
        if (hi <= lo).any(): return
        y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32); mejor = np.zeros_like(x)
        for i in range(45):
            A, B = C[i], C[i + 1]; d = B - A; t = np.clip(((x - A[0]) * d[0] + (y - A[1]) * d[1]) / (d @ d + 1e-9), 0, 1)
            D2 = (x - A[0] - t * d[0]) ** 2 + (y - A[1] - t * d[1]) ** 2; k = f[i] + (f[i + 1] - f[i]) * t
            np.maximum(mejor, r * k * alto * .55 * np.clip(1 - D2 / (r * k) ** 2, 0, 1) ** .85, out=mejor)
        z = self.h[lo[1]:hi[1], lo[0]:hi[0]]; np.maximum(z, mejor, out=z)

    def relieve(self, semilla, fuerza=1.0, um=(.40, .10, .90), hueco=20, menos=None, plano=None):
        """Pasa el relieve a sombra, núcleo, luz y línea con luz de arriba a la derecha."""
        N = 1024; rng = np.random.default_rng(semilla)
        ru = lambda e, a: cv2.resize(cv2.GaussianBlur(rng.normal(size=(N // e, N // e)).astype(np.float32), (0, 0), 1.2), (N, N), interpolation=cv2.INTER_CUBIC) * a
        y, x = np.mgrid[0:N, 0:N].astype(np.float32)  # deformación suave: que no parezcan hechos con regla
        h = cv2.remap(self.h, x + ru(32, 16) + ru(12, 3), y + ru(32, 16) + ru(12, 3), cv2.INTER_LINEAR)
        h = cv2.GaussianBlur(h, (0, 0), 1.6) * fuerza; self.hf = h
        gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8
        hondo = np.clip(cv2.GaussianBlur(h, (0, 0), hueco) - h, 0, None); hondo = np.clip(hondo / (np.percentile(hondo[hondo > .3], 80) + 1e-6), 0, 1.15)  # huecos entre pliegues
        n = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1); L_ = np.array([.44, -.62, .65]); L_ /= np.linalg.norm(L_)
        v = (-gx * L_[0] - gy * L_[1] + L_[2]) * n - hondo * (.40 if menos is None else .40 - .17 * menos(x / N, y / N))
        if plano is not None: v = v + (L_[2] - v) * plano(x / N, y / N)  # zonas sin pliegues, junto a las costuras
        v = cv2.resize(cv2.GaussianBlur(v, (0, 0), 1.1), (self.n * SS,) * 2, interpolation=cv2.INTER_CUBIC)
        sm = lambda a, b: np.clip((v - a) / (b - a), 0, 1)
        capas = dict(sombra=1 - sm(um[0] - .012, um[0] + .012), nucleo=(1 - sm(um[1] - .10, um[1] + .02)), luz=sm(um[2] - .02, um[2] + .07) * .5)
        lap = cv2.Laplacian(cv2.GaussianBlur(h, (0, 0), 1.2), cv2.CV_32F)  # donde dos lomos se tocan queda la línea del quiebre
        lap = cv2.resize(lap, (self.n * SS,) * 2, interpolation=cv2.INTER_CUBIC); capas['linea'] = np.clip((lap - .55) / .25, 0, 1) * .75
        for k, a in capas.items():
            c = self.capa(k); np.maximum(c, (a * 255).astype(np.uint8), out=c)

    def costura(self, pts, g=2.0, puntadas=True, dx=5):
        """Costura: línea hundida y pespunte claro al lado."""
        self.trazo('linea', pts, g, afina=False)
        if puntadas:
            C = catmull(pts, 200) * self.n; t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9
            D = C + np.c_[-t[:, 1], t[:, 0]] * dx; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
            for a in np.arange(4, L[-1] - 6, 13):
                P = np.array([[np.interp(x, L, D[:, 0]), np.interp(x, L, D[:, 1])] for x in (a, a + 7.5)]); d = P[1] - P[0]; m = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * .9
                self.poli('costura', np.r_[P + m, (P - m)[::-1]])

    def acanalado(self, u0, u1, v0, v1, paso):
        """Puño o dobladillo tejido: canales verticales con luz y sombra."""
        n = self.n
        self.poli('sombra', np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)]) * n)
        for x in np.arange(u0 * n + paso / 2, u1 * n, paso):
            y0, y1 = v0 * n + 5, v1 * n - 4
            self.poli('base2', [(x - paso * .36, y0 + 3), (x, y0), (x + paso * .20, y0 + 3), (x + paso * .20, y1 - 3), (x, y1), (x - paso * .36, y1 - 3)])
            self.poli('luz', [(x + paso * .00, y0 + 6), (x + paso * .16, y0 + 4), (x + paso * .16, y1 - 8), (x + paso * .00, y1 - 5)])
        for v, g in ((v0, 4.0), (v1, 3.0)):
            self.trazo('linea', [(u0, v), ((u0 + u1) / 2, v), (u1, v)], g, afina=False)

    def salida(self, pal, extra=()):
        n = self.n; c = np.zeros((n, n, 3), np.float32) + np.array(pal['base'], np.float32)
        for k in ('sombra', 'nucleo', 'base2', 'luz', 'cordon', 'cordon_s', 'linea', 'costura') + tuple(extra):
            if k in self.m:
                a = cv2.resize(self.m[k], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
                col = np.array(pal['base' if k == 'base2' else k], np.float32)
                c = c * (1 - a) + col * a
        return c


def espejo(P):
    return [(1 - u, v) for u, v in P]


def tops(L):
    # ------- lomos: torso (x -1..1, y 0 cuello..1 dobladillo)
    T = lambda x, y: (.5 + .195 * x, .50 + .409 * y)
    R = lambda F, pts, r, a=1.0, p=.35: L.lomo([F(*q) for q in pts], r, a, p)
    R(T, [(-1.25, .16), (-.70, .40), (-.26, .64)], 54, .95, .04); R(T, [(1.25, .16), (.72, .39), (.28, .62)], 52, .95, .04)
    R(T, [(-.58, .04), (-.50, .30), (-.60, .62), (-.80, .92)], 62, .85); R(T, [(.60, .04), (.52, .32), (.58, .60), (.78, .92)], 64, .85)
    R(T, [(.24, .12), (.06, .38), (-.24, .66)], 78, .7, .3)
    R(T, [(-1.02, .60), (-.82, .76), (-.70, .93)], 34, .9); R(T, [(1.02, .62), (.84, .78), (.72, .93)], 36, .9)
    R(T, [(-1.02, .955), (-.5, .935), (0, .945), (.5, .932), (1.02, .955)], 34, 1.0, .9)
    # bolsillo: su propia caída
    R(T, [(-.56, .90), (-.20, .815), (.10, .72)], 40, .75); R(T, [(.50, .74), (.36, .84), (.40, .93)], 32, .7); R(T, [(.24, .93), (-.02, .885), (-.30, .915)], 30, .7)
    # espalda: x 0 centro, 1 costado
    for m in (False, True):
        E = (lambda x, y: (1 - (.107 + .188 * x), .53 + .379 * y)) if m else (lambda x, y: (.107 + .188 * x, .53 + .379 * y))
        R(E, [(1.04, .24), (.55, .43), (-.05, .52)], 58, .9); R(E, [(.60, .04), (.52, .36), (.66, .68), (.90, .93)], 60, .85)
        R(E, [(-.05, .70), (.40, .78), (1.04, .66)], 42, .8); R(E, [(-.05, .95), (.5, .935), (1.04, .95)], 34, 1.0, .9); R(E, [(.30, .93), (.42, .84), (.38, .74)], 28, .6)
    # ------- mangas: u = afuera del brazo en .15 (derecha) y .85 (izquierda)
    def manga(m, k):
        # frente: x 0 = afuera del brazo, 1 = lado del cuerpo; t 0 = hombro, 1 = puño. atrás: igual con x negativa
        def M(x, t):
            u, v = .15 + .143 * x, .165 + .227 * t + k
            return (1 - u, v) if m else (u, v)
        g = -1 if m else 1
        w = .02 if m else 0
        for P, r, a in (([(-1.05, .10), (-.5, .31), (0, .42 + w), (.5, .32), (1.05, .09)], 54, .9), ([(-1.05, .67), (-.45, .53), (0, .47 + w), (.5, .57), (1.05, .74)], 44, .95),
                        ([(-1.05, .52), (-.5, .69), (0, .765 + w), (.45, .70), (1.05, .53)], 46, 1.0), ([(-1.05, .90), (-.5, .81), (0, .79 + w), (.5, .86), (1.05, .94)], 38, .95),
                        ([(-1.05, .80), (-.45, .925), (.1, .955), (.6, .935), (1.05, .81)], 34, 1.05), ([(-.40, .0), (-.34, .14), (-.44, .30)], 46, .8), ([(.42, .0), (.36, .14), (.46, .28)], 46, .8)):
            R(M, P, r, a, .75 if len(P) > 3 else .3)
    manga(False, 0); manga(True, -.004)
    # hombro caído
    for m in (False, True):
        P = [(.024, .176), (.068, .150), (.140, .126), (.212, .150), (.276, .176)]
        L.costura(espejo(P)[::-1] if m else P, 2.4, dx=5)
    # ------- capucha: rollos que siguen el borde
    U = lambda u, v: (u, v)
    for P, r in (([(.246, .136), (.350, .176), (.5, .192), (.650, .176), (.754, .136)], 30), ([(.310, .184), (.410, .228), (.5, .240), (.590, .228), (.690, .184)], 32),
                 ([(.410, .262), (.5, .280), (.590, .262)], 24), ([(.262, .110), (.380, .092), (.5, .086), (.620, .092), (.738, .110)], 28), ([(.330, .066), (.420, .042), (.5, .036), (.580, .042), (.670, .066)], 26)):
        R(U, P, r, .9, .6)
    # el pecho queda más limpio que las mangas: es lo que más se ve en cámara
    L.relieve(4, menos=lambda u, v: (v > .47).astype(np.float32), plano=lambda u, v: np.clip((.205 - v) / .03, 0, 1) * (np.abs(u - .5) > .262 - np.clip((v - .125) * 1.1, 0, .06)))
    L.costura([(.5, .132), (.5, .215), (.5, .298)], 2.6, dx=5)
    L.costura([(.242, .1255), (.5, .1255), (.758, .1255)], 2.4, dx=6)
    # ------- bolsillo canguro
    L.pk = pk = [(.4005, .766), (.5995, .766), (.632, .862), (.618, .908), (.382, .908), (.368, .862), (.4005, .766)]
    L.poli('sombra', np.array([(.362, .862), (.3945, .770), (.4005, .766), (.368, .862), (.382, .908), (.374, .908)]) * L.n)
    for a, b in zip(pk[:-1], pk[1:]):
        if a[1] == b[1] == .908:
            continue
        L.trazo('linea', [a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), b], 3.4, afina=False)
    L.trazo('luz', [(.404, .7705), (.5, .7705), (.596, .7705)], 2.4)
    for s in (0, 1):
        m = (lambda P: espejo(P)) if s else (lambda P: P)
        L.costura(m([(.4115, .770), (.3965, .815), (.3815, .862)]), 0.01, dx=0)
    # costuras del cuerpo y puños
    for m in (False, True):
        P = [(.301, .664), (.301, .78), (.301, .905)]
        L.costura(espejo(P) if m else P, 2.0, puntadas=False)
    L.costura([(.110, .53), (.110, .70), (.110, .905)], 2.0, puntadas=False); L.costura([(.890, .53), (.890, .70), (.890, .905)], 2.0, puntadas=False)
    L.acanalado(.100, .900, .909, .953, 15); L.acanalado(.004, .300, .392, .436, 13); L.acanalado(.700, .996, .392, .436, 13)
    # interior de puños y dobladillo: en sombra
    for r in ((.100, .953, .900, 1.0), (.004, .4365, .300, .485), (.700, .4365, .996, .485)):
        L.poli('nucleo', np.array([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]) * L.n)
    # sombra que la capucha y los auriculares tiran sobre el pecho y la espalda
    f = catmull([(.335, .478), (.372, .512), (.424, .538), (.468, .550), (.500, .566), (.536, .549), (.584, .535), (.630, .508), (.665, .478)], 90)
    L.mancha(np.r_[f, [(.665, .44), (.335, .44)]] * L.n, (1000, 960), (1000, 1165), 1, .72); L.mancha(np.r_[f * [1, 1] - [0, .020], [(.665, .44), (.335, .44)]] * L.n, (1000, 960), (1000, 1130), 1, .35, 'nucleo')
    for m in (False, True):
        P = np.r_[catmull([(.095, .606), (.140, .590), (.178, .566), (.206, .540), (.236, .506)], 50), [(.236, .48), (.095, .48)]]; P[:, 0] = 1 - P[:, 0] if m else P[:, 0]
        L.mancha(P * L.n, (0, 990), (0, 1240), 1, .7); L.mancha((P - [0, .022]) * L.n, (0, 990), (0, 1200), 1, .3, 'nucleo')
    # cordones: claros, con contorno y punta de metal
    for u in (.350, .650):
        q = lambda k, x0, y0, x1, y1: L.poli(k, np.array([(u + x0, y0), (u + x1, y0), (u + x1, y1), (u + x0, y1)]) * L.n)
        q('cordon', -.007, .42, .007, .54); q('cordon_s', -.007, .42, -.0005, .54)
        q('linea', -.007, .497, .007, .4985); q('linea', -.007, .5125, .007, .514)


def bottoms(L):
    def pierna(m, k):
        def Z(x, t):  # frente: x 0 = costura de afuera, 1 = entrepierna; t 0 = cintura, 1 = dobladillo. atrás: x negativa
            u, v = .25 + .222 * x, .10 + .785 * t + k
            return (1 - u, v) if m else (u, v)
        w = .018 if m else 0; R = lambda pts, r, a=1.0, p=.35: L.lomo([Z(*q) for q in pts], r, a, p)
        R([(.40, .03), (.44, .26), (.62, .47)], 96, .60); R([(-.46, .03), (-.50, .28), (-.64, .48)], 96, .60)
        R([(1.05, .16), (.78, .21), (.50, .16)], 48, .9); R([(-1.05, .16), (-.78, .215), (-.50, .17)], 48, .9)
        R([(-1.05, .45), (-.55, .56), (0, .635 + w), (.5, .575), (1.05, .43)], 104, .85, .8); R([(-1.05, .80), (-.5, .715), (0, .655 + w), (.5, .72), (1.05, .83)], 92, .9, .7)
        R([(-1.05, .71), (-.5, .82), (0, .875 + w), (.5, .825), (1.05, .70)], 86, .95, .8); R([(-1.05, .955), (-.5, .905), (0, .90 + w), (.5, .93), (1.05, .965)], 62, .95, .8)
        E = (lambda P: espejo(P)) if m else (lambda P: P)
        # costura de afuera, dobladillo y bolsillo cargo
        L.costura(E([(.2520, .10), (.2520, .50), (.2520, .885)]), 2.4, dx=6 if not m else -6)
        # dobladillo doblado hacia afuera: banda lisa con su sombra arriba
        y0, y1 = .886 + k * .3, .936
        L.poli('sombra', np.array(E([(-.01, y0 - .012), (.49, y0 - .012), (.49, y0), (-.01, y0)])) * L.n)
        L.m.setdefault('limpia', np.zeros_like(L.capa('sombra')))
        cv2.fillPoly(L.m['limpia'], [np.round(np.array(E([(-.01, y0), (.49, y0), (.49, 1.0), (-.01, 1.0)])) * L.n * SS * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        L.vueltas = getattr(L, 'vueltas', []) + [(E, y0, y1)]
        a, b, c, d, e = .178, .312, .330, .388, .548  # izquierda, derecha, arriba, solapa, abajo
        L.poli('sombra', np.array(E([(a - .012, c + .012), (b, c), (b, e), (b - .01, e + .014), (a - .012, e + .014)])) * L.n)
        L.poli('base2', np.array(E([(a, c), (b, c), (b, e), (a, e)])) * L.n)
        L.m.setdefault('limpia', np.zeros_like(L.capa('sombra')))
        cv2.fillPoly(L.m['limpia'], [np.round(np.array(E([(a, c), (b, c), (b, e), (a, e)])) * L.n * SS * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        so = [(a - .004, c), (b + .004, c), (b + .004, d - .006), ((a + b) / 2, d + .012), (a - .004, d - .006), (a - .004, c)]
        L.bols = getattr(L, 'bols', []) + [(E, a, b, c, d, e, so)]
    pierna(False, 0); pierna(True, .006)
    L.relieve(9, hueco=34)
    # cintura y tiro (quedan bajo el buzo)
    L.costura([(.05, .098), (.25, .098), (.47, .098)], 2.6, puntadas=False); L.costura([(.53, .098), (.75, .098), (.95, .098)], 2.6, puntadas=False)


def bolsillos(L):
    """Los cargo y la vuelta del dobladillo van encima de los pliegues."""
    for E, y0, y1 in L.vueltas:
        L.trazo('linea2', E([(-.01, y0), (.24, y0), (.49, y0)]), 3.6, afina=False); L.trazo('luz2', E([(-.01, y0 + .0035), (.24, y0 + .0035), (.49, y0 + .0035)]), 2.6, afina=False)
        L.trazo('linea2', E([(-.01, y1 - .001), (.24, y1 - .001), (.49, y1 - .001)]), 3.4, afina=False)
        for u, w, d in ((.075, .016, .010), (.205, .013, -.008), (.335, .016, .009), (.440, .012, -.007)):  # arruguitas de la vuelta
            C = catmull(E([(u, y0 + .006), (u + d, (y0 + y1) / 2), (u + d * .4, y1 - .002)]), 30) * L.n; g = np.sin(np.pi * np.linspace(.0, 1, 30)) ** .8 * w * L.n / 2
            L.poli('sombra2', np.r_[np.c_[C[:, 0] - g, C[:, 1]], np.c_[C[:, 0] + g * .15, C[:, 1]][::-1]])
        L.poli('sombra2', np.array(E([(-.01, y1 - .009), (.12, y1 - .006), (.24, y1 - .010), (.37, y1 - .006), (.49, y1 - .009), (.49, y1), (-.01, y1)])) * L.n)
    for E, a, b, c, d, e, so in L.bols:
        L.trazo2 = lambda P, g, k='linea2': L.trazo(k, E(P), g, afina=False)
        L.trazo2([(a, d), (a, (d + e) / 2), (a, e)], 3.6); L.trazo2([(a, e), ((a + b) / 2, e), (b, e)], 3.6); L.trazo2([(b, d), (b, (d + e) / 2), (b, e)], 3.6)
        m = (a + b) / 2
        L.trazo2([(m - .014, d), (m - .014, (d + e) / 2), (m - .014, e)], 2.4); L.trazo2([(m + .014, d), (m + .014, (d + e) / 2), (m + .014, e)], 2.4)
        L.poli('sombra2', np.array(E([(a, d - .006), (b, d - .006), (b, d + .008), (m, d + .030), (a, d + .008)])) * L.n)
        L.poli('sombra2', np.array(E([(m - .014, d), (m - .003, d), (m - .003, e), (m - .014, e)])) * L.n)
        L.poli('base3', np.array(E(so)) * L.n)
        for p, q in zip(so[:-1], so[1:]):
            L.trazo2([p, ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), q], 3.6)
        L.trazo('luz2', E([(a + .004, c + .0045), (m, c + .0045), (b - .004, c + .0045)]), 2.6)


def componer(L, pal, extra=False):
    c = L.salida(pal)
    if extra:
        n = L.n; f = lambda k: cv2.resize(L.m[k], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
        for k, col in (('limpia', 'base'), ('sombra2', 'sombra'), ('base3', 'base'), ('luz2', 'luz'), ('linea2', 'linea')):
            if k in L.m:
                a = f(k); c = c * (1 - a) + np.array(pal[col], np.float32) * a
    return c


def auriculares(out):
    """Plástico negro satinado: brillos nítidos arriba, costura y almohadilla con pliegues. En x: del centro de adentro (0) a la
    tapa de afuera (.62) y después la vincha; en y: vuelta completa, .25 = arriba."""
    n = 1024; y, x = np.mgrid[0:n, 0:n].astype(np.float32); u, a = (x + .5) / n, (1 - (y + .5) / n) * 360
    c = np.zeros((n, n, 3), np.float32) + np.array((43, 36, 52), np.float32)
    def pon(m, col, k=1.0):
        m = np.clip(m, 0, 1)[..., None] * k; c[:] = c * (1 - m) + np.array(col, np.float32) * m
    e = .0016; banda = lambda a0, a1: np.clip((u - a0) / e, 0, 1) * np.clip((a1 - u) / e, 0, 1)
    arco = lambda a0, a1, s_=5: np.clip((a - a0) / s_, 0, 1) * np.clip((a1 - a) / s_, 0, 1)
    pon(banda(0, .165), (18, 13, 24)); pon(banda(.150, .165), (62, 53, 74))
    pon(banda(.165, .392), (34, 27, 42))  # almohadilla
    f = np.abs(((a / 360 * 26) % 1) - .5) * 2; pon(banda(.185, .380) * np.clip((f - .84) / .08, 0, 1), (15, 10, 21))
    pon(banda(.205, .262) * arco(35, 150) * np.clip((.74 - f) / .1, 0, 1), (104, 92, 120)); pon(banda(.300, .322) * arco(20, 165) * np.clip((.70 - f) / .1, 0, 1), (70, 60, 84))
    pon(banda(.388, .402), (12, 8, 17)); pon(banda(.402, .418), (92, 82, 108))
    pon(banda(.425, .470) * arco(28, 118, 3), (150, 140, 168)); pon(banda(.425, .470) * arco(126, 140, 3), (150, 140, 168), .8); pon(banda(.445, .470) * arco(205, 330, 14), (74, 64, 90), .8)
    pon(banda(.482, .490), (14, 9, 20)); pon(banda(.490, .498), (112, 102, 130)); pon(banda(.525, .532), (14, 9, 20)); pon(banda(.532, .539) * arco(10, 170, 20), (124, 114, 142))
    pon(banda(.539, .62), (52, 44, 63)); pon(banda(.546, .568) * arco(42, 104, 3), (132, 122, 150), .9); pon(banda(.546, .568) * arco(112, 122, 3), (132, 122, 150), .7); pon(banda(.546, .566) * arco(215, 300, 14), (74, 64, 90), .9)
    pon(banda(.64, 1), (38, 31, 47)); pon(banda(.705, .735), (126, 116, 144)); pon(banda(.742, .748), (126, 116, 144), .7); pon(banda(.845, .855), (14, 9, 20)); pon(banda(.90, .99), (26, 20, 33))
    guardar(c, f'{out}/auris.png')


def zapatillas(out):
    n = 1024; k = n / 1000; m = {}
    def poli(q, P, col=255):
        z = m.setdefault(q, np.zeros((n * 2, n * 2), np.uint8)); cv2.fillPoly(z, [np.round(np.array(P, float) * k * 2 * 16).astype(np.int32)], col, cv2.LINE_AA, 4)
    def linea(q, P, g, curva=True):
        C = catmull(P, 60) if curva else np.array(P, float); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; N = np.c_[-t[:, 1], t[:, 0]] * g / 2; poli(q, np.r_[C + N, (C - N)[::-1]])
    for s_ in (0, 1):
        X = (lambda P: [(1000 - x, y) for x, y in P]) if s_ else (lambda P: P)
        poli('claro', X([(0, 360), (112, 386), (356, 893), (430, 948), (500, 958), (500, 1000), (0, 1000)]))
        poli('gris', X([(20, 430), (58, 420), (330, 925), (420, 990), (500, 1000), (300, 1000)]))
        linea('tinta', X([(112, 386), (356, 893)]), 6, False); linea('tinta', X([(356, 893), (430, 946), (500, 957)]), 5); linea('ciruela', X([(82, 402), (336, 912)]), 5, False)
        poli('oscuro', X([(104, 372), (270, 300), (300, 330), (292, 420), (205, 486), (165, 500)]))  # talón
        linea('tinta', X([(296, 330), (288, 425), (206, 490), (160, 508)]), 4); linea('puntada', X([(304, 350), (298, 432), (214, 500), (168, 520)]), 2)
        linea('tinta', X([(395, 575), (412, 680), (420, 790), (402, 822)]), 4); linea('puntada', X([(384, 580), (402, 684), (409, 790)]), 2)
        poli('oscuro', X([(330, 700), (366, 720), (402, 800), (378, 850), (352, 872), (300, 760)]))
        poli('claro_s', X([(396, 520), (420, 560), (500, 585), (500, 505), (430, 500)]))
        for y in (612, 657, 702, 747):
            poli('tinta', X([(436 + 9 * np.cos(t), y + 9 * np.sin(t)) for t in np.linspace(0, 6.3, 20)])); poli('metal', X([(436 + 5.5 * np.cos(t), y + 5.5 * np.sin(t)) for t in np.linspace(0, 6.3, 20)]))
    poli('claro', [(500 + 146 * np.cos(t), 938 + 136 * np.sin(t)) for t in np.linspace(np.pi, 2 * np.pi, 50)]); poli('gris', [(500 + 146 * np.cos(t), 938 + 136 * np.sin(t)) for t in np.linspace(np.pi, 1.36 * np.pi, 24)] + [(470, 900), (440, 940)])
    linea('tinta', [(500 + 146 * np.cos(t), 938 + 136 * np.sin(t)) for t in np.linspace(np.pi, 2 * np.pi, 12)], 6)
    linea('brillo', [(540, 822), (585, 846), (612, 884)], 10)
    for y0, y1 in ((612, 657), (657, 702), (702, 747), (747, 780)):
        for a, b in (((436, y0), (564, y1)), ((564, y0), (436, y1))):
            linea('tinta', [a, b], 17, False); linea('lazo', [a, b], 11, False)
    poli('gris', [(250, 90), (930, 90), (930, 325), (690, 300), (300, 345), (250, 300)])
    pal = dict(oscuro=(47, 31, 54), claro=(232, 223, 230), gris=(196, 184, 200), claro_s=(206, 196, 208), ciruela=(112, 84, 122), puntada=(120, 94, 130), brillo=(255, 252, 255), tinta=(26, 14, 32), metal=(176, 166, 184), lazo=(236, 229, 236))
    c = np.zeros((n, n, 3), np.float32) + np.array((70, 48, 78), np.float32)
    for q in ('oscuro', 'puntada', 'claro_s', 'claro', 'gris', 'ciruela', 'brillo', 'tinta', 'metal', 'lazo'):
        a = cv2.resize(m[q], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255; c = c * (1 - a) + np.array(pal[q], np.float32) * a
    guardar(c, f'{out}/zapatillas.png')


def guardar(c, p):
    cv2.imwrite(p, np.clip(c, 0, 255).astype(np.uint8)[..., ::-1])


if __name__ == '__main__':
    out, que = sys.argv[1], sys.argv[2:] or ['tops', 'bottoms']
    for q in que:
        if q == 'accesorios':
            auriculares(out); zapatillas(out)
            m = np.full((512, 512, 3), 255, np.uint8)  # sin contorno en la axila: la tela apretada dejaba una línea rota
            for u0, v0, u1, v1 in ((.262, .165, .305, .275), (.0, .165, .034, .275), (.695, .165, .738, .275), (.966, .165, 1, .275), (.262, .585, .345, .735), (.655, .585, .738, .735), (.735, .12, .80, .20), (.20, .12, .265, .20), (.60, .55, .66, .66), (.34, .55, .40, .66), (.33, .30, .67, .42)):
                m[int(v0 * 512):int(v1 * 512), int(u0 * 512):int(u1 * 512)] = 0
            cv2.imwrite(f'{out}/tops_contorno.png', cv2.GaussianBlur(m, (0, 0), 4)); continue
        L = Lienzo(2048)
        if q == 'tops':
            tops(L)
            guardar(componer(L, LIT), f'{out}/tops_lit.png'); guardar(componer(L, SHA), f'{out}/tops_shade.png')
        else:
            bottoms(L); bolsillos(L)
            for n, p in (('lit', LIT), ('shade', SHA)):
                c = np.dstack([componer(L, p, True), np.full((L.n, L.n), 255, np.float32)]); c[int(.936 * L.n):, :, 3] = 0
                cv2.imwrite(f'{out}/bottoms_{n}.png', cv2.resize(np.clip(c, 0, 255).astype(np.uint8)[..., [2, 1, 0, 3]], (1024, 1024), interpolation=cv2.INTER_AREA))
        # altura para mover la malla: el mismo relieve, en unidades de 0 a 1
        h = cv2.resize(cv2.GaussianBlur(L.hf, (0, 0), 2.0), (512, 512), interpolation=cv2.INTER_AREA); h = h / np.percentile(h[h > .5], 98)
        np.save(f'{out}/{q}_altura.npy', h)
