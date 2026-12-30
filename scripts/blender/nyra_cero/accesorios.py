"""Zapatillas y auriculares."""
import numpy as np
from cara import spline, suave
from pintar import Lienzo
from tela import _pinta_tris, atlas, cartas, curva, gradiente, normales, rejilla, rellenar, superficie, unit
from ropa import COPAS

GOMA, GOMA_S, GOMA_L = (206, 188, 194), (164, 144, 154), (228, 214, 218)
LONA, LONA_S, LONA_L, HILO = (64, 45, 72), (43, 29, 50), (79, 58, 87), (30, 19, 36)
CORDON, CORDON_S = (190, 172, 182), (132, 111, 126)
PUNTADA, PUNTADA_L, HERRETE = (136, 110, 142), (196, 180, 192), (58, 42, 62)
c_ = lambda v: np.array(v, np.float32) / 255

# --- Zapatilla, con la punta hacia adelante (-y) y el eje en x = 0 ----------------------------------------------------
_alto = curva([(-.142, .047), (-.131, .060), (-.115, .069), (-.095, .0755), (-.075, .087), (-.055, .104), (-.030, .121), (0, .134), (.040, .139), (.085, .133), (.110, .110)])
PIE_X, ABRE = .087, np.radians(4)
_boca = lambda y: .0165 + .010 * suave((y + .085) / .09)  # medio ancho de la abertura donde van los cordones
FONDO = -.088  # donde empieza esa abertura


def _planta(P, w=.0525):
    """1 en el borde de la suela mirada desde arriba."""
    u, y = np.abs(P[..., 0]), P[..., 1]
    ancho = w - .0105 * suave((y + .06) / .09)
    largo = np.where(y < -.06, (-.06 - y) / .081, np.maximum(y - .068, 0) / .041)
    return ((u / ancho) ** 2.4 + largo ** 2.4) ** (1 / 2.4)


# hacia afuera del borde, altura: labio de arriba, surco y pared
PERFIL_SUELA = [(-.022, .0418), (-.0045, .0415), (-.0014, .0405), (0, .0385), (.0003, .0362), (-.0004, .0350), (.0007, .0338), (.0011, .0310), (.0011, .0085), (.0002, .0030), (-.0026, .0004), (-.0060, 0), (-1, 0)]  # el último cierra en el centro


def suela(cols=88):
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    d, r = np.stack([np.sin(a), -np.cos(a)], -1), np.full(cols, .05)
    for _ in range(60):  # del centro hacia afuera, hasta el borde de la planta
        r = r - np.clip((_planta(np.concatenate([d * r[:, None] + [0, -.025], 0 * d[:, :1]], -1)) - 1) * .04, -.01, .01)
    o = np.array(PERFIL_SUELA)
    q = d * np.maximum(r + o[:, 0, None], 0)[..., None] + [0, -.025]
    z = np.repeat(o[:, 1, None], cols, 1) + .0055 * suave((-q[..., 1] - .10) / .05)  # la punta sube apenas
    V, F, uv = rejilla(np.concatenate([q, z[..., None]], -1), True)
    if np.mean((normales(V, F) * (V - [0, -.025, .021])).sum(-1)) < 0:
        F = F[:, ::-1]
    return V, F, uv


def capellada(P, hueco=True):
    x, y = np.abs(P[..., 0]), P[..., 1]
    h = _alto(y)[0] - .0024 * hueco * suave((_boca(y) - x) / .003) * suave((y - FONDO) / .004)  # la lengüeta queda más abajo que las ojaleras
    r = (_planta(P, .0495) ** 2.3 + (np.maximum(P[..., 2] - .030, 0) / np.maximum(h - .030, .01)) ** 2.3) ** (1 / 2.3)
    return np.maximum((r - 1) * .034, .026 - P[..., 2])


_lisa = lambda P: capellada(P, False)
_borde_puntera = lambda P: P[..., 1] + .120 - 17 * P[..., 0] ** 2  # 0 en el borde: a los costados llega más atrás


def sobre(P, alto):
    """Lleva los puntos a `alto` metros de la capellada, por el camino más corto."""
    P = np.array(P, float)
    for _ in range(30):
        g = gradiente(_lisa, P)
        m = np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), .2)
        P = P - np.clip(_lisa(P)[..., None] / m - np.reshape(alto, (-1, 1)), -.01, .01) * g / m
    return P, unit(gradiente(_lisa, P))


def puntera(cols=57, filas=9):
    """Goma apoyada encima de la lona, desde la suela hasta su borde curvo, que baja redondeado."""
    x = np.linspace(-1, 1, cols)
    ex = .0470 * np.sin(x * np.pi / 2) / np.sin(np.pi / 2)
    ey = 17 * ex ** 2 - .120
    a = np.linspace(-np.arctan2(.0470, .035), np.arctan2(.0470, .035), 400) * 1.0
    a = np.linspace(-2.2, 2.2, 1200)  # contorno a la altura de la suela, de atrás de un lado a atrás del otro
    C = np.stack([np.sin(a) * .030, -.100 - np.cos(a) * .030, 0 * a + .036], -1)
    for _ in range(40):
        f = _lisa(C)
        C[:, :2] -= np.clip(f, -.004, .004)[:, None] * np.stack([np.sin(a), -np.cos(a)], -1)
    C = C[C[:, 1] < 17 * C[:, 0] ** 2 - .120 + .0005]
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    S = np.stack([np.interp(np.linspace(0, t[-1], cols), t, C[:, k]) for k in range(3)], -1)
    E = np.stack([ex, ey, _alto(ey)[0] * .95 - 9 * ex ** 2], -1)
    k = np.linspace(0, 1, filas)[:, None, None]
    filas_ = [np.stack([sobre(q, .0017)[0] for q in S * (1 - k) + E * k])]
    afuera = np.stack([0 * ex, 1 + 0 * ex, 0 * ex], -1)
    for avance, alto in ((.0006, .0013), (.0010, .0004), (.0010, -.0008)):
        filas_.append(sobre(filas_[0][-1] + avance * afuera, alto)[0][None])
    return rejilla(np.concatenate(filas_))


def cordel(P, N, ancho=.0021, grueso=.0014, cols=7):
    """Cordón chato apoyado sobre la zapatilla."""
    T = unit(np.gradient(P, axis=0))
    B = unit(np.cross(T, N))
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    return rejilla(P[:, None] + ancho * np.cos(a)[None, :, None] * B[:, None] + grueso * np.sin(a)[None, :, None] * np.cross(B, T)[:, None], True)


def zapatilla():
    out = []
    V, F, uv = suela()
    out.append(('Suela', V, F, normales(V, F), dict(uv=uv)))
    V, F, N = superficie(capellada, (-.058, -.158, .022), (.058, .114, .148), .0056)
    out.append(('Capellada', V, F, N, {}))
    V, F, uv = puntera()
    N = normales(V, F)
    if N[:, 2].mean() < 0:
        F, N = F[:, ::-1], -N
    out.append(('Puntera', V, F, N, dict(uv=uv)))
    k = 0

    def tira(puntos, alto, n, nom='Cordon', **o):
        nonlocal k
        t, m = np.linspace(0, 1, len(puntos)), np.linspace(0, 1, n)
        P, N = sobre(spline(t, np.array(puntos, float))(m), np.interp(m, np.linspace(0, 1, len(alto)), alto))
        V, F, uv = cordel(P, N, **o)
        out.append((f'{nom}{k}', V, F, None, dict(uv=uv, cols=o.get('cols', 7))))
        k += 1
    en = lambda x, y: (x, y, _alto(np.array(y))[0] + 0.)
    ojal = lambda s, i: en(s * (_boca(np.array(-.078 + .014 * i)) + .0062), -.078 + .014 * i)
    for s in (1, -1):
        for i in range(4):
            (P,), (N,) = sobre([ojal(s, i)], [.0004])
            A = unit(np.cross(N, [0, 1., 0]))
            a = np.linspace(0, 2 * np.pi, 13)[:-1]
            C = P + .0031 * (np.cos(a)[:, None] * A + np.sin(a)[:, None] * np.cross(N, A))
            b = np.linspace(0, 2 * np.pi, 6)[:-1]
            G = C[:, None] + .0010 * (np.cos(b)[None, :, None] * unit(C - P)[:, None] + np.sin(b)[None, :, None] * N)
            V, F, uv = rejilla(np.concatenate([G, G[:1]]), True)
            out.append((f'Ojal{k}', V, F, None, dict(uv=uv, cols=5)))
            k += 1
    cruza = lambda a, b: [a, *(tuple(np.array(a) * (1 - t) + np.array(b) * t) for t in (.12, .5, .88)), b]
    tira(cruza(ojal(1, 0), ojal(-1, 0)), [-.0012, .0016, .0018, .0016, -.0012], 14)
    for i in range(3):
        for s in (1, -1):
            tira(cruza(ojal(s, i), ojal(-s, i + 1)), [-.0012, .0016, .0018 + .0028 * (s > 0), .0016, -.0012], 14)
    # moño: nudo, dos orejas caídas hacia adelante y las puntas colgando a los costados
    for s in (1, -1):
        tira([en(0, -.038), en(s * .010, -.039), en(s * .0225, -.047), en(s * .0280, -.060), en(s * .0225, -.069), en(s * .0125, -.063), en(s * .005, -.050), en(0, -.039)], [.0052, .0085, .0085, .0052, .0046, .0060, .0072, .0052], 26)
        p = [en(0, -.037), en(s * .015, -.034), (s * .031, -.040, .096), (s * .041, -.050, .079), (s * .0460, -.057, .066), (s * .0480, -.060, .057)]
        tira(p, [.0052, .0074, .0046, .0032, .0028, .0026], 18)
        tira([p[-1], (s * .0487, -.0615, .051), (s * .0490, -.0625, .046)], [.0026, .0025, .0024], 5, 'Herrete', ancho=.0016, grueso=.0015, cols=6)
    tira([en(-.0050, -.0365), en(0, -.0385), en(.0050, -.0365)], [.0054, .0070, .0054], 7, ancho=.0040, grueso=.0030, cols=8)
    return out


def zapatillas():
    out, base = [], zapatilla()
    for lado in (1, -1):
        n, c = ('left', 'L') if lado > 0 else ('right', 'R')
        ca, sa = np.cos(ABRE * lado), np.sin(ABRE * lado)
        G = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.]])
        for nom, V, F, N, o in base:
            W = {n + '_toes': suave((-.066 - V[:, 1]) / .022)}
            W[n + '_foot'] = 1 - W[n + '_toes']
            P = V @ G.T + [lado * PIE_X, 0, 0]
            m = normales(P, F)
            if N is None:
                c = o['cols'] + 1
                N2 = m if np.mean((m * (P - P.reshape(-1, c, 3)[:, :-1].mean(1).repeat(c, 0))).sum(-1)) > 0 else -m
                F2 = F if N2 is m else F[:, ::-1]
            else:
                N2, F2 = N @ G.T, F
            out.append(dict(nom=f'Zap{nom}{c}', V=P, F=F2, N=N2, W=W, tipo='zap' + nom.rstrip('0123456789'), local=V, **o))
            if nom == 'Capellada':
                out[-1]['cartas'] = cartas(P, F2, N2, (0, 9), ((2, 1), (1, -1), (1, 1), (0, -1), (0, 1)))
    return out


# --- Auriculares ------------------------------------------------------------------------------------------------------
# contorno de la copa, del fondo del hueco al disco de afuera: radio, avance por el eje, zona
COPA = [(.0004, .0190, 'hueco'), (.0185, .0190, 'hueco'), (.0205, .0170, 'hueco'), (.0212, .0110, 'hueco'), (.0216, .0060, 'labio'), (.0236, .0018, 'labio'), (.0272, .0000, 'labio'), (.0316, .0010, 'labio'), (.0356, .0044, 'almohada'),
        (.0380, .0096, 'almohada'), (.0384, .0142, 'almohada'), (.0370, .0180, 'almohada'), (.0350, .0196, 'surco'), (.0350, .0208, 'surco'), (.0386, .0214, 'aro'), (.0410, .0228, 'aro'), (.0418, .0254, 'aro'), (.0416, .0288, 'aro'),
        (.0404, .0304, 'aro'), (.0390, .0309, 'surco'), (.0390, .0317, 'surco'), (.0402, .0322, 'cono'), (.0402, .0344, 'cono'), (.0384, .0386, 'cono'), (.0346, .0444, 'cono'), (.0306, .0496, 'cono'), (.0284, .0522, 'cono'),
        (.0274, .0528, 'surco'), (.0272, .0536, 'filo'), (.0264, .0548, 'filo'), (.0250, .0550, 'filo'), (.0242, .0540, 'surco'), (.0234, .0538, 'disco'), (.0222, .0546, 'disco'), (.0130, .0556, 'disco'), (.0004, .0559, 'disco')]
ZONAS = {z: k for k, z in enumerate(('hueco', 'labio', 'almohada', 'surco', 'aro', 'cono', 'filo', 'disco'))}
LARGO_COPA = .028
BRILLO = 1.95  # ángulo de la copa donde va el reflejo grande
_GRISES = [0, .25, .5, .75, 1], ((17, 36, 59, 108, 172), (13, 29, 50, 96, 160), (20, 42, 66, 119, 185))
gris = lambda t: np.stack([np.interp(np.clip(t, 0, 1), _GRISES[0], v) for v in _GRISES[1]], -1).astype(np.float32) / 255  # negro violáceo de la hoja


def cinta_gruesa(puntos, alto, grueso, n=48, m=20):
    """Banda de canto redondeado por puntos; `alto` y `grueso` por punto. Devuelve V, F, N, avance (0..1) y vuelta (0..1)."""
    p = np.asarray(puntos, float)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    k = np.linspace(0, t[-1], n)
    q, h, g = spline(t, p)(k), np.interp(k, t, alto), np.interp(k, t, grueso)
    T = unit(np.gradient(q, axis=0))
    A = unit(np.array([0, 0, 1.]) - T * T[:, 2:])
    B = unit(np.cross(T, A))
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    sup = lambda v: np.sign(v) * np.abs(v) ** .5
    V, F, uv = rejilla(q[:, None] + h[:, None, None] * sup(np.sin(a))[None, :, None] * A[:, None] + g[:, None, None] * sup(np.cos(a))[None, :, None] * B[:, None], True)
    N = normales(V, F)
    if np.mean((N * (V - np.repeat(q, m + 1, 0))).sum(-1)) < 0:
        F, N = F[:, ::-1], -N
    b = np.arange(n) * (m + 1)
    N[b] = N[b + m] = unit(N[b] + N[b + m])
    return V, F, N, uv, np.stack([np.repeat(np.linspace(0, 1, n), m + 1), np.tile(np.linspace(0, 1, m + 1), n)], -1)


def auriculares():
    out = []
    pecho = lambda V: {'upper_chest': np.ones(len(V))}
    r_, a_ = np.array([q[0] for q in COPA]), np.array([q[1] for q in COPA])
    for c, (cen, e) in COPAS.items():
        cen, e = np.array(cen), unit(np.array(e))
        A = unit(np.cross([0, 0, 1.], e))
        B = np.cross(e, A)  # hacia arriba
        H = np.array([-.42, -.30, .85])  # la luz viene de arriba a la izquierda: gira la copa para que el reflejo caiga ahí en las dos
        an = np.linspace(0, 2 * np.pi, 64, endpoint=False) + np.arctan2(H @ B, H @ A) - BRILLO
        P = cen + r_[:, None, None] * (np.cos(an)[None, :, None] * A + np.sin(an)[None, :, None] * B) + (a_ - LARGO_COPA)[:, None, None] * e
        V, F, uv = rejilla(P, True)
        uv = np.stack([np.tile(np.linspace(0, .26, 65), len(COPA)), uv[:, 1]], -1)
        m = normales(V, F)
        if np.mean((m * (V - cen)).sum(-1)) < 0:
            F, m = F[:, ::-1], -m
        b = np.arange(len(COPA)) * 65
        m[b] = m[b + 64] = unit(m[b] + m[b + 64])
        out.append(dict(nom='Copa' + c, V=V, F=F, N=m, W=pecho(V), uv=uv, tipo='copa', tira=np.stack([np.tile(np.linspace(0, 1, 65), len(COPA)), np.repeat(np.arange(len(COPA)), 65) / 100.], -1), escala=1.4))
        # bisagra: sale del aro, arriba y atrás, en dos tramos, y se agarra de la vincha
        s = -1 if c == 'R' else 1
        base = cen + .1 * LARGO_COPA * e
        p = [base + B * .030 + A * 0, base + B * .0415 + np.array([s * .002, .007, 0]), (s * .0600, -.0200, 1.3285), (s * .0670, -.0030, 1.3330), (s * .0715, .0150, 1.3370)]  # por dentro del mechón lima, que cae al costado
        V, F, N, uv, tira = cinta_gruesa(p, [.0085, .0098, .0122, .0146, .0162], [.0050, .0052, .0056, .0060, .0062], 40)
        out.append(dict(nom='Bisagra' + c, V=V, F=F, N=N, W=pecho(V), uv=uv, tipo='bisagra', tira=tira, escala=1.4))
    p = np.array([(-.0702, .0080, 1.3355), (-.0745, .0350, 1.3400), (-.0630, .0770, 1.3465), (-.0345, .1020, 1.3495), (0, .1095, 1.3505)])
    p = np.vstack([p, p[-2::-1] * [-1, 1, 1]])
    V, F, N, uv, tira = cinta_gruesa(p, np.full(9, .0155), np.full(9, .0050), 56)
    out.append(dict(nom='Vincha', V=V, F=F, N=N, W=pecho(V), uv=uv, tipo='vincha', tira=tira))
    return out


def pintar_copa(L, n, d):
    """Plástico negro satinado: base casi pareja, reflejos anchos de borde nítido arriba y uno débil abajo, como en la hoja."""
    i, zona = L[:, 1] * 100, np.array([ZONAS[q[2]] for q in COPA])
    k = np.clip(np.floor(i + 1e-3).astype(int), 0, len(COPA) - 2)
    f = i - k
    z = np.where(f < .5, zona[k], zona[k + 1])
    an = L[:, 0] * 2 * np.pi
    haz = lambda c, w, s=.10: suave((w - np.abs((an - c + np.pi) % (2 * np.pi) - np.pi)) / s)  # reflejo entre dos ángulos
    es = lambda *q: np.isin(z, [ZONAS[v] for v in q])
    t = .30 + .22 * d
    # almohada: cuero con fruncidos en el costado, liso y con brillo suave en la cara
    fr = (L[:, 0] * 34 + .10 * np.sin(an * 5)) % 1
    largo = .55 + .45 * np.sin(np.floor(L[:, 0] * 34) * 2.4)
    arruga = suave((.16 - np.abs(fr - .5)) / .10) * suave((i - 7.4 - 1.2 * largo) / .8) * suave((11.4 - i) / .8)
    t = np.where(es('almohada'), .33 + .26 * d - .24 * arruga + .10 * suave((.12 - np.abs(fr - .74)) / .10) * suave((i - 8) / 1), t)
    t = np.where(es('labio'), .27 + .20 * d + .16 * suave((1.1 - np.abs(i - 6.4)) / .9) * haz(np.pi / 2, 1.2, .8), t)
    t = np.where(es('hueco'), .10 * suave((i - 1.5) / 2.5), t)
    t = np.where(es('surco'), .02, t)
    borde = lambda c, w: suave((w - np.abs(i - c)) / (w * .8))
    t = np.where(es('aro'), .34 + .16 * d + .52 * haz(BRILLO, .34) * suave((i - 14.8) / .5) * suave((18.2 - i) / .5) + .16 * haz(1.35, .16) + .10 * haz(-1.2, .5) + .22 * borde(15.0, .5) * haz(1.6, 1.3, .6), t)
    t = np.where(es('cono'), .31 + .16 * d + .46 * haz(BRILLO, .30) * suave((i - 21.2) / .5) * suave((25.8 - i) / .8) + .14 * haz(1.40, .14) + .12 * haz(-1.1, .5, .3) + .24 * borde(21.2, .6) * haz(1.6, 1.4, .6), t)
    t = np.where(es('filo'), .40 + .20 * d + .28 * haz(1.9, .7, .5) + .14 * haz(-1.2, .5, .4), t)
    t = np.where(es('disco'), .31 + .10 * d + .11 * suave((-n[:, 0] - .3) / .4) + .10 * suave((n @ unit(np.array([-.35, -.55, .75])) - .45) / .5) * suave((i - 32) / 1.5), t)
    return gris(t)


def pintar_banda(L, d, bisagra):
    """Vincha y bisagra: satinadas, con costura en los cantos; la bisagra lleva dos cortes y un tornillo."""
    u, v = L[:, 0], L[:, 1] * 2 * np.pi  # v: 90° = canto de arriba, 0 y 180° = las dos caras
    alto = np.sin(v)
    centro, lados = suave((.24 - np.abs(u - .5)) / .20), suave((.09 - np.abs(np.minimum(u, 1 - u) - .07)) / .07)
    t = .36 + .10 * d + (.14 if bisagra else .36 * centro + .12 * lados) * suave((.60 - np.abs(alto - .15)) / .5)
    t = t - .16 * suave((.05 - np.abs(np.abs(alto) - .80)) / .04) + .10 * suave((.04 - np.abs(np.abs(alto) - .90)) / .03)
    if bisagra:
        t = t - .30 * suave((u - .972) / .010)  # donde la vincha entra en la bisagra
        for c in (.44, .74):
            t = t - .30 * suave((.012 - np.abs(u - c)) / .008) + .22 * suave((.010 - np.abs(u - c - .022)) / .008)
        r = np.hypot((u - .59) * 3.2, alto * .55)
        t = t + .20 * suave((.13 - r) / .03) - .25 * suave((.035 - np.abs(r - .13)) / .02)
    return gris(t)


def pintar_zapatilla(rgb, parte, q, G, N, d):
    """Goma, lona y costuras como en las hojas. G: mapa de la posición en la zapatilla, en mm."""
    nada = lambda m, v: np.where(m & q, v, -1e6)

    def lineas(m, X, Y, cuales):
        L = Lienzo(nada(m, X), Y, (0, 0, 0))
        L.rgb = rgb
        for pts, ancho, col, a in cuales:
            L.linea(np.array(pts, float), ancho, col, a, 40)
    if G is None:
        rgb[q] = planos(d, *(((HILO, HERRETE, PUNTADA), (.1, .9)) if parte == 'Herrete' else ((CORDON_S, CORDON, GOMA_L), (-.05, .80))))
        return
    x, y, z = G[q].T
    n = N[q]
    lado, atras, arriba = (np.abs(N[..., 0]) > .35), N[..., 1] > .30, N[..., 2] > .25
    corre = lambda p, dx, dy: [(a + dx, b + dy) for a, b in p]
    if parte == 'Suela':
        c = planos(n[:, 2] * .5 + .5 + .10 * (z > 36) - .16 * suave((9 - z) / 8), (GOMA_S, GOMA, GOMA_L), (.26, .90))
        rgb[q] = c * (1 - .16 * suave((np.abs(n[:, 0]) - .80) / .2))[:, None]
        sube = 5.5 * suave((-G[..., 1] - 100) / 50)
        pared = np.abs(N[..., 2]) < .85
        largo = np.arctan2(G[..., 0], -(G[..., 1] + 25)) * 60
        lineas(pared, largo, G[..., 2] - sube, [([(-190, h), (0, h), (190, h)], g, HILO, a) for h, g, a in ((35.0, 1.0, .70), (31.8, .5, .28), (5.2, .7, .28))])
        lineas(pared & lado, G[..., 1], G[..., 2] - sube, [([(-64, 34.5), (-62.5, 20), (-62, 3)], .7, HILO, .45)])  # la puntera de goma se superpone
        lineas(pared & atras, G[..., 0], G[..., 2], [([(s * 30, 34.5), (s * 30.5, 20), (s * 31, 3)], .7, HILO, .45) for s in (1, -1)])
    elif parte == 'Puntera':
        b = _borde_puntera(G[q] / 1000) * 1000
        c = planos(d + .10 * suave((z - 58) / 10), (GOMA_S, GOMA, GOMA_L), (.12, .84))
        c = c * (1 - .30 * suave((47 - z) / 4))[:, None]  # apoya en la suela
        for v, g, a in ((b + 4.2, .55, .45), (b + .3, 1.1, .60)):
            k = np.clip((g / 2 - np.abs(v)) / .35 + .5, 0, 1)[:, None] * a
            c = c * (1 - k) + c_(HILO) * k
        rgb[q] = c
    elif parte == 'Capellada':
        lona = planos(d + .10 * np.sin(y * .055), (LONA_S, LONA, LONA_L), (-.02, .98))
        dentro = _boca(y / 1000) * 1000 - np.abs(x)  # mm hacia adentro de la abertura
        en_boca = suave((y - FONDO * 1000) / 1.2) * suave((40 - y) / 6)
        lona += (c_(LONA_S) * .82 - lona) * (suave(dentro / 1.4) * en_boca)[:, None]
        ojalera = suave((13 - np.abs(-dentro - 6.5)) / .8) * suave(-dentro / .8) * suave((y + 90) / 2)
        lona *= (1 + .16 * ojalera)[:, None]
        for v, g, col, a in ((dentro, 1.2, HILO, .85), (dentro + 2.0, .55, PUNTADA, .75)):
            k = np.clip((g / 2 - np.abs(v)) / .35 + .5, 0, 1) * a * en_boca
            lona += (c_(col) - lona) * k[:, None]
        sombra = 1 - .42 * suave((49 - z) / 7) - .34 * suave((z - 74) / 34)  # contra la suela y debajo del ruedo del pantalón
        rgb[q] = lona * np.maximum(sombra, .3)[:, None]
        guarda = [(-95, 38), (-92, 50), (-72, 53.5), (-38, 52.5), (-25, 47), (-20, 38)]
        baja = [(-94, 58), (-72, 61), (-44, 70), (-18, 80), (6, 91), (24, 100)]
        lineas(lado & ~atras, G[..., 1], G[..., 2], [(guarda, 1.0, HILO, .8), (corre(guarda, 1.4, -1.7), .5, PUNTADA, .85), (baja, 1.0, HILO, .8), (corre(baja, -.6, 1.8), .5, PUNTADA, .9),
                                                     ([(40, 40), (41, 60), (45, 88), (48, 112)], .9, HILO, .75), ([(42, 40), (43, 60), (47, 88), (50, 112)], .5, PUNTADA, .7)])
        arco = [(-29, 40), (-25.5, 54), (-19.5, 64), (-10.5, 70), (0, 72), (10.5, 70), (19.5, 64), (25.5, 54), (29, 40)]
        chico = [(a * .91, b - 2.1 * (b > 41)) for a, b in arco]
        tirilla = [[(s * 12.5, 72), (s * 12.5, 92), (s * 12, 118)] for s in (1, -1)]
        lineas(atras, G[..., 0], G[..., 2], [(arco, 2.0, HILO, .7), (arco, .85, PUNTADA_L, .95), (chico, .7, PUNTADA_L, .85)] + [(t, 1.7, HILO, .7) for t in tirilla] + [(t, .6, PUNTADA_L, .8) for t in tirilla])
        lineas(arriba, G[..., 0], G[..., 1], [([(-19, FONDO * 1000 + 2), (-9, FONDO * 1000 - 1), (0, FONDO * 1000 - 1.6), (9, FONDO * 1000 - 1), (19, FONDO * 1000 + 2)], 1.1, HILO, .8)]
               + [([(s * 20, -90), (s * 21, -98), (s * 24, -106)], .8, HILO, .6) for s in (1, -1)])


def pintar(ps, tam):
    P, N, Z = atlas(ps, tam)
    N = unit(N)
    rgb = np.ones(Z.shape + (3,), np.float32) * .5
    luz = unit(np.array([-.42, -.62, .66]))
    for k, p in enumerate(ps):
        q = Z == k
        if not q.any():
            continue
        x, n = P[q], N[q]
        d = n @ luz
        tipo = p['tipo']
        G, (iy, ix) = None, np.nonzero(q)
        caja = np.s_[iy.min():iy.max() + 1, ix.min():ix.max() + 1]
        if 'tira' in p or tipo in ('zapSuela', 'zapPuntera', 'zapCapellada'):
            dato = p['local'] if 'local' in p else np.concatenate([p['tira'], np.zeros((len(p['V']), 1))], 1)
            alto, ancho = q[caja].shape
            G, Q, Zq = np.zeros((alto, ancho, 3), np.float32), np.zeros((alto, ancho, 3), np.float32), np.full((alto, ancho), -1, np.int16)
            _pinta_tris(G, Q, Zq, p['uv2'] * tam - [ix.min(), iy.min()], dato[p['i']], p['N'][p['i']], p['F2'], 0)
            L = G[q[caja]]
        if tipo.startswith('zap'):
            pintar_zapatilla(rgb[caja], tipo[3:], q[caja], G if G is None else G * 1000, N[caja], n @ unit(np.array([0, -.50, .66])) + .14)
            continue
        if tipo in ('vincha', 'bisagra'):
            c = pintar_banda(L, d, tipo == 'bisagra')
        else:
            c = pintar_copa(L, n, d)
        rgb[q] = c
    return rellenar(rgb, Z >= 0)


def planos(t, cols, cortes, aa=.06):
    r = np.ones((len(t), 3), np.float32) * c_(cols[0])
    for corte, col in zip(cortes, cols[1:]):
        k = np.clip((t - corte) / aa + .5, 0, 1)[:, None]
        r = r * (1 - k) + c_(col) * k
    return r


if __name__ == '__main__':
    juegos = zapatillas(), auriculares()
    ps = juegos[0] + juegos[1]
    for p in ps:
        assert abs(sum(p['W'].values()) - 1).max() < 1e-6, p['nom']
        assert (normales(p['V'], p['F']) * p['N']).sum(-1).mean() > .5, (p['nom'], (normales(p['V'], p['F']) * p['N']).sum(-1).mean())
    assert all(np.isfinite(pintar(j, 384)).all() for j in juegos)
    print('accesorios ok', len(ps), 'piezas', sum(len(p['V']) for p in ps), 'vértices')
