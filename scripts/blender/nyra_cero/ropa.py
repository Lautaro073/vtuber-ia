"""El buzo de NYRA en reposo, como campos de distancia en metros (brazos abajo, medidas de las hojas de cuerpo entero), y cómo se
pinta con las sombras de esas hojas. La malla que se ve y se mueve la arma buzo_tela.py.
"""
import os
import numpy as np
from cara import suave
from pintar import Lienzo
from tela import DIR, FUERA, G1, HOMBRO, _pinta_tris, a_la_T, atlas, gradiente, muestra, rellenar, rollo, superficie, torneado, unir, unit

I = np.interp
LUZ, TINTA = (108, 78, 114), (30, 19, 36)
VIOLETAS = np.array([(31, 19, 36), (40, 26, 46), (50, 32, 56), (59, 39, 65), (69, 46, 76), (80, 53, 87), (88, 59, 95), (96, 66, 102), (104, 75, 110), (112, 83, 117)], np.float32) / 255  # la escala de la tela en las hojas, de 8 en 8 de claridad

# --- Cuerpo del buzo: altura, medio ancho, adelante, atrás ------------------------------------------------------------
CUERPO = [(.826, .133, -.098, .121), (.834, .145, -.112, .133), (.843, .157, -.127, .146), (.856, .166, -.138, .158), (.872, .170, -.145, .168), (.892, .171, -.147, .173), (.920, .168, -.145, .171),
          (.955, .162, -.138, .161), (1.000, .154, -.130, .149), (1.060, .147, -.1255, .137), (1.115, .142, -.1225, .127), (1.155, .139, -.1190, .120), (1.185, .137, -.1090, .1145), (1.210, .134, -.0900, .1085), (1.232, .126, -.0690, .1035), (1.250, .118, -.055, .100),
          (1.270, .094, -.041, .094), (1.285, .073, -.030, .088), (1.300, .056, -.019, .082), (1.312, .046, -.010, .077), (1.318, .040, -.005, .074)]  # el busto pide 3 cm más adelante que las hojas y la cadera, 1,2 más de cada lado
cae = lambda P: P[..., 2] + .104 * P[..., 1] * (1 - suave((P[..., 2] - .86) / .12)) - .30 * (P[..., 1] - .030) * suave((P[..., 2] - 1.27) / .03)  # abajo cae hacia atrás; el cuello, al revés, sube en la nuca
cuerpo = torneado(CUERPO, 2.5, cae)


def brazo(P):
    """Coordenadas de un punto respecto de su brazo superior: a lo largo, hacia afuera, hacia atrás."""
    v = np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1) - HOMBRO
    return v @ DIR(G1), v @ FUERA(G1), v[..., 1]


sisa = lambda l: .106 + .012 * np.clip(-l / .04, -1, 1)  # dónde va la costura, a lo largo del brazo


def hombro(P):
    """Hombro caído: el cuerpo del buzo sigue sobre el brazo hasta la costura, donde se mete bajo la manga."""
    s, l, y = brazo(P)
    c = s - sisa(l)
    hn, hy = I(c, [-.107, -.057, -.012, 0, .016], [.0540, .0515, .0496, .0480, .0425]), I(c, [-.107, -.057, -.012, 0, .016], [.0690, .0675, .0650, .0628, .0570])
    r = ((np.abs(l) / hn) ** 2.2 + (np.abs(y - .009) / hy) ** 2.2 + (np.minimum(s, 0) / -.05) ** 2.2) ** (1 / 2.2)
    return np.maximum((r - 1) * hn, c - .018)


_torso = lambda P: unir(cuerpo(P), hombro(P), .035)

# --- Manga: largo desde el hombro, medio ancho, medio fondo, corrimiento hacia atrás -----------------------------------
MANGA = [(.060, .0350, .0480, .009), (.078, .0425, .0570, .009), (.092, .0463, .0610, .009), (.107, .0480, .0627, .0092), (.15, .0480, .0630, .010), (.20, .0500, .0665, .010), (.25, .0535, .0725, .010), (.30, .0580, .0790, .009),
         (.330, .0640, .0835, .007), (.357, .0680, .0830, .004), (.379, .0640, .0740, .001), (.392, .0540, .0600, -.002), (.400, .0430, .0460, -.004), (.410, .0370, .0390, -.004)]
_s = np.linspace(0, .6, 601)
_ang = G1 + .15 * suave((_s - .17) / .10)
_eje = HOMBRO + np.concatenate([[np.zeros(3)], np.cumsum((DIR(_ang)[1:] + DIR(_ang)[:-1]) / 2, 0) * .001])
eje = lambda s: np.stack([I(s, _s, _eje[:, k]) for k in range(3)], -1)
ang = lambda s: I(s, _s, _ang)


# --- Capucha: borde, segundo pliegue y bolsa caída en la espalda -------------------------------------------------------
BORDE = [(.030, -.050, 1.2585, .008), (.052, -.020, 1.275, .0095), (.076, .008, 1.291, .010), (.100, .033, 1.308, .011), (.122, .060, 1.322, .014),
         (.129, .088, 1.325, .0155), (.118, .118, 1.318, .016), (.088, .145, 1.302, .0165), (.045, .162, 1.288, .0165), (0, .168, 1.283, .0165)]
PLIEGUE = [(.028, -.056, 1.2495, .0085), (.038, -.050, 1.2540, .0098), (.056, -.030, 1.2635, .0115), (.078, -.002, 1.2745, .013), (.107, .022, 1.2905, .0155), (.132, .045, 1.298, .019),
           (.147, .066, 1.294, .0215), (.143, .094, 1.281, .025), (.122, .120, 1.262, .030), (.080, .138, 1.234, .036), (0, .143, 1.208, .040)]
BOLSA = [(1.136, .010, .060, .128), (1.150, .038, .060, .142), (1.165, .062, .060, .156), (1.190, .090, .055, .172), (1.220, .113, .050, .182), (1.250, .130, .050, .176), (1.268, .122, .055, .162), (1.282, .102, .065, .146), (1.288, .088, .070, .138)]
COPAS = {'R': ((-.0425, -.0570, 1.2935), (-.90, .43, -.06)), 'L': ((.0445, -.0580, 1.2925), (.73, -.67, -.10))}  # auriculares: centro y eje (de la almohadilla al disco)


def _copas(P):
    """Distancia a los auriculares: les da sombra a la tela de abajo."""
    out = np.full(P.shape[:-1], 9.)
    for c, e in COPAS.values():
        q, e = P - c, unit(np.array(e))
        a = q @ e
        out = np.minimum(out, np.maximum(np.linalg.norm(q - a[..., None] * e, axis=-1) - .0425, np.abs(a) - .026))
    return out


def frente_de(campo, x, z, y0=-.20):
    """Adelanta desde y0 hasta tocar la superficie del campo."""
    y = np.full(np.shape(x), y0)
    for _ in range(40):
        y = y + np.clip(campo(np.stack([x, y, z], -1)), -.02, .02) * .8
    return y


def apoyar(T):
    """Adelanta los puntos del frente que quedarían hundidos en el pecho."""
    x, y, z, r = np.array(T).T
    return np.stack([x, np.where((x < .045) & (y < 0), np.minimum(y, frente_de(_torso, x, z) - .4 * r), y), z, r], -1)


BORDE, PLIEGUE = apoyar(BORDE), apoyar(PLIEGUE)
_vuelta = np.arctan2(PLIEGUE[:, 1] - .045, PLIEGUE[:, 0])  # el doblez da la vuelta al cuello: ángulo, distancia y altura
assert (np.diff(_vuelta) > 0).all(), 'el doblez de la capucha retrocede'


def anillo(P):
    """Cuánto se aleja un punto del doblez (visto desde arriba) y a qué altura pasa el doblez por ese lado."""
    x, y = np.abs(P[..., 0]), P[..., 1] - .045
    a = np.arctan2(y, x)
    return np.hypot(x, y) - I(a, _vuelta, np.hypot(PLIEGUE[:, 0], PLIEGUE[:, 1] - .045)), I(a, _vuelta, PLIEGUE[:, 2] - .3 * PLIEGUE[:, 3])


def torso(P):
    """El buzo, recortado para que la capucha apoye encima de los hombros."""
    d, z = anillo(P)
    return -unir(-_torso(P), z - .35 * np.maximum(d, 0) - P[..., 2], .012)


# la bolsa sube a los costados, con el borde
_sube = lambda P: P[..., 2] - I(np.abs(P[..., 0]), [0, .045, .088, .118, .129], [0, .005, .019, .035, .042]) * suave((P[..., 2] - 1.235) / .045)
_borde, _pliegue, _bolsa = rollo(BORDE), rollo(PLIEGUE), torneado(BOLSA, 2.1, _sube)
_hueco = torneado([(1.200, .040, -.020, .090), (1.262, .080, -.040, .125), (1.285, .105, -.050, .148), (1.340, .125, -.060, .160), (1.40, .130, -.070, .165)], 2.0, _sube)
_rollos = lambda P: unir(_borde(P), _pliegue(P), .006)
capucha = lambda P: unir(_rollos(P), np.maximum(_bolsa(P), -_hueco(P)), .014)


def campo_manga(P):
    s, l, y = brazo(P)
    hn, hy, yc = (I(s, [q[0] for q in MANGA], [q[k] for q in MANGA]) for k in (1, 2, 3))
    return (((np.abs(l) / hn) ** 2.25 + (np.abs(y - yc) / hy) ** 2.25) ** (1 / 2.25) - 1) * hn


def hasta_borde(campo, P, N):
    """Distancia por la superficie (en mm) hasta la línea donde el campo cruza 0, y qué tan marcado es el cruce."""
    g = gradiente(campo, P)
    g = np.linalg.norm(g - (g * N).sum(-1, keepdims=True) * N, axis=-1)
    return campo(P) / np.maximum(g, .08) * 1000, g


FX, FY, E, EP = 510, 282, 903, 919
a_px = lambda x, z: (FX + E * x, FY + (1.3548 - z) * E)

TONOS = dict(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tonos.npz')))


def _borroso(a, s=1.7):
    k = np.arange(-5, 6)
    w = np.exp(-(k / s) ** 2 / 2)
    a = a.astype(np.float32)
    for e in (0, 1):
        a = sum(q * np.roll(a, int(i), e) for i, q in zip(k, w / w.sum()))
    return a


SUAVES = {k: _borroso(TONOS[k]) for k in ('frente', 'espalda')}


def tono(vista, a, z, mapas=TONOS):
    """Claridad 0..1 de la hoja en un punto; a = x (frente, espalda) o y (perfiles), en metros."""
    (x0, y0), k = TONOS[vista + '_marco'], TONOS['escala']
    px, py = {'frente': (FX + E * a, FY + (1.3548 - z) * E), 'espalda': (514 - E * a, 1504 - E * z), 'der': (518 - EP * a, 1504 - EP * z), 'izq': (487 + EP * a, 1504 - EP * z)}[vista]
    return muestra(mapas[vista], (px - x0 + .5) * k - .5, (py - y0 + .5) * k - .5) / 255


def mezcla_vistas(P, N, adentro=.88, planas=None):
    """Tono según hacia dónde mira la tela. La cara de adentro no está en las hojas: repite la de afuera, `adentro` más oscura.
    planas: los tonos de frente y de espalda, si no salen derecho de la posición."""
    lado = np.sign(P[..., 0]) + (P[..., 0] == 0)
    w = np.stack([np.maximum(-N[..., 1], 0), np.maximum(N[..., 1], 0), np.maximum(N[..., 0] * lado, 0), np.maximum(-N[..., 0] * lado, 0) + .02], -1) ** 12  # con menos se mezclan dos hojas y los pliegues salen dobles
    perfil = np.where(lado < 0, tono('der', P[..., 1], P[..., 2]), tono('izq', P[..., 1], P[..., 2]))
    f, e = planas or (tono('frente', P[..., 0], P[..., 2]), tono('espalda', P[..., 0], P[..., 2]))
    return (np.stack([f, e, perfil, perfil * adentro], -1) * w).sum(-1) / w.sum(-1)


def tono_manga(P, N, s):
    """La manga del modelo es más corta que la de la hoja (para que se vean las manos): estira el dibujo para que coincida."""
    s2 = I(s, [0, .107, .357, .405, .455], [0, .107, .407, .475, .53])
    lado = np.sign(P[..., 0])[..., None] * [1, 0, 0] + [0, 1, 1]
    Q = P + (eje(s2) - eje(s)) * lado
    return mezcla_vistas(Q, N)


# hasta dónde se ve el cuerpo en las hojas, antes de la rendija con cada brazo (su izquierda, su derecha), por altura
RENDIJA_Z = [.88, .91, .94, .97, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15]
RENDIJA = {'frente': ([.114, .119, .118, .116, .112, .109, .106, .104, .104, .105], [.146, .143, .137, .130, .119, .114, .112, .110, .107, .106]),
           'espalda': ([.144, .150, .147, .143, .138, .129, .122, .122, .120, .117], [.123, .117, .118, .128, .125, .116, .107, .104, .104, .104])}


def tono_torso(P, N):
    """En las hojas el costado del cuerpo queda detrás del brazo y el modelo es más ancho: hacia el costado el dibujo se aprieta de a
    poco para entrar entero (repetir la última columna dejaba franjas)."""
    z, x, izq = P[..., 2], np.abs(P[..., 0]), P[..., 0] > 0
    planas = []
    for vista in ('frente', 'espalda'):
        lim = np.where(izq, *(I(z, RENDIJA_Z, q) for q in RENDIJA[vista]))
        a, ancho = .62 * lim, np.maximum(I(z, [q[0] for q in CUERPO], [q[1] for q in CUERPO]), lim) + .004
        u, k = np.clip((x - a) / (ancho - a), 0, 1), (ancho - a) / (lim - a)
        abajo = suave((1.175 - z) / .02)
        x2 = np.sign(P[..., 0]) * (x + (a + (lim - a) * (1 - (1 - u) ** k) - x) * abajo * (x > a))
        estirado = suave((.75 - (1 - u) ** (k - 1)) / .35) * abajo  # estirado, el borde nítido de un pliegue se vuelve serrucho
        planas.append(tono(vista, x2, z) * (1 - estirado) + tono(vista, x2, z, SUAVES) * estirado)
    en_hombro = suave((cuerpo(P) - hombro(P) + .004) / .012)  # de perfil, el resto del cuerpo queda tapado por el brazo
    t = mezcla_vistas(P, np.stack([N[..., 0] * en_hombro, N[..., 1] + 1e-3, N[..., 2]], -1), planas=planas)
    return t * (1 - .22 * suave((np.abs(N[..., 0]) - .75) / .25) * (1 - en_hombro))


def pecho():
    """Dónde apoyan los cordones: esferas chicas, tangentes a la tela, una abajo de la otra. Una sola grande seguía de largo en la curva del busto y los empujaba al aire."""
    out = []
    for z in (1.238, 1.212, 1.186, 1.160, 1.130, 1.100, 1.070):
        P = np.stack([np.full(3, .036), frente_de(torso, np.full(3, .036), z + np.array([-.004, 0, .004])), z + np.array([-.004, 0, .004])], -1)
        d = unit(P[2] - P[0])
        c = P[1] + .05 * np.array([0, d[2], -d[1]])  # hacia adentro del cuerpo
        out += [('upper_chest' if z > 1.15 else 'chest', (lado * c[0], c[1], c[2]), .0496) for lado in (1, -1)]
    return out


def cel(t):
    """Tono 0..1 → color de la tela, en la escala de violetas de las hojas."""
    k = I(t, [0, .1, .5, .9, 1.1], [0, 1, 4.75, 7.1, 8.6])
    return np.stack([I(k, np.arange(len(VIOLETAS)), VIOLETAS[:, c]) for c in range(3)], -1).astype(np.float32)


def pintar_buzo(piezas, tam, retocar=lambda rgb: None):
    """retocar: arregla la tela ya sombreada, antes de dibujarle encima las costuras."""
    P, N, Z = atlas(piezas, tam)
    n = {p['nom']: k for k, p in enumerate(piezas)}
    N = unit(N)
    x, z = P[..., 0], P[..., 2]
    t = np.full(Z.shape, .5, np.float32)
    es = lambda *q: np.isin(Z, [n[k] for k in q])
    s, l, y_ = brazo(P)
    y = P[..., 1]
    q = es('Torso')
    t[q] = tono_torso(P[q], N[q])
    dentro = suave((.004 - campo_manga(P[q])) / .006) * (s[q] > .05)  # en reposo queda dentro de la manga y copiaba la rendija negra del dibujo; al adelantar el brazo se ve
    t[q] += (np.maximum(t[q], .44) - t[q]) * dentro
    q &= z > 1.12
    t[q] *= 1 - .55 * suave((.016 - capucha(P[q])) / .016)  # sombra de la capucha sobre el buzo
    d, zc = anillo(P[q])
    t[q] *= (1 - .55 * suave((.004 - d) / .012) * suave((z[q] - zc + .035) / .035)) * (1 - .4 * suave((.012 - _copas(P[q])) / .012))  # adentro de la capucha y bajo los auriculares
    desde_arriba = lambda n: .34 + .46 * suave((n[:, 2] + .35) / 1.05)
    q = es('EscoteL', 'EscoteR')
    t[q] = desde_arriba(N[q]) * (1 - .35 * es('EscoteL')[q] * suave((.012 - x[q]) / .008))  # la de abajo, a la sombra de la otra
    hacia_cuello = lambda q: suave((-(N[q][:, :2] * unit(P[q][:, :2] - [0, .045])).sum(-1) - .05) / .45)
    q = es('Capucha')
    doblez = [hasta_borde(lambda X: _pliegue(X) - _borde(X), P[q], N[q]), hasta_borde(lambda X: _bolsa(X) - _rollos(X), P[q], N[q])]  # mm; negativo = del lado de abajo
    vale = [1, suave((1.268 - _sube(P[q])) / .01)]  # la bolsa termina escondida dentro del borde
    hondo = np.max([(suave((d + 13) / 13) * (d < 0) + suave((3 - d) / 3) * (d >= 0)) * suave((g - .25) / .3) * v for (d, g), v in zip(doblez, vale)], 0)
    dibujo = suave((y[q] - .035) / .05)  # adelante, en las hojas la tapan los auriculares: ahí se ilumina desde arriba
    t[q] = (mezcla_vistas(P[q], N[q]) * dibujo + desde_arriba(N[q]) * (1 - dibujo)) * (1 - .8 * hacia_cuello(q)) * (1 - .45 * hondo) * (1 - .4 * suave((.010 - _copas(P[q])) / .010))
    linea_doblez = np.max([np.clip((.65 - np.abs(d)) / .5 + .5, 0, 1) * suave((g - .35) / .3) * v for (d, g), v in zip(doblez, vale)], 0) * .85
    q = es('Cuello')
    t[q] = (.26 + .20 * suave((P[q][:, 1] - .03) / .03)) * (1 - .9 * hacia_cuello(q))
    q = es('Bolsillo')
    t[q] = tono('frente', x[q], z[q])
    for c in 'LR':
        q = es('Manga' + c)
        v = P[q] * [1 if c == 'L' else -1, 1, 1]
        t[q] = tono_manga(P[q], N[q], largo_en_brazo(v))
    rgb = cel(t)
    retocar(rgb)
    q = es('Capucha')
    rgb[q] += (np.array(TINTA) / 255 - rgb[q]) * linea_doblez[:, None]
    q = es('Cordon' + 'L', 'CordonR', 'PunteraL', 'PunteraR')
    rgb[q] = np.array(LUZ) / 255 * (.84 + .26 * suave((-.45 * N[q][:, 0] - .6 * N[q][:, 1] + .5 * N[q][:, 2] + .15) / .75))[:, None]
    fx, fy = a_px(x, z)
    lejos = lambda m, v: np.where(m, v, -1e6)
    # costura del hombro caído: donde termina el cuerpo y empieza la manga
    q = es('Torso', 'MangaL', 'MangaR') & (np.abs(s - sisa(l)) < .012) & (hombro(P) < cuerpo(P) + .012)
    d = (s[q] - sisa(l[q])) * 1000
    llega = suave((np.abs(x[q]) - .100) / .008 + (z[q] > 1.19))  # en la axila se corta: seguía suelta por el pecho
    for d0, g, col, a in ((-2.0, 1.1, TINTA, .85), (2.6, 1.0, TINTA, .55), (.3, 2.2, LUZ, .55)):
        k = np.clip((g / 2 - np.abs(d - d0)) / .5 + .5, 0, 1) * a * llega
        rgb[q] += (np.array(col) / 255 - rgb[q]) * k[:, None]
    f = es('Torso') & (hombro(P) < cuerpo(P) - .004)
    for d, col, a in ((-2.2, TINTA, .55), (2.2, TINTA, .55), (0, LUZ, .30)):  # costura de arriba del hombro
        L2 = Lienzo(lejos(f & (l > 0), (y_ - .009) * 1000), np.where(f, s * 1000, 0), (0, 0, 0))
        L2.rgb = rgb
        L2.linea([(d, -20), (d, 40), (d, 91)], 1.0, col, a, 40)
    # elásticos: canaletas, con la sombra de la tela que cae encima
    for nom, m in (('Elastico', 42), ('PunoL', 17), ('PunoR', 17)):
        p = piezas[n[nom]]
        G, Q, Zq = np.zeros(Z.shape + (3,), np.float32), np.zeros(Z.shape + (3,), np.float32), np.full(Z.shape, -1, np.int16)
        alto = (p['uv'][:, 1] - p['uv'][:, 1].min()) / np.ptp(p['uv'][:, 1])
        _pinta_tris(G, Q, Zq, p['uv2'] * tam, np.stack([p['tira'], alto, 0 * alto], -1)[p['i']], p['N'][p['i']], p['F2'], 0)
        q = Zq == 0
        f, h = (G[q][:, 0] * m) % 1, G[q][:, 1]
        h = h if nom == 'Elastico' else 1 - h  # en los puños la tela cae del lado del codo
        v = .60 - .34 * suave((h - .66) / .34) - .10 * suave((.14 - h) / .14) - .14 * suave((np.abs(N[q][:, 0]) - .6) / .3) * (nom == 'Elastico')
        v = v + .10 * (np.exp(-((f - .70) / .13) ** 2) - np.exp(-((f - .30) / .13) ** 2))  # cada canaleta es redonda
        linea_ = np.clip((.050 - np.abs(f - .5)) / .035 + .5, 0, 1)[:, None] * .8
        rgb[q] = cel(v) * (1 - linea_) + np.array(TINTA) / 255 * linea_
    return rellenar(rgb, Z >= 0)


def largo_en_brazo(v):
    """Largo desde el hombro de puntos (ya en el lado izquierdo): proyección sobre el eje curvo del brazo."""
    e = _eje[::6]
    i = np.empty(len(v), int)
    for c in np.array_split(np.arange(len(v)), len(v) // 40000 + 1):
        i[c] = ((v[c, None][..., [0, 2]] - e[None][..., [0, 2]]) ** 2).sum(-1).argmin(1)
    s = _s[::6][i]
    return s + ((v - e[i]) * DIR(ang(s))).sum(-1)


def juntar(piezas):
    """Todas las piezas de un atlas en una sola malla, ya en T: V, F, uv, N, W."""
    V, F, uv, N, n = [], [], [], [], 0
    W = {h: [] for p in piezas for h in p['W']}
    for p in piezas:
        v, m = (p['V'], p['N']) if p.get('en_T') else a_la_T(p['V'], p['W'], p['N'])
        V.append(v[p['i']]), N.append(m[p['i']]), uv.append(p['uv2']), F.append(p['F2'] + n)
        for h in W:
            W[h].append(p['W'][h][p['i']] if h in p['W'] else np.zeros(len(p['i'])))
        n += len(p['i'])
    return np.concatenate(V), np.concatenate(F), np.concatenate(uv), np.concatenate(N), {h: np.concatenate(w) for h, w in W.items()}


if __name__ == '__main__':
    assert (np.diff(cel(np.linspace(0, 1, 60)).sum(1)) >= 0).all(), 'más claro tiene que dar más claro'
    V, F, N = superficie(torso, (-.25, -.18, .86), (.25, .21, 1.16), .012)
    t = tono_torso(V, N)
    assert np.isfinite(t).all() and t.min() >= 0 and t.max() <= 1.01
    print('ropa ok', len(V), 'puntos del torso')
