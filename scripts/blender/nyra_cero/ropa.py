"""Buzo de NYRA, en metros y en pose de reposo (brazos abajo). Las medidas salen de las hojas de cuerpo entero.

Cada pieza es un dict: nom, V, F, N, W (hueso → peso por vértice) y, si es un tubo o un parche, `uv` en metros.
"""
import os
import numpy as np
from cara import suave
from pintar import Lienzo
from tela import (CODO, DIR, FUERA, G1, HOMBRO, _pinta_tris, a_la_T, atlas, cartas, con_medios, curva, gradiente, muestra, normales, rejilla, rellenar, rollo, spline, superficie, tapa, torneado, unir, unit)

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
PUNO = [(.390, .0370, .0390, -.004), (.397, .0400, .0420, -.004), (.425, .0405, .0425, -.004), (.448, .0392, .0420, -.004), (.4535, .0378, .0405, -.004), (.4535, .0345, .0370, -.004), (.440, .0325, .0350, -.004)]
_s = np.linspace(0, .6, 601)
_ang = G1 + .15 * suave((_s - .17) / .10)
_eje = HOMBRO + np.concatenate([[np.zeros(3)], np.cumsum((DIR(_ang)[1:] + DIR(_ang)[:-1]) / 2, 0) * .001])
eje = lambda s: np.stack([I(s, _s, _eje[:, k]) for k in range(3)], -1)
ang = lambda s: I(s, _s, _ang)


def tubo_brazo(tabla, filas, cols, lado):
    """Tubo alrededor del brazo; ángulo 0 = afuera, 90° = atrás, 180° = contra el cuerpo, 270° = adelante."""
    T = np.asarray(tabla, float)
    t = np.concatenate([[0], np.cumsum(np.hypot(np.diff(T[:, 0]), np.diff(T[:, 1])))])
    s, hn, hy, yc = spline(t, T)(np.linspace(0, t[-1], filas)).T
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False) + np.pi  # la costura de la textura va contra el cuerpo
    sup = lambda c: np.sign(c) * np.abs(c) ** (2 / 2.25)
    P = eje(s)[:, None] + (hn[:, None] * sup(np.cos(a)))[..., None] * FUERA(ang(s))[:, None] + (yc[:, None] + hy[:, None] * sup(np.sin(a)))[..., None] * np.array([0, 1., 0])
    P[..., 0] *= lado
    S = np.repeat(s[:, None], cols + 1, 1).ravel()
    V, F, uv = rejilla(P[:, ::lado] if lado < 0 else P, True)
    return V, F, uv, S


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
# cuello de adentro: altura, medio ancho, adelante, atrás; arriba dobla hacia el cuello y se cierra
CUELLO = [(1.230, .080, -.060, .112), (1.243, .073, -.0585, .107), (1.262, .069, -.045, .102), (1.280, .067, -.035, .097), (1.293, .060, -.0270, .093), (1.306, .0530, -.0205, .0895), (1.316, .0485, -.0170, .087),
          (1.3215, .0465, -.0155, .0855), (1.3220, .0445, -.0138, .0838), (1.3190, .0430, -.0120, .0820), (1.3080, .0425, -.0110, .0812), (1.3070, .0240, .0060, .0600)]


def campo_manga(P):
    s, l, y = brazo(P)
    hn, hy, yc = (I(s, [q[0] for q in MANGA], [q[k] for q in MANGA]) for k in (1, 2, 3))
    return (((np.abs(l) / hn) ** 2.25 + (np.abs(y - yc) / hy) ** 2.25) ** (1 / 2.25) - 1) * hn


def hasta_borde(campo, P, N):
    """Distancia por la superficie (en mm) hasta la línea donde el campo cruza 0, y qué tan marcado es el cruce."""
    g = gradiente(campo, P)
    g = np.linalg.norm(g - (g * N).sum(-1, keepdims=True) * N, axis=-1)
    return campo(P) / np.maximum(g, .08) * 1000, g


BOLSILLO = np.array([(440, 594), (576, 594), (616, 688), (598, 737), (410, 737), (391, 685)], float)  # px de la hoja de frente
FX, FY, E, EP = 510, 282, 903, 919
a_px = lambda x, z: (FX + E * x, FY + (1.3548 - z) * E)

TONOS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tonos.npz'))




def _borroso(M, r):
    k = np.exp(-(np.arange(-2 * r, 2 * r + 1) / r) ** 2 / 2 * 1.5)
    for eje_ in (0, 1):
        q = np.pad(M.astype(float), [(2 * r, 2 * r) if e == eje_ else (0, 0) for e in (0, 1)], 'edge')
        M = np.apply_along_axis(lambda v: np.convolve(v, k / k.sum(), 'valid'), eje_, q)
    return M


RELIEVE = {k: _borroso(TONOS[k], 12) for k in ('frente', 'espalda', 'der', 'izq')}  # para mover la malla: solo los pliegues grandes
_mapa = [TONOS]


def relieve(f, *a):
    """La misma cuenta de tono pero con los mapas borrosos."""
    _mapa.append({**{k: TONOS[k] for k in TONOS.files if k.endswith('_marco')}, **RELIEVE})
    try:
        return f(*a)
    finally:
        _mapa.pop()


def tono(vista, a, z):
    """Claridad 0..1 de la hoja en un punto; a = x (frente, espalda) o y (perfiles), en metros."""
    M = _mapa[-1]
    x0, y0 = M[vista + '_marco']
    px, py = {'frente': (FX + E * a, FY + (1.3548 - z) * E), 'espalda': (514 - E * a, 1504 - E * z), 'der': (518 - EP * a, 1504 - EP * z), 'izq': (487 + EP * a, 1504 - EP * z)}[vista]
    return muestra(M[vista], px - x0, py - y0) / 255


def mezcla_vistas(P, N, adentro=.88):
    """Tono según hacia dónde mira la tela. La cara de adentro no está en las hojas: repite la de afuera, `adentro` más oscura."""
    lado = np.sign(P[..., 0]) + (P[..., 0] == 0)
    w = np.stack([np.maximum(-N[..., 1], 0), np.maximum(N[..., 1], 0), np.maximum(N[..., 0] * lado, 0), np.maximum(-N[..., 0] * lado, 0) + .02], -1) ** 8
    perfil = np.where(lado < 0, tono('der', P[..., 1], P[..., 2]), tono('izq', P[..., 1], P[..., 2]))
    t = np.stack([tono('frente', P[..., 0], P[..., 2]), tono('espalda', P[..., 0], P[..., 2]), perfil, perfil * adentro], -1)
    return (t * w).sum(-1) / w.sum(-1)


def tono_manga(P, N, s):
    """La manga del modelo es más corta que la de la hoja (para que se vean las manos): estira el dibujo para que coincida."""
    s2 = I(s, [0, .107, .357, .405, .455], [0, .107, .407, .475, .53])
    lado = np.sign(P[..., 0])[..., None] * [1, 0, 0] + [0, 1, 1]
    Q = P + (eje(s2) - eje(s)) * lado
    return mezcla_vistas(Q, N)


def tono_torso(P, N):
    lim = I(P[..., 2], [.88, .95, 1.05, 1.12, 1.17], [.140, .131, .117, .108, .200])  # más afuera, en la hoja ya es la manga
    x = np.sign(P[..., 0]) * np.minimum(np.abs(P[..., 0]), lim)
    Q = np.stack([x, P[..., 1], P[..., 2]], -1)
    costado = suave((np.abs(P[..., 0]) - lim - .004) / .02) * (P[..., 2] < 1.14)
    s, l, y = brazo(P)
    t = mezcla_vistas(Q, np.stack([N[..., 0] * suave((s - .02) / .04), N[..., 1], N[..., 2]], -1))
    return t * (1 - costado * .30)


def peso_brazo(V, N):
    """Cuánto sigue la tela al brazo. En el frente y la espalda se corta enseguida; por el costado baja de a poco hasta la
    cintura, así con el brazo en alto cae en diagonal en vez de armar una bolsa."""
    d = cuerpo(V) - hombro(V)
    costado = suave((np.abs(N[:, 0]) - .40) / .35) * suave((1.20 - V[:, 2]) / .06)
    espalda = suave((N[:, 1] - .10) / .40)  # al llevar el brazo adelante la espalda se estira mucho: con una transición corta la tela se daba vuelta
    lejos = np.clip(-d / (.075 + .150 * np.maximum(costado, .5 * espalda)), 0, 1)
    return np.where(d > 0, .5 + .5 * suave(d / (.035 + .015 * espalda)), .5 * (1 - lejos) ** 1.6)


def pecho():
    """Dónde apoyan los cordones: esferas chicas, tangentes a la tela, una abajo de la otra. Una sola grande seguía de largo en la curva del busto y los empujaba al aire."""
    out = []
    for z in (1.238, 1.212, 1.186, 1.160, 1.130, 1.100, 1.070):
        P = np.stack([np.full(3, .036), frente_de(torso, np.full(3, .036), z + np.array([-.004, 0, .004])), z + np.array([-.004, 0, .004])], -1)
        d = unit(P[2] - P[0])
        c = P[1] + .05 * np.array([0, d[2], -d[1]])  # hacia adentro del cuerpo
        out += [('upper_chest' if z > 1.15 else 'chest', (lado * c[0], c[1], c[2]), .0496) for lado in (1, -1)]
    return out


def pesos_torso(V, manga=None):
    z, x = V[:, 2], np.abs(V[:, 0])
    a, b, c = suave((z - .90) / .09), suave((z - 1.02) / .10), suave((z - 1.13) / .10)
    w = {'hips': 1 - a, 'spine': a * (1 - b), 'chest': a * b * (1 - c), 'upper_chest': a * b * c}
    m = np.zeros(len(V)) if manga is None else manga
    cl = suave((x - .03) / .06) * suave((z - 1.20) / .06) * .6 * w['upper_chest']
    w['upper_chest'] = w['upper_chest'] - cl
    w = {k: v * (1 - m) for k, v in w.items()}
    for n, q in (('left', V[:, 0] > 0), ('right', V[:, 0] <= 0)):
        w[n + '_shoulder'], w[n + '_upper_arm'] = cl * (1 - m) * q, m * q
    return {k: v for k, v in w.items() if v.max() > 0}


def pesos_manga(s, lado):
    n = 'left' if lado > 0 else 'right'
    a, b = suave((s - CODO + .070) / .14), .5 * suave((s - .405) / .045)
    return {n + '_upper_arm': 1 - a, n + '_lower_arm': a * (1 - b), n + '_hand': a * b}


def tubo(pts, r, cols=8, aplasta=1.0):
    """Tubo fino por puntos; radio por punto."""
    p = np.asarray(pts, float)
    T = unit(np.gradient(p, axis=0))
    A = unit(np.cross(T, [0, 1., 0]))
    B = np.cross(T, A)
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    r = np.broadcast_to(r, len(p))
    return rejilla(p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * A[:, None] + aplasta * np.sin(a)[None, :, None] * B[:, None]), True)


def buzo():
    out = []

    def pieza(nom, V, F, W, N=None, **o):
        n = normales(V, F)
        if N is None:
            N = n
        elif np.mean((n * N).sum(-1)) < 0:
            F = F[:, ::-1]
        out.append(dict(nom=nom, V=V, F=F, N=N, W=W, **o))
        return out[-1]

    def orientar(V, F, afuera):
        return F if np.mean((normales(V, F) * afuera).sum(-1)) > 0 else F[:, ::-1]

    # torso, con relieve sacado de los mismos pliegues que se pintan
    V, F, N = superficie(torso, (-.25, -.18, .80), (.25, .21, 1.335), .0085)
    m = peso_brazo(V, N)
    pieza('Torso', V + N * (.010 * (relieve(tono_torso, V, N) - .55) * (1 - suave((brazo(V)[0] - .05) / .04) * (hombro(V) < cuerpo(V))))[:, None], F, pesos_torso(V, m), N)
    # elástico de abajo
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    z = np.array([.838, .834, .826, .806, .790, .784, .7825, .786, .800])
    esc, sup = np.array([.955, .985, 1.0, 1.0, .99, .975, .95, .90, .86]), lambda c: np.sign(c) * np.abs(c) ** .85
    x, y = .1335 * esc[:, None] * sup(np.sin(a)), .013 - .117 * esc[:, None] * sup(np.cos(a))
    P = np.stack([x, y, z[:, None] - .104 * y], -1)
    V, F, uv = rejilla(P, True)
    F = orientar(V, F, V - [0, .013, .81])
    pieza('Elastico', V, F, pesos_torso(V), uv=uv, tira=np.tile(np.linspace(0, 1, 97), len(z)))
    # mangas y puños
    for lado in (1, -1):
        n = 'L' if lado > 0 else 'R'
        V, F, uv, s = tubo_brazo(MANGA, 58, 40, lado)
        F = orientar(V, F, V - eje(s) * [lado, 1, 1])
        N = normales(V, F)
        N = unit(N + np.roll(N.reshape(58, 41, 3), 0, 1).reshape(-1, 3))
        V = V + N * (.018 * (relieve(tono_manga, V, N, s) - .50) * suave((s - .12) / .05) * suave((.405 - s) / .03))[:, None]
        borde = np.arange(58) * 41  # cose las normales de la costura
        N = normales(V, F)
        N[borde] = N[borde + 40] = unit(N[borde] + N[borde + 40])
        W, k = pesos_manga(s, lado), len(V)
        axila = .5 * (1 - suave((s - .060) / .085)) * suave((.012 - brazo(V)[1]) / .035)  # el arranque, del lado de la axila, gira la mitad como el buzo: si no, se salía
        b = ('left' if lado > 0 else 'right') + '_upper_arm'
        W[b], W['upper_chest'] = W[b] - axila, axila
        V, F2 = tapa(V, F, np.arange(41))  # y va cerrado, para que nunca se vea el interior
        F2 = F2[len(F):]
        if (normales(V, F2)[k] * DIR(G1) * [lado, 1, 1]).sum() > 0:
            F2 = F2[:, [1, 0, 2, 3]]
        pieza('Manga' + n, V, np.vstack([F, F2]), {h: np.append(w, w[:41].mean()) for h, w in W.items()}, np.vstack([N, -DIR(G1) * [lado, 1, 1]]), uv=np.vstack([uv, uv[20] - [0, .01]]), s=np.append(s, s[0]))
        V, F, uv, s = tubo_brazo(PUNO, 16, 40, lado)
        F = orientar(V, F, V - eje(s) * [lado, 1, 1])
        N = normales(V, F)
        borde = np.arange(16) * 41
        N[borde] = N[borde + 40] = unit(N[borde] + N[borde + 40])
        k = len(V)
        V, F2 = tapa(V, F, np.arange(k - 41, k))
        F2 = np.vstack([F, F2[len(F):] if lado > 0 else F2[len(F):][:, [1, 0, 2, 3]]])
        pieza('Puno' + n, V, F2, pesos_manga(np.append(s, s[-1]), lado), np.vstack([N, DIR(G1) * [lado, 1, 1]]), uv=np.vstack([uv, uv[-21] + [0, .01]]), tira=np.append(np.tile(np.linspace(0, 1, 41), 16), .5), s=np.append(s, s[-1]))
    # cuello de adentro
    T, a = np.array(CUELLO), np.linspace(0, 2 * np.pi, 56, endpoint=False)
    sup = lambda c: np.sign(c) * np.abs(c) ** (2 / 2.3)
    ancho = T[:, 1, None] + .034 * suave((T[:, 0, None] - 1.262) / .03) * suave(-np.cos(a) / .6) * (np.arange(len(T)) < len(T) - 1)[:, None]  # atrás es más abierto
    x, y = ancho * sup(np.sin(a)), (T[:, 3] + T[:, 2])[:, None] / 2 - (T[:, 3] - T[:, 2])[:, None] / 2 * sup(np.cos(a))
    P = np.stack([x, y, T[:, 0, None] + (np.where(y < .03, .18, .35) * (y - .030) + .007 + .013 * suave((y + .010) / .038)) * suave((T[:, 0, None] - 1.262) / .03)], -1)  # a los costados sube: acorta el cuello
    V, F, uv = rejilla(P, True)
    if np.mean((normales(V, F[:56 * 5]) * (V - [0, .03, 0]) * [1, 1, 0]).sum(-1)) < 0:  # hacia afuera, mirando solo la parte de abajo
        F = F[:, ::-1]
    N = normales(V, F)
    b = np.arange(len(T)) * 57
    N[b] = N[b + 56] = unit(N[b] + N[b + 56])
    pieza('Cuello', V, F, pesos_torso(V), N, uv=uv)
    # capucha
    V, F, N = superficie(capucha, (-.20, -.13, 1.11), (.20, .21, 1.37), .0047)
    pieza('Capucha', V + N * (.006 * (relieve(mezcla_vistas, V, N) - .5) * suave((V[:, 1] - .03) / .05))[:, None], F, pesos_torso(V + [0, 0, 1], .32 * peso_brazo(V, 0 * V)), N)  # los hombros la empujan al subir
    out[-1]['cartas'] = cartas(V, out[-1]['F'], N, (0, .088))  # .088: donde el rollo es más ancho y la cara de adentro pasa a mirar al otro lado
    # solapas del escote: se cruzan adelante, la de su derecha por encima
    for lado, encima in ((1, 0), (-1, .0030)):
        q = spline(np.linspace(0, 1, 6), np.array([(.054, -.034, 1.2705, .0080), (.036, -.0545, 1.2575, .0080), (.018, -.0590, 1.2490, .0070), (.005, -.0605, 1.2440, .0056), (-.006, -.0605, 1.2400, .0034), (-.014, -.0595, 1.2372, .0008)]))(np.linspace(0, 1, 26))
        c = q[:, :3] * [lado, 1, 1] - [0, encima, 0]
        V, F, uv = tubo(c, q[:, 3], 12, .42)
        F = orientar(V, F, V - np.repeat(c, 13, 0))
        pieza('Escote' + ('L' if lado > 0 else 'R'), V, F, {'upper_chest': np.ones(len(V))}, uv=uv, escala=1.6)
    # bolsillo: un parche apoyado en el frente
    q = np.stack([(BOLSILLO[:, 0] - FX) / E, 1.3548 - (BOLSILLO[:, 1] - FY) / E], -1)
    izq, der = np.array([q[0], q[5], q[4]]), np.array([q[1], q[2], q[3]])
    zz = np.concatenate([np.linspace(q[0, 1], q[5, 1], 13), np.linspace(q[5, 1], q[4, 1], 8)[1:]])
    xi, xd = I(-zz, -izq[:, 1], izq[:, 0]), I(-zz, -der[:, 1], der[:, 0])
    u = np.concatenate([[-.004, 0], np.linspace(.03, .97, 25), [1, 1.004]])
    X = xi[:, None] * (1 - u) + xd[:, None] * u
    Z = np.repeat(zz[:, None], len(u), 1)
    X, Z = np.vstack([X[:1], X, X[-1:]]), np.vstack([Z[:1] + .003, Z, Z[-1:] - .003])
    Y = frente_de(torso, X, Z)
    sube = np.full(X.shape, .0055)
    sube[[0, -1]], sube[:, [0, -1]] = -.004, -.004
    V, F, uv = rejilla(np.stack([X, Y - sube, Z], -1))
    F = orientar(V, F, np.array([0, -1., 0]))
    pieza('Bolsillo', V, F, pesos_torso(V), uv=np.stack([V[:, 0], V[:, 2]], -1))
    # cordones con su puntera
    for lado in (1, -1):
        zc = np.concatenate([np.linspace(1.262, 1.106, 15)])
        xc = lado * (.0350 + .0035 * np.sin((1.262 - zc) / .156 * np.pi) * (1 if lado > 0 else .4))
        yc = np.minimum.accumulate(frente_de(lambda P: np.minimum(torso(P), capucha(P)), xc, zc) - .0050)  # apoyado en el pecho, que hacia abajo sale
        V, F, uv = tubo(np.stack([xc, yc, zc], -1), .0038)
        F = orientar(V, F, V - np.repeat(np.stack([xc, yc, zc], -1), 9, 0))
        n = 'L' if lado > 0 else 'R'
        largo = suave((1.255 - V[:, 2]) / .02)
        pieza('Cordon' + n, V, F, {'upper_chest': 1 - largo, 'cordon' + n: largo}, uv=uv, puntos=np.stack([xc, yc, zc], -1), escala=1.6)
        x0, y0 = xc[-1], yc[-1]
        z = np.array([1.1085, 1.108, 1.107, 1.0925, 1.0915, 1.0912, 1.0905, 1.0750, 1.0742, 1.0740])
        r = np.array([.0005, .0064, .0072, .0072, .0064, .0042, .0042, .0040, .0034, .0004])
        V, F, uv = tubo(np.stack([np.full(10, x0), np.full(10, y0), z], -1), r, 12)
        F = orientar(V, F, V - np.array([x0, y0, 0]) * [1, 1, 0] - V * [0, 0, 1])
        pieza('Puntera' + n, V, F, {'cordon' + n: np.ones(len(V))}, uv=uv, escala=1.6)
    for p in out:
        p['W'] = con_medios(p['W'])
    return out


def cel(t):
    """Tono 0..1 → color de la tela, en la escala de violetas de las hojas."""
    k = I(t, [0, .1, .5, .9, 1.1], [0, 1, 4.75, 7.1, 8.6])
    return np.stack([I(k, np.arange(len(VIOLETAS)), VIOLETAS[:, c]) for c in range(3)], -1).astype(np.float32)


def quebrada(p, n=6):
    """Más puntos por tramo, para que la curva de una costura recta no se redondee en la esquina."""
    k = np.linspace(0, len(p) - 1, (len(p) - 1) * n + 1)
    return np.stack([I(k, np.arange(len(p)), p[:, c]) for c in range(2)], -1)


def pintar_buzo(piezas, tam):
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
    desde_arriba = lambda n: .48 + .30 * suave((n[:, 2] + .3) / 1.1)
    q = es('EscoteL', 'EscoteR')
    t[q] = desde_arriba(N[q]) * (1 - .35 * es('EscoteL')[q] * suave((.012 - x[q]) / .008))  # la de abajo, a la sombra de la otra
    hacia_cuello = lambda q: suave((-(N[q][:, :2] * unit(P[q][:, :2] - [0, .045])).sum(-1) - .05) / .45)
    q = es('Capucha')
    doblez = [hasta_borde(lambda X: _pliegue(X) - _borde(X), P[q], N[q]), hasta_borde(lambda X: _bolsa(X) - _rollos(X), P[q], N[q])]  # mm; negativo = del lado de abajo
    vale = [1, suave((1.268 - _sube(P[q])) / .01)]  # la bolsa termina escondida dentro del borde
    hondo = np.max([(suave((d + 13) / 13) * (d < 0) + suave((3 - d) / 3) * (d >= 0)) * suave((g - .25) / .3) * v for (d, g), v in zip(doblez, vale)], 0)
    dibujo = suave((y[q] - .035) / .05)  # adelante, en las hojas la tapan los auriculares: ahí se ilumina desde arriba
    t[q] = (mezcla_vistas(P[q], N[q]) * dibujo + desde_arriba(N[q]) * (1 - dibujo)) * (1 - .8 * hacia_cuello(q)) * (1 - .45 * hondo) * (1 - .4 * suave((.010 - _copas(P[q])) / .010))
    linea_doblez = np.max([np.clip((.65 - np.abs(d)) / .5 + .5, 0, 1) * suave((g - .35) / .3) * v for (d, g), v in zip(doblez, vale)], 0) * .7
    q = es('Cuello')
    t[q] = (.26 + .20 * suave((P[q][:, 1] - .03) / .03)) * (1 - .9 * hacia_cuello(q))
    q = es('Bolsillo')
    t[q] = tono('frente', x[q], z[q])
    for c in 'LR':
        q = es('Manga' + c)
        v = P[q] * [1 if c == 'L' else -1, 1, 1]
        t[q] = tono_manga(P[q], N[q], largo_en_brazo(v))
    rgb = cel(t)
    q = es('Capucha')
    rgb[q] += (np.array(TINTA) / 255 - rgb[q]) * linea_doblez[:, None]
    q = es('Cordon' + 'L', 'CordonR', 'PunteraL', 'PunteraR')
    rgb[q] = np.array(LUZ) / 255 * 1.04
    fx, fy = a_px(x, z)
    lejos = lambda m, v: np.where(m, v, -1e6)
    # costura del hombro caído: sigue la línea donde la manga entra en el buzo, hasta la axila
    q = es('Torso') & (s > .085) & (s < .16)
    X = P[q]
    for _ in range(2):  # sobre la forma lisa, sin el relieve: si no, la costura sale temblorosa
        g = gradiente(torso, X)
        X = X - (torso(X) / np.maximum((g ** 2).sum(-1), .2))[:, None] * g
    d, _ = hasta_borde(campo_manga, X, unit(gradiente(torso, X)))
    for d0, col, a in ((2.4, TINTA, .85), (6.6, TINTA, .45), (4.5, LUZ, .45)):
        k = np.clip((.55 - np.abs(d - d0)) / .5 + .5, 0, 1) * a * (1 - suave((s[q] - .135) / .02))
        rgb[q] += (np.array(col) / 255 - rgb[q]) * k[:, None]
    f = es('Torso') & (hombro(P) < cuerpo(P) - .004)
    for d, col, a in ((-2.2, TINTA, .55), (2.2, TINTA, .55), (0, LUZ, .30)):  # costura de arriba del hombro
        L2 = Lienzo(lejos(f & (l > 0), (y_ - .009) * 1000), np.where(f, s * 1000, 0), (0, 0, 0))
        L2.rgb = rgb
        L2.linea([(d, -20), (d, 40), (d, 91)], 1.0, col, a, 40)
    b = es('Bolsillo')
    L = Lienzo(lejos(b, fx), fy, (0, 0, 0))
    L.rgb = rgb
    c = BOLSILLO
    cen = c.mean(0)
    L.linea([c[0] + [1, 9], c[1] + [-1, 9]], 1.0, TINTA, .8)
    L.linea([c[0] + [1, 5], c[1] + [-1, 5]], 1.6, LUZ, .5)
    for i, j, k, d in ((0, 5, 4, 1), (1, 2, 3, -1)):  # bocas del bolsillo: ribete con doble costura
        p = np.array([c[i], c[j], c[k]])
        for corre, g, col, a in (([15, 13, 10], 1.1, TINTA, .8), ([12, 10.4, 8], 1.0, LUZ, .35), ([2, 2, 2], 1.2, LUZ, .6)):
            L.linea(quebrada(p + np.stack([np.array(corre) * d, [9, 0, 0]], -1)), g, col, a, 60)
    # capucha por atrás: costura del medio y ribete del borde
    h = es('Capucha') & (N[..., 1] > -.1)
    L = Lienzo(lejos(h, 514 - E * x), 1504 - E * z, (0, 0, 0))
    L.rgb = rgb
    L.linea([(511, 350), (512.5, 410), (513, 440), (512, 482)], 1.2, TINTA, .75)
    L.linea([(515, 350), (516, 410), (516.5, 440), (515, 482)], 1.0, LUZ, .4)
    L.linea([(385, 312), (410, 336), (455, 357), (514, 366), (573, 357), (618, 336), (643, 312)], 1.2, TINTA, .6)
    # elásticos: canaletas
    for nom, m in (('Elastico', 42), ('PunoL', 17), ('PunoR', 17)):
        p = piezas[n[nom]]
        U = np.zeros(Z.shape, np.float32)
        G, Q, Zq = np.zeros(Z.shape + (3,), np.float32), np.zeros(Z.shape + (3,), np.float32), np.full(Z.shape, -1, np.int16)
        _pinta_tris(G, Q, Zq, p['uv2'] * tam, np.repeat(p['tira'][p['i']][:, None], 3, 1), p['N'][p['i']], p['F2'], 0)
        q = Zq == 0
        f = (G[q][:, 0] * m) % 1
        v = {'Elastico': lambda: mezcla_vistas(P[q], N[q]) * .4 + .36}.get(nom, lambda: np.full(q.sum(), .56))()
        v = v - .16 * suave((np.abs(N[q][:, 0]) - .6) / .3) * (nom == 'Elastico')
        c = cel(v)
        linea_ = np.clip((.055 - np.abs(f - .5)) / .04 + .5, 0, 1)[:, None]
        brillo = np.clip((.07 - np.abs(f - .66)) / .08 + .5, 0, 1)[:, None] * .35
        c = c * (1 - brillo) + np.array(LUZ) / 255 * brillo
        rgb[q] = c * (1 - linea_ * .75) + np.array(TINTA) / 255 * linea_ * .75
    return rellenar(rgb, Z >= 0)


def largo_en_brazo(v):
    """Largo desde el hombro de puntos (ya en el lado izquierdo): proyección sobre el eje curvo del brazo."""
    e = _eje[::6]
    i = np.empty(len(v), int)
    for c in np.array_split(np.arange(len(v)), len(v) // 40000 + 1):
        i[c] = ((v[c, None][..., [0, 2]] - e[None][..., [0, 2]]) ** 2).sum(-1).argmin(1)
    s = _s[::6][i]
    return s + ((v - e[i]) * DIR(ang(s))).sum(-1)


def cadenas_cordon(piezas):
    """Huesos de cada cordón: nombre → juntas (reposo). Reparte los pesos 'cordonX' entre ellos."""
    out = {}
    for c in 'LR':
        q = next(p for p in piezas if p['nom'] == 'Cordon' + c)['puntos']
        z = np.array([1.250, 1.200, 1.150, 1.108, 1.074])
        J = np.stack([I(-z, -q[:, 2], q[:, k]) for k in range(2)] + [z], -1)
        nombres = [f'J_Sec_Cordon_{c}_{k + 1}' for k in range(3)] + [f'J_Sec_Cordon_{c}_end']
        out['Cordon_' + c] = dict(juntas=np.vstack([J[:3], J[4:]]), nombre=nombres, rigidez=[.55, .45, .40], freno=.22)
        for p in piezas:
            w = p['W'].pop('cordon' + c, None)
            if w is not None:
                a, b = suave((1.215 - p['V'][:, 2]) / .03), suave((1.165 - p['V'][:, 2]) / .03)
                p['W'].update({nombres[0]: w * (1 - a), nombres[1]: w * a * (1 - b), nombres[2]: w * a * b})
    return out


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
    import time
    t0 = time.time()
    ps = buzo()
    for p in ps:
        w = sum(p['W'].values())
        assert abs(w - 1).max() < 1e-6, p['nom']
        assert (normales(p['V'], p['F']) * p['N']).sum(-1).mean() > .6, p['nom']
        V = a_la_T(p['V'], {k: v for k, v in p['W'].items()})
        assert np.isfinite(V).all()
    assert np.isfinite(pintar_buzo(ps, 384)).all()
    print('buzo ok', len(ps), 'piezas', sum(len(p['V']) for p in ps), 'vértices', sum(len(p['F']) for p in ps) * 2, 'triángulos', f'{time.time() - t0:.1f} s')
