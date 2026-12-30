"""Interior de la boca: borde de los labios, dos arcadas de dientes, lengua y paladar, con volumen para que no se vea plana de
costado. El reparto (arcada en U, lengua gruesa con surco, fondo cerrado) sigue al de la boca de NYRA Clásica."""
import numpy as np
from cara import BOCA, BOCA_X, Z_BOCA, en_piel, frente, spline, suave, trazo

MM = .001
Y0 = float(frente(np.zeros(1), np.full(1, Z_BOCA), 0)[0])
# lugar de cada pieza en la textura: u0, u1, v0, v1
LUGAR = {'fondo': (.01, .99, .01, .38), 'arriba': (.01, .99, .42, .57), 'abajo': (.01, .99, .60, .72), 'labio_arriba': (.01, .49, .75, .84), 'labio_abajo': (.51, .99, .75, .84), 'lengua': (.01, .99, .87, .99)}
SIN_DIENTES = ('U', 'O', 'Surprised')  # con la boca redonda los dientes se esconden
# La lengua en cada sonido: de la punta al fondo, cuatro puntos de su eje (hacia adentro, altura sobre los labios cerrados), en mm.
# Vocales, como en los cortes de fonética: a baja y plana, e/i arriba y adelante, o/u arriba y atrás.
QUIETA = [(8, -9.4), (18, -8.5), (28, -8.4), (39, -9.6)]
LENGUA = {'A': [(8.2, -13.4), (18, -12.2), (28, -11.6), (39, -12)], 'E': [(8, -10.2), (17, -8.2), (27, -8.0), (39, -9.4)], 'I': [(8, -8.8), (17, -6.6), (27, -6.6), (39, -9)],
          'O': [(15, -15.2), (24, -13.4), (32, -9.6), (41, -8.6)], 'U': [(17, -11.4), (26, -10.0), (34, -6.4), (41, -5.6)], 'Joy': [(8.2, -11.2), (18, -9.6), (28, -9.2), (39, -10)], 'Surprised': [(11, -11.4), (20, -9.8), (29, -8), (40, -8)]}
# Se suman a la boca que haya: la i, la punta contra los dientes de arriba (l n d t s r) y el fondo contra el paladar (c g j)
SONIDOS = {'Lengua_Alta': [(8, -8.4), (16.5, -5.0), (27, -5.2), (39, -8.6)], 'Lengua_Punta': [(8.4, 1.6), (12.5, -4.2), (24, -8.2), (39, -9.6)], 'Lengua_Atras': [(10, -11.2), (19, -9.8), (28, -5.6), (39, -3.6)]}
ARCADA = {True: (17.0, 27.0, 3.6), False: (15.4, 25.0, 5.4)}  # medio ancho, fondo y distancia a los labios, en mm
VUELTA = np.radians(84)


def labio(arriba, forma=None):
    """El grosor del labio: del borde de la piel hacia adentro. Abierta, asoma apenas dentro de la abertura."""
    c = sum(trazo(*BOCA, n=44)) / 2
    q = np.clip(c[:, 0] / BOCA_X, -1, 1)
    p = en_piel(c, forma(q, arriba) if forma else (0 * q, 0 * q), not arriba, -.0002)
    s, r = (1, .5) if arriba else (-1, 1.0)
    r = r * (forma.abre if forma else 0) * np.maximum(np.cos(np.pi / 2 * q), 0) ** .5
    corre = lambda y, z: np.stack([0 * q, 0 * q + y, z], -1) * MM
    return np.stack([p, p + corre(.6, -s * r * .75), p + corre(1.8, -s * r), p * [.97, 1, 1] + corre(6.5, s * 3.2 + 0 * q)])


def dientes(arriba, nombre=None, forma=None):
    """Una arcada: por fuera, el filo redondeado y por dentro. Los colmillos bajan un poco más."""
    a, b, hondo = ARCADA[arriba]
    s = np.linspace(-1, 1, 61)
    t = s * VUELTA
    x, y = a * np.sin(t), hondo + b * (1 - np.cos(t))
    n = np.stack([-b * np.sin(t), a * np.cos(t)], -1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    P = []
    for entra, alto in ((0, 9), (0, 4.5), (0, 1.3), (.35, .3), (1.1, 0), (1.9, .5), (2.2, 4), (2.2, 9)):
        filo = -1.0 + .9 * (x / 12) ** 2 - .6 * np.exp(-((np.abs(x) - 8.2) / 1.1) ** 2) if arriba else -2.6 + .5 * (x / 12) ** 2
        P.append(np.stack([x + n[:, 0] * entra, y + n[:, 1] * entra, filo + alto * (1 if arriba else -1)], -1))
    P = np.stack(P) * MM + [0, Y0, Z_BOCA]
    P[..., 2] += .004 * (nombre in SIN_DIENTES) if arriba else -(max(forma.baja - 2.1, 0) if forma else 0) * MM  # los de abajo van con la mandíbula
    P[..., 1] = np.maximum(P[..., 1], frente(P[..., 0], P[..., 2], 0) + .0024)  # el mentón va para atrás: con la boca muy abierta asomaban por la piel
    return P


def lengua(eje=QUIETA, fina=0.):
    """Gruesa, con la punta redonda y un surco en el medio, a lo largo de un eje que se curva. fina: cuánto se angosta la punta."""
    v, f = np.meshgrid(np.linspace(0, 1, 18), np.linspace(0, 2 * np.pi, 29), indexing='ij')
    c = spline([0, .33, .66, 1], np.array(eje, float))(v[:, 0])
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    punta = np.sqrt(np.clip(1 - (1 - np.minimum(v / .38, 1)) ** 2, 0, 1))
    x = 9.4 * punta * np.cos(f) * (1 - fina * np.exp(-(v / .36) ** 2))
    h = 4.0 * punta * np.sin(f) - 1.0 * np.exp(-(x / 2.0) ** 2) * suave(v / .35) * (np.sin(f) > 0)
    P = np.stack([x, c[:, :1] - h * t[:, 1:], c[:, 1:] + h * t[:, :1]], -1) * MM + [0, Y0, Z_BOCA]
    P[..., 1] = np.maximum(P[..., 1], frente(P[..., 0], P[..., 2], 0) + .004)
    return P


def fondo():
    """La cavidad: un saco cerrado detrás de los labios."""
    d, a = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 2 * np.pi, 37), indexing='ij')
    r = np.sqrt(np.clip(1 - d ** 2.6, 0, 1))
    x, z = .0215 * r * np.cos(a), 1.3795 + .0200 * r * np.sin(a) + .003 * d
    return np.stack([x, frente(x, z, 0) + .0062 + .036 * d, z], -1)


def _pieza(nom, P, formas):
    """Rejilla (filas, columnas, 3) → vértices, caras, uv y sus formas."""
    n, m = P.shape[:2]
    q = np.arange(n * m).reshape(n, m)
    F = np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4)
    v, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing='ij')
    a, b, c, d = LUGAR[nom]
    return P.reshape(-1, 3), F, np.stack([a + (b - a) * u, c + (d - c) * v], -1).reshape(-1, 2), {k: Q.reshape(-1, 3) for k, Q in formas.items()}


def armar(bocas):
    """Todo en una malla: vértices, caras, uv, una forma por cada boca de expresiones.py y las de la lengua."""
    todas = lambda f: {k: f(k, b) for k, b in bocas.items()}
    ps = [_pieza('fondo', fondo(), {})]
    for a, n in ((True, 'arriba'), (False, 'abajo')):
        ps.append(_pieza('labio_' + n, labio(a), todas(lambda k, b, a=a: labio(a, b))))
        ps.append(_pieza(n, dientes(a), todas(lambda k, b, a=a: dientes(a, k, b))))
    ps.append(_pieza('lengua', lengua(), {k: lengua(e, .34 * (k == 'Lengua_Punta')) for k, e in {**LENGUA, **SONIDOS}.items()}))
    o = np.cumsum([0] + [len(p[0]) for p in ps])
    V = np.concatenate([p[0] for p in ps])
    forma = lambda k: np.concatenate([p[3].get(k, p[0]) for p in ps])
    return V, np.concatenate([p[1] + k for p, k in zip(ps, o)]).tolist(), np.concatenate([p[2] for p in ps]), {**{f'Fcl_MTH_{k}': forma(k) for k in bocas}, **{k: forma(k) for k in SONIDOS}}


def textura(n=512):
    """La luz va pintada: adentro de la boca no entra la del visor."""
    v, u = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n, indexing='ij')
    rgb = np.zeros((n, n, 3), np.float32) + np.array([112, 40, 54])
    c = lambda *q: np.array(q, np.float32)

    def en(nom):
        a, b, c0, d = LUGAR[nom]
        m = (u > a - .008) & (u < b + .008) & (v > c0 - .012) & (v < d + .012)
        return m, np.clip((u[m] - a) / (b - a), 0, 1), np.clip((v[m] - c0) / (d - c0), 0, 1)
    mez = lambda a, b, k: a + (b - a) * np.clip(k, 0, 1)[:, None]
    rampa = lambda x, xs, cs: np.stack([np.interp(x, xs, [q[k] for q in cs]) for k in range(3)], -1)

    m, a, d = en('fondo')  # paladar más claro adelante; la garganta, casi negra
    arriba = np.sin(2 * np.pi * a)
    q = rampa(d, [0, .30, .62, 1], [(150, 58, 70), (112, 38, 52), (66, 20, 33), (30, 9, 17)])
    q = mez(q, c(182, 88, 96), suave((arriba - .15) / .5) * suave((.5 - d) / .4) * (.42 + .18 * np.cos(d * 60)))
    rgb[m] = q
    for nom in ('arriba', 'abajo'):
        m, s, f = en(nom)
        lado = np.abs(2 * s - 1)
        q = rampa(f, [0, .16, .34, .55, .70, 1], [(176, 146, 160), (214, 192, 202), (250, 244, 244), (255, 252, 250), (226, 208, 214), (150, 104, 118)])
        x = ARCADA[nom == 'arriba'][0] * np.sin((2 * s - 1) * VUELTA)
        for x0 in (0, 4.3, 7.0, 9.6, 12.2):  # separaciones apenas marcadas: más fuertes parecen de calavera
            q = mez(q, c(204, 174, 186), .22 * suave((.34 - np.abs(np.abs(x) - x0)) / .24) * suave((.62 - f) / .1))
        rgb[m] = mez(q, c(104, 44, 58), .86 * suave((lado - .34) / .56))  # hacia atrás, a la sombra
    for nom, cs in (('labio_arriba', [(134, 62, 70), (150, 66, 76), (128, 48, 60), (74, 24, 36)]), ('labio_abajo', [(190, 104, 110), (222, 130, 134), (186, 86, 94), (92, 30, 44)])):
        m, s, f = en(nom)
        rgb[m] = rampa(f, [0, .33, .66, 1], cs)
    m, f, d = en('lengua')
    x, t = np.cos(2 * np.pi * f), np.sin(2 * np.pi * f)
    q = mez(np.broadcast_to(c(170, 66, 82), (m.sum(), 3)), c(228, 122, 130), suave((t + .25) / .8))
    q = mez(q, c(180, 74, 90), .60 * np.exp(-(x / .11) ** 2) * suave((d - .16) / .2) * (t > 0))
    q = mez(q, c(255, 212, 210), .85 * (t > 0) * suave(1.5 * np.exp(-((x + .36) / .17) ** 2 - ((d - .235) / .055) ** 2) - .25))
    q = mez(q, c(255, 200, 200), .55 * (t > 0) * suave(1.5 * np.exp(-((x - .34) / .10) ** 2 - ((d - .215) / .035) ** 2) - .3))
    abajo = t < 0  # la cara de abajo se ve cuando sube la punta: más clara adelante, con el frenillo y un brillo
    q = mez(q, c(212, 104, 114), .85 * abajo * suave((.21 - d) / .17))
    q = mez(q, c(132, 44, 60), .55 * abajo * np.exp(-(x / .09) ** 2) * suave((d - .05) / .06) * suave((.42 - d) / .15))
    q = mez(q, c(250, 190, 190), .60 * abajo * suave(1.5 * np.exp(-((x + .34) / .15) ** 2 - ((d - .085) / .028) ** 2) - .25))
    rgb[m] = mez(q, c(78, 24, 38), .92 * suave((d - .24) / .42))
    return rgb / 255


if __name__ == '__main__':
    from expresiones import BOCAS
    V, F, uv, formas = armar(BOCAS)
    assert np.isfinite(V).all() and uv.min() >= 0 and uv.max() <= 1 and all(np.isfinite(P).all() and P.shape == V.shape for P in formas.values())
    assert np.isfinite(textura(64)).all()
    for k, P in {'': V, **formas}.items():
        assert (P[:, 1] > frente(P[:, 0], P[:, 2], 0) - .0025).all(), f'{k}: algo del interior asoma por la cara'
    print('boca3d ok', len(V), 'vértices', len(F), 'caras;', len(formas), 'formas')
