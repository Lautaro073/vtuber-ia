"""Formas de la cara con los nombres que ya usa el visor (Fcl_EYE_…, Fcl_BRW_…, Fcl_MTH_…), el interior de la boca y las
expresiones del VRM. Cada forma es la misma malla con los vértices en otro lugar."""
import numpy as np
import cara
from cara import BOCA, BOCA_X, CEJA, ESC, IRIS_C, IRIS_R, X1, X2, Z_BOCA, cinta, en_piel, fondo_ojo, frente, iris, malla, pestanas, spline, trazo

avance = lambda x: (x - X1) / (X2 - X1)  # 0 = lagrimal, 1 = comisura de afuera


def ojo(arriba, abajo):
    """Corrimiento (mm) de cada párpado en cuatro puntos, del lagrimal hacia afuera."""
    a, b = (spline([0, .33, .67, 1], np.array(v) / 1000) for v in (arriba, abajo))
    return lambda x: (cara._sup(x) + a(avance(x)), cara._inf(x) + b(avance(x)))


def cerrado(linea, grosor):
    def f(x):
        z = linea(x)
        return z, z
    f.grosor = grosor
    return f


OJOS = {'Close': cerrado(cara._cer, .75), 'Joy': cerrado(lambda x: 1.4458 + .0078 * (1 - (2 * avance(x) - 1) ** 2), .80), 'Natural': ojo((0, -2.4, -2.4, 0), (0, .3, .3, 0)), 'Fun': ojo((0, -1.6, -1.6, 0), (0, 3.4, 4.0, 0)),
        'Sorrow': ojo((.4, -.6, -2.8, -2.2), (.4, .6, .2, -2.2)), 'Angry': ojo((-2.0, -3.8, -1.4, .8), (-2.0, .4, 1.4, .8)), 'Surprised': ojo((0, 2.8, 2.8, .4), (0, -1.6, -1.6, .4))}
# corrimiento (x, z) en mm de la punta de adentro, el medio y la punta de afuera; x negativo = hacia la nariz
CEJAS = {'Joy': ((0, 1.8), (0, 3.6), (0, 2.0)), 'Fun': ((0, .8), (0, 2.0), (0, .4)), 'Angry': ((-2.6, -7.4), (-.8, -3.2), (0, 2.6)), 'Sorrow': ((-.6, 6.2), (0, 1.0), (0, -3.6)), 'Surprised': ((0, 5.8), (0, 7.4), (0, 5.0))}


def boca(w=1., sube=0., baja=0., der=0., izq=0., z=0., pu=1., pd=1., redonda=0.):
    """w: ancho; sube / baja: cuánto abre cada labio; der / izq: comisuras; z: toda la boca (mm). redonda: 1 = comisuras de
    elipse, 0 = en punta. pu / pd: menos de 1 = más cuadrada, más de 1 = más en punta."""
    def f(q, arriba):
        a = np.pi / 2 * q
        x = (1 - redonda) * q + redonda * np.sin(a)
        c = np.where(q < 0, der, izq) * np.abs(x) ** 1.7
        arco = np.maximum(np.cos(a), 0) ** (pu if arriba else pd)
        return (w * x - q) * BOCA_X, (z + c + (sube if arriba else -baja) * arco) / 1000
    f.mandibula, f.abre, f.redonda = .30 * baja / 1000, min((sube + baja) / 4, 1), redonda
    return f


par = lambda v, **k: boca(der=v, izq=v, **k)
BOCAS = {'A': par(0, w=1.12, sube=2.4, baja=11.6, pu=.72, pd=.72, redonda=.55), 'I': par(.8, w=1.24, sube=1.2, baja=3.8, pu=.7, pd=.72, redonda=.5), 'U': par(0, w=.46, sube=2.2, baja=3.6, pu=.85, pd=.85, redonda=.65), 'E': par(.3, w=1.17, sube=1.8, baja=6.8, pu=.72, pd=.75, redonda=.55),
         'O': par(0, w=.67, sube=3.2, baja=8.4, pu=.80, pd=.80, redonda=.65), 'Joy': par(3.4, w=1.34, sube=.4, baja=8.8, z=-.4, pu=.9, pd=.90, redonda=.4), 'Fun': par(3.0, w=1.28, z=-.6), 'Sorrow': par(-2.8, w=.96, z=.8), 'Angry': par(-3.4, w=1.10, z=.6),
         'Surprised': par(0, w=.56, sube=2.8, baja=6.4, pu=.82, pd=.82, redonda=.65), 'Up': par(0, z=2.2), 'Down': par(-2.0, z=-1.2), 'Small': par(0, w=.66), 'SkinFung_R': boca(w=1.12, der=3.6, izq=.2), 'SkinFung_L': boca(w=1.12, der=.2, izq=3.6)}
SIN_DIENTES = ('U', 'O', 'Surprised')  # con la boca redonda los dientes se esconden

LADOS = {'left': 'L', 'right': 'R'}


def formas_cara():
    base = {f'Fcl_EYE_{k}': malla(f, f)[0] for k, f in OJOS.items()}
    for k in ('Close', 'Joy'):
        base[f'Fcl_EYE_{k}_L'], base[f'Fcl_EYE_{k}_R'] = malla(OJOS[k], None)[0], malla(None, OJOS[k])[0]
    return {**base, **{f'Fcl_MTH_{k}': malla(None, None, f)[0] for k, f in BOCAS.items()}}


def formas_pestanas(lado):
    s = lado == 'right'
    out = {f'Fcl_EYE_{k}': pestanas(f, s)[0] for k, f in OJOS.items()}
    return {**out, **{f'Fcl_EYE_{k}_{LADOS[lado]}': out[f'Fcl_EYE_{k}'] for k in ('Close', 'Joy')}}


def ceja(lado, forma=None):
    a, b = trazo(*CEJA, n=30)
    if forma is not None:
        x0, x1 = a[0, 0], a[-1, 0]
        f = spline([0, .5, 1], np.array(forma) / 1000)
        a, b = (p + f(np.clip((p[:, 0] - x0) / (x1 - x0), 0, 1)) for p in (a, b))
    return cinta(a, b, .0014, 0, lado == 'right')


formas_ceja = lambda lado: {f'Fcl_BRW_{k}': ceja(lado, f)[0] for k, f in CEJAS.items()}


def formas_iris(lado):
    """Con la sorpresa el iris se achica."""
    V = iris(lado == 'right')[0].copy()
    c = np.array([IRIS_C[0] * (-1 if lado == 'right' else 1), 0, IRIS_C[1]])
    V[:, [0, 2]] = c[[0, 2]] + (V[:, [0, 2]] - c[[0, 2]]) * .80
    V[:, 1] = fondo_ojo(V[:, 0], V[:, 2]) - .0009
    return {'Fcl_EYE_Surprised': V}


# --- Boca: dos líneas de labio que cerradas son una, colmillo, dientes, lengua y fondo ---------------------------------
def linea_labio(arriba, forma=None):
    """Cinta sobre el borde del labio. Se ensancha perpendicular a la curva ya abierta, así las comisuras redondas no se cortan."""
    a, b = trazo(*BOCA, n=44)
    c, g = (a + b) / 2, np.linalg.norm(a - b, axis=1) / 2
    d = (0 * c[:, 0], 0 * c[:, 0])
    if forma is not None:
        d = forma(np.clip(c[:, 0] / BOCA_X, -1, 1), arriba)
        g = g + (.00042 - g) * .8 * forma.abre * max(forma.redonda, .4) if arriba else g + (.00030 - g) * forma.abre
    p = np.stack([c[:, 0] + d[0], c[:, 1] + d[1]], -1)
    t = np.gradient(p, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], -1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    V = np.concatenate([en_piel(c, d, not arriba, .0009 if arriba else .0006) + np.stack([n[:, 0] * g, 0 * g, n[:, 1] * g], -1) * s for s in (1, -1)])
    m = len(c)
    return V, [[i, m + i, m + i + 1, i + 1] for i in range(m - 1)]


def colmillo(borde, lado='R', forma=None):
    """Triángulo que asoma bajo el labio; sin la forma queda reducido a un punto."""
    s = -1 if lado == 'R' else 1
    c = np.array([[s * .0064, Z_BOCA + .0001]])
    d = (np.zeros(1), np.zeros(1)) if forma is None else forma(c[:, 0] / BOCA_X, True)
    p = en_piel(c, d, False, .0003 if borde else .0006)[0]
    t = 0 if forma is None else 1
    return p + t * np.array([[-.0014, 0, 0], [.0014, 0, 0], [s * .0002, 0, -.0036]]) * (1.42 if borde else 1) + [0, 0, .0004 * t], [[0, 2, 1]]


def dientes(sube=0.):
    x, k = np.meshgrid(np.linspace(-.0240, .0240, 19), np.linspace(0, 1, 4))
    z = 1.3920 + (1.3850 - 1.3920) * k + .0016 * k * (x / .0135) ** 2 + sube
    V = np.stack([x, frente(x, np.full(x.shape, Z_BOCA), 0) + .0032, z], -1).reshape(-1, 3)  # sigue la curva de la cara y pasa de largo las comisuras: de 3/4 no se ve dónde termina
    g = np.arange(x.size).reshape(x.shape)
    return V, [[g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]] for i in range(3) for j in range(18)]


def bulto(centro, radios, nr=6, na=20):
    """Media esfera achatada que mira hacia adelante (la lengua)."""
    r, a = np.meshgrid(np.linspace(0, np.pi / 2, nr + 1)[1:], np.linspace(0, 2 * np.pi, na, endpoint=False), indexing='ij')
    P = np.concatenate([[[0, -1, 0]], np.stack([np.sin(r) * np.cos(a), -np.cos(r), np.sin(r) * np.sin(a)], -1).reshape(-1, 3)])
    F = [[0, 1 + k, 1 + (k + 1) % na] for k in range(na)] + [[1 + i * na + k, 1 + (i + 1) * na + k, 1 + (i + 1) * na + (k + 1) % na, 1 + i * na + (k + 1) % na] for i in range(nr - 1) for k in range(na)]
    return P * radios + centro, F


lengua = lambda sube=0.: bulto(np.array([0, float(frente(np.zeros(1), np.full(1, Z_BOCA), 0)[0]) + .023, 1.3690 + sube]), np.array([.0092, .014, .0064]))


def fondo_boca(nr=7, na=28):
    r, a = np.meshgrid(np.linspace(0, 1, nr + 1)[1:], np.linspace(0, 2 * np.pi, na, endpoint=False), indexing='ij')
    r, a = np.concatenate([[0], r.ravel()]), np.concatenate([[0], a.ravel()])
    x, z = .0215 * r * np.cos(a), 1.3795 + .0200 * r * np.sin(a)
    V = np.stack([x, frente(x, z, 0) + .0062 + .024 * np.sqrt(1 - r ** 2), z], -1)
    F = [[0, 1 + k, 1 + (k + 1) % na] for k in range(na)] + [[1 + i * na + k, 1 + (i + 1) * na + k, 1 + (i + 1) * na + (k + 1) % na, 1 + i * na + (k + 1) % na] for i in range(nr - 1) for k in range(na)]
    return V, F


def lunar(n=20):
    """Va aparte de la pintura: viaja con la piel de la boca pero no se estira."""
    c, r = cara.px(np.array([[687, 611.5]]))[0], 3.7 / ESC
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.vstack([c, c + r * np.stack([np.cos(a), np.sin(a)], -1)])
    V = en_piel(p, (0 * p[:, 0], 0 * p[:, 0]), False, .0004)
    base = malla()[0]
    d = np.linalg.norm(base[:, [0, 2]] - c, axis=1) + (base[:, 1] > 0)
    k = np.argsort(d)[:4]
    w = 1 / d[k] / (1 / d[k]).sum()
    return V, [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], {f'Fcl_MTH_{q}': V + w @ (malla(None, None, f)[0][k] - base[k]) for q, f in BOCAS.items()}, 'Pestanas'


ADENTRO = {'Dientes': (.17, 1.3846, 1.3900), 'Lengua': (.50, 1.3650, 1.3756), 'FondoBoca': (.83, 1.3680, 1.3900)}  # columna de la paleta y alturas de abajo y de arriba


def uv_adentro(nom, V):
    u, z0, z1 = ADENTRO[nom]
    return np.stack([np.full(len(V), u), np.clip((V[:, 2] - z0) / (z1 - z0), .02, .98)], -1)


def paleta_boca(n=48):
    """Tres columnas de abajo hacia arriba: dientes con la sombra del labio, lengua con brillo y fondo que se oscurece."""
    v = (np.arange(n) + .5) / n
    col = lambda ks, cs: np.stack([np.interp(v, ks, [c[k] for c in cs]) for k in range(3)], -1)
    P = [col([0, .45, .75, 1], [(253, 248, 247), (250, 243, 243), (214, 190, 198), (186, 158, 170)]), col([0, .55, .85, 1], [(176, 74, 90), (212, 104, 116), (234, 136, 142), (226, 122, 130)]), col([0, .5, 1], [(134, 48, 62), (98, 34, 48), (58, 20, 34)])]
    return np.repeat(np.stack(P, 1), n // 3, 1).astype(np.float32) / 255


def piezas_boca():
    """nombre → (vértices, caras, formas, material)"""
    n = lambda f: {f'Fcl_MTH_{k}': f(k) for k in BOCAS}
    out = {'Boca' + s: (*linea_labio(a), n(lambda k, a=a: linea_labio(a, BOCAS[k])[0]), 'Boca' if a else 'LabioAbajo') for s, a in (('Arriba', True), ('Abajo', False))}
    for c in 'RL':
        for b in (True, False):
            out[f'Colmillo{c}{"Borde" if b else ""}'] = (*colmillo(b, c), {f'Fcl_MTH_SkinFung_{c}': colmillo(b, c, BOCAS[f'SkinFung_{c}'])[0]}, 'Boca' if b else 'Dientes')
    out['Lunar'] = lunar()
    out['Dientes'] = (*dientes(), {f'Fcl_MTH_{k}': dientes(.0050)[0] for k in SIN_DIENTES}, 'Dientes')
    out['Lengua'] = (*lengua(), {'Fcl_MTH_Joy': lengua(.0035)[0], 'Fcl_MTH_E': lengua(.0025)[0]}, 'Lengua')
    out['FondoBoca'] = (*fondo_boca(), {}, 'FondoBoca')
    return out


# expresiones del VRM: qué formas usa cada una
PRESETS = {'blink': {'EYE_Close': 1}, 'blink_left': {'EYE_Close_L': 1}, 'blink_right': {'EYE_Close_R': 1}, 'aa': {'MTH_A': 1}, 'ih': {'MTH_I': 1}, 'ou': {'MTH_U': 1}, 'ee': {'MTH_E': 1}, 'oh': {'MTH_O': 1},
           'happy': {'EYE_Fun': .9, 'BRW_Joy': .8, 'MTH_Joy': 1}, 'angry': {'EYE_Angry': 1, 'BRW_Angry': 1, 'MTH_Angry': 1}, 'sad': {'EYE_Sorrow': 1, 'BRW_Sorrow': 1, 'MTH_Sorrow': 1},
           'relaxed': {'EYE_Fun': .4, 'BRW_Fun': 1, 'MTH_Fun': .6}, 'surprised': {'EYE_Surprised': 1, 'BRW_Surprised': 1, 'MTH_Surprised': 1}}

if __name__ == '__main__':
    V, F, _ = malla()
    for k, P in formas_cara().items():
        assert P.shape == V.shape and np.isfinite(P).all(), k
        a, b, c, d = np.array([[f[0], f[1], f[2], f[-1]] for f in F]).T
        area = lambda X: np.cross((X[c] - X[a])[:, [0, 2]], (X[d] - X[b])[:, [0, 2]])  # vista de frente
        cerca = (np.abs(V[a, 0]) < .030) & (V[a, 1] < -.04) & (V[a, 2] > 1.360) & (V[a, 2] < 1.405) & (np.abs(area(V)) > 1e-7)
        plegadas = cerca & (area(P) * np.sign(area(V)) < -1e-9)
        assert not plegadas.any(), (k, plegadas.sum(), V[a[plegadas]][:4].round(4).tolist())  # la piel de la boca no se pliega: ahí asomaba el contorno
    a = formas_cara()['Fcl_MTH_A'][(np.abs(V[:, 0]) < .001) & (np.abs(V[:, 2] - Z_BOCA) < .0002) & (V[:, 1] < 0), 2]
    assert np.ptp(a) > .012, 'la boca no abre'
    for k, (V, F, fs, _) in piezas_boca().items():
        assert all(P.shape == V.shape and np.isfinite(P).all() for P in fs.values()), k
    for l in LADOS:
        assert all(P.shape == ceja(l)[0].shape for P in formas_ceja(l).values()) and all(P.shape == pestanas(None, l == 'right')[0].shape for P in formas_pestanas(l).values())
    hay = {*formas_cara(), *formas_ceja('left')}
    assert all(f'Fcl_{f}' in hay for p in PRESETS.values() for f in p)
    print('expresiones ok', len(hay), 'formas')
