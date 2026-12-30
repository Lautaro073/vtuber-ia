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


_reposo = (lambda c: lambda q: np.interp(q, c[:, 0] / BOCA_X, c[:, 1] - Z_BOCA) * 1000)(sum(trazo(*BOCA, n=44)) / 2)  # la boca quieta es una ondita: mm sobre Z_BOCA


def boca(w=1., sube=0., baja=0., der=0., izq=0., z=0., pu=1., pd=1., redonda=0., recta=0., punta=1.7):
    """w: ancho; sube / baja: cuánto abre cada labio; der / izq: comisuras; z: toda la boca (mm). redonda: 1 = comisuras de
    elipse, 0 = en punta. pu / pd: menos de 1 = más cuadrada, más de 1 = más en punta. recta: cuánto borra la ondita de la boca
    quieta. punta: con 2 las comisuras suben en arco y con más, solo al final (con menos, el labio queda en V)."""
    def f(q, arriba):
        a = np.pi / 2 * q
        x = (1 - redonda) * q + redonda * np.sin(a)
        c = np.where(q < 0, der, izq) * np.abs(x) ** punta - recta * _reposo(q)
        arco = np.maximum(np.cos(a), 0) ** (pu if arriba else pd)
        return (w * x - q) * BOCA_X, (z + c + (sube if arriba else -baja) * arco) / 1000
    f.mandibula, f.abre, f.redonda, f.baja = .30 * baja / 1000, min((sube + baja) / 4, 1), redonda, baja
    return f


par = lambda v, **k: boca(der=v, izq=v, **k)
BOCAS = {'A': par(0, w=1.12, sube=2.4, baja=11.6, pu=.72, pd=.72, redonda=.55, recta=.7), 'I': par(.8, w=1.24, sube=1.2, baja=3.8, pu=.7, pd=.72, redonda=.5, recta=.7), 'U': par(0, w=.46, sube=2.2, baja=3.8, pu=.86, pd=.86, redonda=.85, recta=1), 'E': par(.3, w=1.17, sube=1.8, baja=6.8, pu=.72, pd=.75, redonda=.55, recta=.7),
         'O': par(0, w=.64, sube=3.2, baja=8.4, pu=.92, pd=.92, redonda=.85, recta=1), 'Joy': par(1.9, w=1.40, sube=1.5, baja=9.2, pu=.35, pd=.62, redonda=.15, recta=1, punta=3), 'Fun': par(2.6, w=1.27, z=-.8, recta=1, punta=2.1), 'Sorrow': par(-2.8, w=.96, z=.8), 'Angry': par(-3.4, w=1.10, z=.6),
         'Surprised': par(0, w=.54, sube=2.8, baja=6.4, pu=.92, pd=.92, redonda=.9, recta=1), 'Up': par(0, z=2.2), 'Down': par(-2.0, z=-1.2), 'Small': par(0, w=.66), 'SkinFung_R': boca(w=1.16, der=3.4, izq=.3, z=-.4, recta=1, punta=2.2), 'SkinFung_L': boca(w=1.16, der=.3, izq=3.4, z=-.4, recta=1, punta=2.2)}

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


def pliegue(lado, sube=0.):
    """La línea de arriba del párpado. Va suelta y quieta: pintada en la piel bajaba con cada pestañeo."""
    a, b = trazo(*cara.PLIEGUE, n=30)
    return cinta(a + [0, sube], b + [0, sube], .0007, 0, lado == 'right')


formas_pliegue = lambda lado: {'Fcl_EYE_Surprised': pliegue(lado, .0024)[0]}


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


# --- Boca: dos líneas de labio que cerradas son una, colmillo y lunar; lo de adentro está en boca3d.py -------------------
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
    return p + t * np.array([[-.0012, 0, 0], [.0012, 0, 0], [s * .0002, 0, -.0029]]) * (1.42 if borde else 1) + [0, 0, .0004 * t], [[0, 2, 1]]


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


def piezas_boca():
    """nombre → (vértices, caras, formas, material)"""
    n = lambda f: {f'Fcl_MTH_{k}': f(k) for k in BOCAS}
    out = {'Boca' + s: (*linea_labio(a), n(lambda k, a=a: linea_labio(a, BOCAS[k])[0]), 'Boca' if a else 'LabioAbajo') for s, a in (('Arriba', True), ('Abajo', False))}
    for c in 'RL':
        for b in (True, False):
            out[f'Colmillo{c}{"Borde" if b else ""}'] = (*colmillo(b, c), {f'Fcl_MTH_SkinFung_{c}': colmillo(b, c, BOCAS[f'SkinFung_{c}'])[0]}, 'Boca' if b else 'Dientes')
    out['Lunar'] = lunar()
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
