"""Pantalón cargo: patas anchas que se amontonan sobre las zapatillas, dobladillo inclinado y bolsillos con solapa."""
import numpy as np
from cara import suave
from pintar import Lienzo
from ropa import E, EP, LUZ, TINTA, a_px, cel, mezcla_vistas, relieve
from tela import _pinta_tris, atlas, con_medios, curva, normales, rejilla, rellenar, superficie, unir, unit

# altura, borde de afuera, borde de adentro, adelante, atrás (promedio de las dos patas y de los dos perfiles)
PATA = [(.085, .160, .013, -.050, .128), (.117, .174, .008, -.056, .143), (.150, .187, .005, -.061, .152), (.190, .194, .004, -.070, .161), (.228, .197, .004, -.078, .162), (.266, .196, .005, -.083, .160),
        (.338, .183, .006, -.083, .149), (.449, .182, .007, -.088, .141), (.560, .186, .0065, -.084, .132), (.620, .180, .006, -.085, .126), (.670, .172, .005, -.086, .122), (.705, .163, -.006, -.086, .121), (.735, .154, -.012, -.086, .120), (.765, .145, -.020, -.085, .117), (.785, .136, -.028, -.083, .113), (.805, .126, -.034, -.080, .108), (.870, .116, -.040, -.074, .104), (.935, .110, -.040, -.066, .098)]
_pata = curva(PATA)
baja = lambda P: P[..., 2] + .30 * (P[..., 1] - .035) * (1 - suave((P[..., 2] - .09) / .13))  # el ruedo cae hacia atrás


def pata(P, lado=1, mas=0.0):
    z = baja(P)
    a, b, yf, yb = _pata(z)
    x = P[..., 0] * lado
    m, xc, d, yc = (a - b) / 2 + mas, (a + b) / 2, (yb - yf) / 2 + mas, (yb + yf) / 2
    r = ((np.abs(x - xc) / m) ** 2.35 + (np.abs(P[..., 1] - yc) / d) ** 2.35) ** (1 / 2.35)
    return np.maximum((r - 1) * np.minimum(m, d), np.maximum(PATA[0][0] - z, z - PATA[-1][0]))


pantalon = lambda P: unir(pata(P), pata(P, -1), .030 * suave((P[..., 2] - .66) / .08) + .0001)


def pesos(V):
    cad, izq = suave((V[:, 2] - .745) / .13), suave(.5 + V[:, 0] / .05 * (1 + 6 * (V[:, 2] < .66)))
    rod = suave((.5154 + .075 - V[:, 2]) / .15)
    w = {'hips': cad}
    for n, q in (('left', izq), ('right', 1 - izq)):
        w[n + '_upper_leg'], w[n + '_lower_leg'] = (1 - cad) * q * (1 - rod), (1 - cad) * q * rod
    return w


def radial(lado, fi, z, campo):
    """Punto de la superficie mirando desde el eje de la pata hacia fi (0 = afuera, + = atrás)."""
    a, b, yf, yb = _pata(z)
    c = np.stack([lado * (a + b) / 2, (yf + yb) / 2, z], -1)
    d = np.stack([lado * np.cos(fi), np.sin(fi), 0 * fi], -1)
    r = np.full(np.shape(z), .20)
    for _ in range(40):
        r = r - np.clip(campo(c + d * r[..., None]), -.02, .02) * .8
    return c + d * r[..., None], d


def cargo():
    out = []

    def pieza(nom, V, F, N=None, **o):
        n = normales(V, F)
        out.append(dict(nom=nom, V=V, F=F, N=n if N is None else N, W=con_medios(pesos(V)), **o))

    V, F, N = superficie(pantalon, (-.225, -.115, .0), (.225, .185, .95), .0115)
    pieza('Pantalon', V + N * (.020 * (relieve(mezcla_vistas, V, N) - .52) * suave((V[:, 2] - .10) / .05))[:, None], F, N)
    for lado in (1, -1):
        c = 'L' if lado > 0 else 'R'
        # dobladillo
        a = np.linspace(0, 2 * np.pi, 52, endpoint=False)
        zz, mas = np.array([.100, .0975, .092, .078, .062, .0555, .054, .058, .080, .082]), np.array([-.004, .004, .0075, .0085, .0075, .004, -.002, -.007, -.010, -.048])  # las últimas dos lo cierran por dentro
        A, B, yf, yb = _pata(np.full(10, .080))
        sup = lambda q: np.sign(q) * np.abs(q) ** .86
        x = (A + B)[:, None] / 2 + ((A - B) / 2 + mas)[:, None] * sup(np.cos(a))
        y = (yf + yb)[:, None] / 2 + ((yb - yf) / 2 + mas)[:, None] * sup(np.sin(a))
        P = np.stack([lado * x, y, zz[:, None] - .30 * (y - .035)], -1)
        V, F, uv = rejilla(P, True)
        if np.mean((normales(V, F) * (V - [lado * .087, .035, .08])).sum(-1)) < 0:
            F = F[:, ::-1]
        N = normales(V, F)
        b = np.arange(10) * 53
        N[b] = N[b + 52] = unit(N[b] + N[b + 52])
        pieza('Ruedo' + c, V, F, N, uv=uv)
        # bolsillo con fuelle y solapa: dos parches apoyados en el costado
        for nom, (f0, f1, z0, z1), alto in (('Fuelle', (-1.20, .52, .497, .634), .0085), ('Solapa', (-1.23, .55, .621, .676), .0125)):
            u, v = np.concatenate([[0, .004], np.linspace(.03, .97, 26), [.996, 1]]), np.concatenate([[0, .01], np.linspace(.06, .94, 10), [.99, 1]])
            fi, z = np.meshgrid(f0 + (f1 - f0) * u, z0 + (z1 - z0) * v)
            P, d = radial(lado, fi, z, pantalon)
            sube = np.full(fi.shape, alto)
            sube[[0, -1]], sube[:, [0, -1]] = -.006, -.006
            P = P + d * sube[..., None]
            V, F, _ = rejilla(P)
            if np.mean((normales(V, F) * d.reshape(-1, 3)).sum(-1)) < 0:
                F = F[:, ::-1]
            uv = np.stack([(np.repeat(u[None], len(v), 0) * .150).ravel(), z.ravel()], -1)
            pieza(nom + c, V, F, uv=uv, tira=np.stack([np.repeat(u[None], len(v), 0).ravel(), np.repeat(v[:, None], len(u), 1).ravel()], -1), escala=1.25)
    return out


def pintar_cargo(piezas, tam):
    P, N, Z = atlas(piezas, tam)
    N = unit(N)
    n = {p['nom']: k for k, p in enumerate(piezas)}
    es = lambda *q: np.isin(Z, [n[k] for k in q])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    t = np.full(Z.shape, .5, np.float32)
    q = es('Pantalon')
    t[q] = mezcla_vistas(P[q], N[q], .75)
    q = es('RuedoL', 'RuedoR')
    t[q] = mezcla_vistas(P[q], N[q], .75) * .6 + .22
    t[q] *= 1 - .8 * suave((-(N[q][:, :2] * (P[q][:, :2] - np.stack([np.sign(x[q]) * .0865, 0 * x[q] + .039], -1))).sum(-1) - .01) / .02 + (N[q][:, 2] < -.8))  # por dentro, a la sombra
    rgb = cel(t)
    nada = lambda m, v: np.where(m, v, -1e6)
    # costuras: tiro, lateral y ruedo
    fx, fy = a_px(x, z)
    f = es('Pantalon') & (N[..., 1] < -.1)
    L = Lienzo(nada(f, fx), fy, (0, 0, 0))
    L.rgb = rgb
    L.linea([(511, 770), (511, 850), (508, 905)], 1.6, TINTA, .8)
    L.linea([(517, 775), (517.5, 835), (512, 868)], 1.0, TINTA, .45)
    for s in (1, -1):
        L.linea(np.array([(510 + s * 118, 775), (510 + s * 126, 815), (510 + s * 131, 850), (510 + s * 133, 882)]), 1.2, TINTA, .55)
    f = es('Pantalon') & (N[..., 1] > .1)
    L = Lienzo(nada(f, 514 - E * x), 1504 - E * z, (0, 0, 0))
    L.rgb = rgb
    L.linea([(513, 760), (513, 850), (510, 905)], 1.6, TINTA, .7)
    f = es('Pantalon') & (np.abs(N[..., 0]) > .35) & (N[..., 0] * np.sign(x) > 0)
    L = Lienzo(nada(f, 518 - EP * y), 1504 - EP * z, (0, 0, 0))
    L.rgb = rgb
    for d, col, a in ((0, TINTA, .75), (3.4, LUZ, .4)):
        L.linea(np.array([(503, 820), (500, 900), (495, 1060), (494, 1180), (488, 1270), (477, 1350), (466, 1400), (480, 1460)]) + [d, 0], 1.2, col, a, 60)
    # bolsillos: ribetes, tabla del medio y sombra bajo la solapa
    for c in 'LR':
        for nom, (w, h) in (('Fuelle', (150., 137.)), ('Solapa', (150., 55.))):
            p = piezas[n[nom + c]]
            G, Q, Zq = np.zeros(Z.shape + (3,), np.float32), np.zeros(Z.shape + (3,), np.float32), np.full(Z.shape, -1, np.int16)
            _pinta_tris(G, Q, Zq, p['uv2'] * tam, np.concatenate([p['tira'][p['i']], np.zeros((len(p['i']), 1))], 1), p['N'][p['i']], p['F2'], 0)
            m = Zq == 0
            u, v = G[m][:, 0] * w, G[m][:, 1] * h  # mm
            if nom == 'Fuelle':
                tt = .56 - .22 * suave((v - 116) / 8) - .20 * suave((np.abs(u - 75) - 26) / 3) * suave((38 - np.abs(np.abs(u - 75) - 26 - 14)) / 24) * suave((v - 30 - .8 * np.abs(u - 75)) / 14)
            else:
                tt = .60 + .30 * suave((v - 47) / 4) - .10 * suave((14 - v) / 10)
            col = cel(tt)
            li = lambda d, g: np.clip((g / 2 - np.abs(d)) / .5 + .5, 0, 1)[:, None]
            borde = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v) if nom == 'Solapa' else v)
            for k, a, co in ((li(borde - 6.5, 1.0), .75, TINTA), (li(borde - 5.0, 1.0), .4, LUZ), (li(borde - 1.6, 1.6), .55, LUZ)):
                col = col * (1 - a * k) + np.array(co) / 255 * a * k
            if nom == 'Fuelle':
                for d in (-26, 26):
                    k, k2 = li(u - 75 - d, 1.4), li(u - 75 - d + np.sign(d) * 2.2, 1.0)
                    col = col * (1 - .8 * k) + np.array(TINTA) / 255 * .8 * k
                    col = col * (1 - .4 * k2) + np.array(LUZ) / 255 * .4 * k2
            rgb[m] = col
    return rellenar(rgb, Z >= 0)


if __name__ == '__main__':
    ps = cargo()
    for p in ps:
        assert abs(sum(p['W'].values()) - 1).max() < 1e-6 and (normales(p['V'], p['F']) * p['N']).sum(-1).mean() > .6, p['nom']
    assert np.isfinite(pintar_cargo(ps, 384)).all()
    print('cargo ok', len(ps), 'piezas', sum(len(p['V']) for p in ps), 'vértices')
