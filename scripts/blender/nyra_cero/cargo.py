"""El cargo que se mueve como tela. La malla y su forma en cada pose salen de una simulación (GPT, en Blender) pulida por
pulir_cargo.py; acá se parte en piezas y se le pintan las sombras y las costuras de las hojas."""
import numpy as np
from cara import suave
from pintar import Lienzo
from ropa import E, EP, LUZ, TINTA, a_px, cel, mezcla_vistas
from tela import Simulada, _pinta_tris, atlas, rellenar, unit

PRENDA = Simulada('cargo_tela.npz')
juntar, cadenas = PRENDA.juntar, PRENDA.cadenas


def piezas():
    """Pantalón, ruedos, bolsillos con fuelle y solapas. `k` dice qué vértice de la malla es cada uno."""
    D, F, N, out = PRENDA.D, PRENDA.F, PRENDA.normales(PRENDA.V), []
    for n, nom in enumerate(D['nombres']):
        m = D['pieza'][F[:, 0]] == n
        q, g = np.unique(np.column_stack([F[m].ravel(), D['uv'][m].reshape(-1, 2), D['tira'][m].reshape(-1, 2)]), axis=0, return_inverse=True)
        k, g = q[:, 0].astype(int), g.reshape(-1, 3)
        p = dict(nom=str(nom), k=k, V=PRENDA.V[k], N=N[k], F=np.column_stack([g, g[:, 2]]))
        if nom != 'Pantalon':
            p['uv'] = q[:, 1:3]
        if nom[:-1] in ('Fuelle', 'Solapa'):
            p.update(tira=q[:, 3:], escala=1.25)
        out.append(p)
    return out


def pintar(piezas, tam):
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
    ps = piezas()
    assert {p['nom'] for p in ps} == {'Pantalon', 'RuedoL', 'RuedoR', 'FuelleL', 'FuelleR', 'SolapaL', 'SolapaR'} and sum(len(p['F']) for p in ps) == len(PRENDA.F)
    assert np.isfinite(pintar(ps, 384)).all()
    V, F, uv, N, W, formas = juntar(ps)
    assert abs(sum(W.values()) - 1).max() < 1e-4 and uv.min() >= 0 and uv.max() <= 1 and len(formas) == 8
    X = V[F[:, :3]]
    assert not ((X[..., 2].max(1) < .62) & (X[..., 0].min(1) < .003) & (X[..., 0].max(1) > -.003)).any(), 'una cara une las dos patas'
    print('cargo ok', len(V), 'vértices', len(F), 'triángulos;', len(cadenas()), 'cadenas')
