"""El cargo que se mueve como tela. La malla y su forma en cada pose salen de una simulación (GPT, en Blender) pulida por
pulir_cargo.py; acá se parte en piezas y se le pintan las sombras y las costuras de las hojas."""
import numpy as np
from cara import suave
from ropa import LUZ, TINTA, TONOS, cel, mezcla_vistas
from tela import Simulada, _pinta_tris, atlas, muestra, rellenar, unit

PRENDA = Simulada('cargo_tela.npz')
def cadenas():
    """Resortes del cargo más cadenas secundarias sutiles de nalgas y muslos."""
    out = PRENDA.cadenas()
    for l, sg in (('L', 1.0), ('R', -1.0)):
        out[f'J_Sec_Nalga_{l}'] = dict(
            nombre=[f'J_Sec_Nalga_{l}_1', f'J_Sec_Nalga_{l}_end'],
            juntas=np.array([[sg * 0.068, 0.020, 0.815], [sg * 0.072, 0.105, 0.790]]),
            padre='J_Bip_C_Hips',
            rigidez=[4.2],
            freno=0.68,
            gravedad=0.015,
            radio=0.014,
        )
        out[f'J_Sec_Muslo_{l}'] = dict(
            nombre=[f'J_Sec_Muslo_{l}_1', f'J_Sec_Muslo_{l}_end'],
            juntas=np.array([[sg * 0.077, 0.004, 0.695], [sg * 0.088, -0.078, 0.675]]),
            padre=f'J_Bip_{l}_UpperLeg',
            rigidez=[4.0],
            freno=0.66,
            gravedad=0.015,
            radio=0.012,
        )
    return out


def juntar(ps):
    """Agrega pesos suaves de nalgas y muslos solo en Pantalon, sin tocar bolsillos ni ruedos."""
    X, f, uv, N, pesos, formas = PRENDA.juntar(ps)
    es_pant = np.concatenate([np.full(len(p['i']), p['nom'] == 'Pantalon') for p in ps])
    w_sec = sum(w for h, w in pesos.items() if any(k in h for k in ('Bolsillo', 'Pata')))
    libre = np.clip(1.0 - w_sec * 2.0, 0.0, 1.0)
    extra = {}
    for l, sg in (('L', 1.0), ('R', -1.0)):
        dx = (X[:, 0] - sg * 0.072) / 0.058
        dz = (X[:, 2] - 0.785) / 0.068
        w_n = 0.38 * suave(1.0 - np.hypot(dx, dz) / 1.40) * suave((X[:, 1] - 0.042) / 0.040) * suave((X[:, 0] * sg - 0.008) / 0.030) * es_pant * libre
        dxm = (X[:, 0] - sg * 0.088) / 0.068
        dzm = (X[:, 2] - 0.700) / 0.082
        m_nopkt = 1.0 - suave((X[:, 0] * sg - 0.115) / 0.035) * suave((0.690 - X[:, 2]) / 0.045)
        m_no_nalga = np.clip(1.0 - w_n / 0.38, 0.0, 1.0)
        w_m = 0.36 * suave(1.0 - np.hypot(dxm, dzm) / 1.40) * suave((X[:, 0] * sg - 0.022) / 0.028) * m_nopkt * m_no_nalga * es_pant * libre
        extra[f'J_Sec_Nalga_{l}_1'] = w_n
        extra[f'J_Sec_Muslo_{l}_1'] = w_m
    w_nuevo = sum(extra.values())
    for h in list(pesos):
        pesos[h] = pesos[h] * (1.0 - w_nuevo)
    pesos.update(extra)
    P = np.stack(list(pesos.values()))
    P[np.argsort(np.argsort(-P, 0), 0) > 3] = 0
    return X, f, uv, N, dict(zip(pesos, P / P.sum(0))), formas
TAM = {'Fuelle': (.150, .137), 'Solapa': (.150, .055)}  # ancho y alto de cada parte del bolsillo


def redondear(radio=.009):
    """Los bolsillos venían con las esquinas en punta: las de abajo se curvan, y apenas las de arriba de la solapa."""
    D = PRENDA.D
    for n, nom in enumerate(D['nombres']):
        if nom[:-1] not in TAM:
            continue
        f = D['pieza'][PRENDA.F[:, 0]] == n
        v, a = np.unique(PRENDA.F[f], return_index=True)
        t = D['tira'][f].reshape(-1, 2)[a] * TAM[nom[:-1]]
        w, h = TAM[nom[:-1]]
        P = PRENDA.V[v]
        # hacia dónde crece cada coordenada, con los vecinos de la cara (los cantos doblan hacia el muslo y no cuentan)
        cara = (t[:, 0] > .002) & (t[:, 0] < w - .002) & (t[:, 1] > .002) & (t[:, 1] < h - .002)
        for x0, dx in ((0, 1), (w, -1)):
            for y0, dy, r in ((0, 1, radio), (h, -1, radio * .5 if nom[:-1] == 'Solapa' else 0)):
                if not r:
                    continue
                q = np.stack([1 - (t[:, 0] - x0) * dx / r, 1 - (t[:, 1] - y0) * dy / r], -1)
                m = (q > 0).all(1)
                cerca = cara & (np.abs(t - [x0 + dx * r, y0 + dy * r]).max(1) < .022)
                A = np.linalg.lstsq(np.column_stack([t[cerca], np.ones(cerca.sum())]), P[cerca], rcond=None)[0][:2]
                k = q[m].max(1, keepdims=True) / np.linalg.norm(q[m], axis=1, keepdims=True)
                PRENDA.V[v[m]] += (q[m] * (1 - k) * r * [dx, dy]) @ A


def subir_ruedo():
    """El ruedo bajaba tanto adelante que se metía en la zapatilla y tapaba el moño: ahora descansa sobre el empeine."""
    D, V = PRENDA.D, PRENDA.V
    y = V[:, 1].copy()
    ruedo = np.array([str(q).startswith('Ruedo') for q in D['nombres']])[D['pieza']]
    borde = .124 - .273 * (y + .05)  # altura del canto de arriba del ruedo
    V[:, 2] += (.028 - .018 * suave((y + .05) / .187)) * np.where(ruedo, 1, suave((borde + .085 - V[:, 2]) / .080))


redondear()
subir_ruedo()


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
    t = np.full(Z.shape, .5, np.float32)
    q = Z == n['Pantalon']
    X, Nq = P[q].copy(), N[q]
    # en el modelo el bolsillo va más al costado que en las hojas: a esa altura el dibujo se estira para que siga siendo tela y no lo que tapaba
    alto = np.clip((X[:, 2] - .36) / .14, 0, 1) * np.clip((.80 - X[:, 2]) / .11, 0, 1)
    X[:, 0] *= 1 - np.where(Nq[:, 1] < 0, .34, .20) * alto * (np.abs(Nq[:, 0]) < .97)
    X[:, 2] += .036 * suave((.27 - X[:, 2]) / .18) * suave((Nq[:, 1] - .3) / .4)  # atrás, en la hoja el ruedo y el talón quedan más arriba
    tt = mezcla_vistas(X, Nq, .75)
    for c, lado in (('L', 1), ('R', -1)):  # sombra que deja el bolsillo en la pierna
        B = np.concatenate([p['V'][((p['tira'] < .002) | (p['tira'] > .998)).any(1)] for p in (piezas[n['Fuelle' + c]], piezas[n['Solapa' + c]])]).astype(np.float32)
        k = np.nonzero((P[q][:, 0] * lado > .06) & (np.abs(P[q][:, 2] - .585) < .13))[0]
        Y = P[q][k].astype(np.float32)
        d = np.concatenate([np.sqrt(((y[:, None] - B[None]) ** 2).sum(-1).min(1)) for y in np.array_split(Y, len(Y) // 20000 + 1)])
        abajo = suave((B[:, 2].min() + .012 - Y[:, 2]) / .012)
        tt[k] *= 1 - (.30 + .32 * abajo) * suave((.008 + .010 * abajo - d) / .010)
    t[q] = tt
    rgb = cel(t)
    for p in piezas:
        nom, c = p['nom'][:-1], p['nom'][-1]
        if p['nom'] == 'Pantalon':
            continue
        G, Q, Zq = np.zeros(Z.shape + (3,), np.float32), np.zeros(Z.shape + (3,), np.float32), np.full(Z.shape, -1, np.int16)
        _pinta_tris(G, Q, Zq, p['uv2'] * tam, np.column_stack([p['tira'] * TAM[nom] if nom in TAM else p['uv'], 0 * p['uv'][:, 0]])[p['i']] * 1000, p['N'][p['i']], p['F2'], 0)
        m = Zq == 0
        u, v = G[m][:, 0], G[m][:, 1]  # mm
        if nom in TAM:  # calcado de la hoja de perfil de ese lado
            M = TONOS[nom.lower() + ('_izq' if c == 'L' else '_der')]
            rgb[m] = cel(muestra(M, (u if c == 'L' else 150 - u) * 2 - .5, np.maximum(M.shape[0] / 2 - v, 0) * 2 - .5) / 255)
            continue
        # ruedo doblado: banda lisa con el canto de arriba y el de abajo iluminados, y oscuro por dentro
        frente = suave((-Q[m][:, 1] - .42) / .06) + .6 * suave((Q[m][:, 1] - .55) / .06)
        tt = .47 + .11 * frente + .17 * suave((3 - np.abs(v - 11)) / 2) + .13 * suave((3 - np.abs(v - 50)) / 2.5) - .30 * suave((7 - v) / 5)
        tt = np.where(v > 56, .24 - .20 * suave((v - 58) / 20), tt)
        col = cel(tt)
        for u0 in (0, 256, 512):
            for d, g, co, a in ((-2.6, 1.1, TINTA, .75), (2.6, 1.1, TINTA, .75), (0, 2.6, LUZ, .30)):
                k = np.clip((g / 2 - np.abs(u - u0 - d)) / .5 + .5, 0, 1)[:, None] * a * (v < 56)[:, None]
                col += (np.array(co, np.float32) / 255 - col) * k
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
