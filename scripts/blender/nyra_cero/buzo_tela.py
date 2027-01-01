"""El buzo que se mueve como tela. La malla y su forma en cada pose salen de una simulación (GPT, en Blender) pulida por
pulir_buzo.py; acá se parte en las piezas de ropa.py para pintarla con las mismas sombras y se arman sus resortes."""
import re
import numpy as np
from cara import suave
import ropa
from ropa import ang, brazo, eje, largo_en_brazo, sisa
from tela import BRAZOS, FUERA, HOMBRO, Simulada, _pinta_tris, unit

PRENDA = Simulada('buzo_tela.npz')
D, V, F, W, HUESOS, SK, _soldado = PRENDA.D, PRENDA.V, PRENDA.F, PRENDA.W, PRENDA.HUESOS, PRENDA.SK, PRENDA.soldado
PIEZA, normales = D['pieza'], PRENDA.normales


def cadenas():
    """Resortes del buzo más cadenas secundarias de busto de dos tramos con pivote profundo."""
    out = PRENDA.cadenas()
    for l, sg in (('L', 1.0), ('R', -1.0)):
        out[f'J_Sec_Busto_{l}'] = dict(
            nombre=[f'J_Sec_Busto_{l}_1', f'J_Sec_Busto_{l}_2', f'J_Sec_Busto_{l}_end'],
            juntas=np.array([
                [sg * 0.048, 0.010, 1.164],
                [sg * 0.054, -0.054, 1.158],
                [sg * 0.058, -0.114, 1.152],
            ]),
            padre='J_Bip_C_UpperChest',
            rigidez=[0.78, 0.46],
            freno=0.11,
            gravedad=0.0,
            radio=0.014,
        )
    return out


def _en_brazo(h):
    """Nombre del hueso en tela.BRAZOS; '' si bajar los brazos no lo mueve."""
    m = re.fullmatch(r'J_(Bip|Med)_([LR])_(UpperArm|LowerArm|Hand)|J_Sec_Manga_([LR])_\d', h)
    if not m:
        return ''
    return {'L': 'left', 'R': 'right'}[m[2] or m[4]] + {'UpperArm': '_upper_arm', 'Hand': '_hand'}.get(m[3], '_lower_arm') + ('_medio' if m[1] == 'Med' else '')


def abajo():
    """La malla con los brazos abajo, que es como se la pinta."""
    X, out = V + SK['BrazoAbajo_L'] + SK['BrazoAbajo_R'], np.zeros_like(V)
    for k, h in enumerate(HUESOS):
        R, t = BRAZOS.get(_en_brazo(h), (np.eye(3), np.zeros(3)))
        out += W[:, k, None] * (X @ R.T + t)
    return out


def juntar(ps):
    """Cuando el brazo gira sobre su eje la manga lo sigue de a poco hacia el codo; la hombrera no, va cosida al cuerpo."""
    X, f, uv, N, pesos, formas = PRENDA.juntar(ps)
    for l, lado in (('L', 1), ('R', -1)):
        h = f'J_Bip_{l}_UpperArm'
        t = suave((X[:, 0] * lado - HOMBRO[0] - .04) / .15)
        pesos[h.replace('Bip', 'Dir')], pesos[h] = pesos[h] * (1 - t), pesos[h] * t
    es_torso = np.concatenate([np.full(len(p['i']), p['nom'] == 'Torso') for p in ps])
    w_ajeno = sum(w for h, w in pesos.items() if any(k in h for k in ('Arm', 'Hand', 'Shoulder', 'Manga', 'Cordon', 'Capucha', 'Ruedo')))
    libre = np.clip(1.0 - w_ajeno * 2.0, 0.0, 1.0)
    dx_stad = np.maximum(np.abs(X[:, 0]) - 0.048, 0.0) / 0.072
    dz_stad = (X[:, 2] - 1.148) / 0.092
    m_env = suave(1.0 - np.hypot(dx_stad, dz_stad) / 1.25)
    m_frente = suave((-0.035 - X[:, 1]) / 0.055)
    m_bot = suave((X[:, 2] - 1.018) / 0.038)
    m_top = suave((1.246 - X[:, 2]) / 0.026)
    w_tot_all = 0.90 * m_env * m_frente * m_bot * m_top * es_torso * libre
    s_L = suave((X[:, 0] + 0.036) / 0.072)
    s_side = {'L': s_L, 'R': 1.0 - s_L}
    busto_w = {}
    for l, sg in (('L', 1.0), ('R', -1.0)):
        w_s = w_tot_all * s_side[l]
        dx2 = (X[:, 0] - sg * 0.056) / 0.055
        dz2 = (X[:, 2] - 1.158) / 0.054
        m_tip = suave(1.0 - np.hypot(dx2, dz2) / 1.25) * suave((-0.075 - X[:, 1]) / 0.035) * suave((X[:, 0] * sg - 0.018) / 0.024) * suave((X[:, 2] - 1.105) / 0.025)
        frac2 = 0.62 * m_tip
        busto_w[f'J_Sec_Busto_{l}_1'] = w_s * (1.0 - frac2)
        busto_w[f'J_Sec_Busto_{l}_2'] = w_s * frac2
    w_nuevo = sum(busto_w.values())
    for h in list(pesos):
        pesos[h] = pesos[h] * (1.0 - w_nuevo)
    pesos.update(busto_w)
    P = np.stack(list(pesos.values()))
    P[np.argsort(np.argsort(-P, 0), 0) > 3] = 0  # el formato admite cuatro huesos por vértice
    return X, f, uv, N, dict(zip(pesos, P / P.sum(0))), formas


def cortar(f, t, periodo):
    """Abre una pieza cerrada en redondo donde `t` da la vuelta: los triángulos que cruzan usan copias corridas un período."""
    q = t[f]
    cruza = np.ptp(q, 1) > periodo / 2
    bajo = cruza[:, None] & (q < q.max(1, keepdims=True) - periodo / 2)
    par = np.stack([f.ravel(), bajo.ravel()], -1)
    u, g = np.unique(par, axis=0, return_inverse=True)
    return u[:, 0], t[u[:, 0]] + periodo * u[:, 1], g.reshape(-1, 3)


def piezas():
    """Como las de ropa.buzo(), con V y N de los brazos abajo; `k` dice qué vértice de la malla es cada uno."""
    A = abajo()
    N, out = normales(A), []

    def pieza(nom, f, **o):
        u, g = np.unique(f, return_inverse=True)
        g = g.reshape(-1, 3)
        out.append(dict(nom=nom, k=u, V=A[u], N=N[u], F=np.column_stack([g, g[:, 2]]), **o))

    def redonda(nom, f, t, alto, largo, **o):
        """t: vuelta 0..1; alto: la otra coordenada, en metros."""
        u, vuelta, g = cortar(f, t, 1.)
        out.append(dict(nom=nom, k=u, V=A[u], N=N[u], F=np.column_stack([g, g[:, 2]]), uv=np.stack([vuelta * largo, alto[u]], -1), tira=vuelta, **o))

    def vuelta_brazo(f, lado, desde):
        X = A * [lado, 1, 1]
        s = np.zeros(len(A))
        u = np.unique(f)
        s[u] = largo_en_brazo(X[u])
        d = X - eje(s)
        return ((np.arctan2(d[:, 1], (d * FUERA(ang(s))).sum(-1)) - desde) / (2 * np.pi)) % 1, s
    del_brazo = W[:, [k for k, h in enumerate(HUESOS) if _en_brazo(h)]].sum(1)
    tela, capucha = np.argsort(-np.bincount(PIEZA[F[:, 0]]))[:2]
    for p in range(PIEZA.max() + 1):
        f = F[PIEZA[F[:, 0]] == p]
        lo, hi = A[f].min((0, 1)), A[f].max((0, 1))
        medio = (lo + hi) / 2
        L = 'L' if medio[0] > 0 else 'R'
        if p == tela:
            s, l, _ = brazo(A[f].mean(1))
            manga = (s > sisa(l)) & (del_brazo[f].mean(1) > .5)  # solo por el largo también entraba la cintura, que queda más abajo que la costura
            pieza('Torso', f[~manga])
            for lado in (1, -1):
                g = f[manga & (A[f].mean(1)[:, 0] * lado > 0)]
                t, s = vuelta_brazo(g, lado, np.pi)
                redonda('Manga' + ('L' if lado > 0 else 'R'), g, t, s, .42)
        elif p == capucha:
            pieza('Capucha', f)
        elif abs(medio[0]) > .15:
            t, s = vuelta_brazo(f, np.sign(medio[0]), np.pi)
            d = np.linalg.norm(A * [np.sign(medio[0]), 1, 1] - eje(s), axis=1)
            redonda('Puno' + L, f, t, s + .5 * (.040 - d) * (N * unit(A * [np.sign(medio[0]), 1, 1] - eje(s)) * [np.sign(medio[0]), 1, 1]).sum(-1).clip(-1, 0), .25)
        elif hi[2] < .86:
            x, y = np.sign(A[:, 0]) * np.abs(A[:, 0] / .150) ** (1 / .85), np.sign(.013 - A[:, 1]) * np.abs((.013 - A[:, 1]) / .1205) ** (1 / .85)
            adentro = np.hypot(A[:, 0] / .150, (A[:, 1] - .013) / .1205)
            redonda('Elastico', f, (np.arctan2(x, y) / (2 * np.pi)) % 1, A[:, 2] + .104 * A[:, 1] + .10 * np.clip(1 - adentro, 0, 1), .85)
        elif hi[2] < 1.03:
            pieza('Bolsillo', f, uv_=A[:, [0, 2]])
        elif lo[2] > 1.20 and hi[2] > 1.33:
            pieza('Cuello', f)
        elif lo[2] > 1.20:
            pieza('Escote' + L, f, escala=1.6)
        else:
            pieza(('Puntera' if hi[2] < 1.12 else 'Cordon') + L, f, escala=1.6)
    for p in out:
        if 'uv_' in p:
            p['uv'] = p.pop('uv_')[p['k']]
    return out


def _vecinos():
    """Promedio de los vecinos en la malla soldada."""
    e = _soldado[np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])]
    e = np.concatenate([e, e[:, ::-1]])
    n = np.maximum(np.bincount(e[:, 0]), 1)
    return lambda q: np.bincount(e[:, 0], q[e[:, 1]], len(n)) / n


def _a_textura(ps, valor, tam):
    """Lleva un valor (o un color) por vértice a la textura, en las piezas de tela que se mueven: de a una, (dónde, cuánto)."""
    valor = valor.reshape(len(V), -1)
    for p in ps:
        if p['nom'] in ('Torso', 'MangaL', 'MangaR'):
            G, Q, Z = np.zeros((tam, tam, 3), np.float32), np.zeros((tam, tam, 3), np.float32), np.full((tam, tam), -1, np.int16)
            _pinta_tris(G, Q, Z, p['uv2'] * tam, np.broadcast_to(valor[p['k'][p['i']]], (len(p['i']), 3)), p['N'][p['i']], p['F2'], 0)
            yield Z == 0, np.clip(G[Z == 0][:, :valor.shape[1]], 0, 1)


def pintar(ps, tam):
    """Las sombras de ropa.py. Lo que con los brazos abajo queda escondido copiaba la rendija negra del dibujo y al mover el
    brazo aparecía como una mancha: se lo rellena con el color de la tela de alrededor."""
    A = abajo()
    media, n = _vecinos(), _soldado.max() + 1
    P = np.stack([np.bincount(_soldado, A[:, c], n) for c in range(3)], -1) / np.bincount(_soldado)[:, None]
    lejos = ropa.capucha(P) > .040  # lo que tapan la capucha y los auriculares no se destapa: ahí va su sombra
    axila = np.linalg.norm(np.stack([np.abs(P[:, 0]) - .138, P[:, 1], P[:, 2] - 1.150], -1), axis=1) < .075
    tapa = (np.bincount(_soldado, D['escondido'], n) / np.bincount(_soldado) > .5) & lejos & ~((np.abs(P[:, 0]) < .10) & (P[:, 2] > 1.05))
    for _ in range(2):  # en la axila se come el borde oscuro
        tapa |= (media(tapa.astype(float)) > 0) & axila & lejos
    borde = tapa.astype(float)
    for _ in range(5):  # el pase de una zona a la otra va de a poco: de golpe se veían los triángulos
        borde = media(borde)

    def retocar(rgb):
        color, veces = np.zeros((n, 3)), np.zeros(n)
        for p in ps:
            if p['nom'] in ('Torso', 'MangaL', 'MangaR'):
                x, y = np.clip((p['uv2'] * tam).astype(int), 0, tam - 1).T
                w = _soldado[p['k'][p['i']]]
                np.add.at(color, w, rgb[y, x])
                np.add.at(veces, w, 1)
        color = np.maximum(color / np.maximum(veces, 1)[:, None], ropa.cel(np.array(.40)))
        fijo = ~tapa & (veces > 0)
        color[~fijo] = ropa.cel(np.array(.5))
        for _ in range(600):
            color = np.where(fijo[:, None], color, np.stack([media(color[:, c]) for c in range(3)], -1))
        valor = np.column_stack([color, borde])[_soldado]
        for (q, c), (_, m) in zip(_a_textura(ps, valor[:, :3], tam), _a_textura(ps, valor[:, 3:], tam)):
            rgb[q] += (c - rgb[q]) * suave((m - .25) / .5)
    return ropa.pintar_buzo(ps, tam, retocar)


if __name__ == '__main__':
    ps = piezas()
    falta = {'Torso', 'MangaL', 'MangaR', 'PunoL', 'PunoR', 'Elastico', 'Cuello', 'Capucha', 'EscoteL', 'EscoteR', 'Bolsillo', 'CordonL', 'CordonR', 'PunteraL', 'PunteraR'} ^ {p['nom'] for p in ps}
    assert not falta, falta
    assert sum(len(p['F']) for p in ps) == len(F)
    t = ps[0]['V'] if ps[0]['nom'] == 'Torso' else next(p for p in ps if p['nom'] == 'Torso')['V']
    d = np.abs(ropa.torso(t[(t[:, 2] > .87) & (t[:, 2] < 1.22) & (brazo(t)[0] < .05)]))
    assert np.percentile(d, 95) < .012, 'el torso no coincide con la forma que se pinta'
    rgb = pintar(ps, 1024)
    assert np.isfinite(rgb).all()
    from tela import atlas
    P, _, Z = atlas(ps, 1024)
    for k, p in enumerate(ps):  # cada cara tiene que encontrar en la textura su propio lugar del buzo
        x, y = np.clip((p['uv2'][p['F2'][:, :3]].mean(1) * 1024).astype(int), 0, 1023).T
        mal = (Z[y, x] != k) | (np.linalg.norm(P[y, x] - p['V'][p['i']][p['F2'][:, :3]].mean(1), axis=1) > .014)
        assert mal.mean() < .12, f"{p['nom']}: la textura se pisa en el {mal.mean():.0%} de las caras"
    Vt, f, uv, N, w, formas = juntar(ps)
    assert abs(sum(w.values()) - 1).max() < 1e-4 and uv.min() >= 0 and uv.max() <= 1 and len(formas) == 24
    print('buzo de tela ok', len(Vt), 'vértices', len(f), 'triángulos;', len(cadenas()), 'cadenas')
