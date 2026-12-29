"""El buzo que se mueve como tela. La malla y su forma en cada pose salen de una simulación (GPT, en Blender) pulida por
pulir_buzo.py; acá se parte en las piezas de ropa.py para pintarla con las mismas sombras y se arman sus resortes."""
import json
import os
import re
import numpy as np
from cara import suave
import ropa
from ropa import I, ang, brazo, eje, largo_en_brazo, sisa
from tela import BRAZOS, FUERA, _pinta_tris, unit

D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'buzo_tela.npz'))
V, F, PIEZA, HUESOS = D['V'].astype(float), D['F'].astype(int), D['pieza'], [str(h) for h in D['huesos']]
SK = {k[3:]: D[k].astype(float) for k in D.files if k.startswith('sk_')}
W = np.zeros((len(V), len(HUESOS)))
np.put_along_axis(W, D['hueso'].astype(int), D['peso'].astype(float), 1)
_, _soldado = np.unique(V.round(5), axis=0, return_inverse=True)
_soldado = _soldado.ravel()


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


def normales(X):
    """Suaves, con las costuras de la malla cerradas."""
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N = np.stack([np.bincount(_soldado[F].ravel(), np.repeat(n[:, k], 3)) for k in range(3)], -1)
    return unit(N)[_soldado]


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
    rgb, A = ropa.pintar_buzo(ps, tam), abajo()
    media, n = _vecinos(), _soldado.max() + 1
    P = np.stack([np.bincount(_soldado, A[:, c], n) for c in range(3)], -1) / np.bincount(_soldado)[:, None]
    axila = np.linalg.norm(np.stack([np.abs(P[:, 0]) - .138, P[:, 1], P[:, 2] - 1.150], -1), axis=1) < .11
    tapa = np.bincount(_soldado, D['escondido'], n) / np.bincount(_soldado) > .5
    for vuelta in range(3):  # se come el borde oscuro: una cara en general, tres en la axila
        tapa |= (media(tapa.astype(float)) > 0) & (axila | (vuelta == 0))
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
    valor = np.column_stack([color, tapa])[_soldado]
    for (q, c), (_, m) in zip(_a_textura(ps, valor[:, :3], tam), _a_textura(ps, valor[:, 3:], tam)):
        rgb[q] += (c - rgb[q]) * suave(m)
    return rgb


def juntar(ps):
    """Después de pintar: malla en T, sus formas por pose y los pesos, con las caras partidas como pide la textura."""
    n, caras, uv, k = 0, [], [], []
    for p in ps:
        caras.append(p['F2'] + n)
        uv.append(p['uv2'])
        k.append(p['k'][p['i']])
        n += len(p['i'])
    k = np.concatenate(k)
    return V[k], np.concatenate(caras), np.concatenate(uv), normales(V)[k], {h: W[k, i] for i, h in enumerate(HUESOS) if W[k, i].max() > 0}, {q: (V + d)[k] for q, d in SK.items()}


def cadenas():
    """Huesos con resorte: cordones, capucha, ruedo y caída de las mangas."""
    J, out = {str(h): p for h, p in zip(D['sec'], D['juntas'])}, {}
    for c in json.loads(str(D['resortes'])):
        hs, punta = c['huesos'], c['nombre'] + '_end'
        P = [J[h] for h in hs]
        out[c['nombre']] = dict(nombre=hs + [punta], juntas=np.array(P + [J.get(punta, P[-1] + (P[-1] - P[-2]) * .8)]), padre=c['padre'], rigidez=[c['rigidez']], freno=c['freno'], gravedad=c['gravedad'])
    return out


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
    assert abs(sum(w.values()) - 1).max() < 1e-4 and uv.min() >= 0 and uv.max() <= 1 and len(formas) == 8
    print('buzo de tela ok', len(Vt), 'vértices', len(f), 'triángulos;', len(cadenas()), 'cadenas')
