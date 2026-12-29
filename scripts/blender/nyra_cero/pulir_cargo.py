"""Deja listo para generar.py el cargo que simuló GPT (Python del sistema: necesita scipy).

python scripts/blender/nyra_cero/pulir_cargo.py Cargo.glb resortes.json piezas_meta.npz   →  cargo_tela.npz

piezas_meta.npz trae ruedos, bolsillos y solapas como se modelaron: de ahí sale dónde va cada costura pintada. Después
va faldon.py, que apoya el buzo sobre este pantalón.
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pulir_buzo import AQUI, Glb, c_, en, entre, s_, suave, unit


def partes(b, meta):
    """Número y nombre de la pieza de cada vértice, y las coordenadas de pintura de cada esquina."""
    F = b['F']
    _, w = np.unique(b['V'].round(5), axis=0, return_inverse=True)
    G = w.ravel()[F]
    n = G.max() + 1
    c = connected_components(coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (n, n)), directed=False)[1][w.ravel()]
    uv, tira, nombres = np.zeros((len(F), 3, 2)), np.zeros((len(F), 3, 2)), ['Pantalon'] * (c.max() + 1)
    for nom in sorted({k.rsplit('_', 1)[0] for k in meta.files}):
        V, Q = meta[nom + '_V'], meta[nom + '_F']
        d = cKDTree(V)
        k = next(k for k in range(c.max() + 1) if d.query(b['V'][c == k])[0].max() < 1e-4)
        nombres[k] = nom
        f = np.nonzero(c[F[:, 0]] == k)[0]
        q = Q[cKDTree(V[Q].mean(1)).query(b['V'][F[f]].mean(1), k=4)[1]].reshape(len(f), -1)  # las cuatro caras de la meta más cercanas
        lejos = np.linalg.norm(b['V'][F[f]][:, :, None] - V[q][:, None], axis=-1).reshape(len(f), 3, 4, 4)
        cara = lejos.min(-1).sum(1).argmin(1)  # la que tiene las tres esquinas
        i = np.arange(len(f))
        esquina = np.take_along_axis(q.reshape(len(f), 4, 4)[i, cara], lejos[i, :, cara].argmin(-1), 1)
        assert np.abs(V[esquina] - b['V'][F[f]]).max() < 1e-4, nom
        uv[f], tira[f] = meta[nom + '_uv'][esquina], meta[nom + '_tira'][esquina]
    return c, nombres, uv, tira


def cintura(V):
    """Lo que tapa el buzo va más angosto: quedaba a 3 mm del canalé y asomaba por afuera al arrodillarse o abrir las piernas."""
    c = np.array([0, .016])
    k = 1 - .16 * suave((V[:, 2:] - .745) / .085)
    return np.column_stack([c + (V[:, :2] - c) * k, V[:, 2]])


def matrices(J, izq, der):
    """Como el visor: cada pierna es (dirección del muslo, dirección de la canilla); los J_Med giran la mitad."""
    M = {h: np.eye(4) for h in J}
    ap = lambda T, p: T[:3, :3] @ p + T[:3, 3]
    for lado, sg, pose in (('L', 1, izq), ('R', -1, der)):
        u, a = (unit(np.array(v, float)) * [sg, 1, 1] for v in pose)
        U, L, P = (J[f'J_Bip_{lado}_{h}'] for h in ('UpperLeg', 'LowerLeg', 'Foot'))
        Tu, Tmu = (en(U, entre(L - U, u, k)) for k in (1, .5))
        ql, qp = ap(Tu, L), ap(Tu, P)
        Tl, Tml = (en(ql, entre(qp - ql, a, k)) @ Tu for k in (1, .5))
        for h in J:
            if h.startswith(f'J_Sec_Pata_{lado}') or h == f'J_Bip_{lado}_LowerLeg':
                M[h] = Tl
            elif h.startswith(f'J_Sec_Bolsillo_{lado}') or h == f'J_Bip_{lado}_UpperLeg':
                M[h] = Tu
        M[f'J_Med_{lado}_UpperLeg'], M[f'J_Med_{lado}_LowerLeg'] = Tmu, Tml
    return M


def pierna(adelante=0, rodilla=0, afuera=0):
    d = lambda g: (s_(afuera), -c_(afuera) * s_(g), -c_(afuera) * c_(g))
    return d(adelante), d(adelante - rodilla)


CLAVES = {'MusloAdelante': pierna(90), 'MusloAtras': pierna(-30), 'MusloAfuera': pierna(0, 0, 35), 'Rodilla': pierna(0, 120)}


def coser(b, J, pieza, nombres, tira):
    """Los bolsillos venían pegados al muslo y con la rodilla doblada quedaban como una tabla suelta, o se hundían. Ahora los
    lleva la tela que tienen debajo (abajo solo en parte: del todo, la punta se estiraba hasta la rodilla) y en cada pose apoyan
    en ella a la misma altura que parada. El resorte hamaca solo lo que está despegado de la pierna."""
    V, F, W, T = b['V'], b['F'], b['W'], b['T']
    tela = np.nonzero(pieza == nombres.index('Pantalon'))[0]
    _, w = np.unique(V.round(5), axis=0, return_inverse=True)
    w = w.ravel()
    n = w.max() + 1
    e = w[np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])]
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    A.data[:] = 1
    g = np.asarray(A.sum(1))

    def normales(X):
        c = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        return unit(np.stack([np.bincount(w[F].ravel(), np.repeat(c[:, k], 3), n) for k in range(3)], -1))[w]

    def matriz(pose):
        M = matrices(J, pose, pose)
        G = np.stack([M.get(h, np.eye(4)) for h in b['hs']])
        return np.einsum('vb,bij->vij', W, G[:, :3, :3]), W @ G[:, :3, 3]

    def altura(X, v, N):
        """Alto de cada punto sobre la tela, y hacia dónde es afuera, promediando la tela de 1 cm alrededor."""
        d, q = cKDTree(X[tela]).query(X[v], k=40)
        p = np.exp(-((d - d[:, :1]) / .010) ** 2 / 2)
        p /= p.sum(1, keepdims=True)
        m = unit(np.einsum('vk,vkc->vc', p, N[tela[q]]))
        return ((X[v] - np.einsum('vk,vkc->vc', p, X[tela[q]])) * m).sum(1), m
    uv = np.zeros((len(V), 2))
    uv[F.ravel()] = tira.reshape(-1, 2)
    N0, tapa, partes_ = normales(V), np.zeros(len(V), bool), []
    for lado in 'LR':
        sec = [b['hs'].index(f'J_Sec_Bolsillo_{lado}_{k}') for k in (1, 2)]
        W[:, b['hs'].index(f'J_Bip_{lado}_UpperLeg')] += W[:, sec].sum(1)
        W[:, sec] = 0
        for nom, cuanto, abajo in (('Fuelle', .45, .40), ('Solapa', .20, .85)):
            v = np.nonzero(pieza == nombres.index(nom + lado))[0]
            u, alto = uv[v].T
            adentro = (np.minimum(u, 1 - u) > .05) & (alto > .08) & (alto < .92)
            tapa[tela[np.unique(np.concatenate(cKDTree(V[tela]).query_ball_point(V[v[adentro]], .012)).astype(int))]] = True
            d, q = cKDTree(V[tela]).query(V[v], k=300)
            p = np.exp(-((d - d[:, :1]) / .026) ** 2 / 2)
            p /= p.sum(1, keepdims=True)
            m = (abajo + (1 - abajo) * suave(alto))[:, None]
            W[v] = (1 - m) * W[v] + m * np.einsum('vk,vkh->vh', p, W[tela[q]])
            for k in T:
                T[k][v] = (1 - m) * T[k][v] + m * np.einsum('vk,vkc->vc', p, T[k][tela[q]])
            s = cuanto * suave(np.minimum(u, 1 - u) / .25) * suave((1 - alto) / .8)
            W[v] *= 1 - s[:, None]
            W[v, sec[0]] += s * alto
            W[v, sec[1]] += s * (1 - alto)
            partes_.append((v, altura(V, v, N0)[0]))
    # la tela de abajo del bolsillo no se ve: va lisa, así ninguna arruga lo atraviesa
    H = np.zeros(n, bool)
    H[w[tapa]] = True
    for k in T:
        D = np.zeros((n, 3))
        D[w] = T[k]
        for _ in range(300):
            D[H] = (A @ D / g)[H]
        T[k] = np.where(H[w][:, None], D[w], T[k])
    for k, pose in CLAVES.items():
        M, t = matriz(pose)
        X = np.einsum('vij,vj->vi', M, V + T[k + '_L'] + T[k + '_R']) + t
        N = normales(X)
        for v, h0 in partes_:
            Y = X[v].copy()
            for _ in range(4):
                h, m = altura(X, v, N)
                X[v] += (h0 - h)[:, None] * m
            mueve = np.linalg.solve(M[v], (X[v] - Y)[..., None])[..., 0]
            T[k + ('_L' if V[v[0], 0] > 0 else '_R')][v] += mueve


def caida(b):
    """La pata flota atrás de la pierna, pero adelante la frena la canilla: con el mismo resorte en toda la vuelta, al dar un
    paso el tobillo quedaba afuera del pantalón."""
    f = (.30 + .45 * suave((b['V'][:, 1:2] + .05) / .15))
    for lado in 'LR':
        sec = [b['hs'].index(f'J_Sec_Pata_{lado}_{k}') for k in (1, 2)]
        b['W'][:, b['hs'].index(f'J_Bip_{lado}_LowerLeg')] += (b['W'][:, sec] * (1 - f)).sum(1)
        b['W'][:, sec] *= f


if __name__ == '__main__':
    gl = Glb(sys.argv[1])
    J, b = gl.juntas(), gl.malla('Cargo')
    pieza, nombres, uv, tira = partes(b, np.load(sys.argv[3]))
    coser(b, J, pieza, nombres, tira)
    caida(b)
    b['V'] = cintura(b['V'])
    cadenas = json.load(open(sys.argv[2], encoding='utf-8'))['cadenas']
    sec = [h for c in cadenas for h in c['huesos']]
    orden = np.argsort(-b['W'], 1)[:, :4]
    peso = np.take_along_axis(b['W'], orden, 1)
    np.savez_compressed(os.path.join(AQUI, 'cargo_tela.npz'), V=b['V'].astype('f4'), F=b['F'].astype('u2'), hueso=orden.astype('u1'), peso=(peso / peso.sum(1, keepdims=True)).astype('f4'), huesos=np.array(b['hs']), pieza=pieza.astype('u1'), nombres=np.array(nombres),
                        uv=uv.astype('f4'), tira=tira.astype('f4'), sec=np.array(sec), juntas=np.array([J[h] for h in sec]), resortes=json.dumps(cadenas), **{'sk_' + k: v.astype('f4') for k, v in b['T'].items()})
    print('cargo_tela.npz', os.path.getsize(os.path.join(AQUI, 'cargo_tela.npz')) // 1024, 'KB', len(b['V']), 'vértices', len(b['F']), 'triángulos', nombres)
