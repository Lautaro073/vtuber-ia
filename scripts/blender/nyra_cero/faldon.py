"""Cómo cae el buzo sobre los muslos: al dar un paso, con una pierna arriba y sentada (Python del sistema: necesita scipy).

python scripts/blender/nyra_cero/faldon.py Cargo.glb   →  le agrega esas formas a buzo_tela.npz (va después de pulir_cargo.py)

La simulación de GPT solo movía los brazos y el muslo atravesaba el buzo. De la mitad para abajo se lo vuelve a simular como una
tela en grilla que cuelga del pecho y choca contra el cargo en movimiento.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from pulir_buzo import AQUI, Glb, suave, unit
from pulir_cargo import matrices, pierna
from tela import Simulada

EJE, NT, NZ, ARRIBA = np.array([0, .016]), 112, 34, 1.125  # columnas alrededor, filas de abajo hacia arriba y altura de la que cuelga
B, C = Simulada('buzo_tela.npz'), Simulada('cargo_tela.npz')
A = B.V + B.SK['BrazoAbajo_L'] + B.SK['BrazoAbajo_R']
ZONA = np.nonzero((B.W[:, [k for k, h in enumerate(B.HUESOS) if any(q in h for q in ('Arm', 'Hand', 'Manga'))]].sum(1) < .02) & (A[:, 2] < ARRIBA))[0]
TELA = np.unique(C.F[C.D['pieza'][C.F[:, 0]] == list(C.D['nombres']).index('Pantalon')])
NADA = (0, 0, 0)
# cada pierna: grados adelante, de rodilla y hacia afuera
POSES = {'quieta': (NADA, NADA), 'Ruedo30': ((30, 10, 0), NADA), 'Ruedo60': ((60, 40, 0), NADA), 'Ruedo90': ((90, 80, 0), NADA), 'MusloAtras': ((-30, 10, 0), NADA), 'MusloAfuera': ((0, 0, 35), NADA),
         'RuedoDos60': ((60, 40, 2), (60, 40, 2)), 'RuedoDos90': ((90, 85, 4), (90, 85, 4))}


def cargo_en(J, izq, der):
    """Superficie del pantalón en una pose, mezclada como en el visor."""
    M, X = matrices(J, pierna(*izq), pierna(*der)), C.V.copy()
    for lado, (a, r, f) in (('L', izq), ('R', der)):
        for k, w in (('MusloAdelante', a / 90), ('MusloAtras', -a / 30), ('MusloAfuera', f / 35), ('Rodilla', r / 120)):
            X += max(w, 0) * C.SK[f'{k}_{lado}']
    G = np.stack([M.get(h, np.eye(4)) for h in C.HUESOS])
    X = np.einsum('vb,bij,vj->vi', C.W, G[:, :3, :3], X) + C.W @ G[:, :3, 3]
    return X[TELA], C.normales(X)[TELA]


def altura(Q, arbol, Y, N, k, s):
    """Cuánto sobresale cada punto de la tela más cercana, hacia dónde es afuera y a qué distancia está."""
    d, q = arbol.query(Q, k=k)
    w = np.exp(-((d - d[:, :1]) / s) ** 2 / 2)
    w /= w.sum(1, keepdims=True)
    n = unit(np.einsum('vk,vkc->vc', w, N[q]))
    return ((Q - np.einsum('vk,vkc->vc', w, Y[q])) * n).sum(1), n, d[:, 0]


def grilla():
    """La cara de afuera del buzo parada, por vuelta y altura."""
    P = A[ZONA]
    r, a = np.hypot(*(P[:, :2] - EJE).T), np.arctan2(P[:, 1] - EJE[1], P[:, 0])
    t = np.arange(NT) * 2 * np.pi / NT
    lejos = lambda q: np.abs((a - q + np.pi) % (2 * np.pi) - np.pi)
    borde = gaussian_filter(np.array([P[lejos(q) < .10, 2].min() for q in t]), 3, mode='wrap')
    Z = borde + (ARRIBA - borde) * np.linspace(0, 1, NZ)[:, None]
    R = np.zeros((NZ, NT))
    for j, q in enumerate(t):
        d = (lejos(q) * .15) ** 2 + (P[:, 2] - Z[:, j, None]) ** 2
        for i in range(NZ):
            R[i, j] = np.percentile(r[d[i] < max(.012 ** 2, np.partition(d[i], 6)[6])], 92)
    R = gaussian_filter(R, (.7, 1), mode=('nearest', 'wrap'))
    return np.stack([EJE[0] + R * np.cos(t), EJE[1] + R * np.sin(t), Z], -1)


def simular(S0, J, izq, der, pasos=150, vueltas=30, dt=1 / 40):
    """Tela por posiciones (PBD): los largos se respetan, encogida se arruga, y nada entra en el pantalón."""
    base, pares = S0.reshape(-1, 3), []
    for di, dj, k in ((0, 1, 1), (1, 0, 1), (1, 1, .5), (1, -1, .5), (0, 2, .12), (2, 0, .12), (0, 4, .05), (4, 0, .05)):
        i, j = (q.ravel() for q in np.meshgrid(np.arange(NZ - di), np.arange(NT), indexing='ij'))
        a, b = i * NT + j, (i + di) * NT + (j + dj) % NT
        pares.append((a, b, np.linalg.norm(base[a] - base[b], axis=1), np.full(len(a), float(k))))
    a, b, L, K = (np.concatenate(q) for q in zip(*pares))
    n = len(base)
    cuantos = np.bincount(np.r_[a, b], np.r_[K, K], n)[:, None]
    fijo = np.repeat(np.arange(NZ) >= NZ - 3, NT)
    grueso = np.repeat(np.where(np.arange(NZ) < 6, .018, .011), NT)
    # ningún punto se aleja de donde cuelga más que el largo de su tela: sin esto se estiraba como un chicle
    tramo = np.linalg.norm(np.diff(S0, axis=0), axis=-1)[:-2]
    cuelga = 1.02 * np.concatenate([np.cumsum(tramo[::-1], 0)[::-1], np.zeros((3, NT))]).ravel()
    ancla = base[np.tile((NZ - 3) * NT + np.arange(NT), NZ)]
    X, v = base.copy(), np.zeros((n, 3))
    for p in range(pasos):
        t = suave(p / (pasos * .55))
        Y, N = cargo_en(J, *(tuple(q * t for q in pata) for pata in (izq, der)))
        arbol = cKDTree(Y)
        v *= .94
        v[:, 2] -= .8 * dt  # poca gravedad: la forma de reposo ya la trae, y tira apenas a volver a ella para no perder lo inflado
        Q = X + v * dt + .015 * (base - X)
        Q[fijo] = base[fijo]
        for vuelta in range(vueltas):
            d = Q[b] - Q[a]
            largo = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            e = (largo - L) / largo
            d *= (.75 * K * np.where(e < 0, .35 * e, e))[:, None]
            Q += np.stack([np.bincount(a, d[:, c], n) - np.bincount(b, d[:, c], n) for c in range(3)], -1) / cuantos
            d = Q - ancla
            largo = np.linalg.norm(d, axis=1)
            Q -= d * (np.maximum(largo - cuelga, 0) / np.maximum(largo, 1e-9))[:, None]
            if vuelta % 5 == 0:
                h, m, lejos = altura(Q, arbol, Y, N, 8, .008)
                plano = (Q * m).sum(1) - h
            falta = np.maximum(grueso - (Q * m).sum(1) + plano, 0) * (lejos < .10)
            Q += falta[:, None] * m
            Q[fijo] = base[fijo]
        v = (Q - X) / dt
        toca = falta > 0
        v[toca] = .5 * v[toca] + .5 * (v[toca] * m[toca]).sum(1, keepdims=True) * m[toca]  # roce
        X = Q
    return X.reshape(NZ, NT, 3)


def marcos(G):
    """En cada punto de la grilla: a lo largo de la vuelta, hacia arriba y hacia afuera."""
    u = unit(np.roll(G, -1, 1) - np.roll(G, 1, 1))
    n = unit(np.cross(u, np.gradient(G, axis=0)))
    return np.stack([u, unit(np.cross(n, u)), n], -1)


def llevar(P, S0, S1):
    """Cada punto del buzo guarda su lugar respecto de la grilla parada y lo recupera en la otra."""
    j = np.arctan2(P[:, 1] - EJE[1], P[:, 0]) / (2 * np.pi) % 1 * NT
    j0, g = np.floor(j).astype(int) % NT, j - np.floor(j)
    j1 = (j0 + 1) % NT
    borde = S0[0, j0, 2] * (1 - g) + S0[0, j1, 2] * g
    i = np.clip((P[:, 2] - borde) / (ARRIBA - borde) * (NZ - 1), 0, NZ - 1.001)
    i0 = i.astype(int)
    f = i - i0

    def lee(M):
        q = lambda x: x.reshape(-1, *[1] * (M.ndim - 2))
        return (M[i0, j0] * q(1 - f) + M[i0 + 1, j0] * q(f)) * q(1 - g) + (M[i0, j1] * q(1 - f) + M[i0 + 1, j1] * q(f)) * q(g)
    return lee(S1) + np.einsum('nij,nkj,nk->ni', lee(marcos(S1)), lee(marcos(S0)), P - lee(S0))


def corregir(P, X, Y, N):
    """Lo que después de pasar a la malla todavía roza el pantalón, afuera. Se suaviza por cercanía y no por la malla: torso y
    canalé son piezas sueltas y se abría una rendija."""
    d, q = cKDTree(P).query(P, k=48)
    s = np.exp(-(d / .012) ** 2 / 2)
    S = coo_matrix(((s / s.sum(1, keepdims=True)).ravel(), (np.repeat(np.arange(len(P)), 48), q.ravel())), (len(P),) * 2).tocsr()
    eje, bajo = P[:, :2] - EJE, P[:, 2] < .86
    radio, rumbo = np.hypot(*eje.T), unit(eje)
    grueso = np.clip(radio - np.percentile(radio[bajo][cKDTree(rumbo[bajo]).query(rumbo, k=60)[1]], 8, axis=1), 0, .016)
    D, arbol = np.zeros_like(X), cKDTree(Y)
    for vuelta in range(50):
        h, m, lejos = altura(X + D, arbol, Y, N, 12, .010)
        D += (.6 * np.clip(.003 + grueso - h, 0, None) * (lejos < .09) * (P[:, 2] < 1.02))[:, None] * m
        for _ in range(3 if vuelta < 38 else 1):
            D = S @ D
    h = altura(X + D, arbol, Y, N, 12, .010)[0]
    return X + D, (h < -.002).mean(), max(0, -h.min())


def una(a):
    return simular(*a)


if __name__ == '__main__':
    T0 = time.time()
    J, S0 = Glb(sys.argv[1]).juntas(), grilla()
    with Pool(4) as p:
        G = dict(zip(POSES, p.map(una, [(S0, J, *q) for q in POSES.values()], chunksize=1)))
    print('la tela sola, parada, se corre', f"{np.linalg.norm(G['quieta'] - S0, axis=-1).max() * 1000:.0f} mm")
    P, formas = A[ZONA], {}
    espejo = lambda q: q[:, (NT // 2 - np.arange(NT)) % NT] * [-1, 1, 1]
    for k, (izq, der) in POSES.items():
        if k == 'quieta':
            continue
        dif = gaussian_filter(G[k] - G['quieta'], (.6, .8, 0), mode=('nearest', 'wrap', 'nearest'))
        for lado in ('',) if der != NADA else 'LR':
            pose = (der, izq) if lado == 'R' else (izq, der)
            X, metido, hondo = corregir(P, llevar(P, S0, S0 + (espejo(dif) if lado == 'R' else dif)), *cargo_en(J, *pose))
            assert metido < .02 and hondo < .02, f'{k}{lado}: el {metido:.1%} del buzo quedó adentro del pantalón, hasta {hondo * 1000:.0f} mm'
            formas[k + '_' * bool(lado) + lado] = X - P
    for a in ('60', '90'):  # las dos piernas arriba no son la suma de cada una: al medio lo levantarían dos veces
        formas['RuedoDos' + a] -= formas[f'Ruedo{a}_L'] + formas[f'Ruedo{a}_R']
    ruta = os.path.join(AQUI, 'buzo_tela.npz')
    D = {k: v for k, v in np.load(ruta).items() if not k.startswith(('sk_Ruedo', 'sk_Muslo'))}
    for k, v in formas.items():
        D['sk_' + k] = np.zeros((len(A), 3), 'f4')
        D['sk_' + k][ZONA] = v
    np.savez_compressed(ruta, **D)
    print('buzo_tela.npz', os.path.getsize(ruta) // 1024, 'KB;', {k: f'{np.linalg.norm(v, axis=1).max() * 1000:.0f} mm' for k, v in formas.items() if not k.endswith('R')}, f'{time.time() - T0:.0f} s')
