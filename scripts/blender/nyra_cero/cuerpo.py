"""Cuerpo entero de NYRA Cero: la base sobre la que se modela cualquier ropa, lisa como un maniquí.

La anatomía sale de «GEO-body_female_realistic», de Human Base Meshes v1.4.1 (Blender Studio, dominio público CC0), guardada
en cuerpo_base.npz. Acá se la lleva a los huesos y proporciones de NYRA: cada parte se mapea por su articulación y se mezclan.
Va de la base del cuello a los pies y hasta las muñecas, donde se mete en las manos. Metros; mira hacia -y, su izquierda es +x."""
import os
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from cara import suave
from tela import CODO, DIR, G1, G2, HOMBRO, MUNECA, a_la_T, con_medios, normales, unit

I = np.interp
# --- Articulaciones: en la base (medidas en sus secciones) y en NYRA (brazos abajo) -----------------------------------
B_HOMBRO, B_CODO, B_MUNECA = (np.array(p) for p in ((.163, .013, 1.300), (.245, .029, 1.045), (.342, -.030, .856)))
B_CADERA, B_RODILLA, B_TOBILLO = (np.array(p) for p in ((.090, -.002, .865), (.104, .000, .490), (.122, .040, .085)))
N_HOMBRO = HOMBRO
N_CODO = HOMBRO + CODO * DIR(G1)
N_MUNECA = N_CODO + (MUNECA - CODO) * DIR(G2)
N_CADERA, N_RODILLA, N_TOBILLO = (np.array(p) for p in ((.0772, .0001, .8683), (.0772, .0075, .5154), (.0772, .0324, .1007)))

# --- Tronco: altura en la base → altura, centro (y) y escalas en NYRA --------------------------------------------------
CENTRO_B = [(.760, .004), (.800, .008), (.850, .0105), (.880, .0015), (.910, -.009), (.940, -.022), (.970, -.0365), (1.000, -.044), (1.030, -.0465), (1.060, -.0515), (1.090, -.0555), (1.120, -.052), (1.150, -.0455), (1.180, -.0385),
            (1.210, -.0335), (1.240, -.025), (1.270, -.018), (1.300, -.0125), (1.330, -.0060), (1.360, -.0090), (1.390, -.0220), (1.420, -.0310)]
ALTO = [(.700, .714), (.865, .8683), (1.055, 1.0400), (1.185, 1.1620), (1.300, 1.2742), (1.345, 1.3070), (1.371, 1.3240), (1.400, 1.3440), (1.425, 1.3620)]
# altura en NYRA: centro, escala a lo ancho, escala a lo hondo
TRONCO = [(.780, .019, .765, .82), (.820, .019, .765, .82), (.868, .019, .752, .81), (.910, .011, .725, .76), (.950, .004, .700, .71), (1.030, -.0080, .668, .640), (1.100, -.001, .705, .685), (1.165, .005, .708, .695), (1.230, .012, .705, .68),
          (1.274, .017, .702, .68), (1.300, .0255, .695, .73), (1.320, .0325, .680, .80), (1.345, .0370, .680, .87)]
BUSTO, BUSTO_R, BUSTO_MAS = np.array([.0465, 1.1500]), np.array([.0500, .0440]), .0235  # centro (x, z), radios y cuánto suma al de la base, que ya trae la caída natural


def tronco(P):
    z = I(P[:, 2], *np.array(ALTO).T)
    c0 = I(P[:, 2], *np.array(CENTRO_B).T)
    c1, sx, sy = (I(z, np.array(TRONCO)[:, 0], np.array(TRONCO)[:, k]) for k in (1, 2, 3))
    x, cad = P[:, 0], suave((.965 - z) / .09)
    x = x * (sx + .11 * cad * np.clip(1 - (x / .182) ** 2, 0, 1))  # los fémures de NYRA están más separados que los de la base
    Q = np.stack([x, c1 + (P[:, 1] - c0) * sy, z], -1)
    u, v = (np.abs(Q[:, 0]) - BUSTO[0]) / BUSTO_R[0], (Q[:, 2] - BUSTO[1]) / BUSTO_R[1]
    c = u ** 2 + np.where(v > 0, v / 1.65, v) ** 2  # gota: llena abajo, larga y suave hacia la clavícula
    Q[:, 1] -= BUSTO_MAS * np.exp(-c ** 1.45) * suave((.010 - Q[:, 1]) / .05)
    return Q


def miembro(P, A, B, a, b, escala, frente=np.array([0, -1., 0])):
    """Lleva el tramo A→B al a→b. `escala(t)`: a lo hondo y a lo ancho, con t = 0..1 a lo largo."""
    ejes = []
    for p, q in ((A, B), (a, b)):
        d = unit(q - p)
        f = unit(frente - d * (frente @ d))
        ejes.append(np.stack([d, f, np.cross(d, f)]))
    L = np.linalg.norm(B - A)
    r = (P - A) @ ejes[0].T
    t = r[:, 0] / L
    sf, sg = escala(t)
    t = np.where(t < 0, t * .72, t)  # la punta del hombro, más baja: si no, queda un pozo contra el cuello
    return a + np.stack([t * np.linalg.norm(b - a), r[:, 1] * sf, r[:, 2] * sg], -1) @ ejes[1]


def arap(V, tri, fijo, meta, ini, vueltas=60):
    """Mueve la malla V con los puntos fijos en `meta`, cada pedacito lo más rígido posible (Sorkine y Alexa, 2007)."""
    n = len(V)
    I_, J_, C_ = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = V[tri[:, a]] - V[tri[:, c]], V[tri[:, b]] - V[tri[:, c]]
        cot = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), .05, 6) / 2
        I_ += [tri[:, a], tri[:, b]]; J_ += [tri[:, b], tri[:, a]]; C_ += [cot, cot]
    A = sp.csr_matrix((np.concatenate(C_), (np.concatenate(I_), np.concatenate(J_))), (n, n)).tocoo()
    i, j, w = A.row, A.col, A.data
    L = (sp.diags(np.bincount(i, w, n)) - A.tocsr()).tocsr()
    lib = np.nonzero(~fijo)[0]
    R_, K = splu(L[lib][:, lib].tocsc()), L[lib][:, np.nonzero(fijo)[0]]
    P = np.where(fijo[:, None], meta, ini)
    e0 = V[i] - V[j]
    junta = lambda q: np.stack([np.bincount(i, q[:, k], n) for k in range(q.shape[1])], -1)
    for _ in range(vueltas):
        S = junta((w[:, None, None] * e0[:, :, None] * (P[i] - P[j])[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
        S = .7 * S + .3 * (junta(w[:, None] * S[j].reshape(-1, 9)) / junta(w[:, None])).reshape(-1, 3, 3)  # giros parecidos a los del vecino: sin pellizcos
        U, _, Vt = np.linalg.svd(S)
        d = np.linalg.det(np.einsum('nji,nkj->nik', Vt, U))
        Vt[:, 2] *= d[:, None]
        G = np.einsum('nji,nkj->nik', Vt, U)
        b = junta(w[:, None] * .5 * np.einsum('nij,nj->ni', G[i] + G[j], e0))
        P[lib] = R_.solve(b[lib] - K @ P[fijo])
    return P


CLAVICULA = np.array([.0224, .0255, 1.2865])  # donde gira el hueso del hombro


def alza(d):
    """Cuánto sube la clavícula según hacia dónde apunta el brazo: con el brazo colgando nada, en T 12°, bien arriba 30°. Es el
    ritmo del hombro real (un tercio del movimiento no lo hace el brazo). El visor y las poses usan la misma cuenta."""
    e = np.degrees(np.arcsin(np.clip(unit(np.asarray(d, float))[2], -1, 1)))
    return np.radians(34 * suave((e + 60) / 150))


def ajustar_hombro(Q, F, brazo, t1, media):
    """Pesos de clavícula, mitad y brazo, y forma en T. Se sacan de cómo se acomoda la piel en poses de ejemplo, así el hombro y la
    axila quedan bien con el brazo abajo, en T, arriba y adelante. Q: brazos abajo, con los dos lados en x > 0."""
    J, C = np.array(HOMBRO), CLAVICULA
    x, y, z = Q.T
    s = brazo > .5
    largo = t1 * CODO
    d = np.linalg.norm(Q - J, axis=1)
    zona = (d < .26) & (~s | (largo < .150))  # antes de que empiece el codo
    cuello = (z > 1.300) & (x < .062)
    libre = zona & ~cuello & np.where(s, largo < .110, (z > 1.178) & (d < .135) & (x > .040))
    # el torso sigue en parte a la clavícula: mucho junto a la axila y el omóplato, poco el busto, nada el cuello
    sigue = .72 * suave((z - 1.105) / .105) * suave((x - .026) / .060) * (1 - .55 * suave((-.030 - y) / .040) * suave((1.235 - z) / .03)) * ~cuello * ~s
    tri = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    u = np.nonzero(zona)[0]
    nuevo = np.full(len(Q), -1)
    nuevo[u] = np.arange(len(u))
    tz = nuevo[tri[zona[tri].all(1)]]
    suelto = np.ones(len(u), bool)
    suelto[np.unique(tz)] = False
    guia = suave((largo + .012) / .070) * s
    for _ in range(24):
        guia = np.where(libre, media(guia[:, None])[:, 0], s * 1.)
    alisa = (suave((.098 - np.linalg.norm((Q - J - [-.012, .002, .026]) * [1, .85, 1], axis=1)) / .045) * libre)[:, None]
    hueco = (suave((.066 - np.linalg.norm((Q - [.104, .022, 1.208]) * [1, .75, 1], axis=1)) / .040) * libre)[:, None]
    abajo = giro_a(DIR(G1))
    peso = np.array([3.0, 1.8, 1.6, 1.4, 1.4, 1.0])
    R, t, S = [], [], []
    for pose in (DIR(G1), (1, 0, 0), DIR(-np.radians(30)), DIR(-np.radians(60)), (0, -1, 0), (.7, -.7, 0)):
        E, f = giro_a(np.array(pose, float)), alza(pose)
        K = Rotation.from_rotvec([0, -f, 0]).as_matrix()
        Jp = C + K @ (J - C)
        M = K @ Rotation.from_rotvec(Rotation.from_matrix(K.T @ E).as_rotvec() / 2).as_matrix()  # el hueso de la mitad cuelga de la clavícula
        R.append(np.stack([np.eye(3), K, M, E]))
        t.append(np.stack([0 * J, C - K @ C, Jp - M @ J, Jp - E @ J]))
        G = E @ abajo.T
        if np.allclose(G, np.eye(3)):
            S.append(Q)
            continue
        tronco_ = Q + sigue[:, None] * ((Q - C) @ K.T + C - Q)
        meta = np.where(s[:, None], (Q - J) @ G.T + Jp, tronco_)
        ini = Rotation.from_rotvec(guia[:, None] * Rotation.from_matrix(G).as_rotvec()[None]).apply(Q - J) + J + np.maximum(guia, sigue)[:, None] * (Jp - J)
        sal = meta.copy()
        sal[u] = arap(Q[u], tz, ~libre[u] | suelto, meta[u], ini[u])
        for _ in range(30):  # al subir el brazo la carne del hombro se amontona arriba: se reparte
            sal = sal + .5 * np.maximum(alisa, hueco) * (media(sal) - sal)  # y la axila queda redondeada, no en ángulo
        S.append(sal)
    R, t, S = np.array(R), np.array(t), np.stack(S, 1)  # pose × hueso

    def forma(w):
        """w (..., 4) → matriz y traslado de cada pose, y la matriz normal para despejar la forma en T."""
        M, v = np.einsum('...b,pbij->...pij', w, R), np.einsum('...b,pbi->...pi', w, t)
        return M, v, np.einsum('p,...pki,...pkj->...ij', peso, M, M)
    # para cada reparto posible, la mejor forma en T sale directo; se elige el reparto que menos error deja
    n = 12
    reja = np.array([(n - a - b - c, a, b, c) for a in range(n + 1) for b in range(n + 1 - a) for c in range(n + 1 - a - b)]) / n
    Z, mejor, cual = S[u], np.full(len(u), np.inf), np.zeros(len(u), int)
    for k, w in enumerate(reja):
        M, v, A = forma(w)
        r0 = np.einsum('ij,p,pkj,npk->ni', np.linalg.inv(A + 1e-9 * np.eye(3)), peso, M, Z - v)
        err = np.einsum('p,npk->n', peso, (np.einsum('pki,ni->npk', M, r0) + v - Z) ** 2) + 1.5e-6 * w[2]
        m = err < mejor
        mejor[m], cual[m] = err[m], k
    w = np.zeros((len(Q), 4))
    w[u] = reja[cual]
    fijo = ~zona | (s & ~libre)
    w[fijo] = np.stack([~s, 0 * s, 0 * s, s], -1)[fijo]
    for _ in range(12):
        w = np.where(fijo[:, None], w, .4 * w + .6 * media(w))
    M, v, A = forma(w)
    r0 = np.linalg.solve(A, np.einsum('p,npkj,npk->nj', peso, M, S - v)[..., None])[..., 0]
    return r0, w[:, 1], w[:, 2], w[:, 3], zona


def giro_a(d):
    """Giro más corto que lleva el brazo de la T (+x) a la dirección d."""
    d = unit(np.asarray(d, float))
    e = np.cross([1., 0, 0], d)
    n = np.linalg.norm(e)
    return np.eye(3) if n < 1e-9 else Rotation.from_rotvec(e / n * np.arctan2(n, d[0])).as_matrix()


def cuerpo():
    """V, F, N y pesos por hueso, ya en T."""
    D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cuerpo_base.npz'))
    P, F = D['V'].astype(float), D['F']
    lado = np.where(P[:, 0] >= 0, 1., -1.)
    P = P * np.stack([lado, 1 + 0 * lado, 1 + 0 * lado], -1)
    x, z = P[:, 0], P[:, 2]
    # cuánto es brazo y cuánto pierna
    xb = I(z, [.74, .78, .86, .94, 1.02, 1.10, 1.22, 1.40], [.30, .262, .232, .192, .166, .150, .147, .150])
    brazo = suave((x - xb) / I(z, [1.10, 1.24], [.030, .066]) + .5)
    zb = .790 + .32 * x
    pierna = suave((zb - z) / .085 + .5) * (1 - brazo)
    t1, t2 = ((P - A) @ unit(B - A) / np.linalg.norm(B - A) for A, B in ((B_HOMBRO, B_CODO), (B_CODO, B_MUNECA)))
    codo = suave((t1 - 1) / .30 + .5)
    p1, p2 = ((P - A) @ unit(B - A) / np.linalg.norm(B - A) for A, B in ((B_CADERA, B_RODILLA), (B_RODILLA, B_TOBILLO)))
    rodilla, pie = suave((p1 - 1) / .30 + .5), suave((.095 - z) / .05 + .5) * (z < .16)
    # cada parte en su lugar
    sup = miembro(P, B_HOMBRO, B_CODO, N_HOMBRO, N_CODO, lambda t: (I(t, [0, .45, 1], [.90, .97, .93]), I(t, [0, .45, 1], [.90, .95, .88])))
    ant = miembro(P, B_CODO, B_MUNECA, N_CODO, N_MUNECA, lambda t: (I(t, [0, .25, .55, .86], [.90, .89, .84, .74]), I(t, [0, .25, .55, .86], [.82, .79, .80, .70])))
    muslo = miembro(P, B_CADERA, B_RODILLA, N_CADERA, N_RODILLA, lambda t: (I(t, [0, .25, .45, 1], [.88, .90, .89, .80]), I(t, [0, .25, .45, 1], [.84, .87, .89, .80])))
    muslo[:, 0] -= .0060 * suave((muslo[:, 2] - .54) / .22)  # la carne del muslo va un poco más adentro que el hueso
    cana = miembro(P, B_RODILLA, B_TOBILLO, N_RODILLA, N_TOBILLO, lambda t: (I(t, [0, .35, 1], [.80, .87, .80]), I(t, [0, .35, 1], [.80, .85, .80])))
    g = np.radians(-9)
    q = (P - B_TOBILLO) @ np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1.]]).T
    planta = N_TOBILLO + q * [.88, .90, .94]
    w = {'tronco': (1 - brazo) * (1 - pierna), 'sup': brazo * (1 - codo), 'ant': brazo * codo, 'muslo': pierna * (1 - rodilla), 'cana': pierna * rodilla * (1 - pie), 'pie': pierna * rodilla * pie}
    Q = sum(w[k][:, None] * v for k, v in (('tronco', tronco(P)), ('sup', sup), ('ant', ant), ('muslo', muslo), ('cana', cana), ('pie', planta)))
    # sin cabeza ni manos: ahí van las de NYRA
    queda = (Q[:, 2] < 1.347) | (brazo > .5)
    queda &= ~((brazo > .5) & (t2 > .80 + .02))
    F = F[queda[F].all(1)]
    u, f = np.unique(F, return_inverse=True)
    F, Q, lado, brazo, pierna, t1, t2, p1 = f.reshape(-1, 4), Q[u], lado[u], brazo[u], pierna[u], t1[u], t2[u], p1[u]
    Px, Pz = x[u], z[u]
    # pesos. En la axila el torso y el brazo están casi pegados: ahí la transición va por la superficie (del costado hacia arriba
    # y de nuevo hacia abajo por el brazo), no por la distancia, que mezclaba los dos y hacía bultos al levantarlo
    X, Y, Z = Q.T
    ady = [np.concatenate([F[:, k], F[:, (k + 1) % 4]]) for k in range(4)], [np.concatenate([F[:, (k + 1) % 4], F[:, k]]) for k in range(4)]
    i, j = np.concatenate(ady[0]), np.concatenate(ady[1])
    grado = np.bincount(i, minlength=len(Q))
    media = lambda A: np.stack([np.bincount(i, A[j, k], len(Q)) for k in range(A.shape[1])], -1) / grado[:, None]
    T_brazo, wc, wm, wb, zona = ajustar_hombro(Q, F, brazo, t1, media)
    wp = suave((.812 + .40 * Px - Pz) / .13 + .5) * (1 - wb - wm - wc)
    c, m = suave((t1 - 1) / .34 + .5), suave((t2 - .98) / .22 + .5)
    r, e, d = suave((p1 - 1) / .26 + .5), suave((.115 - Z) / .06 + .5) * (Z < .19), suave((-.050 - Y) / .040)
    a1, a2, a3 = suave((Z - .90) / .09), suave((Z - 1.02) / .10), suave((Z - 1.13) / .10)
    t = np.maximum(1 - wb - wm - wc, 0) * (1 - wp)
    W = {'hips': t * (1 - a1), 'spine': t * a1 * (1 - a2), 'chest': t * a1 * a2 * (1 - a3), 'upper_chest': t * a1 * a2 * a3}
    for n, s in (('left_', lado > 0), ('right_', lado < 0)):
        W[n + 'shoulder'], W[n + 'upper_arm'], W[n + 'lower_arm'], W[n + 'hand'] = wc * s, wb * s * (1 - c), wb * s * c * (1 - m), wb * s * c * m
        W[n + 'upper_leg'], W[n + 'lower_leg'] = wp * s * (1 - r), wp * s * r * (1 - e)
        W[n + 'foot'], W[n + 'toes'] = wp * s * r * e * (1 - d), wp * s * r * e * d
    W = con_medios({k: v for k, v in W.items()}, saltar=('upper_arm',))
    for n, s in (('left_', lado > 0), ('right_', lado < 0)):
        W[n + 'upper_arm_medio'] = wm * s
    W = {k: v for k, v in W.items() if v.max() > 1e-4}
    Q[:, 0] *= lado
    medio = np.abs(Q[:, 0]) < 1e-5
    Q[medio, 0] = 0
    T = a_la_T(Q, W)
    T = np.where(zona[:, None], T_brazo * np.stack([lado, 0 * lado + 1, 0 * lado + 1], -1), T)
    # bordes: el del cuello queda parejo y metido en el cuello de NYRA, y los de las muñecas, en sus manos
    lados = np.sort(np.concatenate([F[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    par, veces = np.unique(lados[lados[:, 0] != lados[:, 1]], axis=0, return_counts=True)
    borde = np.zeros(len(T), bool)
    borde[par[veces == 1]] = True
    arriba = borde & (T[:, 2] > 1.31) & (np.abs(T[:, 0]) < .09)
    a = np.arctan2(T[arriba, 0], .0370 - T[arriba, 1])
    T[arriba] = np.stack([.0352 * np.sin(a), .0370 - .0390 * np.cos(a), np.full(arriba.sum(), 1.346)], -1)
    cuello = (T[:, 2] > 1.312) & (np.abs(T[:, 0]) < .075)  # de los trapecios al cuello, en embudo
    q = T[cuello]
    a, rad = np.arctan2(q[:, 0], .0370 - q[:, 1]), np.hypot(q[:, 0], q[:, 1] - .0370)
    justo = 1 / np.sqrt((np.sin(a) / .0352) ** 2 + (np.cos(a) / .0390) ** 2)
    nuevo = justo + (rad - justo) * (1 - suave((q[:, 2] - 1.314) / .026))
    T[cuello, 0], T[cuello, 1] = nuevo * np.sin(a), .0370 - nuevo * np.cos(a)
    ax = np.abs(T[:, 0])
    for s in (1, -1):
        b = (T[:, 0] * s > .36)
        x = ax[b]
        cy, cz, hy, hz = np.zeros((4, 40))
        e = np.linspace(.36, .51, 40)
        for k, xx in enumerate(e):
            q = T[b][np.abs(x - xx) < .010]
            q = q if len(q) > 5 else T[b][np.argsort(np.abs(x - xx))[:16]]
            cy[k], cz[k], hy[k], hz[k] = (q[:, 1].max() + q[:, 1].min()) / 2, (q[:, 2].max() + q[:, 2].min()) / 2, np.ptp(q[:, 1]) / 2, np.ptp(q[:, 2]) / 2
        m = suave((x - .375) / .105)  # medidas de la muñeca de NYRA: 39 × 26 mm
        for eje, c, h, c1, h1 in ((1, cy, hy, .0257, .0203), (2, cz, hz, 1.2744, .0140)):
            v = T[b, eje]
            T[b, eje] = v * (1 - m) + (c1 + (v - I(x, e, c)) * h1 / I(x, e, h)) * m
        T[b & borde] = np.stack([np.full((b & borde).sum(), .503 * s), .0257 + (T[b & borde, 1] - .0257) * .93, 1.2744 + (T[b & borde, 2] - 1.2744) * .90], -1)
    nuca = suave((T[:, 2] - 1.290) / .020) * suave((.105 - np.abs(T[:, 0])) / .04) * ~borde
    for _ in range(90):  # borra la nuez y la papada de la base, que acá caen en medio del cuello
        T = T + .55 * nuca[:, None] * (media(T) - T)
    return T, F, normales(T, F), W, Q


if __name__ == '__main__':
    V, F, N, W, Q = cuerpo()
    assert abs(sum(W.values()) - 1).max() < 1e-6 and np.isfinite(V).all()
    for h in (.72, .80, .87, .95, 1.03, 1.10, 1.16, 1.22, 1.27, 1.33):
        q = Q[(abs(Q[:, 2] - h) < .012) & (abs(Q[:, 0]) < I(h, [1.0, 1.10, 1.2, 1.3], [.17, .13, .105, .11]))]
        print(f'z {h:.2f}: medio ancho {abs(q[:, 0]).max() * 1000:.0f}, de {q[:, 1].min() * 1000:.0f} a {q[:, 1].max() * 1000:.0f} mm')
    print('cuerpo ok', len(V), 'vértices', 2 * len(F), 'triángulos')
    if len(sys.argv) > 1:
        np.savez(sys.argv[1], V=V, F=F, N=N, **{'w_' + k: v for k, v in W.items()})
