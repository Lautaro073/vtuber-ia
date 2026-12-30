"""Pule el buzo que simuló GPT y lo deja listo para generar.py (Python del sistema: necesita scipy).

python scripts/blender/nyra_cero/pulir_buzo.py Buzo.glb resortes.json   →  buzo_tela.npz

Saca el serrucho de las poses, hace que la capucha suba con los hombros, rehace los shape keys para la clavícula del visor y
anota qué tela queda escondida con los brazos abajo.
"""
import json
import math
import os
import struct
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

AQUI = os.path.dirname(os.path.abspath(__file__))
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # de glTF a Blender
TIPO = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class Glb:
    def __init__(s, p):
        b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]
        s.j, s.b = json.loads(b[20:20 + n]), b[20 + n + 8:]
        N = s.j['nodes']; s.padre = {c: k for k, q in enumerate(N) for c in q.get('children', [])}

    def acc(s, k):
        a = s.j['accessors'][k]; t, c = TIPO[a['componentType']], COMP[a['type']]
        if 'bufferView' not in a: out = np.zeros((a['count'], c), t)
        else:
            v = s.j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); paso = v.get('byteStride', c * t().itemsize)
            out = np.ndarray((a['count'], c), t, s.b, o, (paso, t().itemsize)).copy()
        if 'sparse' in a:
            q = a['sparse']; vi, vv = s.j['bufferViews'][q['indices']['bufferView']], s.j['bufferViews'][q['values']['bufferView']]
            ti = TIPO[q['indices']['componentType']]
            i = np.frombuffer(s.b, ti, q['count'], vi.get('byteOffset', 0) + q['indices'].get('byteOffset', 0))
            out[i] = np.frombuffer(s.b, t, q['count'] * c, vv.get('byteOffset', 0) + q['values'].get('byteOffset', 0)).reshape(-1, c)
        if a.get('normalized'): out = out / np.iinfo(t).max
        return out[:, 0] if c == 1 else out

    def mundo(s, k):
        q = s.j['nodes'][k]; M = np.eye(4)
        if 'matrix' in q: M = np.array(q['matrix'], float).reshape(4, 4).T
        else:
            x, y, z, w = q.get('rotation', [0, 0, 0, 1])
            Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            M[:3, :3] = Rm * np.array(q.get('scale', [1, 1, 1])); M[:3, 3] = q.get('translation', [0, 0, 0])
        return s.mundo(s.padre[k]) @ M if k in s.padre else M

    def juntas(s):
        return {s.j['nodes'][k]['name']: B @ s.mundo(k)[:3, 3] for k in s.j['skins'][0]['joints']}

    def malla(s, nom):
        nodo = next((q for q in s.j['nodes'] if q.get('mesh') is not None and s.j['meshes'][q['mesh']]['name'] == nom), None)
        assert nodo, f'falta la malla {nom}'
        m = s.j['meshes'][nodo['mesh']]
        hs = [s.j['nodes'][k]['name'] for k in s.j['skins'][nodo['skin']]['joints']] if 'skin' in nodo else []
        out, n, T = dict(V=[], F=[], W=[]), 0, []
        for p in m['primitives']:
            a = p['attributes']
            V, F = s.acc(a['POSITION']) @ B.T, s.acc(p['indices']).reshape(-1, 3).astype(int)
            W = np.zeros((len(V), len(hs)))
            if hs:
                J, w = s.acc(a['JOINTS_0']), s.acc(a['WEIGHTS_0'])
                for c in range(4):
                    np.add.at(W, (np.arange(len(V)), J[:, c].astype(int)), w[:, c])
            for k, v in (('V', V), ('F', F + n), ('W', W)):
                out[k].append(v)
            n += len(V)
            T.append([s.acc(t['POSITION']) @ B.T for t in p.get('targets', [])])
        for k in ('V', 'F', 'W'):
            out[k] = np.concatenate(out[k])
        out['hs'] = hs
        out['T'] = {q: np.concatenate([t[k] for t in T]) for k, q in enumerate((m.get('extras') or {}).get('targetNames') or [])}
        return out


def rot(eje, a):
    x, y, z = eje; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def entre(a, b, k=1.):
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); e = np.cross(a, b); s = np.linalg.norm(e)
    return np.eye(3) if s < 1e-9 else rot(e / s, k * np.arctan2(s, a @ b))


def en(p, Rm):
    M = np.eye(4); M[:3, :3] = Rm; M[:3, 3] = p - Rm @ p; return M


c_, s_ = lambda g: np.cos(np.radians(g)), lambda g: np.sin(np.radians(g))
POSES = {'T': None, 'BrazoAbajo': ((c_(71.6), 0, -s_(71.6)), (c_(80.2), 0, -s_(80.2))), 'BrazoArriba': ((c_(60), 0, s_(60)),) * 2, 'BrazoAdelante': ((0, -1, 0),) * 2, 'Codo': ((1, 0, 0), (c_(110), -s_(110), 0)),
         'Saludo': ((.98, -.10, -.17), (.10, -.15, .98)), 'Cruzados': ((.28, -.42, -.86), (-.90, -.40, .17)), 'ManosALaCara': ((.35, -.45, -.82), (-.28, -.42, .86))}


def alza(z):
    k = np.clip((np.degrees(np.arcsin(np.clip(z, -1, 1))) + 60) / 150, 0, 1); return np.radians(34 * k * k * (3 - 2 * k))


def matrices(J, izq, der=None):
    """J: juntas en T. izq/der: (dirección del brazo, dirección del antebrazo) o None; der ya en espejo (x positivo = afuera)."""
    M = {h: np.eye(4) for h in J}
    for lado, sg, pose in (('L', 1, izq), ('R', -1, izq if der is None else der)):
        if pose is None: continue
        u, a = unit(np.array(pose[0], float)) * [sg, 1, 1], unit(np.array(pose[1], float)) * [sg, 1, 1]
        ap = lambda M_, p: M_[:3, :3] @ p + M_[:3, 3]
        S, U, L, H = (J[f'J_Bip_{lado}_{h}'] for h in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand'))
        Tc = en(S, rot(np.array([0, 1., 0]), -sg * alza(u[2])))
        pu, pl = ap(Tc, U), ap(Tc, L)
        Tu, Tmu = (en(pu, entre(pl - pu, u, k)) @ Tc for k in (1, .5))
        ql, qh = ap(Tu, L), ap(Tu, H)
        Tl, Tml = (en(ql, entre(qh - ql, a, k)) @ Tu for k in (1, .5))
        for h in J:
            if h == f'J_Bip_{lado}_Shoulder': M[h] = Tc
            elif h == f'J_Bip_{lado}_UpperArm': M[h] = Tu
            elif h == f'J_Med_{lado}_UpperArm': M[h] = Tmu
            elif h == f'J_Med_{lado}_LowerArm': M[h] = Tml
            elif h in (f'J_Bip_{lado}_LowerArm', f'J_Bip_{lado}_Hand', f'J_Med_{lado}_Hand') or h.startswith(f'J_Sec_Manga_{lado}') or any(h.startswith(f'J_Bip_{lado}_{d}') for d in ('Thumb', 'Index', 'Middle', 'Ring', 'Little')): M[h] = Tl
    return M


def posar(m, J, izq, der=None, sk=None):
    M = matrices(J, izq, der); V = m['V'] + sum((k * m['T'][n] for n, k in (sk or {}).items() if k), np.zeros_like(m['V']))
    A = np.stack([M.get(h, np.eye(4)) for h in m['hs']])
    return np.einsum('vb,bij,vj->vi', m['W'], A[:, :3, :3], V) + m['W'] @ A[:, :3, 3]


EJES = {'T': (1, 0, 0), 'BrazoAbajo': (.3157, 0, -.9489), 'BrazoArriba': (.5, 0, .8660), 'BrazoAdelante': (0, -1, 0)}
# por acá pasan casi todos los gestos y no se simularon: mezclando las otras, el hombro quedaba en punta
DEDUCIDAS = {'BrazoDiagonal': (.14, -.75, -.65), 'BrazoCostado': (.72, -.47, -.51)}


def mezcla(brazo, antebrazo, EJES=EJES | DEDUCIDAS):
    """brazo y antebrazo: dirección de cada hueso respecto del pecho; x hacia afuera del cuerpo, y hacia atrás, z hacia arriba."""
    ang = lambda a, b: math.degrees(math.acos(max(-1, min(1, sum(p * q for p, q in zip(a, b)) / math.dist(a, (0, 0, 0)) / math.dist(b, (0, 0, 0))))))
    w = {k: 1 / max(ang(brazo, d), .01) ** 3 for k, d in EJES.items()}
    out = {k: v / sum(w.values()) for k, v in w.items() if k != 'T'}
    out['Codo'] = min(max((ang(brazo, antebrazo) - 8.6) / 101.4, 0), 1.15)
    return out


suave = lambda t: (lambda k: k * k * (3 - 2 * k))(np.clip(t, 0, 1))
CLAVES = {'BrazoAbajo': POSES['BrazoAbajo'], 'BrazoArriba': POSES['BrazoArriba'], 'BrazoAdelante': POSES['BrazoAdelante'], 'Codo': POSES['Codo']}
T12 = ((1, 0, 0), (1, 0, 0))  # en T el visor sube 12° la clavícula; la base se ajusta a eso


def matriz(m, J, pose):
    M = matrices(J, pose); A = np.stack([M.get(h, np.eye(4)) for h in m['hs']]); return np.einsum('vb,bij->vij', m['W'], A[:, :3, :3]), m['W'] @ A[:, :3, 3]


def filosos(V, F, G, corte=60):
    e = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); f = np.tile(np.arange(len(F)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]; k = np.nonzero((e[1:] == e[:-1]).all(1))[0]
    N = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])); m = (N[f[k]] * N[f[k + 1]]).sum(-1) < np.cos(np.radians(corte)); return e[k][m]


def escondido(A, F, celda=.005):
    """Por vértice, si con los brazos abajo no se lo ve de ningún lado (axilas, lo que tapa la manga)."""
    _, w = np.unique(A.round(5), axis=0, return_inverse=True)
    w, T = w.ravel(), A[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N = unit(np.stack([np.bincount(w[F].ravel(), np.repeat(n[:, k], 3)) for k in range(3)], -1))[w]
    puntos = np.concatenate([(T * w).sum(1) for w in np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (.34, .33, .33)])[..., None]])
    ve = np.zeros(len(A), bool)
    for alto in (-.5, 0, .5):
        for a in np.arange(16) * np.pi / 8:
            d = np.array([np.cos(a) * np.cos(alto), np.sin(a) * np.cos(alto), np.sin(alto)])  # hacia la cámara
            u = np.array([-np.sin(a), np.cos(a), 0])
            M = np.stack([u, np.cross(d, u), d], -1)
            p, q = puntos @ M, A @ M
            o = p[:, :2].min(0) - .02
            i, j = ((p[:, :2] - o) / celda).astype(int), ((q[:, :2] - o) / celda).astype(int)
            Z = np.full(i.max(0) + 3, -9.)
            np.maximum.at(Z, (i[:, 0], i[:, 1]), p[:, 2])
            Z = np.max([np.roll(Z, (x, y), (0, 1)) for x in (-1, 0, 1) for y in (-1, 0, 1)], 0)
            ve |= (q[:, 2] > Z[j[:, 0], j[:, 1]] - .006) & (N @ d > .15)
    return (np.bincount(w, ~ve) / np.bincount(w) > .5)[w]


def laplaciano(X, G):
    """Cotangentes de la malla soldada y área de cada vértice."""
    n, I, K, Q, area = len(X), [], [], [], np.zeros(len(X))
    t = np.linalg.norm(np.cross(X[G[:, 1]] - X[G[:, 0]], X[G[:, 2]] - X[G[:, 0]]), axis=1) / 6
    for a in range(3):
        i, j, k = G[:, a], G[:, (a + 1) % 3], G[:, (a + 2) % 3]
        u, v = X[i] - X[k], X[j] - X[k]
        q = np.clip((u * v).sum(-1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-9), .05, 8) / 2
        I, K, Q = I + [i, j], K + [j, i], Q + [q, q]
        area += np.bincount(G[:, a], t, n)
    A = coo_matrix((np.concatenate(Q), (np.concatenate(I), np.concatenate(K))), (n, n)).tocsr()
    return A - diags(np.asarray(A.sum(1)).ravel()), np.maximum(area, 1e-9)


def tensar(X, libre, L, area):
    """La superficie más pareja que llega sin quiebres al borde de la zona libre."""
    Q = (L.T @ diags(1 / area) @ L).tocsr()
    i, f = np.nonzero(libre)[0], np.nonzero(~libre)[0]
    X = X.copy()
    X[i] = spsolve(Q[i][:, i].tocsc(), -Q[i][:, f] @ X[f])
    return X


def pulir(b, J, pares=12, info=True):
    F, V0 = b['F'], b['V']; _, w = np.unique(V0.round(5), axis=0, return_inverse=True); w = w.ravel(); n = w.max() + 1; G = w[F]
    c = connected_components(coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (n, n)), directed=False)[1]; tam = np.bincount(c); cap, tela = np.argsort(-np.bincount(c[w]))[:2]
    e = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); A.data[:] = 1; g = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    cu = np.bincount(w, minlength=n)[:, None]; junta = lambda q: np.stack([np.bincount(w, q[:, k], n) for k in range(3)], 1) / cu
    P = {k: junta(posar(b, J, p, sk={f'{k}_{l}': 1 for l in 'LR'})) for k, p in CLAVES.items()}; P['T'] = junta(posar(b, J, T12)); ab = P['BrazoAbajo']
    # en la axila, con los brazos abajo, la tela se pellizcaba en un pliegue que se cruzaba solo: queda como un hueco liso
    d = np.linalg.norm((ab - np.stack([np.sign(ab[:, 0]) * .142, 0 * ab[:, 0] - .040, 0 * ab[:, 0] + 1.158], -1)) * [1, .55, 1], axis=1)
    pellizco = .6 * suave((.052 - d) / .030) * (c == tela)
    for _ in range(120): ab += pellizco[:, None] * (A @ ab / g - ab)
    es_tela, es_cap = c == tela, c == cap; borde = np.zeros(n, bool); u, k_ = np.unique(np.sort(e, 1), axis=0, return_counts=True); borde[u[k_ == 2].ravel()] = True  # aristas de una sola cara
    filo_reposo = np.zeros(n, bool); filo_reposo[filosos(junta(ab[w])[w], F, G, 50).ravel()] = True
    libre = (es_tela & ~borde & ~filo_reposo).astype(float)
    for _ in range(2): libre = np.minimum(libre, (A @ libre / g[:, 0]) * .5 + .5 * libre)
    libre[~es_tela] = 0
    axila = suave((.125 - np.linalg.norm(np.stack([np.abs(ab[:, 0]) - .145, ab[:, 1], ab[:, 2] - 1.130], -1), axis=1)) / .045)
    # 1. saca las ondas de dos o tres caras (serrucho) y deja los pliegues grandes: Taubin
    for k in P:
        if k == 'BrazoAbajo': continue
        X = P[k].copy()
        for _ in range(pares):
            for l in (.60, -.76): X += (l * libre)[:, None] * (A @ X / g - X)
        for _ in range(40):  # la axila no se ve en reposo: ahí alcanza con que quede lisa, sin achicar la manga
            for l in (.50, -.53): X += (l * (es_tela & ~borde) * axila)[:, None] * (A @ X / g - X)
        if info: print(f'{k}: filosos {len(filosos(P[k][w], F, G))} → {len(filosos(X[w], F, G))}, se movió hasta {np.linalg.norm(X - P[k], axis=1).max() * 1000:.0f} mm')
        P[k] = X
    # 2. la capucha apoya en los hombros: la mueve lo que se mueve la tela de abajo, promediado en unos centímetros
    br = junta(np.repeat(b['W'][:, [i for i, h in enumerate(b['hs']) if any(q in h for q in ('UpperArm', 'LowerArm', 'Hand', 'Manga'))]].sum(1)[:, None], 3, 1))[:, 0]
    i, j = np.nonzero(es_tela & (br < .45) & (ab[:, 2] > 1.10))[0], np.nonzero(es_cap)[0]; arbol = cKDTree(ab[i]); d, q = arbol.query(ab[j], k=160); s = .030; pes = np.exp(-(d / s) ** 2 / 2) * (1 - br[i][q] / .45); fuerza = pes.sum(1) / (pes.sum(1) + .6)
    t_ = np.nonzero(es_tela)[0]; dt, qt = cKDTree(ab[j]).query(ab[t_], k=24); junto = suave((.060 - dt[:, 0]) / .045); pt = np.exp(-((dt - dt[:, :1]) / .015) ** 2 / 2); pt /= pt.sum(1, keepdims=True)
    alto = np.full(c.max() + 1, -9.); np.maximum.at(alto, c, ab[:, 2]); chico = np.nonzero(~es_tela & ~es_cap & (ab[:, 2] > 1.06) & (alto[c] < 1.33))[0]; frente = np.nonzero(br[t_] < .2)[0]; dc, qc = cKDTree(ab[t_[frente]]).query(ab[chico], k=40); qc = frente[qc]; pc = np.exp(-((dc - dc[:, :1]) / .012) ** 2 / 2); pc /= pc.sum(1, keepdims=True)
    for k in P:
        if k == 'BrazoAbajo': continue
        D = np.zeros((n, 3)); D[j] = np.einsum('vk,vkc->vc', pes, (P[k] - ab)[i][q]) / np.maximum(pes.sum(1), 1e-9)[:, None] * fuerza[:, None]
        for _ in range(40): D[j] = (A @ D / g)[j]
        m = np.linalg.norm(D, axis=1, keepdims=True); D *= .045 * np.tanh(m / .045) / np.maximum(m, 1e-9)  # nunca más de 4,5 cm
        P[k][j] = ab[j] + D[j]
        X, U = P[k], ab[t_] + np.einsum('vk,vkc->vc', pt, D[j][qt])  # la tela que está debajo de la capucha acompaña el mismo movimiento
        X[t_] += junto[:, None] * (U - X[t_])
        # cordones y escote van apoyados en esa tela: se corren lo mismo que ella, según el punto más cercano con los brazos abajo
        X[chico] = ab[chico] + np.einsum('vk,vkc->vc', pc, (X - ab)[t_[qc]])
        cose = np.zeros(n); cose[t_] = libre[t_] * np.clip(4 * junto * (1 - junto) + .3 * (junto > 0), 0, 1)
        for _ in range(8):
            for l in (.60, -.76): X += (l * cose)[:, None] * (A @ X / g - X)
        if info: print(f'{k}: la capucha se mueve hasta {np.linalg.norm(D[j], axis=1).max() * 1000:.0f} mm')
    # de vuelta a base y diferencias, cada una en su pose
    def soltar(X, pose): M, t = matriz(b, J, pose); return np.linalg.solve(M, (X[w] - t)[..., None])[..., 0]
    out = dict(b); out['V'] = base = soltar(P['T'], T12); xs = V0[:, 0]; lado = {'L': suave(xs / .06 + .5), 'R': 1 - suave(xs / .06 + .5)}
    dif = {k: soltar(P[k], CLAVES[k]) - base for k in CLAVES}
    # la forma de reposo está muy arrugada donde no se ve, y un poco de ella entra en casi todas las mezclas: ahí se la alisa
    tapado = escondido(P['BrazoAbajo'][w], F)
    H = np.zeros(n, bool)
    H[w[tapado]] = True
    H &= es_tela & (axila > .3)
    d = junta(dif['BrazoAbajo'])
    for _ in range(400): d[H] = (A @ d / g)[H]
    dif['BrazoAbajo'] = np.where(H[w][:, None], d[w], dif['BrazoAbajo'])
    out['escondido'] = tapado
    partir = lambda k, d: {f'{k}_{l}': d * lado[l][:, None] for l in 'LR'}
    out['T'] = {q: v for k in CLAVES for q, v in partir(k, dif[k]).items()}
    L, area = laplaciano(junta(base), G)
    lejos = cKDTree(ab[j]).query(ab)[0] > .012
    for k, d in DEDUCIDAS.items():
        X = junta(posar(out, J, (d, d), sk={f'{q}_{l}': v for q, v in mezcla(d, d, EJES).items() for l in 'LR'}))
        M = matrices(J, (d, d))
        hombro = [M[h][:3, :3] @ J[h] + M[h][:3, 3] for h in ('J_Bip_L_UpperArm', 'J_Bip_R_UpperArm')]
        Y = tensar(X, es_tela & lejos & (np.min([np.linalg.norm(X - h, axis=1) for h in hombro], 0) < .11), L, area)
        if info: print(f'{k}: el hombro se movió hasta {np.linalg.norm(Y - X, axis=1).max() * 1000:.0f} mm')
        out['T'].update(partir(k, soltar(Y, (d, d)) - base))
    out['pieza'] = c[w]; out['tela'], out['cap'] = tela, cap; return out


if __name__ == '__main__':
    gl = Glb(sys.argv[1])
    J, b = gl.juntas(), gl.malla('Buzo')
    p = pulir(b, J)
    # cada pose clave tiene que dar lo mismo sumando los dos lados que haciéndola de una
    for k, pose in CLAVES.items():
        juntos = posar(p, J, pose, sk={f'{k}_{l}': 1 for l in 'LR'})
        M, t = matriz(p, J, pose)
        assert np.abs(np.einsum('vij,vj->vi', M, p['V'] + p['T'][k + '_L'] + p['T'][k + '_R']) + t - juntos).max() < 1e-6
        assert len(filosos(juntos, b['F'], np.unique(b['V'].round(5), axis=0, return_inverse=True)[1].ravel()[b['F']])) < 1100, f'{k}: quedó serrucho'
    orden = np.argsort(-p['W'], 1)[:, :4]
    peso = np.take_along_axis(p['W'], orden, 1)
    sec = [h for h in J if h.startswith('J_Sec_')]
    np.savez_compressed(os.path.join(AQUI, 'buzo_tela.npz'), V=p['V'].astype('f4'), F=p['F'].astype('u2'), hueso=orden.astype('u1'), peso=(peso / peso.sum(1, keepdims=True)).astype('f4'), huesos=np.array(p['hs']), pieza=p['pieza'].astype('u1'), escondido=p['escondido'],
                        sec=np.array(sec), juntas=np.array([J[h] for h in sec]), resortes=json.dumps(json.load(open(sys.argv[2], encoding='utf-8'))['cadenas']), **{'sk_' + k: v.astype('f4') for k, v in p['T'].items()})
    print('buzo_tela.npz', os.path.getsize(os.path.join(AQUI, 'buzo_tela.npz')) // 1024, 'KB', len(p['V']), 'vértices', len(p['F']), 'triángulos')
