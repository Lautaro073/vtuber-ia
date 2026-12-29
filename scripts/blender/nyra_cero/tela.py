"""Herramientas para modelar la ropa con numpy: campos, superficies, tubos, pose de reposo, atlas y texturas por posición."""
import json
import os
import numpy as np
from cara import spline, suave

unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

# --- Pose. La ropa se modela con los brazos como los deja vrm.js en reposo (así se la ve casi siempre) y después se lleva
# a la T del esqueleto deshaciendo los pesos: en reposo queda igual a como se la modeló.
HOMBRO, CODO, MUNECA, G1, G2 = np.array([.1086, .0255, 1.2742]), .2198, .4345, 1.25, 1.40
DIR = lambda a: np.stack([np.cos(a), 0 * np.asarray(a, float), -np.sin(a)], -1)  # del hombro a la mano (brazo izquierdo)
FUERA = lambda a: np.stack([np.sin(a), 0 * np.asarray(a, float), np.cos(a)], -1)


def _giro(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def huesos_brazo(lado):
    """hueso → (giro, traslado) de la T al reposo; lado 1 = su izquierda, -1 = su derecha."""
    M = np.diag([lado, 1, 1.])
    A, B = M @ _giro(G1) @ M, M @ _giro(G2) @ M
    h = HOMBRO * [lado, 1, 1]
    c = h + [CODO * lado, 0, 0]
    c2 = h + A @ (c - h)
    n = 'left' if lado > 0 else 'right'
    A2, B2 = M @ _giro(G1 / 2) @ M, M @ _giro((G1 + G2) / 2) @ M
    return {n + '_upper_arm': (A, h - A @ h), n + '_lower_arm': (B, c2 - B @ c), n + '_hand': (B, c2 - B @ c), n + '_hand_medio': (B, c2 - B @ c), n + '_upper_arm_medio': (A2, h - A2 @ h), n + '_lower_arm_medio': (B2, c2 - B2 @ c)}


BRAZOS = {**huesos_brazo(1), **huesos_brazo(-1)}


def con_medios(W, saltar=()):
    """En cada articulación mete el hueso que gira la mitad: lo que era mezcla directa entre un hueso y el siguiente se
    aplastaba con el brazo en alto o el codo muy doblado."""
    W = dict(W)
    for n in ('left_', 'right_'):
        for b, antes in (('upper_arm', ['hips', 'spine', 'chest', 'upper_chest', n + 'shoulder']), ('lower_arm', [n + 'upper_arm']), ('hand', [n + 'lower_arm']), ('upper_leg', ['hips']), ('lower_leg', [n + 'upper_leg'])):
            antes = [a for a in antes if a in W]
            if n + b not in W or not antes or b in saltar:
                continue
            wa, wb = sum(W[a] for a in antes), W[n + b]
            if not (wa * wb).any():
                continue
            tot = wa + wb
            t = wb / np.maximum(tot, 1e-9)
            for a in antes:
                W[a] = W[a] * tot * np.maximum(1 - 2 * t, 0) / np.maximum(wa, 1e-9)
            W[n + b], W[n + b + '_medio'] = tot * np.maximum(2 * t - 1, 0), tot * (1 - np.abs(2 * t - 1))
    return W


def a_la_T(V, W, N=None):
    """Posiciones (y normales) en reposo → en T, según los pesos W (dict hueso → array)."""
    A, t = np.zeros((len(V), 3, 3)), np.zeros((len(V), 3))
    for h, w in W.items():
        R, d = BRAZOS.get(h, (np.eye(3), np.zeros(3)))
        A += w[:, None, None] * R
        t += w[:, None] * d
    P = np.linalg.solve(A, (V - t)[..., None])[..., 0]
    return P if N is None else (P, unit(np.einsum('nij,ni->nj', A, N)))


# --- Campos: negativo adentro, aproximadamente en metros ---------------------------------------------------------------
def unir(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def curva(T):
    """Tabla (parámetro, columnas...) → función suave de cada columna."""
    T = np.asarray(T, float)
    f = spline(T[:, 0], T[:, 1:])
    return lambda t: np.moveaxis(f(np.clip(t, T[0, 0], T[-1, 0]).ravel()).reshape(np.shape(t) + (T.shape[1] - 1,)), -1, 0)


def torneado(T, n=2.4, z=lambda P: P[..., 2]):
    """Volumen vertical por secciones: tabla (z, medio ancho, adelante, atrás)."""
    f, z0, z1 = curva(T), T[0][0], T[-1][0]

    def campo(P):
        zz = z(P)
        a, yf, yb = f(zz)
        d, yc = (yb - yf) / 2, (yb + yf) / 2
        r = ((np.abs(P[..., 0]) / a) ** n + (np.abs(P[..., 1] - yc) / d) ** n) ** (1 / n)
        return np.maximum((r - 1) * np.minimum(a, d), np.maximum(z0 - zz, zz - z1))
    return campo


def rollo(pts, cerrado=False, n=70):
    """Tubo de radio variable por puntos (x, y, z, r); espejado en x."""
    p = np.asarray(pts, float)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))])
    q = spline(t, p)(np.linspace(0, t[-1], n))

    def campo(P):
        X = np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1).reshape(-1, 3)
        out = np.empty(len(X))
        for i in np.array_split(np.arange(len(X)), len(X) // 60000 + 1):
            d = np.sqrt(((X[i, None] - q[None, :, :3]) ** 2).sum(-1)) - q[None, :, 3]
            out[i] = d.min(1)
        return out.reshape(P.shape[:-1])
    return campo


def superficie(campo, lo, hi, paso):
    """Malla de caras de 4 donde el campo vale 0 (surface nets), con las normales del campo. `paso` puede ser uno por eje."""
    paso = np.broadcast_to(paso, 3)
    e = [np.arange(a, b + p, p) for a, b, p in zip(lo, hi, paso)]
    G = np.stack(np.meshgrid(*e, indexing='ij'), -1)
    F = campo(G)
    s = F < 0
    esq = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    corte = lambda A, c: A[tuple(slice(o, o - 1 or None) for o in c)]
    suma = sum(corte(s, c).astype(int) for c in esq)
    act = (suma > 0) & (suma < 8)
    V, n = np.zeros((act.sum(), 3)), np.zeros(act.sum())
    for a in esq:
        for ax in range(3):
            if a[ax]:
                continue
            b = tuple(1 if i == ax else a[i] for i in range(3))
            fa, fb = corte(F, a)[act], corte(F, b)[act]
            m = (fa < 0) != (fb < 0)
            t = (fa[m] / (fa[m] - fb[m]))[:, None]
            V[m] += corte(G, a)[act][m] * (1 - t) + corte(G, b)[act][m] * t
            n[m] += 1
    V /= n[:, None]
    idx = np.full(act.shape, -1)
    idx[act] = np.arange(len(V))
    Q = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        a = np.moveaxis(s, (ax, u, v), (0, 1, 2))
        ii = np.moveaxis(idx, (ax, u, v), (0, 1, 2))
        x = (a[:-1] != a[1:])[:, 1:-1, 1:-1]
        i, j, k = np.nonzero(x)
        q = np.stack([ii[i, j, k], ii[i, j + 1, k], ii[i, j + 1, k + 1], ii[i, j, k + 1]], -1)
        fuera = a[:-1][:, 1:-1, 1:-1][i, j, k]  # adentro → afuera a lo largo del eje
        Q.append(np.where(fuera[:, None], q, q[:, ::-1]))
    Q = np.concatenate(Q)
    for _ in range(3):  # acomoda los vértices sobre la superficie exacta
        g = gradiente(campo, V)
        V = V - np.clip(campo(V), -paso.min() / 2, paso.min() / 2)[:, None] * g / np.maximum((g ** 2).sum(-1, keepdims=True), .2)
    return V, Q, unit(gradiente(campo, V))


def gradiente(campo, V, h=.0015):
    return np.stack([campo(V + d) - campo(V - d) for d in np.eye(3) * h], -1) / (2 * h)


def normales(V, F):
    n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
    N = np.zeros_like(V)
    for k in range(4):
        np.add.at(N, F[:, k], n)
    return unit(N)


def rejilla(P, cerrada=False):
    """Puntos (filas, columnas, 3) → V, F, uv en metros. `cerrada`: la última columna se cose con la primera."""
    if cerrada:
        P = np.concatenate([P, P[:, :1]], 1)
    n, m = P.shape[:2]
    du = np.linalg.norm(np.diff(P, axis=1), axis=-1).mean(0)
    dv = np.linalg.norm(np.diff(P, axis=0), axis=-1).mean(1)
    uv = np.stack(np.meshgrid(np.concatenate([[0], np.cumsum(du)]), np.concatenate([[0], np.cumsum(dv)])), -1)
    q = np.arange(n * m).reshape(n, m)
    F = np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 4)
    return P.reshape(-1, 3), F, uv.reshape(-1, 2)


def tapa(V, F, anillo, centro=None):
    """Cierra un borde con un abanico hacia su centro."""
    c = V[anillo].mean(0) if centro is None else centro
    k = len(V)
    return np.vstack([V, c]), np.vstack([F, [[a, b, k, k] for a, b in zip(anillo[:-1], anillo[1:])]])


class Simulada:
    """Prenda simulada como tela (GPT, en Blender) y pulida por pulir_*.py: malla en T, pesos, forma en cada pose y resortes."""
    def __init__(s, archivo):
        D = s.D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), archivo))
        s.V, s.F, s.HUESOS = D['V'].astype(float), D['F'].astype(int), [str(h) for h in D['huesos']]
        s.SK = {k[3:]: D[k].astype(float) for k in D.files if k.startswith('sk_')}
        s.W = np.zeros((len(s.V), len(s.HUESOS)))
        np.put_along_axis(s.W, D['hueso'].astype(int), D['peso'].astype(float), 1)
        s.soldado = np.unique(s.V.round(5), axis=0, return_inverse=True)[1].ravel()

    def normales(s, X):
        """Suaves, con las costuras de la malla cerradas."""
        n = np.cross(X[s.F[:, 1]] - X[s.F[:, 0]], X[s.F[:, 2]] - X[s.F[:, 0]])
        N = np.stack([np.bincount(s.soldado[s.F].ravel(), np.repeat(n[:, k], 3)) for k in range(3)], -1)
        return unit(N)[s.soldado]

    def juntar(s, ps):
        """Después de pintar: malla en T, sus formas por pose y los pesos, con las caras partidas como pide la textura."""
        n, caras, uv, k = 0, [], [], []
        for p in ps:
            caras.append(p['F2'] + n)
            uv.append(p['uv2'])
            k.append(p['k'][p['i']])
            n += len(p['i'])
        k = np.concatenate(k)
        return s.V[k], np.concatenate(caras), np.concatenate(uv), s.normales(s.V)[k], {h: s.W[k, i] for i, h in enumerate(s.HUESOS) if s.W[k, i].max() > 0}, {q: (s.V + d)[k] for q, d in s.SK.items()}

    def cadenas(s):
        """Huesos con resorte."""
        J, out = {str(h): p for h, p in zip(s.D['sec'], s.D['juntas'])}, {}
        for c in json.loads(str(s.D['resortes'])):
            hs, punta = c['huesos'], c['nombre'] + '_end'
            P = [J[h] for h in hs]
            out[c['nombre']] = dict(nombre=hs + [punta], juntas=np.array(P + [J.get(punta, P[-1] + (P[-1] - P[-2]) * .8)]), padre=c['padre'], rigidez=[c['rigidez']], freno=c['freno'], gravedad=c['gravedad'])
        return out


# --- Atlas -------------------------------------------------------------------------------------------------------------
def cartas(V, F, N, centro=(0, .04), ejes=((1, -1), (1, 1), (0, -1), (0, 1))):
    """Reparte las caras según hacia dónde miran (eje, signo) y las despliega por proyección: lista de (caras, uv de V en m).
    Además separa los cuatro cuartos alrededor de `centro`: si no, la cara de adentro de un lado cae sobre la de afuera del otro."""
    n, c = unit(N[F].mean(1)), V[F].mean(1)
    cuarto = 2 * (c[:, 0] > centro[0]) + (c[:, 1] > centro[1])
    cual = np.argmax(np.stack([n[:, a] * s + (.12 if a == 1 else 0) for a, s in ejes], -1), -1)
    out = []
    for k, (a, s) in enumerate(ejes):
        for g in range(4):
            m = (cual == k) & (cuarto == g)
            uv = np.stack([V[:, 0] * s, V[:, 1]], -1) if a == 2 else np.stack([V[:, 1 - a] * (s if a == 0 else -s), V[:, 2]], -1)
            while m.any():  # lo que queda atrás de otra superficie va a una carta propia
                q = uv[F[m]].mean(1)
                i, j = ((q - q.min(0)) / .004).astype(int).T + 1
                D = np.full((i.max() + 2, j.max() + 2), -np.inf)
                np.maximum.at(D, (i, j), c[m][:, a] * s)
                D = np.max([np.roll(D, (x, y), (0, 1)) for x in (-1, 0, 1) for y in (-1, 0, 1)], 0)
                atras = D[i, j] > c[m][:, a] * s + .012
                u = np.nonzero(m)[0]
                out.append((F[u[~atras]], uv))
                m = np.isin(np.arange(len(F)), u[atras])
    return out


def empacar(tams, margen):
    orden = np.argsort([-h for _, h in tams])
    lo, hi, bien = .05, 60., None
    for _ in range(40):
        e, x, y, alto, pos = (lo + hi) / 2, 0., 0., 0., {}
        for i in orden:
            a, b = tams[i][0] * e + margen, tams[i][1] * e + margen
            if x + a > 1:
                x, y, alto = 0., y + alto, 0.
            alto = max(alto, b)
            pos[i] = (x + margen / 2, y + margen / 2)
            x += a
        ok = y + alto <= 1 and max(t[0] for t in tams) * e + margen <= 1
        lo, hi = (e, hi) if ok else (lo, e)
        if ok:
            bien = pos, e
    return bien


def atlas(piezas, tam, margen=.004):
    """piezas: dicts con V (reposo), F, N y opcionalmente uv (m) o cartas. Les deja las mallas partidas por carta y devuelve
    los mapas (alto, ancho) de posición, normal y número de pieza (-1 = vacío)."""
    lista = []
    for k, p in enumerate(piezas):
        for F, uv in ([(p['F'], p['uv'])] if 'uv' in p else p['cartas'] if 'cartas' in p else cartas(p['V'], p['F'], p['N'])):
            u, f = np.unique(F, return_inverse=True)
            q = uv[u] - uv[u].min(0)
            lista.append((k, u, f.reshape(-1, 4), q))
    pos, e = empacar([tuple(np.maximum(q.max(0), .002) * p_esc(piezas[k])) for k, _, _, q in lista], margen)
    P, N, Z = np.zeros((tam, tam, 3), np.float32), np.zeros((tam, tam, 3), np.float32), np.full((tam, tam), -1, np.int16)
    for p in piezas:
        p['v'], p['f'], p['t'], p['_n'] = [], [], [], 0
    for i, (k, u, f, q) in enumerate(lista):
        p = piezas[k]
        t = q * e * p_esc(p) + pos[i]
        p['v'].append(u)
        p['f'].append(f + p['_n'])
        p['t'].append(t)
        p['_n'] += len(u)
        _pinta_tris(P, N, Z, t * tam, p['V'][u], p['N'][u], f, k)
    for p in piezas:
        i = np.concatenate(p.pop('v'))
        p['i'], p['F2'], p['uv2'] = i, np.concatenate(p.pop('f')), np.concatenate(p.pop('t'))
    return P, N, Z


p_esc = lambda p: p.get('escala', 1.)  # más de 1 = más detalle de textura para esa pieza


def _pinta_tris(P, N, Z, t, V, Nv, F, k):
    tam = Z.shape[0]
    T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    a = t[T]  # (n, 3, 2)
    lo, hi = np.floor(a.min(1) - 1.5).astype(int), np.ceil(a.max(1) + 1.5).astype(int)
    lado = (hi - lo).max(1)
    for m in (12, 20, 32, 48, 80, 160, 400, 1200, 4200):
        s = np.nonzero(lado <= m)[0]
        lado[s] = 10 ** 6
        for c in np.array_split(s, len(s) * m * m // 3000000 + 1) if len(s) else []:
            g = np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2)
            X = lo[c][:, None] + g[None]
            q, A, B, C = X + .5, a[c, 0][:, None], a[c, 1][:, None], a[c, 2][:, None]
            det = (B[..., 0] - A[..., 0]) * (C[..., 1] - A[..., 1]) - (C[..., 0] - A[..., 0]) * (B[..., 1] - A[..., 1])
            det = np.where(np.abs(det) < 1e-9, 1e-9, det)
            u = ((q[..., 0] - A[..., 0]) * (C[..., 1] - A[..., 1]) - (C[..., 0] - A[..., 0]) * (q[..., 1] - A[..., 1])) / det
            v = ((B[..., 0] - A[..., 0]) * (q[..., 1] - A[..., 1]) - (q[..., 0] - A[..., 0]) * (B[..., 1] - A[..., 1])) / det
            pl = 1.6 / np.sqrt(np.maximum(np.abs(det), 4))  # se pasa un poco del borde: margen contra costuras
            for borde in (pl, 0 * pl - 1e-6):
                d = (u > -borde) & (v > -borde) & (u + v < 1 + borde) & (X.min(-1) >= 0) & (X.max(-1) < tam)
                i, j = np.nonzero(d)
                x, y, uu, vv, tr = X[i, j, 0], X[i, j, 1], u[i, j, None], v[i, j, None], T[c][i]
                if borde.any() and borde.min() > 0:
                    libre = Z[y, x] < 0
                    x, y, uu, vv, tr = x[libre], y[libre], uu[libre], vv[libre], tr[libre]
                P[y, x] = V[tr[:, 0]] * (1 - uu - vv) + V[tr[:, 1]] * uu + V[tr[:, 2]] * vv
                N[y, x] = Nv[tr[:, 0]] * (1 - uu - vv) + Nv[tr[:, 1]] * uu + Nv[tr[:, 2]] * vv
                Z[y, x] = k


def rellenar(rgb, lleno, veces=6):
    """Corre el color de cada carta unos px hacia afuera: sin eso, al achicarse la textura se ven rayitas en las costuras."""
    lleno = lleno.copy()
    rgb[~lleno] = rgb[lleno].mean(0)
    for _ in range(veces):
        for eje, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            v = np.roll(lleno, d, eje) & ~lleno
            i, j = np.nonzero(v)
            rgb[i, j] = rgb[(i - d) % len(rgb), j] if eje == 0 else rgb[i, (j - d) % rgb.shape[1]]
            lleno[i, j] = True
    return rgb


def muestra(M, x, y):
    """Bilineal sobre un mapa (alto, ancho); x, y en px del mapa."""
    h, w = M.shape
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = y.astype(int), x.astype(int)
    f, g = y - i, x - j
    return (M[i, j] * (1 - g) + M[i, j + 1] * g) * (1 - f) + (M[i + 1, j] * (1 - g) + M[i + 1, j + 1] * g) * f


if __name__ == '__main__':  # autochequeo: una esfera sale con su radio, normales hacia afuera y la T se deshace bien
    V, F, N = superficie(lambda P: np.linalg.norm(P, axis=-1) - .1, (-.13,) * 3, (.13,) * 3, .01)
    assert abs(np.linalg.norm(V, axis=1) - .1).max() < 1e-4 and (N * V).sum(-1).min() > 0 and (normales(V, F) * N).sum(-1).min() > .8
    w = {'upper_chest': np.array([0, .5, 0.]), 'left_upper_arm': np.array([1, .5, 0.]), 'left_lower_arm': np.array([0, 0, 1.])}
    X = np.array([[.15, .03, 1.2], [.14, .02, 1.22], [.2, .02, .95]])
    T = a_la_T(X, w)
    Y = sum(w[h][:, None] * (T @ BRAZOS[h][0].T + BRAZOS[h][1] if h in BRAZOS else T) for h in w)
    assert abs(X - Y).max() < 1e-9 and abs(a_la_T(np.array([HOMBRO + CODO * DIR(G1)]), {'left_upper_arm': np.ones(1)}) - (HOMBRO + [CODO, 0, 0])).max() < 1e-9
    q = con_medios({'left_upper_arm': np.array([1, .7, .2, 0.]), 'left_lower_arm': np.array([0, .3, .8, 1.])})
    assert abs(sum(q.values()) - 1).max() < 1e-9 and abs(q['left_lower_arm_medio'] - [0, .6, .4, 0]).max() < 1e-9
    p = [dict(V=V, F=F, N=N)]
    P, Nn, Z = atlas(p, 256)
    assert (Z >= 0).mean() > .3 and abs(np.linalg.norm(P[Z >= 0], axis=-1) - .1).max() < .003
    print('tela ok', V.shape, f'{(Z >= 0).mean():.0%} del atlas usado')
