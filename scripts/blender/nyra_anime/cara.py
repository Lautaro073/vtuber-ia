"""Cara anime de NYRA: ojos más grandes con párpado bajo, delineado y boca dibujados con malla, cejas y expresiones."""
import collections
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

M = {'boca': 'FaceMouth', 'iris': 'EyeIris', 'brillo': 'EyeHighlight', 'piel': 'Face_00_SKIN', 'blanco': 'EyeWhite',
     'ceja': 'FaceBrow', 'pestana': 'FaceEyelash', 'linea': 'FaceEyeline'}

# Tinta: columna de la paleta (face_ink.png, 8 celdas) que usa cada trazo
LINER, PLIEGUE, PESTANITA, CEJA = 0, 1, 2, 3


def smooth(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def catmull(P, q):
    """Curva suave por los puntos P (n,k), evaluada en q (índices reales de 0 a n-1)."""
    P = np.asarray(P, float)
    E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    q = np.clip(np.asarray(q, float), 0, len(P) - 1 - 1e-9)
    i = q.astype(int); t = (q - i)[:, None]
    p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
    return .5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)


def perfil(s, pts):
    """Grosor a lo largo del trazo: pts = [(s, valor), ...], interpolación suave."""
    x, y = zip(*pts)
    return np.interp(s, x, y)


# ---------------------------------------------------------------- formas de los ojos
# Por expresión: cuánto baja el párpado de arriba (t) y cuánto sube el de abajo, en la comisura interna, al medio y en
# la externa. 1 = cerrado; negativo abre más que el original. Neutra = NEUTRO
NEUTRO = ((.09, .22, .07), (0, 0, 0))
OJOS = {
    'Fcl_EYE_Natural': ((0, 0, 0), (0, 0, 0)),              # bien abiertos (en VRoid venía vacía)
    'Fcl_EYE_Angry': ((.40, .24, .02), (.5, .7, .5)),       # ceño: el párpado cae hacia la nariz
    'Fcl_EYE_Sorrow': ((.02, .20, .30), (0, .4, .6)),       # se caen las comisuras de afuera
    'Fcl_EYE_Fun': ((.10, .24, .14), (.4, 1.5, 1.1)),       # sonrisa con los ojos: sube el párpado de abajo
    'Fcl_EYE_Surprised': ((-.10, -.10, -.08), (-.4, -.6, -.4)),
    'Fcl_EYE_Spread': ((-.06, -.06, -.05), (-.2, -.3, -.2)),
}
# Cejas: (dx, dz) en mm de la punta interna, el medio y la punta externa respecto de la neutra
CEJAS = {
    'Fcl_BRW_Angry': ((-1.6, -4.6), (0, -2.4), (.4, 2.2)),
    'Fcl_BRW_Fun': ((0, 1.6), (0, 2.6), (0, 1.0)),
    'Fcl_BRW_Joy': ((.4, 2.6), (0, 4.4), (0, 1.4)),
    'Fcl_BRW_Sorrow': ((-1.2, 3.6), (0, .6), (0, -3.4)),
    'Fcl_BRW_Surprised': ((.4, 5.2), (0, 7.4), (0, 4.6)),
}
PARTES = ('Angry', 'Fun', 'Joy', 'Sorrow', 'Surprised')
# Boca, en mm: (medio ancho, comisuras, medio del labio de arriba, medio del de abajo, redondez arriba, redondez abajo,
# baja del mentón, parte de la abertura que tapan los dientes). Alturas respecto de la línea de la boca cerrada;
# redondez 1 = óvalo, menos = más cuadrada
BOCA0 = (11.4, -.9, .1, .1, 1, 1, 0, 0)
BOCAS = {
    'Fcl_MTH_Fun': (12.8, 2.3, -.7, -.7, 1.1, 1.1, 0, 0),          # sonrisa cerrada
    'Fcl_MTH_Joy': (12.6, 1.9, .5, -7.6, .9, .75, 1.6, .24),         # sonrisa abierta en D
    'Fcl_MTH_Sorrow': (9.6, -2.3, .7, .7, .8, .8, 0, 0),           # puchero
    'Fcl_MTH_Angry': (9.4, -2.7, 1.1, -.9, .7, .75, 0, 1),           # へ apenas abierta
    'Fcl_MTH_Surprised': (4.4, -1.6, 1.6, -5.2, .9, .9, 1.6, 0), # o chica
    'Fcl_MTH_A': (9.6, .2, 1.9, -9.0, .75, .70, 2.6, .22),
    'Fcl_MTH_I': (11.6, .4, .9, -2.4, .7, .7, .3, .8),
    'Fcl_MTH_U': (3.8, -.7, 1.2, -2.9, .9, .9, .5, 0),
    'Fcl_MTH_E': (10.6, .2, 1.3, -4.8, .7, .65, 1.2, .42),
    'Fcl_MTH_O': (6.0, -1.0, 2.2, -6.6, .9, .9, 2.0, .16),
    'Fcl_MTH_Small': (7.6, -.8, .1, .1, 1, 1, 0, 0),
    'Fcl_MTH_Large': (14.2, -1.0, .1, .1, 1, 1, 0, 0),
    'Fcl_MTH_Up': (11.4, .5, 1.5, 1.5, 1, 1, 0, 0),
    'Fcl_MTH_Down': (11.4, -2.4, -.2, -.2, .9, .9, 0, 0),
}
# Estas tres en VRoid eran colmillos que rompían la comisura: ahora son la sonrisa de costado (una sola comisura sube)
COSTADO = {'Fcl_MTH_SkinFung_R': -1, 'Fcl_MTH_SkinFung_L': 1, 'Fcl_MTH_SkinFung': 0}


def deformar(C):
    """Rasgos: ojo 10 % más grande y con la comisura externa apenas más alta, mandíbula más fina. Es una función del
    espacio, así que aplicada a todas las formas (parpadeo, visemas...) sigue cerrando donde cerraba."""
    P = C.copy()
    s = np.sign(P[:, 0]); x = np.abs(P[:, 0]); z = P[:, 2]
    cx, cz = .0455, 1.4470
    r = np.hypot((x - cx) / .050, (z - cz) / .036)
    w = 1 - smooth(r, .52, 1.0)
    delante = 1 - smooth(P[:, 1], -.030, -.010)
    w = w * delante
    dx, dz = x - cx, z - cz
    x2 = x + w * (.19 * dx)
    z2 = z + w * (.17 * dz + .085 * dx)
    # mandíbula: se afina de los pómulos al mentón
    j = smooth(1.452 - z2, 0, .055) * (1 - smooth(P[:, 1], -.005, .03))
    x2 = x2 * (1 - .055 * j)
    P[:, 0] = s * x2; P[:, 2] = z2
    return P


def bordes(tri, P):
    """Bordes abiertos de una malla (soldada por posición), cada uno como lista ordenada de vértices."""
    rep, key = np.zeros(len(P), int), {}
    for i, c in enumerate(np.round(P, 6)):
        rep[i] = key.setdefault(tuple(c), i)
    T = rep[tri]
    cnt = collections.Counter(tuple(sorted(e)) for t in T for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    adj = collections.defaultdict(list)
    for (a, b), n in cnt.items():
        if n == 1:
            adj[a].append(b); adj[b].append(a)
    out, seen = [], set()
    for s0 in list(adj):
        if s0 in seen:
            continue
        L, cur = [s0], s0
        seen.add(s0)
        while True:
            nx = [n for n in adj[cur] if n not in seen]
            if not nx:
                break
            cur = nx[0]; seen.add(cur); L.append(cur)
        out.append(L)
    return out


class Tinta:
    """Acumula tiras (trazos) cuya forma se recalcula en cada shape key con la misma topología."""

    def __init__(self):
        self.P, self.F, self.U = [], [], []

    def tira(self, A, B, col):
        """A y B: bordes del trazo (n,3)."""
        n0 = sum(len(p) for p in self.P)
        n = len(A)
        self.P += [A, B]
        for i in range(n - 1):
            self.F.append((n0 + i, n0 + i + 1, n0 + n + i + 1, n0 + n + i))
            self.U.append(col)

    def puntos(self):
        return np.vstack(self.P)


def sobre_piel(bvh, x, z, yref, off, lejos=.02):
    """Altura (y) de la piel vista de frente en (x, z), adelantada `off`; sin piel (hueco del ojo) usa yref."""
    y = np.empty(len(x))
    for i in range(len(x)):
        h = bvh.ray_cast(Vector((x[i], -.3, z[i])), Vector((0, 1, 0)), .6)[0]
        y[i] = h.y if h is not None and abs(h.y - yref[i]) < lejos else yref[i]
    return y - off


def dibujar_ojo(T, P, bvh, up, lo, lado):
    """Delineado, rabillo, pliegue y pestañas de un ojo, pegados al borde del párpado de la forma P."""
    U, L = P[up], P[lo]
    n = 34
    q = np.linspace(0, 1, n)
    R = catmull(U, q * (len(U) - 1))
    W = catmull(L, q * (len(L) - 1))

    def normal(C, sent):
        t = np.gradient(C[:, [0, 2]], axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        nn = np.c_[-t[:, 1], t[:, 0]] * lado * sent
        for _ in range(2):  # las comisuras giran de golpe: se suaviza para que el trazo no se pliegue
            nn[1:-1] = (nn[:-2] + 2 * nn[1:-1] + nn[2:]) / 4
        return nn / (np.linalg.norm(nn, axis=1)[:, None] + 1e-12)

    nU, nL = normal(R, 1), normal(W, -1)

    def pegar(xz, yref, off, col, otro):
        A = np.c_[xz[:, 0], sobre_piel(bvh, xz[:, 0], xz[:, 1], yref, off), xz[:, 1]]
        B = np.c_[otro[:, 0], sobre_piel(bvh, otro[:, 0], otro[:, 1], yref, off), otro[:, 1]]
        T.tira(A, B, col)

    # delineado de arriba: fino en el lagrimal, grueso hacia afuera, y sigue en el rabillo
    th = perfil(q, [(0, .8), (.12, 1.9), (.35, 3.6), (.65, 4.5), (.88, 4.8), (1, 4.2)]) * 1e-3
    c2 = R[:, [0, 2]]
    top = c2 + nU * th[:, None]
    bot = c2 - nU * .0007
    corner = c2[-1]
    tip = corner + np.array([lado * .0132, .0058])
    m = 9
    k = np.linspace(0, 1, m + 1)[1:, None]
    a0, a1 = top[-3], top[-3] + (top[-3] - top[-7]) * .55
    up_w = (1 - k) ** 2 * a0 + 2 * k * (1 - k) * a1 + k ** 2 * tip
    b0 = bot[-1]
    dn_w = (1 - k) ** 2 * b0 + 2 * k * (1 - k) * (b0 + np.array([lado * .0042, -.0002])) + k ** 2 * tip
    top2 = np.vstack([top[:-2], up_w])
    kk = np.linspace(0, 1, m + 1)[:, None]
    dn_all = np.vstack([(1 - kk) ** 2 * b0 + 2 * kk * (1 - kk) * (b0 + np.array([lado * .0042, -.0002])) + kk ** 2 * tip])
    bot2 = np.vstack([bot[:-3], dn_all]) if len(top2) == len(bot) - 3 + m + 1 else np.vstack([bot[:len(top2) - m - 1], dn_all])
    yref = np.r_[R[:len(top2) - m, 1], np.full(m, R[-1, 1])]
    pegar(top2, yref, .0006, LINER, bot2)

    # el delineado da la vuelta a la comisura y se afina por el párpado de abajo
    s = np.linspace(1, .60, 14)
    i = s * (n - 1)
    w2 = catmull(W, i)[:, [0, 2]]
    nl = np.c_[np.interp(i, np.arange(n), nL[:, 0]), np.interp(i, np.arange(n), nL[:, 1])]
    tl = perfil(1 - s, [(0, 3.0), (.10, 2.3), (.24, 1.1), (.40, .15)])[:, None] * 1e-3
    yl = np.interp(i, np.arange(n), W[:, 1])
    pegar(w2 + nl * tl, yl, .0005, LINER, w2 - nl * .0004)

    # línea fina del párpado de abajo
    s = np.linspace(.64, .16, 16)
    i = s * (n - 1)
    w3 = catmull(W, i)[:, [0, 2]]
    nl3 = np.c_[np.interp(i, np.arange(n), nL[:, 0]), np.interp(i, np.arange(n), nL[:, 1])]
    tl3 = perfil(s, [(.16, .05), (.3, .32), (.5, .42), (.64, .30)])[:, None] * 1e-3
    pegar(w3 + nl3 * tl3, np.interp(i, np.arange(n), W[:, 1]), .0004, PESTANITA, w3 - nl3 * .0002)

    def pelo(base, d, largo, ancho, yb, col, curva=0.0):
        """Pestaña: triangulito que nace en base y apunta en d."""
        d = np.asarray(d, float); d = d / np.linalg.norm(d)
        nn = np.array([-d[1], d[0]])
        t = np.linspace(0, 1, 5)[:, None]
        eje = base + d * largo * t + nn * curva * largo * t ** 2
        g = ancho * (1 - t) ** .8 * .5
        pegar(eje + nn * g, np.full(5, yb), .0006, col, eje - nn * g)

    # pestañas: dos arriba junto al rabillo, tres en el lagrimal y cuatro cortas abajo
    for sq, d, la, an in ((.80, (lado * .75, .72), .0044, .0013), (.91, (lado * .92, .46), .0052, .0014)):
        j = int(sq * (n - 1))
        pelo(top[j] - nU[j] * .0008, d, la, an, R[j, 1], LINER, -.25 * lado)
    for sq, d, la, an in ((.0, (-lado * .80, -.62), .0046, .0011), (.05, (-lado * .95, -.22), .0036, .0009), (.12, (-lado * .85, .30), .0030, .0008)):
        j = int(sq * (n - 1))
        pelo(c2[j] + nU[j] * th[j] * .5, d, la, an, R[j, 1], LINER, .15 * lado)
    for sq, d, la in ((.60, (lado * .25, -1), .0021), (.69, (lado * .40, -1), .0026), (.78, (lado * .58, -.9), .0028), (.87, (lado * .80, -.75), .0026)):
        j = int(sq * (n - 1))
        pelo(W[j, [0, 2]] + nL[j] * .0002, d, la, .0007, W[j, 1], PESTANITA)

    # pliegue del párpado, separado del delineado y afinado en las puntas
    i0, i1 = 3, n - 3
    off = perfil(q, [(0, 1.6), (.3, 2.7), (.7, 2.7), (1, 1.6)]) * 1e-3
    base = top + nU * off[:, None]
    g = perfil(q, [(.08, .04), (.3, .42), (.7, .50), (.95, .05)])[:, None] * 1e-3
    pegar((base + nU * g)[i0:i1], R[i0:i1, 1], .0005, PLIEGUE, base[i0:i1])


def dibujar_ceja(T, bvh, d, lado, dy):
    """d: corrimientos (mm) de punta interna, medio y punta externa."""
    pts = np.array([(.0205, 1.4757), (.0345, 1.4806), (.0500, 1.4850), (.0650, 1.4866), (.0775, 1.4850)])
    f = np.array([(1, 0, 0), (.45, .55, 0), (0, 1, 0), (0, .45, .55), (0, 0, 1)])
    pts = pts + f @ np.array(d, float) * 1e-3
    pts[:, 0] *= lado
    n = 22
    q = np.linspace(0, 1, n)
    C = catmull(pts, q * (len(pts) - 1))
    t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nn = np.c_[-t[:, 1], t[:, 0]] * lado
    g = perfil(q, [(0, .9), (.06, 2.6), (.22, 3.8), (.5, 3.1), (.8, 1.6), (1, .08)])[:, None] * .5e-3
    for a, b in (((C + nn * g), (C - nn * g)),):
        ya = sobre_piel(bvh, a[:, 0], a[:, 1], np.full(n, dy), .0007, .06)
        yb = sobre_piel(bvh, b[:, 0], b[:, 1], np.full(n, dy), .0007, .06)
        T.tira(np.c_[a[:, 0], ya, a[:, 1]], np.c_[b[:, 0], yb, b[:, 1]], CEJA)


def dibujar_boca(T, P, lu, ll):
    """Trazo de la boca: labio de arriba y de abajo; cerrada se juntan en una sola línea."""
    n = 30
    q = np.linspace(0, 1, n)
    for idx, sent, pts in ((lu, 1, [(0, .12), (.06, .75), (.25, .70), (.5, .46), (.75, .70), (.94, .75), (1, .12)]),
                           (ll, -1, [(0, .10), (.06, .40), (.3, .36), (.5, .40), (.7, .36), (.94, .40), (1, .10)])):
        R = catmull(P[idx], q * (len(idx) - 1))
        c = R[:, [0, 2]]
        t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        nn = np.c_[-t[:, 1], t[:, 0]]
        nn *= np.sign(np.median(nn[:, 1])) * sent
        g = perfil(q, pts)[:, None] * (.35 + .65 * np.abs(nn[:, 1:])) * 1e-3
        a, b = c + nn * g, c - nn * .00025
        T.tira(np.c_[a[:, 0], R[:, 1] - .0007, a[:, 1]], np.c_[b[:, 0], R[:, 1] - .0005, b[:, 1]], 0)


def rehacer_cara(face):
    me = face.data
    slot = {k: next(i for i, m in enumerate(me.materials) if v in m.name) for k, v in M.items()}

    # 1) fuera lo que se rehace: cejas, pestañas, delineado y brillos de textura, y los dientes de abajo (en la U salían por el mentón)
    bm = bmesh.new(); bm.from_mesh(me)
    uvl = bm.loops.layers.uv.active
    borrar = [f for f in bm.faces if f.material_index in (slot['ceja'], slot['pestana'], slot['linea'], slot['brillo'])]
    borrar += [f for f in bm.faces if f.material_index == slot['boca'] and all(l[uvl].uv.x < .5 and .5 < l[uvl].uv.y < .75 for l in f.loops)]
    bmesh.ops.delete(bm, geom=borrar, context='FACES')
    bm.to_mesh(me); bm.free()

    nv = len(me.vertices)
    kb = me.shape_keys.key_blocks
    A = {}
    for k in kb:
        a = np.empty(nv * 3); k.data.foreach_get('co', a); A[k.name] = a.reshape(-1, 3)
    me.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in me.loop_triangles]); mat = np.array([t.material_index for t in me.loop_triangles])
    vm = {k: np.unique(tri[mat == s]) for k, s in slot.items()}
    piel = tri[mat == slot['piel']]
    B, C = A['Basis'], A['Fcl_EYE_Close']
    uvv = np.zeros((nv, 2))
    for p in me.polygons:
        for li in p.loop_indices:
            uvv[me.loops[li].vertex_index] = me.uv_layers.active.data[li].uv

    # 2) bordes de ojos y boca
    L = bordes(piel, B)
    ojo = {}
    for l in L:
        c = B[l]
        if len(l) == 24:
            ojo[1 if c[:, 0].mean() > 0 else -1] = l
        elif len(l) == 32:
            boca = l
    rim = {}
    for lado, l in ojo.items():
        x = np.abs(B[l][:, 0])
        a, b = int(np.argmin(x)), int(np.argmax(x))
        n = len(l)
        c1 = [l[(a + i) % n] for i in range((b - a) % n + 1)]
        c2 = [l[(a - i) % n] for i in range((a - b) % n + 1)]
        up, lo = (c1, c2) if B[c1][:, 2].mean() > B[c2][:, 2].mean() else (c2, c1)
        rim[lado] = (up, lo)
    x = B[boca][:, 0]; n = len(boca)
    a, b = int(np.argmin(x)), int(np.argmax(x))
    c1 = [boca[(a + i) % n] for i in range((b - a) % n + 1)]; c2 = [boca[(a - i) % n] for i in range((a - b) % n + 1)]
    mu, ml = (c1, c2) if B[c1][:, 2].mean() > B[c2][:, 2].mean() else (c2, c1)

    # 3) párpados: mezcla hacia la forma cerrada, distinta a lo ancho del ojo
    dC = C - B
    s_ojo = np.clip((np.abs(B[:, 0]) - .0245) / (.0665 - .0245), 0, 1)
    arriba = dC[:, 2] < 0

    def parpado(conf):
        (ui, um, uo), (li, lm, lo) = conf
        m = np.sin(np.pi * s_ojo)
        tu = (1 - s_ojo) * ui + s_ojo * uo + m * (um - (ui + uo) / 2)
        tl = (1 - s_ojo) * li + s_ojo * lo + m * (lm - (li + lo) / 2)
        return np.where(arriba, tu, tl)[:, None] * dC

    base_ojo = parpado(NEUTRO)

    # 4) boca
    v_boca = np.zeros(nv, bool); v_boca[vm['boca']] = True
    dientes = v_boca & (uvv[:, 0] < .5) & (uvv[:, 1] > .5)
    lengua = v_boca & (uvv[:, 0] > .5) & (uvv[:, 1] > .5)
    bvh0 = BVHTree.FromPolygons([tuple(q) for q in B], [tuple(t) for t in piel])
    A0, Z0 = float(np.abs(B[mu][:, 0]).max()), float(B[mu + ml][:, 2].mean())
    ym = lambda x: np.interp(np.abs(x), np.abs(B[mu][:, 0])[len(mu) // 2:], B[mu][:, 1][len(mu) // 2:]) if B[mu[-1], 0] > 0 else np.interp(np.abs(x), np.abs(B[mu][:, 0])[len(mu) // 2 - 1::-1], B[mu][:, 1][len(mu) // 2 - 1::-1])
    cav = v_boca & ~dientes & ~lengua
    cerca = np.zeros(nv, bool); cerca[np.unique(piel)] = True
    cerca &= (B[:, 1] < -.02) & (B[:, 2] < 1.42) & ~v_boca

    def boca(conf, costado=None):
        """Mueve labios, piel de alrededor y el interior a la boca descrita en mm."""
        a, c, hu, hl, eu, el, menton, fd = np.array(conf, float) * (1e-3, 1e-3, 1e-3, 1e-3, 1, 1, 1e-3, 1)
        def labio(x, h, e):
            X = np.clip(x / A0, -1, 1); th = X * np.pi / 2; cs = np.maximum(np.cos(th), 0) ** e
            com = np.full_like(X, c)
            if costado is not None:  # una comisura arriba y la otra quieta
                com = c + .0036 * smooth(X * costado, -.2, 1) if costado else c + .0030 * np.abs(X)
            return a * np.sin(th) * (1 if costado is None else 1 + .10 * (X * costado > 0)) , Z0 + com + (h - c) * cs * (1 if costado is None else .9)
        P = B.copy()
        nu = {}
        for idx, h, e in ((mu, hu, eu), (ml, hl, el)):
            x, z = labio(B[idx][:, 0], h, e)
            y = sobre_piel(bvh0, x, z, ym(x), 0, .012)
            nu[id(idx)] = np.c_[x, y, z] - B[idx]
        # la piel sigue a su labio (arriba o abajo de la línea) y se apaga con la distancia
        for idx, lado_, alc in ((mu, 1, .015), (ml, -1, .026)):
            m = (cerca | cav) & ((B[:, 2] - Z0) * lado_ > 0)
            m[idx] = True
            q = B[m]; r2 = ((q[:, None, [0, 2]] - B[idx][None][:, :, [0, 2]]) ** 2).sum(2)
            w = 1 / (r2 + 1e-7) ** 1.5; w /= w.sum(1, keepdims=True)
            d = w @ nu[id(idx)]
            rr = np.sqrt(r2.min(1)); f = 1 - smooth(rr, 0, alc)
            prof = np.where(cav[m], 1 - .45 * smooth(q[:, 1], -.070, -.045), f)  # el paladar y el fondo acompañan en parte
            P[m] = q + d * prof[:, None]
        for idx in (mu, ml):
            P[idx] = B[idx] + nu[id(idx)]
        for v, r in gemelo.items():
            P[v] = P[r]
        # mentón: baja con la mandíbula
        P[:, 2] -= menton * smooth(Z0 - .004 - B[:, 2], 0, .022) * (B[:, 1] < .0) * (1 - smooth(B[:, 1], -.045, .0)) * cerca
        # dientes: una franja pegada al labio de arriba; lengua: abajo, ocupa menos de la mitad
        g = hu - hl
        P[dientes, 0] = B[dientes, 0] * (.35 + .65 * a / A0) * .96
        labio_x = np.interp(P[dientes, 0], *np.array(sorted(zip(P[mu][:, 0], P[mu][:, 2]))).T)
        P[dientes, 2] = labio_x - min(.0045, fd * g) + alto_d + .0002
        lb, lt = B[lengua, 2].min(), B[lengua, 2].max()
        P[lengua, 0] = B[lengua, 0] * min(1.15, .30 + .80 * a / A0)
        fr = (B[lengua, 2] - lb) / (lt - lb)
        P[lengua, 2] = (Z0 + hl - .0035) + fr * (.0035 + .46 * g)
        return P

    # altura de cada diente sobre el filo de la fila (el arco sube hacia los costados: se endereza)
    qd = B[dientes]; alto_d = qd[:, 2] - np.array([qd[np.abs(np.abs(qd[:, 0]) - abs(x)) < .0015, 2].min() for x in qd[:, 0]])
    # los bordes de la piel y de la boca están duplicados: el gemelo copia al original
    gemelo = {}
    for r in mu + ml:
        for v in np.nonzero(np.abs(B - B[r]).max(1) < 2e-6)[0]:
            if v != r:
                gemelo[int(v)] = r

    D = {}
    for k, a in A.items():
        D[k] = a - B
    for k, conf in OJOS.items():
        ir = np.zeros(nv, bool); ir[vm['iris']] = True
        d = parpado(conf) - base_ojo
        d[ir] = D[k][ir] * .75
        D[k] = d
    # ojos cerrados con curva: parpadeo hacia abajo, risa hacia arriba (∩)
    for s_, l_ in (('', 0), ('_L', 1), ('_R', -1)):
        m = np.ones(nv, bool) if not l_ else (np.sign(B[:, 0]) == l_)
        cerrado = B + dC
        seam = {l: np.array(sorted(((abs(cerrado[v, 0]), cerrado[v, 2]) for v in rim[l][1]))) for l in (1, -1)}
        zs = np.where(B[:, 0] > 0, np.interp(np.abs(B[:, 0]), *seam[1].T), np.interp(np.abs(B[:, 0]), *seam[-1].T))
        t = (np.abs(B[:, 0]) - .0455) / .0245
        campo = np.clip(1 - t ** 2, 0, 1) * (1 - smooth(np.abs(cerrado[:, 2] - zs), .003, .017)) * (B[:, 1] < -.02)
        for n_, alto in (('Close', -.0012), ('Joy', .0062)):
            d = dC.copy(); d[:, 2] += alto * campo
            if n_ == 'Joy':
                d[:, 2] -= .0012 * (B[:, 1] < -.02) * (1 - smooth(np.abs(cerrado[:, 2] - zs), .003, .017)) * np.clip(t ** 2, 0, 1) * (np.abs(t) < 1.3)
            D[f'Fcl_EYE_{n_}{s_}'] = np.where(m[:, None], d - base_ojo, 0)
    B_boca = boca(BOCA0)
    for k, conf in BOCAS.items():
        D[k] = boca(conf) - B_boca
    for k, l_ in COSTADO.items():
        D[k] = boca((11.8, -.5, .1, .1, 1, 1, 0, 0), l_) - B_boca
    for k in A:
        if k.startswith('Fcl_MTH_') and k not in BOCAS and k not in COSTADO:
            D[k] = np.zeros_like(B)  # Close y Neutral: la boca en reposo ya es la cerrada
    for e in PARTES:
        D['Fcl_ALL_' + e] = D['Fcl_BRW_' + e] + D['Fcl_EYE_' + e] + D['Fcl_MTH_' + e]
    B1 = B_boca + base_ojo
    N = {k: deformar(B1 + (d if k != 'Basis' else 0)) for k, d in D.items()}

    # 5) trazos de tinta, recalculados en cada forma
    por_forma, ref = {}, None
    for k, P in N.items():
        bvh = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(t) for t in piel])
        cej = next((CEJAS[c] for c in CEJAS if c == k or c.replace('BRW', 'ALL') == k), ((0, 0),) * 3)
        T, TB = Tinta(), Tinta()
        for lado in (1, -1):
            dibujar_ojo(T, P, bvh, rim[lado][0], rim[lado][1], lado)
        for lado in (1, -1):
            dibujar_ceja(T, bvh, cej, lado, -.07)
        dibujar_boca(TB, P, mu, ml)
        por_forma[k] = (T.puntos(), TB.puntos())
        ref = ref or (T, TB)

    # 6) escribir la piel nueva y unir los trazos con las mismas shape keys
    for k, P in N.items():
        kb[k].data.foreach_set('co', P.ravel())
    me.vertices.foreach_set('co', N['Basis'].ravel())

    T, TB = ref
    nT = len(por_forma['Basis'][0])
    verts = np.vstack(por_forma['Basis'])
    faces = T.F + [tuple(i + nT for i in f) for f in TB.F]
    tm = bpy.data.meshes.new('Tinta')
    tm.from_pydata([tuple(v) for v in verts], [], faces)
    for m in me.materials:
        tm.materials.append(m)
    uv = tm.uv_layers.new(name=me.uv_layers.active.name)
    for i, p in enumerate(tm.polygons):
        if i < len(T.F):
            p.material_index = slot['ceja'] if T.U[i] == CEJA else slot['linea']
            u, v = (T.U[i] + .5) / 8, .5
        else:
            p.material_index = slot['boca']
            u, v = .985, .015  # esquina de la textura de la boca reservada para la tinta
        p.use_smooth = True
        for li in p.loop_indices:
            uv.data[li].uv = (u, v)
    to = bpy.data.objects.new('Tinta', tm)
    bpy.context.scene.collection.objects.link(to)
    to.parent = face.parent; to.matrix_world = face.matrix_world.copy()
    for name in A:
        sk = to.shape_key_add(name=name, from_mix=False)
        sk.data.foreach_set('co', np.vstack(por_forma[name]).ravel().astype(np.float32))
    g = to.vertex_groups.new(name='J_Bip_C_Head')
    g.add(list(range(len(verts))), 1.0, 'REPLACE')
    for o in bpy.context.selected_objects:
        o.select_set(False)
    to.select_set(True); face.select_set(True)
    bpy.context.view_layer.objects.active = face
    bpy.ops.object.join()
    print(f'CARA ok: {len(me.vertices)} vértices, {len(me.shape_keys.key_blocks)} formas, trazos {len(faces)} caras')
    return {'P': N['Basis'], 'rim': rim, 'boca': (mu, ml)}
