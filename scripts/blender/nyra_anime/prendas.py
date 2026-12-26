"""Herramientas de malla para vestir a NYRA (vestir.py): leer y alisar una prenda, cambiarle los pesos y agregarle piezas nuevas."""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


def cambiar_pesos(o, f):
    """f(W, co) recibe {hueso: pesos por vértice}, lo cambia ahí mismo, y se guarda normalizado."""
    n = len(o.data.vertices); nom = {g.index: g.name for g in o.vertex_groups}; W = {k: np.zeros(n) for k in nom.values()}
    for v in o.data.vertices:
        for g in v.groups: W[nom[g.group]][v.index] = g.weight
    f(W, np.array([v.co for v in o.data.vertices])); tot = sum(W.values()) + 1e-9; o.vertex_groups.clear()
    for k, w in W.items():
        w = w / tot; ii = np.nonzero(w > 1e-3)[0]
        if len(ii):
            g = o.vertex_groups.new(name=k)
            for i in ii.tolist(): g.add([i], float(w[i]), 'REPLACE')


class Tela:
    """Acceso cómodo a una prenda: posiciones, normales y molde (u, v) promediado por vértice."""

    def __init__(self, o):
        self.o = o; me = self.me = o.data; n = self.n = len(me.vertices)
        self.co = np.empty(n * 3); me.vertices.foreach_get('co', self.co); self.co = self.co.reshape(-1, 3)
        nl = len(me.loops); self.lv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', self.lv)
        uv = np.empty(nl * 2); me.uv_layers.active.data.foreach_get('uv', uv); self.luv = uv.reshape(-1, 2) * [1, -1] + [0, 1]
        c = self.cnt = np.maximum(np.bincount(self.lv, minlength=n), 1); self.u, self.v = np.bincount(self.lv, self.luv[:, 0], n) / c, np.bincount(self.lv, self.luv[:, 1], n) / c

    def guardar(self):
        self.me.vertices.foreach_set('co', self.co.ravel()); self.me.update()

    def normales(self):
        self.guardar(); no = np.empty(self.n * 3); self.me.vertices.foreach_get('normal', no); return no.reshape(-1, 3)

    def alisar(self, k, veces=12):
        """Plancha la tela con fuerza k (por vértice). Los bordes solo siguen a su propio borde."""
        me = self.me; ne = len(me.edges); e = np.empty(ne * 2, np.int32); me.edges.foreach_get('vertices', e); e = e.reshape(-1, 2); le = np.empty(len(me.loops), np.int32); me.loops.foreach_get('edge_index', le)
        B = np.bincount(le, minlength=ne) == 1; bv = np.zeros(self.n, bool); bv[e[B]] = True; a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; m = ~bv[a] | np.r_[B, B]; a, b = a[m], b[m]
        q = np.maximum(np.bincount(a, minlength=self.n), 1)
        for _ in range(veces): self.co += (np.stack([np.bincount(a, self.co[b, i], self.n) for i in range(3)], 1) / q[:, None] - self.co) * np.asarray(k)[:, None]


class Piezas:
    """Junta mallas nuevas de un mismo material y las convierte en un objeto con pesos."""

    def __init__(self):
        self.P, self.F, self.U, self.W = [], [], [], []; self.n = 0

    def rejilla(self, P, rect, pesos=None, grosor=0.0, cerrada=False, vuelta=False):
        """P: (filas, columnas, 3). rect: (u0, v0, u1, v1) en el molde, v hacia abajo. grosor: la vuelve una tela con canto.
        cerrada: la última columna sigue en la primera (anillos). pesos: {hueso: peso} o None para copiarlos del cuerpo."""
        P = np.asarray(P, float); m, n = P.shape[:2]; u0, v0, u1, v1 = rect
        d1 = np.gradient(P, axis=0); d2 = np.gradient(P, axis=1)
        if cerrada: d2[:, 0] = d2[:, -1] = (P[:, 1] - P[:, -2]) / 2
        N = np.cross(d2, d1); N /= np.linalg.norm(N, axis=2)[..., None] + 1e-12
        if vuelta: N = -N
        U = np.stack(np.meshgrid(np.linspace(u0, u1, n), np.linspace(v0, v1, m)), -1)
        caras = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(m - 1) for j in range(n - 1)]
        if vuelta: caras = [f[::-1] for f in caras]
        capas = [(P + N * grosor / 2, False)] + ([(P - N * grosor / 2, True)] if grosor else []); b = self.n
        for Q, inv in capas:
            self.P.append(Q.reshape(-1, 3)); self.U.append(U.reshape(-1, 2)); self.F += [tuple(b + i for i in (f[::-1] if inv else f)) for f in caras]; b += m * n
        if grosor:
            k = m * n; B = [i * n + j for i, j in ([(0, j) for j in range(n)] + [(i, n - 1) for i in range(1, m)] + [(m - 1, j) for j in range(n - 2, -1, -1)] + [(i, 0) for i in range(m - 2, 0, -1)])]
            if cerrada: tramos = [B[:n], B[n + m - 2:2 * n + m - 2]]
            else: tramos = [B + B[:1]]
            for t in tramos:
                for p, q in zip(t[:-1], t[1:]):
                    f = (self.n + p, self.n + k + p, self.n + k + q, self.n + q); self.F.append(f[::-1] if vuelta else f)
        self.W += [pesos] * (len(capas) * m * n); self.n = b

    def objeto(self, nombre, mat, arm, ref):
        """ref: lista de (objeto) de los que copiar pesos por cercanía."""
        me = bpy.data.meshes.new(nombre); V = np.vstack(self.P); U = np.vstack(self.U); me.from_pydata(V.tolist(), [], self.F); me.materials.append(mat)
        uv = me.uv_layers.new(name='UVMap'); lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv); uv.data.foreach_set('uv', (U[lv] * [1, -1] + [0, 1]).ravel())
        o = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(o); o.parent = arm
        me.polygons.foreach_set('use_smooth', np.ones(len(me.polygons), bool)); me.update()
        libres = [i for i, w in enumerate(self.W) if w is None]
        if libres: copiar_pesos(o, libres, V, ref)
        for i, w in enumerate(self.W):
            for h, p in (w or {}).items(): (o.vertex_groups.get(h) or o.vertex_groups.new(name=h)).add([i], p, 'REPLACE')
        return o


def copiar_pesos(o, indices, V, refs):
    tot = sum(len(r.data.vertices) for r in refs); kd = KDTree(tot); datos = []; i = 0
    for r in refs:
        nom = {g.index: g.name for g in r.vertex_groups}
        for v in r.data.vertices: kd.insert(v.co, i); datos.append({nom[g.group]: g.weight for g in v.groups if g.weight > 1e-4}); i += 1
    kd.balance()
    for i in indices:
        s = {}; t = 0
        for _, k, dist in kd.find_n(Vector(V[i]), 6):
            w = 1 / (dist + .004) ** 2; t += w
            for h, p in datos[k].items(): s[h] = s.get(h, 0) + p * w
        s = sorted(((p / t, h) for h, p in s.items()), reverse=True)[:4]; q = sum(p for p, _ in s)
        for p, h in s: (o.vertex_groups.get(h) or o.vertex_groups.new(name=h)).add([i], p / q, 'REPLACE')


def aro_cuello(th, k=1.0, dz=0.0):
    """Base del cuello alrededor de la nuca (th 0 = frente, ±pi = nuca), k veces más ancha y dz más arriba."""
    c = (1 - np.cos(th)) / 2
    return np.stack([.064 * k * np.sin(th), .022 - (.082 * np.cos(th) * (1 - c) + .064 * np.cos(th) * c) * k, 1.284 + .052 * c ** .8 + dz], -1)
