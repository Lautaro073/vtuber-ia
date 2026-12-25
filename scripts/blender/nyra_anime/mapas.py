"""Mapas en espacio de textura (posición 3D por píxel y sombras proyectadas) para pintar sobre la malla final."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def malla(o, filtro=None):
    """Vértices en mundo y triángulos (con sus loops) de un objeto, opcionalmente solo de ciertos materiales."""
    me = o.data
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    mw = np.array(o.matrix_world); co = co @ mw[:3, :3].T + mw[:3, 3]
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    v = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('vertices', v)
    l = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('loops', l)
    m = np.empty(n, np.int32); me.loop_triangles.foreach_get('material_index', m)
    ok = np.ones(n, bool)
    if filtro:
        ok = np.isin(m, [i for i, x in enumerate(me.materials) if x and any(f in x.name for f in filtro)])
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    return co, v.reshape(-1, 3)[ok], uv[l.reshape(-1, 3)[ok]]


def raster(uvt, attr, size):
    """Interpola attr (tri,3,k) en una imagen size×size según las UV; devuelve el mapa y la máscara (fila 0 = arriba)."""
    k = attr.shape[2]
    out = np.zeros((size, size, k), np.float32); msk = np.zeros((size, size), bool)
    P = np.stack([uvt[..., 0] * size, (1 - uvt[..., 1]) * size], -1)
    for t in range(len(P)):
        a, b, c = P[t]
        x0, y0 = np.floor(P[t].min(0)).astype(int); x1, y1 = np.ceil(P[t].max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        w0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        w1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        w2 = 1 - w0 - w1
        e = -.6 / max(1, np.sqrt(abs(den)))  # un pelo más allá del borde: sin costuras
        ok = (w0 >= e) & (w1 >= e) & (w2 >= e)
        if not ok.any():
            continue
        v = w0[ok, None] * attr[t, 0] + w1[ok, None] * attr[t, 1] + w2[ok, None] * attr[t, 2]
        s = out[y0:y1 + 1, x0:x1 + 1]; s[ok] = v
        msk[y0:y1 + 1, x0:x1 + 1] |= ok
    return out, msk


def sombra(pos, msk, tapa, d, sal=.0012, lejos=.12):
    """1 donde un rayo hacia la luz (d) choca con `tapa`."""
    bvh = BVHTree.FromPolygons([tuple(p) for p in tapa[0]], [tuple(t) for t in tapa[1]])
    d = Vector(d).normalized()
    out = np.zeros(msk.shape, np.float32)
    ys, xs = np.nonzero(msk)
    rc = bvh.ray_cast
    for y, x in zip(ys.tolist(), xs.tolist()):
        p = pos[y, x]
        if rc(Vector((float(p[0]), float(p[1]), float(p[2]))) + d * sal, d, lejos)[0] is not None:
            out[y, x] = 1
    return out


def guardar(ruta, face, hair, body, R):
    """Todo lo que necesita pintar_cara.py: posición por píxel de piel, iris, blanco y cuello, y las sombras del pelo y del mentón."""
    co, tri, uv = malla(face, ['Face_00_SKIN'])
    pos, msk = raster(uv, co[tri], 2048); p1, m1 = raster(uv, co[tri], 1024)
    hc, ht, _ = malla(hair)
    sh = sombra(p1, m1 & (p1[..., 1] < .05) & (p1[..., 2] > 1.365), (hc, ht), (.17, -1.0, .30), lejos=.060)
    ic, it, iu = malla(face, ['EyeIris']); ipos, imsk = raster(iu, ic[it], 1024)
    wc, wt, wu = malla(face, ['EyeWhite']); wpos, wmsk = raster(wu, wc[wt], 1024)
    bc, bt, bu = malla(body, ['Body_00_SKIN']); cuello = np.all((bc[bt][..., 2] > 1.19) & (np.abs(bc[bt][..., 0]) < .10), 1)
    bpos, bmsk = raster(bu[cuello], bc[bt][cuello], 2048)
    bs = sombra(bpos, bmsk & (bpos[..., 1] < .03), (co, tri), (.22, -1.0, .60), lejos=.10)
    rim = {f'rim_{"L" if k > 0 else "R"}_{n}': R['P'][v] for k, (u, l) in R['rim'].items() for n, v in (('up', u), ('lo', l))}
    np.savez(ruta, pos=pos, msk=msk, sh=sh, ipos=ipos, imsk=imsk, wpos=wpos, wmsk=wmsk, bs=bs, bu=R['P'][R['boca'][0]], bl=R['P'][R['boca'][1]], **rim)
