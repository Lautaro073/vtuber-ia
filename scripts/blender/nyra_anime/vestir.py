"""Le pone a NYRA Tinta una ropa modelada aparte en lugar del buzo, el cargo y los auriculares.

  blender --background --disable-autoexec --python vestir.py -- <NYRA_tinta.vrm> <outfits/chaleco> <salida.vrm> [carpeta_de_trabajo]

La carpeta del outfit trae ropa.blend (una malla en quads por prenda, en T y con los huesos de NYRA) y una textura por prenda; las
modeló ChatGPT con Blender. Acá se suavizan, se les dibuja la sombra de sus propios pliegues con los brazos abajo (pintar_prendas.py)
y pasan a materiales MToon con el estilo de Tinta. Tarda menos de un minuto.
"""
import math
import os
import subprocess
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.dont_write_bytecode = True
import mapas
from prendas import Piezas, Tela, aro_cuello, cambiar_pesos

arg = sys.argv[sys.argv.index('--') + 1:]; BASE, OUTFIT, SALIDA = arg[:3]; OBRA = arg[3] if len(arg) > 3 else tempfile.mkdtemp(prefix='nyra_ropa_')
TINTA = (.012, .005, .018); LUZ = np.array((.44, -.65, .62)); LUZ /= np.linalg.norm(LUZ)
PRENDAS = ('Camisa', 'Chaleco', 'Corbata', 'Pantalon'); os.makedirs(OBRA, exist_ok=True)
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.import_scene.vrm(filepath=BASE)
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE'); body = next(o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('Body')); huesos = {b.name for b in arm.data.bones}
with bpy.data.libraries.load(os.path.abspath(f'{OUTFIT}/ropa.blend'), link=False) as (de, a): a.objects = [n for n in de.objects if n in PRENDAS]
ropa = {o.name.split('.')[0]: o for o in a.objects}; tela = next(m for m in body.data.materials if 'Tops_01' in m.name); piel = next(i for i, m in enumerate(body.data.materials) if 'Body_00_SKIN' in m.name)


def rincon_vacio(o, w=.20, h=.07, n=256):
    """Un rectángulo (u0, v0, u1, v1) del molde donde no hay nada dibujado, para una pieza nueva."""
    co, _, uv = mapas.malla(o); m = mapas.raster(uv, np.zeros((len(uv), 3, 1)), n)[1]; I = np.pad(m.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0))); a, b = int((h + .03) * n), int((w + .03) * n)
    y, x = np.nonzero(I[a:, b:] - I[:-a, b:] - I[a:, :-b] + I[:-a, :-b] == 0); assert len(y), 'no queda lugar en el molde'; k = len(y) // 2; u, v = x[k] / n + .015, y[k] / n + .015; return u, v, u + w, v + h


def suavizar(o):
    """Un nivel de subdivisión. Los cantos (cuello, puños, ruedos) quedan firmes."""
    bm = bmesh.new(); bm.from_mesh(o.data); cr = bm.edges.layers.float.get('crease_edge') or bm.edges.layers.float.new('crease_edge')
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(52): e[cr] = .9
    bm.to_mesh(o.data); bm.free(); bpy.context.view_layer.objects.active = o; m = o.modifiers.new('s', 'SUBSURF'); m.levels = 1; m.boundary_smooth = 'PRESERVE_CORNERS'; m.uv_smooth = 'PRESERVE_BOUNDARIES'
    bpy.ops.object.modifier_apply(modifier='s'); o.data.polygons.foreach_set('use_smooth', np.ones(len(o.data.polygons), bool))


for n, o in ropa.items():
    assert not {g.name for g in o.vertex_groups} - huesos; bpy.context.scene.collection.objects.link(o); o.data.transform(o.matrix_world); o.modifiers.clear(); o.parent = arm; o.matrix_world.identity(); suavizar(o)
# espalda de la camisa: une el cuello con lo que tapa el chaleco
cv = Tela(ropa['Chaleco']).co; th = np.radians(np.linspace(80, 280, 45)); borde = []
for a in th:
    w = np.abs((np.arctan2(cv[:, 0], -(cv[:, 1] - .022)) - a + np.pi) % (2 * np.pi) - np.pi) < .09; c = cv[w & (np.hypot(cv[:, 0], cv[:, 1] - .022) < .135) & (cv[:, 2] > 1.25)]; c = c[c[:, 2] > c[:, 2].max() - .012]; borde.append((np.hypot(c[:, 0], c[:, 1] - .022).min(), c[:, 2].min()))
r, z = np.array(borde).T; f = np.ones(9) / 9; r, z = (np.convolve(np.pad(k, 4, 'edge'), f, 'valid') for k in (r, z)); r -= .009; z -= .013; b = np.stack([r * np.sin(th), .022 - r * np.cos(th), z], -1); a = aro_cuello(th, .97, .004); k = np.linspace(0, 1, 7)[:, None, None]
p = Piezas(); p.rejilla(a * (1 - k) + b * k, rincon_vacio(ropa['Camisa'])); q = p.objeto('canesu', ropa['Camisa'].data.materials[0], arm, [ropa['Camisa'], ropa['Chaleco']]); q.data.uv_layers[0].name = ropa['Camisa'].data.uv_layers[0].name
for x in bpy.context.selected_objects: x.select_set(False)
q.select_set(True); ropa['Camisa'].select_set(True); bpy.context.view_layer.objects.active = ropa['Camisa']; bpy.ops.object.join()
bm = bmesh.new(); bm.from_mesh(ropa['Camisa'].data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(v.co.z < 1.06 and abs(v.co.x) < .165 for v in f.verts)], context='FACES'); bm.to_mesh(ropa['Camisa'].data); bm.free()  # lo que siempre tapa el chaleco


def paso(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


t = Tela(ropa['Camisa']); k = (1 - paso(t.co[:, 2], 1.13, 1.17)) * (np.abs(t.co[:, 0]) < .20) * .045; t.co[:, 0] *= 1 - k; t.co[:, 1] += (.005 - t.co[:, 1]) * k; t.guardar()  # más pegada al cuerpo donde la tapa el chaleco


def hombro_caido(W, co):
    """La punta del hombro del chaleco baja con el brazo y apoya sobre la manga."""
    k = paso(np.abs(co[:, 0]), .112, .148) * paso(co[:, 2], 1.255, 1.300) * .48
    for s, L in ((1, 'L'), (-1, 'R')):
        q = k * (co[:, 0] * s > 0); h0 = f'J_Bip_{L}_UpperArm'; W.setdefault(h0, np.zeros(len(co)))
        for h in W:
            if h != h0: W[h0] += W[h] * q; W[h] = W[h] * (1 - q)


cambiar_pesos(ropa['Chaleco'], hombro_caido)
t = Tela(ropa['Pantalon']); t.alisar(np.clip(1 - np.abs(t.co[:, 2] - .50) / .09, 0, 1) * .5, 10); t.guardar()
t = Tela(ropa['Chaleco']); bm = bmesh.new(); bm.from_mesh(t.me); firme = np.array([any(e.is_boundary or e.calc_face_angle(0) > .7 for e in v.link_edges) for v in bm.verts]); bm.free(); t.alisar(np.where(firme, 0, .5), 7); t.guardar()  # los pliegues en diagonal venían escalonados

# con los brazos abajo, que es como se la ve: de ahí salen las sombras de los pliegues
for o in ropa.values(): m = o.modifiers.new('Armature', 'ARMATURE'); m.object = arm
for s, L in ((1, 'L'), (-1, 'R')):
    for h, g in (('UpperArm', 63.5), ('LowerArm', 8.6)):
        pb = arm.pose.bones[f'J_Bip_{L}_{h}']; bpy.context.view_layer.update(); c = pb.head.copy(); pb.matrix = Matrix.Translation(c) @ Matrix.Rotation(math.radians(s * g), 4, 'Y') @ Matrix.Translation(-c) @ pb.matrix; bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get(); pose = {}
for n, o in ropa.items(): q = bpy.data.objects.new(n + '_p', bpy.data.meshes.new_from_object(o.evaluated_get(dg))); bpy.context.scene.collection.objects.link(q); pose[n] = q
tapa = [mapas.malla(q)[:2] for q in pose.values()]; k = np.cumsum([0] + [len(c) for c, _ in tapa]); tapa = (np.vstack([c for c, _ in tapa]), np.vstack([t + i for (_, t), i in zip(tapa, k)])); d = {}
for n, q in pose.items():
    t = Tela(q); P0 = t.co.copy(); N0 = t.normales(); t.alisar(np.full(t.n, .5), dict(Camisa=40, Corbata=8).get(n, 16)); N1 = t.normales()
    det = (N0 - N1) @ LUZ; hondo = np.clip(((P0 - t.co) * N1).sum(1) / .005, -1.2, 1.2); c = np.abs(Tela(ropa[n]).co); axila = paso(c[:, 0], .09, .11) * (1 - paso(c[:, 0], .215, .27)) * (1 - paso(c[:, 2], 1.262, 1.290)) if n == 'Camisa' else np.zeros(t.n); det *= 1 - axila; hondo *= 1 - axila  # la axila no lleva sombra fija: cambia con cada gesto
    co, tri, uv = mapas.malla(q)
    R, m = mapas.raster(uv, np.c_[P0, det, hondo, np.minimum(N0 @ LUZ, 1 - 2 * axila)][tri], 1024); d[n + '_msk'], d[n + '_det'], d[n + '_hondo'], d[n + '_cara'] = m, R[..., 3], R[..., 4], R[..., 5]
    S, ms = mapas.raster(uv, P0[tri], 512); d[n + '_som'] = mapas.sombra(S, ms, tapa, LUZ, sal=.006, lejos=.07)
    print('PRENDA', n, 'vértices', len(co), 'detalle', np.percentile(det, [2, 10, 50, 90, 98]).round(3), 'hondo', np.percentile(hondo, [2, 50, 98]).round(2))
np.savez(f'{OBRA}/prendas.npz', **d)
for q in pose.values(): bpy.data.objects.remove(q, do_unlink=True)
for pb in arm.pose.bones: pb.matrix_basis.identity()
r = subprocess.run(['python', f'{AQUI}/pintar_prendas.py', OUTFIT, OBRA], capture_output=True, text=True, errors='replace'); print(r.stdout)
if r.returncode: raise SystemExit('No se pudo pintar:\n' + r.stderr[-1500:])
for i, (n, o) in enumerate(sorted(ropa.items())):
    m = tela.copy(); m.name = f'N00_01{i}_01_{n}_01_CLOTH'; g = m.vrm_addon_extension.mtoon1; t = g.extensions.vrmc_materials_mtoon; im = bpy.data.images.load(f'{OBRA}/{n}.png'); im.pack()
    for x in (g.pbr_metallic_roughness.base_color_texture, t.shade_multiply_texture): x.index.source = im; x.index.sampler.min_filter = 'LINEAR_MIPMAP_LINEAR'
    g.normal_texture.index.source = None; t.outline_width_multiply_texture.index.source = None; g.alpha_mode = 'OPAQUE'; g.double_sided = True
    t.shade_color_factor = (.76, .71, .82) if n == 'Camisa' else (.80, .76, .85); t.shading_toony_factor = .95; t.shading_shift_factor = -.08; t.parametric_rim_color_factor = (0, 0, 0)
    t.outline_width_mode = 'worldCoordinates'; t.outline_width_factor = .0011; t.outline_color_factor = TINTA; t.outline_lighting_mix_factor = 0; o.data.materials.clear(); o.data.materials.append(m)
    # la luz del visor corta sobre la forma grande, sin serrucho; el pliegue ya está dibujado
    t = Tela(o); N0 = t.normales(); P0 = t.co.copy(); t.alisar(np.full(t.n, .5), 14); N1 = t.normales(); t.co = P0; t.guardar(); N = N0 * .35 + N1 * .65; o.data.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith('Accessories')]: bpy.data.objects.remove(o, do_unlink=True)

# afuera el buzo, el cargo y la piel que queda tapada; el escote abierto necesita pecho, que en la base está borrado
fuera = [i for i, m in enumerate(body.data.materials) if any(k in m.name for k in ('Tops_01', 'Bottoms_01'))]; bm = bmesh.new(); bm.from_mesh(body.data); uvl = bm.loops.layers.uv.active; dl = bm.verts.layers.deform.active
tapada = lambda c: (.12 < c.z < 1.228 and abs(c.x) < .30) or .4 < abs(c.x) < .530
bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in fuera or (f.material_index == piel and all(tapada(v.co) for v in f.verts))], context='FACES')
muestra = min((l for f in bm.faces if f.material_index == piel for l in f.loops), key=lambda l: (l.vert.co - Vector((0, -.075, 1.245))).length); uv = muestra[uvl].uv.copy()
gi = {g.name: g.index for g in body.vertex_groups}; Z = np.linspace(1.262, 1.140, 14); T = np.radians(np.linspace(-62, 62, 17)); zz = [1.10, 1.15, 1.20, 1.24, 1.262]; F, A = np.interp(Z, zz, [-.119, -.121, -.102, -.0785, -.0670]), np.interp(Z, zz, [.107, .110, .108, .092, .082])
V = [[bm.verts.new((a * np.sin(t), .01 + (f - .01) * np.cos(t), z)) for t in T] for z, f, a in zip(Z, F, A)]
for z, L in zip(Z, V):
    k = float(np.clip((z - 1.10) / .09, 0, 1))
    for v in L: v[dl][gi['J_Bip_C_UpperChest']] = k; v[dl][gi['J_Bip_C_Chest']] = 1 - k
for a, b in zip(V[:-1], V[1:]):
    for i in range(len(a) - 1):
        f = bm.faces.new((a[i], b[i], b[i + 1], a[i + 1])); f.material_index = piel; f.smooth = True
        for l in f.loops: l[uvl].uv = uv
bm.to_mesh(body.data); bm.free(); body.data.update()
for i in sorted(fuera, reverse=True): body.data.materials.pop(index=i)
mini = arm.data.vrm_addon_extension.vrm1.meta.thumbnail_image
if mini and max(mini.size) > 512: mini.scale(512, 512); mini.pack()
for m in [m for m in bpy.data.materials if not m.users]: bpy.data.materials.remove(m)
bpy.ops.export_scene.vrm(filepath=SALIDA, armature_object_name=arm.name); print('LISTA', round(os.path.getsize(SALIDA) / 1e6, 1), 'MB')
