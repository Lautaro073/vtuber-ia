"""NYRA más anime: misma chica, mismo pelo y misma ropa, redibujados como en las hojas de referencia.

  blender --background --python armar.py -- <base.vrm> <salida.vrm> [carpeta_de_trabajo]

La base es el modelo del commit 0bfb4d2 (git show 0bfb4d2:public/avatar3d/NYRA.vrm). Usa el Python del sistema (numpy, cv2 y
PIL) para pintar las texturas; tarda cerca de un minuto.
  cara.py   ojos, delineado, cejas y boca de malla, y todas las expresiones y visemas
  pelo.py   la forma no se toca: reparte los mechones en un atlas dibujado; cabeza un 5 % más grande
  ropa.py   malla suavizada, volumen en los pliegues y auriculares con brillos
"""
import os
import subprocess
import sys
import tempfile
import time

import bpy
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.dont_write_bytecode = True
import cara
import mapas
import pelo
import ropa

arg = sys.argv[sys.argv.index('--') + 1:]
BASE, SALIDA = arg[:2]; TEX = arg[2] if len(arg) > 2 else tempfile.mkdtemp(prefix='nyra_anime_'); T0 = time.time()
os.makedirs(TEX, exist_ok=True)


def pintar(guion, *partes):
    return [subprocess.Popen(['python', f'{AQUI}/{guion}', TEX, q], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for q in partes]


def esperar(ps):
    for p in ps:
        s = p.communicate()[0]
        if p.returncode: raise SystemExit('No se pudo pintar:\n' + s[-2000:])


def mtoon(clave):
    g = next(m for m in bpy.data.materials if clave in m.name and m.name.startswith('N00')).vrm_addon_extension.mtoon1
    return g, g.extensions.vrmc_materials_mtoon


def poner(destino, archivo, dato=False):
    im = bpy.data.images.load(f'{TEX}/{archivo}', check_existing=True); im.pack(); destino.index.source = im
    if dato: im.colorspace_settings.name = 'Non-Color'


def lit_sombra(clave, lit, sombra=None):
    g, t = mtoon(clave); poner(g.pbr_metallic_roughness.base_color_texture, lit); poner(t.shade_multiply_texture, sombra or lit); return g, t


def estilo(t, contorno, color, corte, sombra=(1, 1, 1)):
    t.shade_color_factor = sombra; t.shading_toony_factor = .95; t.shading_shift_factor = corte; t.parametric_rim_color_factor = (0, 0, 0)
    t.outline_width_mode = 'worldCoordinates'; t.outline_width_factor = contorno; t.outline_color_factor = color; t.outline_lighting_mix_factor = 0


for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.import_scene.vrm(filepath=BASE)
obj = {n: next(o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith(n)) for n in ('Face', 'Hair', 'Body', 'Accessories')}
arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
for clave, n in (('Face_00_SKIN', 'face_skin'), ('EyeWhite', 'eye_white'), ('Body_00_SKIN', 'body_skin')):
    open(f'{TEX}/base_{n}.png', 'wb').write(mtoon(clave)[0].pbr_metallic_roughness.base_color_texture.index.source.packed_file.data)
otras = pintar('pintar_pelo.py', 'outer', 'inner', 'streak', 'crown') + pintar('pintar_ropa.py', 'tops', 'bottoms', 'accesorios')

# cara
R = cara.rehacer_cara(obj['Face'])
mapas.guardar(f'{TEX}/mapas.npz', obj['Face'], obj['Hair'], obj['Body'], R)
esperar(pintar('pintar_cara.py', 'piel', 'iris', 'resto') + otras)
for clave, f in (('FaceEyeline', 'face_ink.png'), ('FaceBrow', 'face_ink.png'), ('FaceMouth', 'mouth.png')):
    g, t = lit_sombra(clave, f); g.double_sided = True; t.shade_color_factor = (1, 1, 1); t.matcap_factor = (0, 0, 0); t.parametric_rim_lift_factor = 0
    if clave != 'FaceMouth': g.alpha_mode = 'OPAQUE'; t.render_queue_offset_number = 0
for clave, f in (('EyeIris', 'iris.png'), ('EyeWhite', 'white.png'), ('Face_00_SKIN', 'face.png'), ('Body_00_SKIN', 'body.png')): lit_sombra(clave, f)

# pelo
pelo.agrandar_cabeza(arm, [obj['Face'], obj['Hair'], obj['Body']], 1.05)
pelo.repartir(obj['Hair'], TEX)
pelo.acomodar(obj['Hair'], obj['Accessories'])
for clave, n, tinta in (('HAIR_01', 'outer', (.055, .030, .075)), ('HAIR_04', 'inner', (.050, .028, .068)), ('HAIR_STREAK', 'streak', (.060, .050, .060)), ('HAIR_CROWN', 'crown', (.055, .030, .075))):
    g, t = lit_sombra(clave, f'hair_{n}_lit.png', f'hair_{n}_shade.png'); g.normal_texture.index.source = None
    poner(t.outline_width_multiply_texture, 'hair_contorno.png', True); estilo(t, .00075, tinta, -.02)
for s in arm.data.vrm_addon_extension.spring_bone1.springs:  # los cordones no tenían freno: quedaban rebotando
    if s.vrm_name == 'HoodString':
        for j in s.joints: j.drag_force = .38

# ropa
ropa.rehacer_ropa(obj['Body'], TEX); ropa.uv_auriculares(obj['Accessories'])
TINTA = (.012, .005, .018)
for clave, n in (('Tops_01', 'tops'), ('Bottoms_01', 'bottoms')): estilo(lit_sombra(clave, f'{n}_lit.png', f'{n}_shade.png')[1], .0012, TINTA, -.05)
poner(mtoon('Tops_01')[1].outline_width_multiply_texture, 'tops_contorno.png', True)
estilo(lit_sombra('Headphones', 'auris.png')[1], .0010, TINTA, -.05, (.62, .58, .70)); estilo(lit_sombra('Shoes_01', 'zapatillas.png')[1], .0010, TINTA, -.05, (.70, .62, .76))

for m in bpy.data.materials:  # sin mipmaps los trazos finos se veían punteados de lejos
    g = m.vrm_addon_extension.mtoon1; t = g.extensions.vrmc_materials_mtoon
    for d in (g.pbr_metallic_roughness.base_color_texture, t.shade_multiply_texture, t.outline_width_multiply_texture):
        if d.index.source: d.index.sampler.min_filter = 'LINEAR_MIPMAP_LINEAR'
bpy.ops.export_scene.vrm(filepath=SALIDA, armature_object_name=arm.name)
print('NYRA lista:', SALIDA, round(os.path.getsize(SALIDA) / 1e6, 1), 'MB en', round(time.time() - T0), 's')
