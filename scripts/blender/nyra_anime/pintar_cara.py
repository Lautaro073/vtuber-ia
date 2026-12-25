"""Pinta la cara de NYRA (piel, iris, blanco, boca, tinta y cuello) sobre los mapas que armar.py sacó de la malla.

  python pintar_cara.py <carpeta> [piel|iris|resto]
"""
import sys
import numpy as np, cv2
from PIL import Image
out, parte = sys.argv[1:3]
D = np.load(f'{out}/mapas.npz')
def leer(p): return np.array(Image.open(f'{out}/base_{p}.png').convert('RGBA')).astype(np.float32)
def guardar(a, n): Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA').save(f'{out}/{n}')
def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mez(c, col, a): return c * (1 - a[..., None]) + np.array(col, np.float32) * a[..., None]

# ---------------- piel de la cara
if parte == 'piel':
    PIEL = (242, 212, 205); SOMBRA = (.93, .835, .85)
    pos, msk = D['pos'], D['msk']
    X, Y, Z = (pos[..., i] * 1000 for i in range(3)); Z = Z - 1400  # mm
    viejo = leer('face_skin'); alfa = viejo[..., 3:4]
    v0, u0 = (np.mgrid[0:2048, 0:2048] + .5) / 2048  # las orejas son las cuatro islas de las esquinas
    orejas = ((v0 < .16) & (np.abs(u0 - .5) > .26)) | ((v0 > .87) & (np.abs(u0 - .5) > .285))
    c = np.where(orejas[..., None], viejo[..., :3], np.array(PIEL, np.float32))
    bu, bl = D['bu'] * 1000, D['bl'] * 1000; bu[:, 2] -= 1400; bl[:, 2] -= 1400
    bz = float(np.interp(0, bu[:, 0], bu[:, 2]))
    # rubor: mancha suave y rayitas finas en diagonal, como en la referencia (misma dirección en las dos mejillas)
    ub = {k: D[f'rim_{k}_lo'] * 1000 for k in 'LR'}
    for k, s in (('L', 1), ('R', -1)):
        lo = ub[k]; cx = float(lo[:, 0].mean()) + s * 3; cz = float(lo[:, 2].min()) - 1400 - 8.5
        a = np.exp(-(((X - cx) / 17) ** 2 + ((Z - cz) / 7.5) ** 2) * 1.1)
        c = mez(c, (236, 158, 164), a * .52 * (Y < 0))
        for j in range(12):
            lx = cx + (j - 5.5) * 2.75; L = (6.6 + 1.6 * np.cos((j - 5.5) * .55)) * (.8 if j % 3 == 1 else 1)
            u = np.array([.66, .751]); px, pz = X - lx, Z - (cz - .8 + (j % 2) * .6)
            al, ac = px * u[0] + pz * u[1], np.abs(-px * u[1] + pz * u[0])
            g = .25 * np.sqrt(np.clip(1 - (al / L) ** 2, 0, 1))
            c = mez(c, (204, 104, 118), (1 - ss(ac, g - .06, g + .10)) * (np.abs(al) < L) * .62 * (Y < 0))
    # puente de la nariz: rubor apenas
    c = mez(c, (238, 172, 174), np.exp(-((X / 13) ** 2 + ((Z - 24) / 5.5) ** 2)) * .30 * (Y < -40))
    # nariz: gota de luz y trazo corto de sombra
    ny = np.where(msk & (np.abs(X) < 1.5) & (Z > -5) & (Z < 25), Y, 0); tip = np.unravel_index(np.argmin(ny), ny.shape); tz = float(Z[tip]); print('punta de la nariz z', tz, 'boca z', bz)
    g = np.hypot((X + .3) / np.where(Z > tz + 3.2, 1.3 * np.clip(1 - (Z - tz - 3.2) / 6.0, .02, 1), 1.3), (Z - tz - 3.2) / np.where(Z > tz + 3.2, 6.0, 1.9))
    c = mez(c, (255, 250, 247), (1 - ss(g, .82, 1.0)) * (Y < -60))
    al = Z - (tz - 2.2); c = mez(c, (112, 56, 68), (1 - ss(np.abs(X - .55 - al * .10) - .42 * np.clip(1 - (al / 2.5) ** 2, 0, 1), -.05, .16)) * (np.abs(al) < 2.5) * (Y < -60))
    # labio de abajo: brillo y sombrita
    c = mez(c, (226, 160, 164), np.exp(-((X / 6.5) ** 2 + ((Z - bz + 2.2) / 1.7) ** 2)) * .42 * (Y < -40))
    c = mez(c, (255, 238, 234), (1 - ss(np.hypot((X + .4) / 2.4, (Z - bz + 2.3) / .55), .6, 1.0)) * .85 * (Y < -40))
    c = mez(c, (218, 160, 162), np.exp(-((X / 4.2) ** 2 + ((Z - bz + 6.2) / 1.1) ** 2)) * .45 * (Y < -40))
    # párpado: sombra suave entre el delineado y el pliegue
    for k in 'LR':
        up = D[f'rim_{k}_up'] * 1000; o = np.argsort(up[:, 0]); zl = np.interp(X, up[o, 0], up[o, 2] - 1400, left=-99, right=-99)
        d = Z - zl; dentro = (X > up[:, 0].min()) & (X < up[:, 0].max())
        c = mez(c, (224, 164, 168), np.where(dentro & (d > -1) & (d < 9), 1 - ss(d, 3.5, 8.0), 0) * .55 * (Y < 0))
    # sombra del pelo sobre la cara: borde duro
    sh = cv2.resize(cv2.GaussianBlur(D['sh'], (0, 0), 1.6), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    sh = ss(sh, .42, .58) * (~orejas) * (.30 + .70 * ss(Z, -2, 16))  # hacia la mandíbula se aclara: ahí el pelo se mueve y la sombra pintada no lo sigue
    c = c * (1 - sh[..., None] * (1 - np.array(SOMBRA, np.float32)))
    # lunar
    c = mez(c, (34, 18, 26), 1 - ss(np.hypot(X - 16.8, Z - (bz - 5.8)), .95, 1.2))
    fondo = np.array(PIEL, np.float32); c = np.where(msk[..., None], c, fondo)
    guardar(np.dstack([c, alfa]), 'face.png')

# ---------------- iris (2048x1024, dos ojos)
if parte == 'iris':
    W, H = 2048, 1024; v, u = np.mgrid[0:H, 0:W].astype(np.float32); u = (u + .5) / W; v = (v + .5) / H
    ir = np.zeros((H, W, 4), np.float32); im = cv2.resize(D['imsk'].astype(np.float32), (W, H)) ; ip = cv2.resize(D['ipos'], (W, H))
    RU, RV, VC = .1105, .2560, .508
    for uc, k in ((.25, 'L' if D['ipos'][int(.5 * 1024), int(.25 * 1024), 0] > 0 else 'R'), (.75, 'L' if D['ipos'][int(.5 * 1024), int(.75 * 1024), 0] > 0 else 'R')):
        m = np.abs(u - uc) < .25
        a, b = (u - uc) / RU, -(v - VC) / RV            # a: derecha, b: arriba, en radios del iris
        r = np.hypot(a, b); th = np.arctan2(b, a)
        q = ss(b, -.95, .85)[..., None]                  # 0 abajo, 1 arriba
        col = np.array((190, 202, 176), np.float32) * (1 - q) + np.array((88, 95, 104), np.float32) * q
        col = col + (np.sin(th * 23 + np.sin(th * 7) * 1.6) * 9 * ss(r, .35, .75) * (1 - ss(r, .86, .95)))[..., None]
        col = mez(col, (106, 116, 118), (1 - ss(np.abs(r - .46), .03, .07)) * .75)
        col = mez(col, (226, 232, 206), (1 - ss(np.hypot(a / .66, (b + .60) / .27), .55, 1)) * .75 * (r < .92))
        col = mez(col, (44, 36, 52), ss(r + .06 * ss(b, 0, .8), .84, .90))
        col = mez(col, (20, 13, 24), 1 - ss(np.hypot(a / .205, (b - .02) / .315), .90, 1.02))
        # sombra del párpado sobre el iris (borde duro)
        up = D[f'rim_{k}_up'] * 1000; o = np.argsort(up[:, 0]); lid = np.interp(ip[..., 0] * 1000, up[o, 0], up[o, 2])
        col = col * (1 - .42 * ss(ip[..., 2] * 1000 - lid, -4.6, -4.0)[..., None])
        for hx, hy, rx, ry, g in ((-.40, .30, .19, .115, .28), (.06, .37, .075, .12, 0), (-.50, -.34, .17, .035, .55), (.42, -.42, .07, .05, 0)):
            da, db = a - hx, b - hy; ca, sa = np.cos(g), np.sin(g)
            col = mez(col, (255, 255, 255), 1 - ss(np.hypot((da * ca + db * sa) / rx, (-da * sa + db * ca) / ry), .86, 1.0))
        al = (1 - ss(r, .985, 1.005)) * 255
        ir[m] = np.dstack([col, al])[m]
    guardar(ir, 'iris.png')

# ---------------- blanco del ojo: sombra dura bajo el párpado
if parte == 'resto':
    w = leer('eye_white'); wp = D['wpos'] * 1000; w = cv2.resize(w, (1024, 1024)); col = np.zeros((1024, 1024, 3), np.float32) + np.array((243, 237, 242), np.float32)
    for k, s in (('L', 1), ('R', -1)):
        up = D[f'rim_{k}_up'] * 1000; o = np.argsort(up[:, 0]); lid = np.interp(wp[..., 0], up[o, 0], up[o, 2]); m = np.sign(wp[..., 0]) == s
        lo = D[f'rim_{k}_lo'] * 1000; esq = ss(np.abs(wp[..., 0]), np.abs(lo[:, 0]).max() - 7, np.abs(lo[:, 0]).max())
        sh_ = np.clip(ss(wp[..., 2] - lid, -4.9, -4.2) + esq * .6, 0, 1) * m
        col = mez(col, (186, 170, 196), sh_ * .85)
    guardar(np.dstack([col, w[..., 3]]), 'white.png')

# ---------------- boca y paleta de tinta
if parte == 'resto':
    b = np.zeros((512, 512, 4), np.float32); b[..., 3] = 255
    b[256:, :, :3] = (96, 34, 48); b[:256, 256:, :3] = (214, 108, 116); b[:256, :256, :3] = (251, 246, 248); b[-16:, -16:, :3] = (78, 32, 46)
    guardar(b, 'mouth.png')
    pal = [(22, 14, 26), (126, 72, 88), (84, 46, 60), (90, 66, 104)]
    i = np.zeros((16, 128, 4), np.float32); i[..., 3] = 255
    for j, p in enumerate(pal): i[:, j * 16:(j + 1) * 16, :3] = p
    guardar(i, 'face_ink.png')

# ---------------- cuello: sombra del mentón
if parte == 'resto':
    cu = leer('body_skin'); bs = ss(cv2.GaussianBlur(D['bs'], (0, 0), 2.0), .42, .58)[..., None]
    cu[..., :3] *= 1 - bs * (1 - np.array((.80, .60, .68), np.float32)); guardar(cu, 'body.png')
