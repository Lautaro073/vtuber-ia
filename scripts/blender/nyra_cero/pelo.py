"""Pelo de NYRA. Tres maneras de definir un mechón:

* Los de adelante están calcados del retrato: puntos (x, y, ancho) en px, de la raíz a la punta. La profundidad sale de la
  superficie del peinado, más `alza` en mm hacia afuera (un número o uno por punto), o de `y=[...]` en mm. `atras` corre la
  punta esos mm hacia la nuca, para que de costado también se vea como mechón y no de punta.
* Costados y nuca, calcados igual pero de la hoja de seis vistas. Encima de los gruesos salen los medianos y los finos (ACOMPANAN).
* El relleno, por capas: nace en el remolino, corre pegado a la masa de pelo hasta una dirección (azimut, elevación) y ahí se
  despega. Tapa lo que se vería entre mechón y mechón.

Opciones comunes: desde / abre = dónde se despega y dónde se separa de sus hermanos, lima=(desde, hasta) del largo, crema=1 (lima lavada), hondo=0..1 (capa de abajo, oscura).
"""
import numpy as np
from cara import spline, suave

C0 = np.array([0, .045, 1.470])  # centro de la masa de pelo
RADIOS = np.array([.167, .143, .163])
YM = 0.050  # y del ancho máximo
I = np.interp
# Masa de pelo sin contar puntas sueltas: z, medio ancho (de la hoja de frente), atrás. Coronilla y nuca van más bajas y
# más pegadas que en las hojas, a pedido: con el volumen dibujado, en 3D la cabeza parecía de alien
MASA = np.array([
    [1.300, .112, .148], [1.330, .130, .160], [1.350, .144, .167], [1.370, .154, .173], [1.390, .161, .178], [1.410, .165, .182], [1.430, .167, .184], [1.450, .167, .185], [1.470, .164, .184],
    [1.490, .160, .181], [1.510, .154, .176], [1.530, .147, .168], [1.550, .137, .158], [1.570, .125, .145], [1.590, .109, .127], [1.605, .092, .109], [1.615, .075, .092], [1.623, .054, .072], [1.629, .030, .050], [1.633, .008, .028]])
_y0 = lambda z: I(z, [1.300, 1.435, 1.443, 1.457, 1.472, 1.491, 1.510, 1.529, 1.5485, 1.563, 1.577, 1.588, 1.600, 1.612, 1.625, 1.635, 1.645, 1.670],
                  [-.080, -.081, -.081, -.082, -.084, -.087, -.089, -.091, -.090, -.083, -.074, -.064, -.052, -.038, -.016, .008, .035, .060])  # medido en los dos perfiles: el flequillo arranca hacia adelante y recién después cae
_DX, _DY = np.array([0, .02, .04, .05, .06, .07, .08, .09, .10, .12, .15, .17, .20, .25]), np.array([0, .002, .008, .012, .018, .026, .040, .062, .086, .107, .128, .142, .150, .152])
_VOL = lambda z: I(z, [1.435, 1.472, 1.510, 1.5485, 1.588, 1.625, 1.645], [.003, .011, .017, .017, .016, .008, .002])  # volumen extra del flequillo, a pedido: calcado del perfil parecía pegado a la frente
frente_y = lambda x, z: _y0(z) - _VOL(z) * (1 - suave((np.abs(x) - .035) / .05)) + I(np.abs(x), _DX, _DY) * I(z, [1.53, 1.585], [1.0, 0.6])  # superficie de adelante: flequillo al medio, se retira a los costados


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def direccion(az, el):
    """az 0 = frente, + = su izquierda, 180 = nuca. En grados."""
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e) * np.ones_like(a)], -1)


def normal(P):
    """Hacia afuera de la masa de pelo, como si fuera un huevo liso: da los marcos y el sombreado."""
    return unit((P - C0) / RADIOS ** 2)


def _tabla():
    """Radio de la masa de pelo en cada dirección, suavizado."""
    d = direccion(*np.meshgrid(np.arange(-180, 181, 4.), np.arange(-72, 91, 3.)))
    lo, hi = np.full(d.shape[:2], .02), np.full(d.shape[:2], .32)
    for _ in range(28):
        r = (lo + hi) / 2
        x, y, z = np.moveaxis(C0 + d * r[..., None], -1, 0)
        a, b = I(z, MASA[:, 0], MASA[:, 1]), I(z, MASA[:, 0], MASA[:, 2]) - YM
        den = (z < MASA[-1, 0]) & (np.abs(x) < a) & np.where(y > YM, (x / a) ** 2 + ((y - YM) / b) ** 2 < 1, y > frente_y(x, z))
        lo, hi = np.where(den, r, lo), np.where(den, hi, r)
    for _ in range(3):
        r = (np.roll(r[:, :-1], 1, 1) + 2 * r[:, :-1] + np.roll(r[:, :-1], -1, 1)) / 4
        r = np.concatenate([r, r[:, :1]], 1)
        q = np.pad(r, ((1, 1), (0, 0)), 'edge')
        r = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        r[-1] = r[-1].mean()
    return r


_R = _tabla()


def radio(d):
    az, el = np.degrees(np.arctan2(d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    u, v = (az + 180) / 4, np.clip((el + 72) / 3, 0, _R.shape[0] - 1.001)
    i, j = np.minimum(u.astype(int), _R.shape[1] - 2), v.astype(int)
    f, g = u - i, v - j
    return (_R[j, i] * (1 - f) + _R[j, i + 1] * f) * (1 - g) + (_R[j + 1, i] * (1 - f) + _R[j + 1, i + 1] * f) * g


M = []  # mechones calcados: (nombre, vista, puntos, alza, opciones)
K = []  # mechones por capas


def m(nom, vista, pts, alza=0, **o):
    M.append((nom, vista, np.array(pts, float), alza, o))


def capa(nom, az, el, ancho, hijos=3, alza=0, gancho=100, giro=0, **o):
    """az, el: hasta dónde corre pegado a la masa de pelo (grados); ancho en mm. Después la punta dobla `gancho` grados hacia
    afuera (negativo: hacia adentro) y `giro` grados de costado, como un rulo que se despega. `gancho` va por punta, de la de
    más arriba a la de más abajo; un número solo vale para todas."""
    K.append(dict(nom=nom, az=az, el=el, ancho=ancho, hijos=hijos, alza=alza, gancho=gancho, giro=giro, o=o))


# --- Flequillo: sale del remolino (653, 178) ----------------------------------------------------------------------
m('c1', 'F', [(650, 178, 6), (622, 190, 14), (600, 222, 20), (587, 262, 22), (580, 310, 20), (579, 360, 18), (582, 398, 17), (588, 425, 10), (597, 447, 0)], 2, cam=.5, grueso=1.4)
m('c2', 'F', [(640, 185, 8), (612, 225, 20), (598, 285, 26), (596, 340, 28), (601, 390, 28), (611, 430, 26), (624, 465, 13), (644, 492, 0)], [1, 1, 0, -2, -5, -6, -5, -3], cam=.5, grueso=1.4)
m('c3', 'F', [(651, 178, 8), (628, 196, 22), (613, 235, 38), (606, 285, 50), (608, 335, 58), (617, 380, 58), (630, 420, 48), (645, 455, 32), (667, 482, 14), (697, 498, 0)], [10, 10, 8, 6, 5, 5, 5, 5, 5, 5], cam=.5, grueso=1.4)
m('c4', 'F', [(648, 176, 4), (622, 192, 7), (607, 225, 8), (602, 265, 8), (604, 300, 9), (618, 335, 11), (642, 370, 11), (667, 398, 9), (698, 426, 0)], 13, cam=.5)
m('c5a', 'F', [(653, 178, 6), (636, 200, 20), (626, 245, 34), (626, 300, 40), (636, 350, 38), (655, 395, 28), (680, 430, 14), (704, 456, 0)], 1, cam=.5, grueso=1.4)
m('c5b', 'F', [(656, 178, 6), (660, 205, 18), (662, 250, 28), (661, 300, 30), (663, 350, 28), (670, 395, 20), (684, 428, 12), (703, 455, 0)], -2, cam=.5, grueso=1.4)
m('c6', 'F', [(658, 178, 6), (672, 205, 22), (684, 250, 30), (694, 300, 27), (707, 345, 20), (717, 385, 13), (715, 420, 11), (702, 458, 0)], 2, cam=.25)
m('c7', 'F', [(660, 176, 6), (686, 198, 24), (715, 232, 40), (735, 285, 48), (752, 335, 48), (768, 378, 42), (782, 412, 22), (790, 436, 0)], -1, cam=.25)
m('c8', 'F', [(662, 174, 6), (697, 198, 24), (738, 228, 36), (764, 280, 42), (780, 330, 40), (791, 375, 34), (799, 410, 20), (806, 441, 0)], [-7, -7, -7, -6, -3, 0, 0, 0], hondo=.25, cam=.25)
m('l1', 'F', [(648, 178, 6), (610, 194, 18), (580, 228, 28), (560, 272, 30), (543, 315, 26), (531, 355, 18), (526, 390, 12), (529, 414, 8), (535, 434, 0)], 1, cam=.25)
m('l2', 'F', [(646, 180, 6), (600, 204, 22), (560, 245, 32), (533, 295, 32), (516, 345, 22), (507, 385, 10), (503, 412, 0)], [-8, -8, -7, -5, -2, 0, 1], hondo=.35, cam=.25)
# --- Enmarcan la cara: su derecha (con la mecha lima) y su izquierda. Caen derechos por la sien, como en las hojas de
# perfil: pegados a la cara rodeaban el ojo en "C" y se notaba forzado --------------------------------------------------
m('s1', 'F', [(646, 174, 6), (605, 180, 18), (560, 212, 32), (527, 262, 38), (505, 315, 35), (490, 365, 30), (484, 415, 26), (487, 460, 23), (499, 495, 17), (518, 521, 9), (541, 536, 0)], y=[-70, -76, -74, -68, -60, -52, -47, -46, -52, -61, -69], lima=(.55, .85), cam=.35, gordo=1.85)
m('s2b', 'F', [(650, 166, 6), (604, 152, 20), (556, 166, 34), (515, 207, 44), (480, 264, 50), (457, 322, 48), (444, 376, 44), (441, 430, 40), (450, 475, 38), (470, 515, 30), (505, 545, 16), (546, 554, 0)], y=[-66, -70, -68, -64, -57, -44, -36, -34, -38, -48, -61, -71], lima=(.55, .80), cam=.35, gordo=1.6)
m('ps1', 'F', [(648, 170, 6), (594, 174, 20), (546, 206, 34), (506, 262, 42), (486, 320, 42), (476, 375, 40), (473, 420, 36), (478, 465, 28), (490, 505, 16), (508, 534, 0)], y=[-60, -60, -56, -50, -42, -33, -29, -30, -38, -50], lima=(.60, .87), cam=0)
m('pe', 'X', [(-12, -12, 1605, 7), (-78, 12, 1571, 27), (-104, 33, 1526, 33), (-109, 40, 1482, 28), (-106, 41, 1437, 21), (-100, 38, 1393, 16), (-96, 34, 1357, 9), (-92, 26, 1333, 0)], lima=(.74, 1))
m('ll1', 'F', [(482, 300, 14), (467, 372, 32), (456, 450, 40), (455, 530, 42), (463, 600, 46), (476, 650, 40), (489, 695, 30), (491, 728, 20), (480, 755, 12), (461, 774, 0)], y=[-16, -15, -13, -11, -10, -11, -13, -14, -12, -7], lima=(.42, 1))
m('rl1', 'F', [(820, 300, 14), (836, 372, 32), (846, 450, 38), (849, 530, 38), (845, 600, 32), (838, 650, 20), (842, 690, 10), (858, 716, 0)], y=[-16, -15, -13, -11, -9, -8, -6, -2], lima=(.46, 1))  # lo mismo del otro lado: tapan el hueco delante de la oreja
m('ll2', 'F', [(447, 540, 12), (447, 620, 19), (455, 665, 18), (455, 695, 14), (441, 714, 9), (421, 723, 0)], y=[28, 30, 30, 29, 28, 28], lima=(0, 1))
m('ll3', 'F', [(430, 440, 16), (420, 530, 32), (405, 600, 34), (394, 645, 28), (397, 675, 20), (411, 695, 12), (436, 701, 0)], y=[30, 38, 42, 44, 43, 42, 40], lima=(.52, 1))
m('ll4', 'F', [(415, 560, 14), (395, 615, 16), (382, 650, 11), (381, 672, 6), (389, 684, 0)], y=[50, 52, 54, 54, 54], lima=(.3, 1))
m('ll5', 'F', [(480, 500, 14), (492, 575, 22), (507, 625, 23), (527, 660, 20), (548, 686, 12), (576, 693, 0)], y=[24, 26, 24, 17, 9, 3], lima=(.35, 1), hondo=.2)
m('ll6', 'F', [(487, 545, 8), (497, 600, 11), (519, 632, 8), (547, 645, 0)], y=[14, 14, 14, 14], lima=(.2, 1))
m('ll7', 'F', [(478, 640, 10), (492, 680, 10), (510, 704, 7), (536, 715, 0)], y=[22, 22, 22, 22], lima=(0, 1))
m('r1a', 'F', [(660, 168, 6), (699, 159, 28), (740, 181, 40), (776, 223, 48), (801, 276, 49), (817, 335, 43), (822, 395, 36), (821, 440, 31), (812, 485, 26), (795, 520, 19), (772, 543, 11), (747, 556, 0)], y=[-66, -66, -67, -64, -57, -50, -45, -44, -47, -54, -62, -70], cam=.35, gordo=1.6)
m('r1b', 'F', [(664, 160, 6), (706, 143, 16), (757, 160, 28), (801, 207, 36), (829, 265, 40), (846, 325, 38), (853, 385, 35), (853, 440, 34), (846, 500, 36), (833, 550, 40), (816, 600, 42), (801, 645, 32), (794, 680, 22), (804, 705, 13), (830, 720, 0)], y=[-62, -58, -52, -45, -38, -32, -29, -28, -29, -32, -37, -42, -44, -42, -36], lima=(.64, 1), cam=.35, gordo=1.6)
m('qr1', 'F', [(664, 166, 6), (712, 156, 24), (757, 190, 38), (792, 245, 46), (812, 305, 46), (822, 365, 44), (827, 420, 38), (825, 470, 28), (815, 512, 15), (800, 542, 0)], y=[-58, -52, -46, -40, -33, -28, -26, -28, -36, -48], cam=0)
m('qe', 'X', [(14, -7, 1606, 7), (68, 10, 1570, 26), (90, 23, 1529, 33), (95, 28, 1483, 28), (94, 28, 1437, 22), (92, 29, 1396, 14), (90, 28, 1359, 8), (88, 21, 1332, 0)], lima=(.70, 1))
m('r1c', 'F', [(838, 480, 12), (818, 550, 24), (798, 605, 24), (775, 645, 18), (754, 668, 11), (728, 680, 0)], -2, lima=(.25, 1))
m('r1d', 'F', [(806, 610, 12), (795, 655, 14), (787, 690, 12), (776, 706, 7), (757, 714, 0)], -10, lima=(0, 1))
m('r1e', 'F', [(866, 470, 12), (866, 540, 15), (853, 600, 15), (844, 640, 13), (831, 672, 9), (806, 694, 0)], -8, lima=(.45, 1))
# --- Costados que se ven de frente: calcados, apoyados en la masa de pelo y con la punta corrida hacia atrás ----------
m('s3', 'F', [(656, 160, 6), (614, 143, 20), (556, 143, 36), (502, 167, 44), (455, 210, 46), (410, 261, 44), (365, 303, 38), (320, 329, 28), (282, 340, 19), (250, 331, 11), (228, 305, 0)], 9, cam=.25, gordo=1.8, grueso=1.1, atras=92, cara=1.79)
m('s4', 'F', [(652, 160, 6), (592, 148, 18), (532, 180, 30), (484, 235, 38), (445, 297, 44), (405, 362, 46), (364, 417, 40), (321, 458, 30), (277, 485, 19), (240, 480, 11), (214, 455, 0)], 3, cam=.25, gordo=1.8, grueso=1.1, atras=88, cara=1.74)
m('s5', 'F', [(650, 158, 5), (585, 150, 16), (520, 195, 26), (470, 265, 34), (432, 335, 38), (400, 400, 38), (376, 455, 36), (362, 505, 31), (366, 542, 24), (386, 566, 16), (416, 577, 9), (448, 563, 0)], -3, cam=.25, gordo=1.5, grueso=1.1, atras=46)
m('s6', 'F', [(520, 210, 16), (470, 300, 28), (440, 390, 32), (425, 465, 32), (402, 535, 30), (373, 587, 22), (340, 619, 13), (308, 632, 8), (281, 612, 0)], -10, lima=(.78, 1), crema=1, atras=44, hunde=.034)
m('s6b', 'F', [(540, 200, 14), (490, 290, 30), (455, 380, 38), (430, 460, 40), (412, 530, 34), (398, 590, 18), (385, 640, 0)], -18, lima=(.84, 1), hondo=.6, atras=20)
m('s10', 'F', [(668, 142, 6), (636, 117, 20), (574, 109, 34), (505, 125, 42), (445, 165, 44), (398, 212, 42), (365, 260, 36), (347, 305, 28), (342, 350, 18), (352, 392, 0)], 3, cam=.25, gordo=1.7, grueso=1.1, atras=52, cara=1.43)
m('s11', 'F', [(674, 128, 6), (645, 98, 18), (590, 88, 30), (525, 100, 36), (465, 130, 38), (415, 172, 34), (378, 218, 26), (352, 262, 16), (338, 305, 0)], -7, cam=.25, gordo=1.7, grueso=1.1, atras=60, cara=1.3)
m('r2', 'F', [(662, 150, 6), (702, 131, 22), (756, 146, 32), (800, 191, 38), (836, 243, 40), (862, 300, 38), (885, 355, 34), (906, 400, 28), (933, 432, 20), (965, 446, 12), (1002, 439, 0)], 6, cam=.25, gordo=1.7, grueso=1.1, atras=84, cara=1.78)
m('r3', 'F', [(669, 134, 6), (714, 111, 26), (776, 127, 34), (826, 174, 36), (868, 231, 35), (905, 283, 32), (940, 319, 28), (975, 333, 23), (1005, 320, 13), (1022, 280, 0)], 4, cam=.25, gordo=1.75, grueso=1.1, atras=94, cara=1.82)
m('r4', 'F', [(700, 128, 8), (780, 141, 20), (845, 198, 30), (888, 264, 36), (921, 325, 38), (958, 374, 38), (996, 421, 31), (1022, 470, 21), (1031, 513, 13), (1022, 546, 8), (999, 565, 0)], 0, cam=.25, gordo=1.6, grueso=1.1, atras=74, cara=1.4)
m('r6', 'F', [(800, 180, 12), (860, 260, 24), (900, 330, 32), (930, 400, 34), (952, 460, 30), (965, 516, 0)], -6, hondo=.1, atras=16, hunde=.034)
m('r7', 'F', [(870, 400, 14), (890, 470, 30), (905, 535, 36), (905, 585, 34), (888, 620, 25), (868, 641, 14), (844, 653, 0)], -12, lima=(.42, 1), atras=14, hunde=.034)
m('r8', 'F', [(905, 500, 20), (912, 560, 32), (898, 620, 28), (880, 665, 20), (885, 692, 12), (916, 706, 0)], -16, lima=(.3, 1), hondo=.15, atras=16, hunde=.034)
m('r9', 'F', [(890, 400, 16), (920, 480, 26), (942, 545, 25), (948, 585, 18), (939, 615, 11), (917, 641, 0)], -10, lima=(.5, 1), atras=22, hunde=.034)
m('r10', 'F', [(905, 420, 20), (945, 500, 28), (976, 550, 24), (990, 590, 16), (983, 620, 10), (947, 632, 0)], -4, lima=(.6, 1), crema=1, atras=34, hunde=.034)
m('r11', 'F', [(915, 570, 16), (909, 625, 22), (914, 656, 20), (930, 676, 13), (947, 681, 8), (964, 672, 0)], -18, lima=(.2, 1), atras=24, hunde=.034)
# --- Remolino y rulos sueltos de la silueta -------------------------------------------------------------------------
m('raya', 'X', [(0, -74, 1564, 7), (1, -58, 1570, 11), (3, -38, 1577, 12), (7, -18, 1586, 12), (12, 4, 1593, 7)], hondo=1.25, gordo=1)  # fondo oscuro de la raya
m('ahoge', 'X', [(17, -2, 1598, 9), (20, 4, 1629, 18), (16, 22, 1651, 22), (4, 46, 1661, 20), (-17, 71, 1658, 15), (-40, 92, 1644, 11), (-58, 106, 1622, 6), (-70, 113, 1596, 0)], gordo=1.1, grueso=1.3)
m('cu1', 'F', [(640, 158, 5), (570, 156, 9), (505, 166, 12), (440, 162, 13), (385, 174, 13), (340, 205, 10), (308, 240, 7), (296, 275, 5), (301, 298, 0)], 0, y=[4, 30, 56, 74, 88, 98, 106, 110, 111], grueso=2.1, hunde=.010)
m('cu2', 'F', [(390, 325, 13), (335, 348, 13), (288, 368, 10), (259, 400, 7), (253, 430, 6), (266, 450, 3), (293, 455, 0)], -4, y=[92, 96, 101, 107, 115, 126, 141], grueso=2.4, hunde=.034)
m('cu3', 'F', [(400, 420, 13), (345, 472, 15), (301, 508, 14), (279, 545, 10), (283, 575, 7), (302, 595, 4), (333, 590, 0)], -6, y=[88, 92, 98, 106, 116, 128, 143], grueso=2.4, hunde=.034)
m('r13', 'F', [(668, 150, 5), (712, 134, 9), (760, 128, 12), (810, 145, 15), (862, 183, 16), (912, 217, 14), (946, 252, 9), (963, 284, 6), (964, 306, 0)], 2, y=[4, 22, 42, 60, 76, 89, 98, 104, 106], grueso=2.1, hunde=.010)
m('r14', 'F', [(930, 290, 10), (980, 338, 10), (1012, 374, 7), (1027, 410, 5), (1023, 441, 1)], -10, y=[92, 99, 108, 120, 137], grueso=2.4, hunde=.034)
m('r5', 'F', [(850, 300, 8), (885, 380, 13), (915, 440, 13), (945, 493, 12), (970, 525, 9), (995, 538, 7), (1017, 527, 4), (1026, 504, 0)], -8, y=[78, 86, 94, 102, 112, 123, 135, 148], grueso=2.4, hunde=.034)

# --- Nuca y costados: calcados de la hoja de seis vistas, en px de esa hoja -------------------------------------------
# 'N' mirando la nuca, 'D' su perfil derecho, 'I' el izquierdo. La profundidad es la de la masa de pelo más `alza` en mm hacia
# afuera por punto. `cima`: nace en el remolino y pasa por arriba de la cabeza; los otros salen de abajo de sus vecinos.
# 'S' alrededor de la cabeza: (azimut, elevación, mm hacia afuera de la masa, ancho en mm), para los que se escapan de la silueta.
# Los nombres con z son de la nuca, y las puntas lima; d e i, los costados.
# Pétalos del medio: se cruzan abajo
m('zc', 'N', [(214, 690, 24), (218, 715, 50), (220, 745, 66), (221, 775, 62), (222, 798, 49), (220, 815, 33), (214, 829, 16), (199, 837, 0)], [-1, -1, -1, 0, 4, 11, 22, 38], cima=1)
m('za', 'N', [(203, 686, 9), (187, 700, 22), (173, 722, 30), (168, 750, 35), (169, 780, 35), (175, 808, 31), (187, 830, 24), (204, 845, 14), (226, 850, 0)], [0, 0, 0, 1, 2, 4, 9, 19, 35], cima=1)
m('zb', 'N', [(222, 686, 9), (243, 702, 22), (260, 725, 30), (268, 752, 32), (269, 782, 32), (263, 808, 29), (251, 830, 24), (236, 845, 14), (218, 846, 0)], [0, 0, 0, 1, 2, 5, 12, 29, 52], cima=1)
m('zd', 'N', [(197, 680, 8), (170, 695, 20), (150, 722, 27), (139, 755, 30), (135, 790, 29), (137, 820, 26), (145, 845, 21), (157, 865, 12), (175, 878, 0)], [-3, -4, -4, -3, -2, 0, 6, 16, 31], cima=1)
m('ze', 'N', [(230, 676, 8), (258, 692, 20), (280, 718, 27), (293, 752, 30), (296, 785, 28), (293, 815, 25), (285, 838, 19), (273, 853, 11), (255, 861, 0)], [-3, -4, -4, -3, -2, 1, 9, 21, 39], cima=1)
m('zf', 'N', [(190, 672, 8), (160, 684, 19), (132, 710, 27), (114, 745, 31), (103, 785, 31), (99, 825, 28), (99, 860, 23), (106, 886, 14), (123, 903, 0)], [-5, -6, -6, -5, -4, -2, 1, 7, 17], cima=1)
m('zg', 'N', [(238, 668, 8), (270, 680, 19), (298, 706, 27), (316, 742, 31), (326, 782, 30), (330, 822, 27), (329, 858, 23), (322, 885, 17), (311, 903, 10), (295, 914, 0)], [-5, -6, -6, -5, -4, -2, 0, 4, 11, 21], cima=1)
# Los que se escapan de la silueta y levantan la punta
m('zl1', 'S', [(172, 84, -4, 9), (148, 71, 1, 20), (136, 58, 2, 28), (127, 46, 3, 30), (121, 35, 6, 27), (118, 27, 16, 21), (118, 23, 35, 14), (120, 24, 58, 7), (125, 30, 84, 0)])
m('zl2', 'S', [(136, 60, -6, 9), (127, 43, -3, 25), (121, 28, -1, 32), (117, 15, 1, 31), (115, 5, 6, 25), (115, -2, 16, 16), (116, -3, 30, 7), (119, 1, 45, 0)])
m('zr1', 'S', [(-172, 84, -5, 9), (-156, 68, -3, 20), (-146, 54, -3, 28), (-137, 43, 0, 28), (-131, 35, 7, 23), (-128, 29, 22, 15), (-129, 27, 46, 8), (-133, 32, 76, 0)])
m('zr3', 'S', [(-138, 60, -6, 9), (-129, 44, -3, 25), (-123, 30, -1, 32), (-119, 18, 1, 31), (-118, 8, 6, 24), (-119, 1, 16, 15), (-121, 0, 30, 7), (-125, 5, 46, 0)])
# Los de abajo, que asoman entre los pétalos
m('zh', 'N', [(178, 800, 20), (190, 835, 30), (198, 865, 29), (200, 888, 23), (193, 907, 15), (180, 919, 7), (161, 925, 0)], [-5, -5, -4, -1, 4, 12, 22])
m('zi', 'N', [(262, 800, 18), (256, 835, 28), (254, 862, 27), (258, 885, 23), (268, 904, 15), (280, 916, 7), (293, 922, 0)], [-5, -5, -4, -1, 4, 12, 22])
m('zk', 'N', [(128, 790, 18), (116, 835, 28), (112, 868, 28), (116, 893, 23), (128, 912, 15), (145, 923, 7), (166, 927, 0)], [-6, -6, -5, -2, 2, 9, 18], lima=(.66, 1), crema=1)
m('zj', 'N', [(306, 800, 16), (311, 845, 26), (309, 880, 26), (301, 905, 18), (289, 922, 9), (272, 931, 0)], [-6, -6, -5, -1, 6, 16], lima=(.70, 1), crema=1)
m('zm', 'N', [(92, 825, 12), (80, 866, 17), (76, 898, 13), (83, 921, 7), (98, 932, 0)], [-7, -6, -4, -2, 0], lima=(.62, 1), crema=1)
m('zn', 'N', [(345, 830, 12), (353, 868, 17), (353, 896, 12), (346, 915, 6), (331, 924, 0)], [-7, -6, -4, -2, 0], lima=(.62, 1), crema=1)
# Puntas lima de la nuca: cada una con su curva, como llamitas
for nom, pts, al in (
        ('y1', [(112, 845, 14), (107, 895, 23), (103, 925, 20), (93, 943, 11), (72, 951, 0)], [-13, -11, -8, -3, 6]),
        ('y2', [(94, 890, 12), (91, 932, 16), (93, 957, 10), (107, 976, 0)], [-15, -13, -9, -5]),
        ('y3', [(140, 850, 16), (146, 905, 27), (148, 935, 25), (143, 957, 18), (132, 972, 9), (116, 977, 0)], [-14, -12, -8, -2, 7, 19]),
        ('y4', [(168, 850, 18), (172, 905, 31), (177, 935, 29), (175, 960, 21), (163, 977, 11), (143, 985, 0)], [-14, -12, -7, 0, 11, 26]),
        ('y5', [(226, 850, 18), (224, 905, 31), (212, 938, 31), (204, 963, 21), (207, 982, 10), (217, 998, 0)], [-14, -12, -7, 1, 13, 31]),
        ('y6', [(240, 850, 18), (244, 905, 29), (248, 935, 28), (253, 960, 20), (263, 976, 10), (280, 982, 0)], [-16, -14, -10, -4, 5, 17]),
        ('y7', [(292, 850, 18), (289, 905, 31), (288, 935, 30), (293, 960, 20), (302, 974, 10), (318, 979, 0)], [-14, -12, -7, 0, 11, 25]),
        ('y8', [(322, 845, 16), (322, 895, 25), (330, 922, 21), (345, 940, 11), (369, 943, 0)], [-13, -11, -8, -3, 6]),
        ('y9', [(338, 885, 10), (340, 930, 16), (339, 955, 12), (332, 970, 6), (318, 977, 0)], [-15, -13, -9, -6, -4])):
    m(nom, 'N', pts, al, lima=(.46, 1))
# Su costado derecho y el izquierdo: caen de la mitad de la cabeza y se dan vuelta detrás de la oreja
m('d1', 'D', [(1078, 72, 10), (1040, 92, 24), (1006, 128, 34), (978, 172, 37), (956, 222, 36), (945, 266, 35), (945, 300, 30), (954, 322, 20), (972, 336, 10), (998, 341, 0)], [-3, -4, -4, -3, -2, -1, 0, 4, 8, 14], cima=1)
m('d2', 'D', [(1062, 62, 10), (1012, 82, 24), (968, 122, 32), (940, 168, 33), (923, 215, 31), (914, 262, 29), (912, 306, 25), (919, 333, 16), (932, 346, 7), (951, 348, 0)], [-6, -7, -7, -6, -5, -4, -2, 1, 7, 13], cima=1)
m('d6', 'D', [(1098, 96, 10), (1082, 130, 24), (1066, 170, 34), (1054, 212, 35), (1047, 254, 32), (1048, 290, 24), (1059, 316, 13), (1080, 331, 0)], [-14, -15, -15, -15, -14, -12, -7, -1], cima=1)
m('d3', 'D', [(1000, 205, 14), (982, 244, 22), (971, 278, 20), (971, 302, 11), (987, 319, 0)], [-6, -5, -4, -1, 4])
m('d5', 'D', [(1070, 80, 10), (1044, 108, 26), (1022, 146, 36), (1006, 190, 36), (992, 234, 32), (982, 274, 29), (977, 305, 20), (986, 328, 9), (1006, 339, 0)], [-3, -4, -4, -4, -3, -2, 1, 5, 10], cima=1)
m('d4', 'D', [(1040, 190, 14), (1008, 236, 24), (996, 276, 24), (994, 306, 16), (1006, 328, 7), (1024, 337, 0)], [-4, -4, -3, 0, 4, 8])
m('i1', 'I', [(1006, 660, 10), (1042, 682, 24), (1072, 718, 34), (1098, 762, 36), (1119, 806, 35), (1135, 846, 34), (1141, 876, 28), (1136, 896, 18), (1124, 907, 9), (1105, 908, 0)], [-3, -4, -4, -3, -2, -1, 0, 4, 8, 14], cima=1)
m('i2', 'I', [(1058, 795, 14), (1078, 834, 22), (1086, 866, 22), (1081, 890, 15), (1068, 908, 7), (1048, 918, 0)], [-6, -5, -4, -1, 3, 8])
m('i3', 'I', [(1020, 652, 10), (1072, 672, 24), (1112, 706, 32), (1140, 752, 33), (1156, 802, 31), (1165, 850, 29), (1173, 886, 24), (1185, 911, 16), (1200, 924, 8), (1218, 921, 0)], [-6, -7, -7, -6, -5, -4, -2, 2, 8, 13], cima=1)
m('i5', 'I', [(1010, 666, 10), (1034, 692, 26), (1055, 730, 35), (1071, 775, 35), (1084, 818, 32), (1094, 856, 29), (1098, 884, 21), (1089, 905, 10), (1070, 916, 0)], [-3, -4, -4, -4, -3, -2, 1, 5, 10], cima=1)
m('i6', 'I', [(972, 664, 10), (984, 690, 28), (1004, 720, 36), (1026, 752, 34), (1046, 786, 26), (1062, 816, 13), (1076, 836, 0)], [-9, -11, -11, -11, -10, -8, -6], cima=1)
m('i7', 'I', [(976, 666, 10), (992, 705, 24), (1008, 745, 34), (1020, 790, 35), (1026, 835, 32), (1024, 872, 24), (1013, 899, 13), (992, 914, 0)], [-14, -15, -15, -15, -14, -12, -7, -1], cima=1)
m('i8', 'I', [(958, 662, 10), (962, 682, 28), (975, 705, 36), (994, 730, 35), (1014, 757, 28), (1032, 783, 16), (1048, 808, 0)], [-12, -13, -13, -13, -13, -12, -10], cima=1)
m('i4', 'I', [(1026, 775, 14), (1052, 822, 24), (1062, 860, 24), (1062, 890, 16), (1050, 911, 7), (1032, 919, 0)], [-4, -4, -3, 0, 4, 8])
for nom, v, pts, al in (
        ('yd3', 'D', [(964, 305, 16), (959, 342, 24), (948, 361, 14), (928, 374, 0)], [-13, -11, -5, 3]),
        ('yd4', 'D', [(988, 300, 18), (990, 347, 28), (998, 374, 21), (1000, 390, 11), (988, 400, 0)], [-13, -11, -7, -3, 2]),
        ('yd5', 'D', [(1016, 295, 16), (1013, 335, 25), (1018, 358, 17), (1028, 371, 9), (1047, 376, 0)], [-12, -10, -6, -2, 3]),
        ('yi1', 'I', [(1062, 845, 14), (1062, 898, 24), (1055, 930, 20), (1042, 950, 11), (1012, 961, 0)], [-12, -10, -6, -2, 3]),
        ('yi2', 'I', [(1096, 845, 16), (1092, 898, 28), (1080, 935, 25), (1066, 957, 17), (1060, 983, 0)], [-13, -11, -7, -3, 1])):
    m(nom, v, pts, al, lima=(.44, 1))
# Delante de la oreja
for q in (-1, 1):
    n = 'd' if q < 0 else 'i'
    capa(f'a0{n}', q * 77, -16, 50, 2, -3, (44, 14), desde=.70, arco=7)
    capa(f'b0{n}', q * 91, -34, 58, 2, -7, (-46, 22), -q * 26, desde=.72, arco=6)
# Debajo de todo, arriba: que entre mechón y mechón se vea pelo en sombra y no la cabeza
for k, az in enumerate((-74, -104, -134, -164, 164, 134, 104, 74)):
    capa(f'fc{k}', az, 14, 74, 2, -13, 0, hondo=.45 if abs(az) > 140 else .28)  # al saltar se destapan: más oscuros parecían agujeros
# --- Fondo: tapa el hueco entre la cabeza y las capas ---------------------------------------------------------------
for k, az in enumerate((-72, -98, -126, -154, 180, 154, 126, 98, 72)):
    capa(f'f{k}', az, -38, 70, 2, -30, 0, lima=(.90, 1), hondo=.5 if k in (1, 7) else .65 if k in (2, 6) else .85, raiz=(az, 44))  # los de la oreja, más claros: se ven

# --- Medianos y finos: salen de encima de uno grueso, van con él y se abren hacia la punta ---------------------------
# (mechón, lado, desde qué parte del largo, ancho en mm, cuánto se abre en mm, cuánto se pasa de la punta). lado 1 = hacia su izquierda o abajo.
# Los finos con `solo` tienen su propio hueso y se mueven más que el grueso
ACOMPANAN = [
    ('zc', 1, .46, 11, 9, -.10, 0), ('zc', -1, .50, 4.5, 12, -.04, 1), ('za', 1, .34, 12, 8, .02, 0), ('zb', -1, .34, 12, 8, .02, 0), ('zb', 1, .54, 4, 10, .04, 1),
    ('zd', 1, .46, 5, 11, .03, 1), ('zd', -1, .30, 9, 5, -.12, 0), ('ze', -1, .40, 10, 11, .02, 0), ('zf', 1, .36, 9, 12, .02, 0), ('zg', -1, .36, 9, 12, .02, 0), ('zg', -1, .60, 4, 16, .03, 1),
    ('zl1', 1, .40, 7, 12, -.06, 0), ('zl2', 1, .42, 8, 12, -.05, 0), ('zl2', -1, .55, 4, 9, .02, 1), ('zr1', -1, .42, 5, 12, .02, 1), ('zr3', -1, .42, 8, 12, -.05, 0),
    ('zh', 1, .35, 6, 9, .04, 0), ('zi', -1, .35, 6, 9, .04, 0),
    ('d1', 1, .56, 11, 10, -.02, 0), ('d1', -1, .62, 4, 9, -.03, 1), ('d2', 1, .50, 8, 10, .02, 0), ('d5', 1, .62, 9, 10, .02, 0),
    ('i1', 1, .46, 11, 9, -.04, 0), ('i1', -1, .62, 4, 9, -.03, 1), ('i3', -1, .50, 8, 10, .02, 0), ('i5', 1, .60, 9, 10, .02, 0),
    ('y3', 1, .40, 6, 9, .02, 0), ('y5', 1, .40, 7, 9, -.02, 0), ('y7', -1, .40, 6, 9, .02, 0), ('yd4', 1, .42, 6, 8, .02, 0), ('yi2', -1, .42, 6, 8, .02, 0)]
# Pelitos sueltos de la silueta, como los trazos finos de la hoja
for nom, pts in (('hp5', [(128, 14, 3, 3.0), (124, -6, 10, 3.4), (119, -22, 19, 3.0), (111, -31, 24, 2.2), (103, -33, 22, 0)]), ('hp6', [(-126, 12, 3, 3.0), (-122, -8, 10, 3.4), (-117, -24, 19, 3.0), (-109, -33, 24, 2.2), (-101, -35, 22, 0)])):
    m(nom, 'S', pts, grueso=1.4, hunde=.006)

# --- Geometría ------------------------------------------------------------------------------------------------------
SEC_AF, SEC_AD = np.linspace(-1, 1, 6), np.linspace(1, -1, 4)[1:-1]  # vueltas de la sección: afuera y adentro
VISTA = {'F': np.array([0, -1, 0])}
HOJA = {'N': (1070, 219, 960.5), 'D': (1125, 1099, 368), 'I': (1090, 974, 950)}  # px por metro, eje del cuerpo y mentón en la hoja de seis vistas
# en los perfiles la coronilla dibujada va más atrás que la nuestra (a pedido: parecía de alien): se arrima en esa dirección
_ARRIMA = lambda t: I(t, [-90, -45, 0, 20, 45, 65, 90, 120], [1, .98, .96, .90, .79, .87, .965, 1])


def en_la_masa(vista, a, z):
    """Punto de la superficie del pelo que se ve en (a, z) desde esa vista: a es x mirando la nuca, y de costado."""
    A, B = I(z, MASA[:, 0], MASA[:, 1]), I(z, MASA[:, 0], MASA[:, 2]) - YM
    redondo = lambda q: np.sqrt(1 - np.clip(q, 0, .97 if vista == 'N' else .84) ** 2)
    if vista == 'N':
        return np.stack([a, YM + B * redondo(np.abs(a) / A), z], -1)
    lo, hi = np.zeros(len(a)), A.copy()  # adelante del ancho máximo manda la superficie de la cara
    for _ in range(30):
        x = (lo + hi) / 2
        lo, hi = np.where(frente_y(x, z) < a, x, lo), np.where(frente_y(x, z) < a, hi, x)
    return np.stack([(-1 if vista == 'D' else 1) * np.where(a > YM, A * redondo((a - YM) / B), hi), a, z], -1)


def de_hoja(pts, vista, alza, cima):
    """Puntos (u, v, ancho) en px de la hoja de seis vistas → metros. Devuelve la curva y el ancho."""
    e, eje, menton = HOJA[vista]
    a, z, w = (pts[:, 0] - eje) / e * (-1 if vista != 'I' else 1), 1.3548 + (menton - pts[:, 1]) / e, pts[:, 2] / e
    if vista != 'N':
        dy, dz = a - C0[1], z - C0[2]
        k = _ARRIMA(np.degrees(np.arctan2(dz, dy)))
        a, z = C0[1] + dy * k, C0[2] + dz * k
    P = en_la_masa(vista, a, z)
    P = P + normal(P) * (np.zeros(len(P)) + np.asarray(alza, float))[:, None] / 1000
    if cima:  # del remolino, por arriba de la cabeza, hasta donde se lo ve
        r0, d1 = np.array([.007, -.004, 1.608]), unit(P[0] - C0)
        d0 = unit(np.array([.010 * np.sign(P[1, 0]) + .3 * P[0, 0], .012, 1.630]) - C0)
        medio = [C0 + unit(d0 * (1 - t) + d1 * t) * (radio(unit(d0 * (1 - t) + d1 * t)) - .002) for t in (0, .5)]
        P, w = np.vstack([r0, *medio, P]), np.concatenate([[.008, .010, max(w[0], .010)], w])
    return P, w


def a3d(p, alza, y=None):
    """Puntos (n, 2) en px del retrato → metros en Blender."""
    p = np.asarray(p, float)
    x, z = (p[:, 0] - 650.5) / 2080, 1.449 + (467 - p[:, 1]) / 2080
    return np.stack([x, frente_y(x, z) - np.asarray(alza, float) / 1000 if y is None else np.asarray(y, float) / 1000, z], -1)


def largo_de(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def marco(C, Ns):
    """T, W, N a lo largo de la curva: sigue la superficie; donde la punta se despega conserva el giro que traía."""
    T = unit(np.gradient(C, axis=0))
    W = np.zeros_like(C)
    ant = np.cross(T, Ns)[:max(len(C) // 3, 2)].sum(0)  # el lado lo decide el primer tercio: en la raíz T y N pueden ser casi paralelos y salía dado vuelta
    for i in range(len(C)):
        c = np.cross(T[i], Ns[i])
        k = np.linalg.norm(c)
        ant = unit(ant - T[i] * (ant @ T[i]))
        ant = unit(c * k * 0.5 + ant * (1.02 - k)) if c @ ant > 0 else ant
        W[i] = ant
    return T, W, np.cross(W, T)


def muestras(C, n):
    """Posiciones (0..1) de n anillos: más donde la curva dobla y en la punta."""
    L = largo_de(C)
    D = np.gradient(C, L, axis=0)
    dens = 1 + 0.035 * np.linalg.norm(np.gradient(D, L, axis=0), axis=1) + 1.2 * (L / L[-1] > 0.9)
    ac = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(L))])
    return np.interp(np.linspace(0, ac[-1], n), ac, L) / L[-1], L


def pieza(nom, C, w, Ns, o, maestro, s_m, grueso=1.0, vec=(0, 0), corte=0, raiz=.12, tapado=0):
    """Termina un mechón a partir de su curva fina: anillos, marco y datos para pintarlo y moverlo. `tapado`: mm de raíz
    que quedan debajo de otros; recién después arrancan las líneas y el color pleno."""
    s, L = muestras(C, int(np.clip(10 + largo_de(C)[-1] * 70, 14, 28)))
    f = lambda q: np.stack([np.interp(s * L[-1], L, q[:, k]) for k in range(q.shape[1])], -1)
    C2, w2, N2 = f(C), np.interp(s * L[-1], L, w), unit(f(Ns))
    w2 = w2 * (raiz + (1 - raiz) * suave(s / 0.07))  # la raíz que asoma termina en punta; la que nace en la raya queda tapada y entra ancha
    T, W, N = marco(C2, N2)
    if W[len(W) // 3] @ np.array([-0.5, -0.2, 1.0]) > 0:  # a = -1 siempre es el borde de arriba / izquierda: ahí va el filo claro
        W, vec = -W, vec[::-1]
    return dict(nom=nom, o=o, C=C2, w=w2, W=W, N=N, s=s, largo=L[-1], maestro=maestro, sm=np.interp(s * L[-1], L, s_m), grueso=grueso, vec=vec, corte=corte, tapado=tapado, brillo=o.get('brillo', w.max() > .012))


def desde_la_raya(nom, P, w):
    """Raíz de un mechón que nace en la raya del pelo. Los de los costados entran anchos, bajan y cruzan por debajo hacia el
    otro lado; el flequillo sale de abajo de ellos. Así no hay un punto del que salgan todos ni raíces a la vista."""
    if nom == 'c3':  # el del medio pasa por encima de la raya y tapa la unión: si no, de lejos parece un pozo
        R, G, tapado = np.array([[.004, -.026, 1.586], [.003, -.041, 1.591]]), np.array([0, -.057, 1.5950]), 18
    elif nom[0] in 'cl':
        R, G, tapado = np.array([P[1, 0] * .25, -.042, 1.572]), np.array([P[1, 0] * .60, -.068, 1.580]), 34
    else:
        q, t = np.sign(P[2, 0]), np.clip((P[0, 2] - 1.588) / .024, 0, 1)
        L = np.array([.010 * t, -.066 + .060 * t, 1.587 + .017 * t])  # la raya: de adelante hacia el mechón suelto
        R, G, tapado = L + [-q * .008, .002, -.018], L + [q * .002, 0, -.003], 17
        if nom in ('ps1', 'qr1'):  # van por debajo de los de adelante y tapan el hueco entre ellos y el flequillo
            R, G = R + [0, .004, -.008], G + [q * .003, .004, -.007]
    a = max(w[1], w[2] * .5)
    R = np.atleast_2d(R)
    return np.vstack([R, G, P[1:]]), np.concatenate([[a] * (len(R) + 1), w[1:]]), tapado


def calcado(mech):
    """Mechón del retrato: una sola pieza."""
    nom, vista, pts, alza, o = mech
    if vista == 'X':
        P, w = pts[:, :3] / 1000, pts[:, 3] / 1000
    elif vista == 'S':
        d = direccion(pts[:, 0], pts[:, 1])
        P, w = C0 + d * (radio(d) + pts[:, 2] / 1000)[:, None], pts[:, 3] / 1000
    elif vista in HOJA:
        P, w = de_hoja(pts, vista, alza, o.get('cima'))
    else:
        P, w = a3d(pts[:, :2], np.zeros(len(pts)) + np.asarray(alza, float), o.get('y')), pts[:, 2] / 2080
        t = largo_de(pts[:, :2])
        P[:, 1] += o.get('atras', 0) / 1000 * suave((t / t[-1] - .35) / .65)
        P[1:, 2] += .002 * suave((P[1:, 2] - 1.590) / .03)  # arriba el mechón va acostado: se levanta lo que en el dibujo era ancho
    raya, tapado = vista == 'F' and pts[0, 1] < 200 and pts[0, 2] < 9, 0
    if raya:
        P, w, tapado = desde_la_raya(nom, P, w)
    f = spline(largo_de(P), np.column_stack([P, w]))
    F = f(np.linspace(0, largo_de(P)[-1], 300))
    C, w = F[:, :3], np.maximum(F[:, 3], 0) * o.get('gordo', 1.12 if vista in HOJA else 1.0 if vista == 'S' else 1.3)
    t = largo_de(C)
    t = t / t[-1]
    w = np.where(t > .9, np.minimum(w, np.interp(.9, t, w) * ((1 - t) / .1) ** .8), w)
    if nom != 'ahoge':  # la raíz se hunde bajo los vecinos (más si no nace en el remolino)
        C = C - normal(C) * (o.get('hunde', .004 if raya or o.get('cima') else .016) * (1 - suave(t / .28)))[:, None]
    c = o.get('cam', .12) if vista == 'F' else 0  # el ancho calcado se tiene que ver de frente
    Ns = unit(normal(C) * (1 - c) + VISTA.get(vista, 0) * c)
    if 'cara' in o:  # la parte que vuela gira y muestra la cara en diagonal, hacia adelante y al costado; de canto había que engordarla
        k = suave((t - .30) / .40)
        Ns = unit(Ns * (1 - k)[:, None] + unit(np.array([.62 * np.sign(C[-1, 0]), -.75, .20])) * k[:, None])
        w = w * (1 - k * (1 - o['cara'] / o.get('gordo', 1.3)))
    return [pieza(nom, C, w, Ns, o, nom, t, o.get('grueso', 1.0), raiz=.8 if raya else .12, tapado=tapado)]


def acompana(p, lado, s0, ancho, abre, pasa, solo):
    """Un mechón más fino que nace encima de `p`, corre por su borde y se despega."""
    t = np.linspace(0, 1, 160)
    L = largo_de(p['C'])
    L = L / L[-1]
    f = lambda q: np.stack([np.interp(s0 + (1 - s0) * t, L, q[:, k]) for k in range(3)], -1)
    C, W, N, w = f(p['C']), unit(f(p['W'])), unit(f(p['N'])), np.interp(s0 + (1 - s0) * t, L, p['w'])
    lat = lado * (w / 2 * (.35 + .60 * suave(t / .55)) + abre / 1000 * t ** 2)
    alto = np.minimum(w, .030) * .22 * p['grueso'] * (1 - .6 * suave(t / .5)) + .0012 + .0035 * t
    C = C + W * lat[:, None] + N * alto[:, None]
    if pasa < 0:  # más corto que el grueso
        corta = np.linspace(0, 1 + pasa, 160)
        C, N = (np.stack([np.interp(corta, t, q[:, k]) for k in range(3)], -1) for q in (C, N))
    elif pasa > 0:  # sigue de largo con la misma curva que traía
        T = unit(np.gradient(C, axis=0))
        paso, gira = np.linalg.norm(C[-1] - C[-2]), (T[-3] - T[-23]) / 20
        n = int(pasa * p['largo'] * (1 - s0) / paso / .4)
        T2 = unit(T[-3] + gira * np.arange(1, n + 1)[:, None])
        C, N = np.vstack([C, C[-1] + np.cumsum(T2, 0) * paso]), np.vstack([N, np.repeat(N[-1:], n, 0)])
    t = largo_de(C)
    t = t / t[-1]
    a = ancho / 1000 * np.clip(t / .30, 0, 1) ** .7 * np.clip((1 - t) / .62, 0, 1) ** .8
    o = {k: v for k, v in p['o'].items() if k in ('crema', 'hondo')}
    if 'lima' in p['o']:
        o['lima'] = (max((p['o']['lima'][0] - s0) / (1 - s0), 0), 1)
    nom = ('h' if solo else '') + p['nom'] + ('+' if lado > 0 else '-') + str(int(ancho))
    return pieza(nom, C, a, N, o, nom if solo else p['maestro'], t if solo else s0 + (1 - s0) * t, 1.3, raiz=.3)


def todas():
    piezas = [p for mech in M for p in calcado(mech)] + [p for c in K for p in en_capas(c)]
    por = {p['nom']: p for p in piezas}
    return piezas + [acompana(por[n], *q) for n, *q in ACOMPANAN]


def guia_capa(c, desde, gancho, giro, largo):
    """Curva de una punta: corre por la superficie hasta `desde` y después dobla. Devuelve 200 puntos y su parte del largo."""
    o, az, q = c['o'], c['az'], np.sign(c['az']) or 1
    d1 = direccion(az, c['el'])
    if 'raiz' in o:
        d0 = direccion(*o['raiz'])
        p0 = C0 + d0 * (radio(d0) - .030)
    else:
        f = suave((abs(az) - 80) / 75)
        p0 = (1 - f) * np.array([.003 * q, -.028, 1.584]) + f * np.array([.008, -.018, 1.594])  # abajo de los mechones de adelante: la raíz no se ve
        d0 = unit(p0 - C0)
    t = np.linspace(0, 1, 200)
    om = np.arccos(np.clip(d0 @ d1, -1, 1))
    D = unit((np.sin((1 - t) * om)[:, None] * d0 + np.sin(t * om)[:, None] * d1) / np.sin(om) + unit(np.cross(d0, d1)) * (np.sin(np.pi * t) * np.radians(o.get('arco', 0) * q))[:, None])
    b = suave(t / (.24 if 'raiz' in o else .15))
    R = np.linalg.norm(p0 - C0) * (1 - b) + (radio(D) - .009 + c['alza'] / 1000 + .005 * np.sin(np.pi * np.clip(t / .6, 0, 1))) * b
    C = C0 + D * R[:, None]
    L = largo_de(C)
    s = np.linspace(0, 1, 200)
    C = np.stack([np.interp(s * L[-1], L, C[:, k]) for k in range(3)], -1)
    paso = L[-1] / 199
    i0 = int(desde * 199)
    T0, N0 = unit(C[i0] - C[i0 - 3]), normal(C[i0])
    N0 = unit(N0 - T0 * (N0 @ T0))
    H0 = np.cross(N0, T0)  # de costado
    H0 = H0 if H0 @ np.cross([0, 0, 1.], N0) > 0 else -H0  # + = azimut creciente
    u = np.linspace(0, 1, 200 - i0) * largo
    a, g = np.radians(gancho) * u ** 1.35, np.radians(giro) * u ** 1.2
    T = np.cos(a)[:, None] * (np.cos(g)[:, None] * T0 + np.sin(g)[:, None] * H0) + np.sin(a)[:, None] * N0
    C[i0:] = C[i0] + np.concatenate([[np.zeros(3)], np.cumsum((T[1:] + T[:-1]) / 2, axis=0)]) * paso * largo
    return C, s


def en_capas(c):
    """Mechón ancho: varias puntas que van juntas por la superficie y se abren al final."""
    o, q, n = c['o'], np.sign(c['az']) or 1, c['hijos']
    rng = np.random.default_rng(sum(map(ord, c['nom'])) * 7)
    ganchos = c['gancho'] if isinstance(c['gancho'], tuple) else (c['gancho'],) * n
    largos = {1: [1], 2: [.84, 1], 3: [.92, 1, .86]}[n]
    partes = {1: [(0, 1)], 2: [(.32, .72), (-.62, .46)], 3: [(.60, .46), (0, .50), (-.62, .44)]}[n]  # centro y ancho de cada punta, de atrás hacia adelante
    desde = o.get('desde', .60)
    out = []
    for j in range(n):
        az_ = rng.uniform(-1, 1, 5)
        k = j if q < 0 else n - 1 - j  # 0 = la de más arriba (la de más atrás), que es la que se despega
        aj, parte = partes[k][0] * q, partes[k][1]
        de = min(desde + .07 * k, .9)
        C, s = guia_capa(c, de, ganchos[k] + 8 * az_[0], c['giro'] + 12 * az_[1] + aj * 8, largos[k])
        L = largo_de(C)
        s = L / L[-1]
        T, W, N = marco(C, normal(C))
        W = W if W[60] @ np.cross([0, 0, 1.], N[60]) > 0 else -W
        corte = (o.get('abre', desde - .06) + .05 * az_[2]) / (de + (1 - de) * largos[k])
        u = np.clip((s - corte) / (1 - corte), 0, 1)  # 0 mientras va unido a sus hermanos; 1 en la punta
        ancho = c['ancho'] / 1000 * np.interp(s, [0, .12, .30, .50, 1], [.45, .64, .94, 1, 1])
        lat = aj * ancho / 2 * (1 - .30 * u) + .004 * az_[3] * u ** 1.5
        lev = (j - (n - 1) / 2) * .0013 * q + .004 * az_[4] * u ** 1.6 - lat ** 2 / (2 * .16) * (1 - u)
        P = C + W * lat[:, None] + N * lev[:, None]
        w = ancho * parte * (1 + .10 * np.sin(np.pi * np.clip(u * 1.5, 0, 1))) * np.clip(1 - u ** 1.6, 0, 1) ** .9
        out.append(pieza(f"{c['nom']}{'abc'[j]}", P, w, normal(P), o, c['nom'], s, o.get('grueso', 1.0), (j > 0, j < n - 1), corte, .12 if 'raiz' in o else .6, 0 if 'raiz' in o else 12))
    return out


# --- Movimiento: cadenas de huesos para los SpringBones --------------------------------------------------------------
GRUPO = {'c1': 'c3', 'c2': 'c3', 'c4': 'c5a', 'c5b': 'c5a', 'c8': 'c7', 'l2': 'l1', 's1': 's2b', 'ps1': 's2b', 'll2': 'll1', 'll7': 'll1', 'll4': 'll3', 'll6': 'll5', 'qr1': 'r1a', 'r1c': 'r1b', 'r1d': 'r1b', 's6b': 's6', 'r6': 'r4', 'r8': 'r7', 'r11': 'r9',
         'd6': 'd5', 'i6': 'i5', 'i7': 'i5', 'i8': 'i5', 'f1': 'd5', 'f2': 'd1', 'f3': 'ze', 'f4': 'zb', 'f5': 'zd', 'f6': 'i3', 'f7': 'i5'}  # se mueven con otro; el relleno, con el que tiene encima
# prefijo del nombre: desde dónde se suelta, rigidez de cada hueso (de la raíz a la punta), freno. Medido girando la cabeza de golpe: con la rigidez de
# antes (.7 pareja) vibraban 5 veces por segundo y parecían de goma dura. Ahora la raíz sostiene la forma y la punta se hamaca a unas 3,5 con un solo
# rebote, y los finos a 2. Con menos freno, el pelo de atrás se desarmaba al decir que no o al saltar. Los que enmarcan la cara y el flequillo van firmes para no tapar los ojos
_LADO = ((.74, .58, .46), .22)
SUELTO = [*((n, .42, *_LADO) for n in 's3 s4 s5 s6 s10 s11 r2 r3 r4 r6 r7 r8 r9 r10 r11'.split()), ('ahoge', .30, (.90, .80, .74, .74), .17), *((n, .40, (.46, .38), .16) for n in ('cu', 'r13', 'r14', 'r5')), ('c', .40, (.95, .85), .24), ('l1', .40, (.95, .85), .24),
          ('ll', .28, (.55, .48, .40), .16), ('s', .40, (1.3, 1.15, 1.0), .30), ('r', .40, (1.3, 1.15, 1.0), .30), ('pe', .40, (.42, .36), .13), ('qe', .40, (.42, .36), .13),
          ('h', .22, (.28, .22), .13), ('z', .42, (.76, .58, .44), .22), ('y', .30, (.50, .40), .20), ('d', .36, (.70, .52), .22), ('i', .36, (.70, .52), .22), ('a', .42, (.74, .60, .48), .22), ('b', .46, (.74, .60, .48), .22)]
# apoyo de los de atrás y los costados, un poco más adentro que la masa de pelo: sin esto se metían en el relleno al hamacarse
APOYO = [((0, .062, 1.475), .112), ((-.052, .050, 1.470), .098), ((.052, .050, 1.470), .098), ((0, .050, 1.512), .104)]  # centro, radio
COLISIONES = [('head', (0, .040, 1.488), .086), ('head', (0, .000, 1.440), .064), ('neck', (0, .036, 1.375), .034), ('neck', (0, .034, 1.330), .034)]  # hueso, centro, radio
RADIO_PUNTA = .008


def cadenas(piezas):
    """Arma los huesos de cada mechón suelto y deja en cada pieza sus pesos: p['pesos'] = [(hueso, peso por anillo)]."""
    out = {}
    for p in piezas:
        g = GRUPO.get(p['maestro'], p['maestro'])
        p['cadena'] = None if g == 'raya' or g[0] == 'f' else g
        if p['cadena'] and p['maestro'] == g and (g not in out or p['largo'] > out[g]['guia']['largo']):
            out[g] = dict(guia=p)
    for g, c in out.items():
        desde, rig, freno = next(s[1:] for s in SUELTO if g.startswith(s[0]))
        P = c['guia']['C']
        L = largo_de(P)
        n = len(rig)
        c['s'] = desde + (1 - desde) * {2: np.array([0, .52, 1]), 3: np.array([0, .37, .70, 1]), 4: np.array([0, .28, .54, .78, 1])}[n]
        fino = np.linspace(0, 1, 240)
        c['fino'] = np.stack([np.interp(fino * L[-1], L, P[:, k]) for k in range(3)], -1)
        c['juntas'] = np.stack([np.interp(c['s'], fino, c['fino'][:, k]) for k in range(3)], -1)
        c['nombre'] = ['J_Sec_Hair_' + ('Ahoge' if g == 'ahoge' else g) + f'_{k + 1}' for k in range(n)] + ['J_Sec_Hair_' + ('Ahoge' if g == 'ahoge' else g) + '_end']
        c['apoyo'] = min(np.linalg.norm(c['juntas'][1:] - np.array(q), axis=1).min() - r for q, r in APOYO) > RADIO_PUNTA  # los que en reposo ya están más adentro no lo usan
        c['rigidez'], c['freno'], c['gravedad'] = rig, freno, .005  # con más, los mechones flojos se caen y pierden la curva
    for p in piezas:
        if not p['cadena']:
            p['pesos'] = [('head', np.ones(len(p['C'])))]
            continue
        c = out[p['cadena']]
        d = np.linalg.norm(p['C'][:, None] - c['fino'][None], axis=2).argmin(1) / 239
        d = np.maximum.accumulate(d)  # por dónde va cada anillo a lo largo de la guía
        n = len(c['rigidez'])
        j = c['s']
        f = np.where(d < j[0], (d - j[0]) / (j[1] - j[0]), np.interp(d, j, np.arange(n + 1)))
        u = np.clip(f + .5, 0, n)  # 0 = cabeza, 1..n = huesos: cada uno manda en su tramo y se mezcla con el vecino en la junta
        k = np.minimum(u.astype(int), n - 1)
        p['pesos'] = [(h, np.where(k == i, 1 - (u - k), 0) + np.where(k + 1 == i, u - k, 0)) for i, h in enumerate(['head'] + c['nombre'][:-1])]
    libre = min(np.linalg.norm(c['juntas'][1:] - np.array(q), axis=1).min() - r - RADIO_PUNTA for c in out.values() for _, q, r in COLISIONES)
    assert libre > 0, f'hay una junta del pelo metida {-libre * 1000:.1f} mm en un colisionador: en reposo saldría empujada'
    return out


def seccion(p, a, afuera, extra=0.0):
    """(anillos, len(a), 3): cara de afuera (lomo redondeado) o de adentro (casi plana). Hacia la punta es más redondo."""
    C, w, W, N, s = p['C'], p['w'], p['W'], p['N'], p['s']
    alto = (0.21 + 0.20 * suave((s - .5) / .4)) if afuera else -(0.08 + 0.16 * suave((s - .5) / .4))
    gr = np.minimum(w, 0.030)[:, None] * (alto * p['grueso'])[:, None] * ((1 - np.abs(a) ** 2.2) ** 0.75)[None]
    comba = -(w[:, None] / 2 * a[None]) ** 2 / (2 * 0.15)
    return C[:, None] + W[:, None] * (w[:, None] / 2 * a[None])[..., None] + N[:, None] * (gr + comba)[..., None]


_OJO = []


def translucido(P):
    """0..1: cuánto se trasluce el pelo en cada punto. Vale 1 donde, mirado de frente, pasa pegado por delante del ojo o de
    sus pestañas. El flequillo del medio, que está más separado, no: se vería la frente a través y parece una mancha."""
    if not _OJO:
        import cara
        u, v = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4))
        for espejo in (False, True):  # puntos bien juntos sobre cada cara de las pestañas y del ojo
            for A, caras in (cara.pestanas(None, espejo)[:2], cara.esclera(espejo, margen=0)[:2]):
                q = np.asarray(A)[np.array([list(f) + [f[-1]] * (4 - len(f)) for f in caras])]
                _OJO.append(((1 - u)[..., None] * (1 - v)[..., None] * q[:, None, None, 0] + u[..., None] * (1 - v)[..., None] * q[:, None, None, 1]
                             + (u * v)[..., None] * q[:, None, None, 2] + ((1 - u) * v)[..., None] * q[:, None, None, 3]).reshape(-1, 3))
        P0 = np.concatenate(_OJO)
        _OJO[:] = [P0[np.unique(np.round(P0[:, [0, 2]] / .0008).astype(int), axis=0, return_index=True)[1]]]
        _OJO[:] = [np.concatenate(_OJO).astype(np.float32)]
    Q, X = _OJO[0], P.reshape(-1, 3).astype(np.float32)
    out = np.zeros(len(X), np.float32)
    cerca = np.nonzero((X[:, 1] < -.02) & (np.abs(X[:, 2] - 1.452) < .05) & (np.abs(X[:, 0]) < .11))[0]
    for i in np.array_split(cerca, len(cerca) // 4000 + 1):
        d = np.hypot(X[i, 0, None] - Q[:, 0], X[i, 2, None] - Q[:, 2])
        k = d.argmin(1)
        aire = Q[k, 1] - X[i, 1]
        out[i] = suave((.0025 - d[np.arange(len(i)), k]) / .004 + .5) * (aire > -.002) * (1 - suave((aire - .018) / .010))
    return out.reshape(P.shape[:-1])


def construir(tam=4096):
    piezas = todas()
    cad = cadenas(piezas)
    k = len(SEC_AF) + len(SEC_AD)
    V, NS, UV, F, LV, LF, nv = [], [], [], [], [], [], 0
    FT = []  # caras que se traslucen: van en otro material
    rects = empacar([(p['w'].max() * 1.25, p['largo']) for p in piezas])
    us = np.concatenate([(SEC_AF + 1) / 2 * 0.80, 0.80 + (1 - SEC_AD) / 2 * 0.20, [1.0]])  # columna extra para cerrar la uv
    for p, (x, y, a, b) in zip(piezas, rects):
        p['rect'] = (x, y, a, b)
        P = np.concatenate([seccion(p, SEC_AF, True), seccion(p, SEC_AD, False)], 1)
        n = len(P)
        G = np.concatenate([P, P[:, :1]], 1)
        # normal real (para el contorno) y normal del peinado (para el sombreado: así no se ve cada mechón como un tubo)
        da = np.roll(P, -1, 1) - np.roll(P, 1, 1)
        ds = np.gradient(P, axis=0)
        nr = unit(np.cross(da, ds))
        if np.mean(np.sum(nr * (P - P.mean(1, keepdims=True)), -1)) < 0:
            nr, giro = -nr, True
        else:
            giro = False
        suaves = unit(normal(P) * .74 + nr * .26)
        g = np.interp(p['s'], [0, .10, .78, 1], [.0004, .0010, .0010, .0004])[:, None]
        g = g * np.clip(p['w'].max() / .010, .35, 1) * (.65 if p['nom'][0] == 'y' else 1)  # los finos, con un contorno fino: si no, parecen rayones
        if p['tapado']:  # donde sale de la raya la línea nace fina: si no, se amontonan todas
            g = g * (.1 + .9 * suave((p['s'] * p['largo'] * 1000 - p['tapado']) / 24))[:, None]
        pegado = np.where(np.concatenate([SEC_AF, SEC_AD]) < 0, *p['vec'])[None]  # del lado del hermano la línea nace fina donde se separan
        g = g * (1 - pegado * .85 * (1 - suave((p['s'] - p['corte']) / .22))[:, None])
        V.append(G.reshape(-1, 3))
        NS.append(np.concatenate([suaves, suaves[:, :1]], 1).reshape(-1, 3))
        L = P + nr * g[..., None]
        LV.append(np.concatenate([L, L[:, :1]], 1).reshape(-1, 3))
        UV.append(np.stack([x + a * (0.02 + 0.96 * np.tile(us, n)), y + b * (0.01 + 0.98 * np.repeat(p['s'], k + 1))], -1))
        q = nv + np.arange(n * (k + 1)).reshape(n, k + 1)
        # tramos (entre anillos) que se traslucen en algún punto: ahí no va la malla de contorno, que se vería oscura por detrás
        fino = translucido(np.stack([G[:-1] * (1 - t) + G[1:] * t for t in (0, .25, .5, .75, 1)])[..., :len(SEC_AF), :])
        ojo = fino.max((0, 2)) > .01
        p['ojo'] = bool(ojo.any())
        for i in range(n - 1):
            for j in range(k):
                c = (q[i, j], q[i, j + 1], q[i + 1, j + 1], q[i + 1, j])
                (FT if ojo[i] else F).append(c[::-1] if giro else c)
                if not ojo[i]:
                    LF.append(c if giro else c[::-1])  # el contorno es el mismo mechón, más gordo y dado vuelta
        p['v'] = (nv, nv + n * (k + 1))
        nv += n * (k + 1)
    pesos = {}
    for p in piezas:
        for h, w in p['pesos']:
            pesos.setdefault(h, np.zeros(nv))[p['v'][0]:p['v'][1]] = np.repeat(w, k + 1)
    import pelo_tex
    tex, sombra = pelo_tex.atlas(piezas, tam)
    print(f'[nyra] {len(M) + len(K)} mechones, {len(piezas)} puntas, {nv} vértices, {2 * len(F)} triángulos (y otro tanto de contorno), {len(cad)} cadenas, {sum(len(c["rigidez"]) for c in cad.values())} huesos sueltos')
    V = np.concatenate(V)
    FT.sort(key=lambda c: V[list(c), 1].mean())  # primero lo de más adelante: así se trasluce una sola capa
    return dict(V=V, N=np.concatenate(NS), F=F, FT=FT, uv=np.concatenate(UV), LV=np.concatenate(LV), LF=LF, pesos=pesos, cadenas=cad, tex=tex, sombra=sombra, piezas=piezas)


def empacar(tams):
    """Estantes: rectángulos (x, y, ancho, alto) en 0..1 con la escala más grande que entre."""
    orden = np.argsort([-t[1] for t in tams])
    lo, hi = 0.5, 20.0
    for _ in range(40):
        e = (lo + hi) / 2
        x = y = alto = 0.0
        pos = {}
        for i in orden:
            a, b = tams[i][0] * e + 0.002, tams[i][1] * e * 0.8 + 0.002
            if x + a > 1:
                x, y, alto = 0.0, y + alto, 0.0
            alto = max(alto, b)
            pos[i] = (x, y, a - 0.002, b - 0.002)
            x += a
        lo, hi = (e, hi) if y + alto <= 1 else (lo, e)
        if y + alto <= 1:
            bien = pos
    return [bien[i] for i in range(len(tams))]


def sombra_en_cara(datos, n):
    """Máscara (n, n) en la uv de la cara: dónde le hacen sombra los mechones, con luz de frente y algo de arriba."""
    import cara
    from pelo_tex import cara_afuera
    luz_x, luz_z, paso = -.10, .26, .0004  # cuánto corre la sombra por metro de separación entre pelo y piel
    plano = lambda P: (P[..., 0] + luz_x * (P[..., 1] + .12), P[..., 2] + luz_z * (P[..., 1] + .12))
    celda = lambda x, z: (np.clip(((z - 1.32) / paso).astype(int), 0, 799), np.clip(((x + .12) / paso).astype(int), 0, 599))
    y_pelo = np.full((800, 600), 9.0)
    for p in datos['piezas']:
        P = cara_afuera(p, np.linspace(-1, 1, 110), np.linspace(0.02, 1, 600))
        P = P[P[..., 1] < .03]
        np.minimum.at(y_pelo, celda(*plano(P)), P[:, 1])
    y_pelo = np.minimum.reduce([np.roll(y_pelo, d, e) for d in (-1, 0, 1) for e in (0, 1)])
    x, z = cara.mapa_uv(n)
    P = np.stack([x, cara.frente(x, z), z], -1)
    u, v = plano(P)
    m = np.zeros((n, n), np.float32)
    for du in (-.0007, 0, .0007):
        for dv in (-.0007, 0, .0007):
            m += y_pelo[celda(u + du, v + dv)] < P[..., 1] - .0015
    m = np.repeat(np.repeat(suave((m / 9 - .3) / .4), 2, 0), 2, 1)  # se calcula a la mitad y se suaviza al agrandar
    return (m + np.roll(m, 1, 0) + np.roll(m, 1, 1) + np.roll(m, (1, 1), (0, 1))) / 4


if __name__ == '__main__':
    ps = todas()
    for p in ps:
        assert all(np.isfinite(p[k]).all() for k in ('C', 'W', 'N', 'w')), p['nom']
        assert np.allclose(np.linalg.norm(p['W'], axis=1), 1) and abs((p['W'] * p['N']).sum(1)).max() < 1e-6, p['nom']
    cadenas(ps)
    assert all(np.allclose(sum(w for _, w in p['pesos']), 1) for p in ps)
    print('pelo ok', len(M), 'calcados +', len(K), 'por capas =', len(ps), 'puntas')
