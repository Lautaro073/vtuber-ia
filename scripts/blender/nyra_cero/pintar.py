"""Texturas de NYRA pintadas con numpy (el Python de Blender no trae PIL). Colores sacados con cuentagotas de las hojas."""
import numpy as np
import cara
from cara import ESC, CX, CY, Z_OJO, remuestrear, suave

PIEL, PIEL_SOMBRA = (238, 206, 202), (176, 114, 128)
TINTA = (52, 26, 40)


class Lienzo:
    """Imagen float RGB con la coordenada (X, Y) de dibujo de cada texel; fila 0 = v 0 (abajo), como en Blender."""

    def __init__(self, X, Y, color):
        self.X, self.Y = X.astype(np.float32), Y.astype(np.float32)
        self.rgb = np.ones(X.shape + (3,), np.float32) * np.array(color, np.float32) / 255
        paso = np.abs(np.gradient(self.X, axis=1)) + np.abs(np.gradient(self.Y, axis=0))
        self.aa = np.clip(paso / 2, 0.05, 1.5).astype(np.float32)

    def _zona(self, x0, y0, x1, y1):
        return np.nonzero((self.X > x0) & (self.X < x1) & (self.Y > y0) & (self.Y < y1))

    def mezcla(self, m, a, color):
        a = np.clip(a, 0, 1)[..., None]
        self.rgb[m] = self.rgb[m] * (1 - a) + np.array(color, np.float32) / 255 * a

    def linea(self, pts, anchos, color, alfa=1.0, n=28):
        anchos = np.full(len(pts), anchos, float) if np.isscalar(anchos) else anchos
        p = remuestrear(np.column_stack([pts, anchos]), n) if len(pts) > 2 else np.column_stack([pts, anchos]).astype(float)
        g = p[:, 2].max() + 2
        m = self._zona(p[:, 0].min() - g, p[:, 1].min() - g, p[:, 0].max() + g, p[:, 1].max() + g)
        X, Y, aa = self.X[m], self.Y[m], self.aa[m]
        cob = np.zeros(len(X), np.float32)
        for a, b in zip(p[:-1], p[1:]):
            d = b[:2] - a[:2]
            t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
            dist = np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1])
            cob = np.maximum(cob, np.clip(((a[2] + (b[2] - a[2]) * t) / 2 - dist) / aa + 0.5, 0, 1))
        self.mezcla(m, cob * alfa, color)

    def poligono(self, pts, color, alfa=1.0, borde=0.0, curvo=0):
        p = np.asarray(pts, float)
        if curvo:
            p = remuestrear(np.vstack([p, p[:1]]), curvo)[:-1]
        g = borde + 2
        m = self._zona(p[:, 0].min() - g, p[:, 1].min() - g, p[:, 0].max() + g, p[:, 1].max() + g)
        X, Y = self.X[m], self.Y[m]
        dentro, dist = np.zeros(len(X), bool), np.full(len(X), 1e9, np.float32)
        for a, b in zip(p, np.roll(p, -1, 0)):
            c = (a[1] > Y) != (b[1] > Y)
            with np.errstate(divide='ignore', invalid='ignore'):
                dentro ^= c & (X < (b[0] - a[0]) * (Y - a[1]) / (b[1] - a[1]) + a[0])
            d = b - a
            t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
            dist = np.minimum(dist, np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1]))
        s = np.where(dentro, dist, -dist)
        self.mezcla(m, np.clip(s / np.maximum(self.aa[m], borde) + 0.5, 0, 1) * alfa, color)

    def mancha(self, c, r, color, alfa=1.0, duro=0.0, ang=0.0):
        """Elipse; duro 0 = se apaga suave desde el centro, 1 = borde neto."""
        g = max(r) * 1.1 + 2
        m = self._zona(c[0] - g, c[1] - g, c[0] + g, c[1] + g)
        dx, dy = self.X[m] - c[0], self.Y[m] - c[1]
        ca, sa = np.cos(ang), np.sin(ang)
        d = np.hypot((dx * ca + dy * sa) / r[0], (-dx * sa + dy * ca) / r[1])
        a = suave((1 - d) / max(1 - duro, 0.03)) if duro < 1 else np.clip((1 - d) * min(r) / self.aa[m] + 0.5, 0, 1)
        self.mezcla(m, a * alfa, color)


def espejo(p):
    q = np.array(p, float)
    q[..., 0] = 2 * CX - q[..., 0]
    return q


def _normal(x, z):
    """Normal de la cara lisa, calculada a un cuarto de resolución."""
    a, b = x[::4, ::4], z[::4, ::4]
    P = np.stack([a, cara.frente(a, b, 0), b], -1)
    N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)
    return np.repeat(np.repeat(N, 4, 0), 4, 1)


def cara_tex(n=2048, sombra=None):
    x, z = cara.mapa_uv(n)
    L = Lienzo(CX + x * ESC, CY - (z - Z_OJO) * ESC, PIEL)
    for lado in (lambda p: np.array(p, float), espejo):
        L.mancha(lado([746, 519]), (66, 38), (232, 160, 168), 0.62)
        L.poligono(lado([[694, 456], [708, 446], [728, 439], [750, 436], [774, 436], [796, 441], [796, 456], [700, 470]]), (222, 176, 178), 0.55, 2.5)
        L.linea(lado([[714, 489], [728, 493.6], [745, 495.2], [758, 494.6], [770, 490.6], [782, 483]]), [0.4, 1.6, 1.9, 2.0, 1.9, 0.8], (128, 62, 74), 0.95)
        for a, b in (((752, 494.5), (757, 498)), ((761, 493.5), (767, 496.5)), ((768, 490.5), (775, 493)), ((774, 487.5), (781, 489)), ((779, 484), (786, 484.5)), ((783, 480), (789, 478.5))):
            L.linea(lado([a, b]), [2.0, 0.3], (110, 48, 62), 0.95)
    for x0 in (518, 706):  # rayitas del rubor, inclinadas igual de los dos lados como en la hoja
        for k in range(9):
            q = 1 - abs(k - 4) / 6.5
            cx, cy = x0 + 9 * k + 6, 520
            L.linea([[cx - 13 * q, cy + 17 * q], [cx + 13 * q, cy - 17 * q]], [0.3, 1.3], (206, 104, 120), 0.6)
    L.mancha([650, 521], (30, 22), (226, 158, 166), 0.65)
    for k in range(9):
        q = np.sqrt(max(1 - ((k - 4) / 5) ** 2, 0))
        L.linea([[633 + 4 * k - 6 * q, 522 + 8 * q], [633 + 4 * k + 6 * q, 522 - 8 * q]], 0.6, (206, 116, 130), 0.4)
    L.poligono([[648.5, 525], [644.5, 532], [641.3, 540], [644.5, 545.5], [648.8, 543], [649.6, 534]], (255, 252, 250), 1, 0.5, 40)
    L.linea([[648, 545.5], [648.4, 551], [649.2, 558]], [2.6, 2.4, 1.2], TINTA, 0.95)
    L.mancha([651, 610.5], (17, 6), (204, 146, 148), 0.55)
    L.mancha([648, 603.2], (8, 2.8), (255, 240, 238), 0.7)
    fi = np.abs(((np.arange(n) + .5) / n - 0.5) / 0.42)[None] * np.ones((n, 1))  # 0 = eje de la cara, 1 = costado, >1 = atrás
    N = _normal(x, z)
    if sombra is not None:  # sombra del pelo sobre la piel, horneada con la forma real de los mechones
        L.mezcla((slice(None), slice(None)), sombra * suave((-N[..., 1] - .64) / .14) * 0.92, PIEL_SOMBRA)
    oreja = suave((fi - 0.90) / 0.02) * suave((1.10 - fi) / 0.015)  # alrededor de la oreja y delante de ella va piel
    cuero = np.maximum(suave((z - 1.532 + 0.030 * fi) / 0.004), suave((fi - 0.95 + 0.15 * suave((z - 1.478) / 0.03)) / 0.03) * suave((z - 1.425 - 0.047 * oreja) / 0.006))
    L.mezcla((slice(None), slice(None)), cuero, (122, 94, 132))  # cuero cabelludo: por los huecos se ve pelo en sombra, no piel
    return L.rgb


def ojos_tex(n=512):
    v, u = np.meshgrid((np.arange(n) + .5) / n, (np.arange(2 * n) + .5) / (2 * n), indexing='ij')
    esc = u < 0.5
    X = np.where(esc, CX + ((u - 0.01) / 0.48 * 0.0525 + 0.0195) * ESC, 742 + (u - 0.75) / 0.24 * 28.5)
    Y = np.where(esc, CY - ((v - 0.02) / 0.96 * 0.0330 + 1.4310 - Z_OJO) * ESC, 465 - (v - 0.5) / 0.48 * 28.5)
    L = Lienzo(X, Y, (238, 234, 240))
    L.aa[:] = 28.5 * 2 / (0.96 * n)
    m = np.nonzero(esc)
    L.mezcla(m, suave((465.5 - Y[m] + 0.06 * (X[m] - 742)) / 1.2), (176, 160, 180))
    L.mezcla(m, suave((457 - Y[m]) / 1.2), (118, 98, 122))
    L.mezcla(m, suave((X[m] - 776) / 8) * 0.55, (150, 128, 152))
    blanco = L.rgb[esc].copy()
    m = np.nonzero(~esc)
    dx, dy = X[m] - 742, Y[m] - 465
    r = np.hypot(dx, dy) / 28.5
    paradas = np.array([[-28, 46, 42, 54], [-12, 62, 60, 70], [-2, 104, 104, 112], [8, 146, 150, 148], [17, 186, 192, 172], [28, 214, 216, 186]], float)
    L.rgb[m] = np.stack([np.interp(dy, paradas[:, 0], paradas[:, k]) for k in (1, 2, 3)], -1) / 255
    an = np.arctan2(dy, dx)
    rayo = np.sin(an * 23 + 2 * np.sin(an * 5)) * np.sin(an * 11 + 1)
    L.mezcla(m, np.clip(rayo, 0, 1) * suave((r - 0.35) / 0.25) * suave((0.95 - r) / 0.2) * 0.16, (92, 96, 104))
    L.mezcla(m, np.clip(-rayo, 0, 1) * suave((r - 0.35) / 0.25) * suave((0.95 - r) / 0.2) * suave(dy / 10) * 0.22, (232, 234, 206))
    L.mancha([742, 483], (17, 7.5), (226, 226, 194), 0.75)
    L.mancha([740.5, 465], (13.5, 15.5), (62, 62, 72), 0.72, 0.55)
    L.mancha([740.5, 464.5], (6.8, 9.8), (22, 18, 26), 1, 0.9)
    L.mezcla(m, suave((r - 0.86) / 0.07), (46, 40, 52))
    L.mezcla(m, suave((458.5 - Y[m]) / 1.5) * 0.45, (30, 26, 38))
    L.mancha([725.5, 462], (5.4, 3.5), (255, 255, 255), 1, 0.8, -0.15)
    L.mancha([737.5, 457.2], (2.7, 3.6), (255, 255, 255), 1, 0.8)
    for c in ((729, 481), (752, 478), (757, 470)):
        L.mancha(c, (1.7, 1.7), (246, 248, 230), 0.8, 0.5)
    L.rgb[esc] = blanco  # las manchas del iris también caían acá y se veían al mover la mirada
    return L.rgb


def piel_tex(n=1024):
    """Mitad izquierda: oreja (px del perfil izquierdo). Mitad derecha: cuello (px del retrato)."""
    v, u = np.meshgrid((np.arange(n) + .5) / n, (np.arange(2 * n) + .5) / (2 * n), indexing='ij')
    ore = u < 0.5
    zt, zb = cara.CUELLO[0, 0], cara.CUELLO[-1, 0]
    z = zb + np.clip((v - 0.02) / 0.96, 0, 1) * (zt - zb)
    an = ((u - 0.51) / 0.48 * 2 - 1) * np.pi
    rx = cara.spline(-cara.CUELLO[:, 0], cara.CUELLO[:, 2])(-z)
    X = np.where(ore, 1010 + (u - 0.01) / 0.48 * 58, CX + rx * np.sin(an) * ESC)
    Y = np.where(ore, 890 - (v - 0.02) / 0.96 * 76, CY - (z - Z_OJO) * ESC)
    L = Lienzo(X, Y, PIEL)
    L.aa[:] = 0.12
    osc, medio = (178, 116, 130), (214, 164, 168)
    L.poligono([[1024, 834], [1031, 826], [1041, 823.5], [1050, 827], [1054, 838], [1055, 851], [1050, 862], [1043, 870], [1034, 873], [1027, 870], [1029, 858], [1026, 846]], (222, 180, 180), 0.9, 0.8, 60)
    L.poligono([[1029, 832], [1036, 827.5], [1044, 828], [1049, 834], [1051, 843], [1046, 845], [1041, 840], [1035, 842], [1029, 847], [1026, 841]], medio, 1, 0.3, 60)
    L.poligono([[1029, 833], [1036, 828], [1043, 829], [1040, 834], [1034, 835], [1030, 842], [1027, 842]], osc, 1, 0.3, 40)
    L.poligono([[1031, 849], [1037, 846.5], [1043, 849], [1045.5, 856], [1042, 863], [1035, 866.5], [1026, 869], [1029.5, 862], [1031.5, 856]], osc, 1, 0.3, 50)
    L.linea([[1025, 842], [1028, 832], [1036, 826], [1045, 826], [1051.5, 832], [1054.5, 844], [1053.5, 856], [1047, 865]], [0.6, 1.5, 1.7, 1.6, 1.4, 1.2, 0.9, 0.3], TINTA, 0.9)
    L.linea([[1028, 846], [1031.5, 851], [1031, 859], [1026, 866], [1022, 872]], [0.8, 1.5, 1.6, 1.4, 0.5], TINTA, 0.9)
    m = np.nonzero(~ore)
    frente_ = np.abs(an[m]) < np.pi / 2
    dx, Y_ = np.abs(X[m] - CX), Y[m]
    corte = 715 - np.sqrt((.62 * dx) ** 2 + 9)  # borde de abajo de la sombra del mentón, en V con la punta redondeada
    corte += (765 - corte) * suave((np.abs(an[m]) - .95) / .55)  # a los costados baja en curva, como en la hoja
    L.mezcla(m, suave((corte - Y_) / 1.2 + 0.5), PIEL_SOMBRA)
    fondo = 682 - .86 * np.abs(an[m]) * 63 - Y_  # px adentro de la V oscura de abajo del mentón, que se afina hacia los costados
    trama = sum(suave((.55 - np.abs((X[m] * .5 + k * Y_ * .87) % 2.8 - 1.4)) / .4) for k in (1, -1))
    L.mezcla(m, frente_ * suave(fondo / 1.2 + .5), (56, 27, 36))
    L.mezcla(m, frente_ * suave((fondo - 1.5) / 1.2) * np.clip(trama, 0, 1) * .55, (112, 66, 78))
    L.linea([[704, 688], [698, 704], [689, 722], [680, 742], [672, 760]], [0.5, 5, 6, 5, 2.5], (222, 180, 181), 0.7)
    L.linea([[615, 702], [620, 712], [627, 728], [634, 748], [640, 762]], [0.4, 2, 3, 4, 2.5], (222, 180, 181), 0.7)
    return L.rgb
