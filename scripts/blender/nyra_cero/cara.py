"""Cabeza de NYRA desde cero: secciones horizontales medidas en las hojas + rasgos, con ranuras para ojos y boca.

Ejes de Blender: x = izquierda de NYRA, -y = frente, z = arriba. Metros. Los puntos dibujados están en px del
retrato_frente (1254 px), que es la hoja con más resolución; `px()` los pasa a metros.
"""
import numpy as np

ESC, CX, CY, Z_OJO = 2080.0, 650.5, 467.0, 1.449  # px por metro, eje de la cara y altura de los ojos (la del rig actual)


def px(p):
    p = np.asarray(p, float)
    return np.stack([(p[..., 0] - CX) / ESC, Z_OJO + (CY - p[..., 1]) / ESC], -1)


def spline(t, v):
    """Spline cúbica natural; v puede tener varias columnas."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    v2 = v.reshape(len(t), -1)
    n, h = len(t), np.diff(t)
    A, r = np.zeros((n, n)), np.zeros_like(v2)
    A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((v2[i + 1] - v2[i]) / h[i] - (v2[i] - v2[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, r)

    def f(x):
        x = np.clip(np.asarray(x, float), t[0], t[-1])
        k = np.clip(np.searchsorted(t, x, side='right') - 1, 0, n - 2)
        a, b, hk = (t[k + 1] - x)[..., None], (x - t[k])[..., None], h[k][..., None]
        y = (M[k] * a**3 + M[k + 1] * b**3) / (6 * hk) + (v2[k] / hk - M[k] * hk / 6) * a + (v2[k + 1] / hk - M[k + 1] * hk / 6) * b
        return y.reshape(x.shape + v.shape[1:])
    return f


def suave(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# z, medio ancho, frente (perfil sin nariz ni labios), y del ancho máximo, atrás, exponente del frente (2 = elipse)
FILAS = np.array([
    [1.3549, 0.0000, -0.0420, -0.0420, -0.0420, 2.0],
    [1.3553, 0.0036, -0.0528, -0.0425, -0.0300, 2.0],
    [1.3566, 0.0072, -0.0578, -0.0420, -0.0170, 2.0],
    [1.3590, 0.0120, -0.0605, -0.0410, -0.0080, 2.0],
    [1.3630, 0.0196, -0.0625, -0.0380, 0.0000, 2.0],
    [1.3697, 0.0314, -0.0643, -0.0300, 0.0130, 2.0],
    [1.3790, 0.0437, -0.0662, -0.0190, 0.0300, 2.05],
    [1.3900, 0.0550, -0.0688, -0.0080, 0.0500, 2.1],
    [1.4040, 0.0642, -0.0710, 0.0030, 0.0720, 2.3],
    [1.4187, 0.0704, -0.0716, 0.0090, 0.0900, 2.55],
    [1.4340, 0.0755, -0.0708, 0.0145, 0.1030, 2.8],
    [1.4500, 0.0803, -0.0699, 0.0195, 0.1150, 3.0],
    [1.4680, 0.0840, -0.0712, 0.0240, 0.1250, 2.9],
    [1.4870, 0.0862, -0.0726, 0.0280, 0.1310, 2.65],
    [1.5060, 0.0866, -0.0716, 0.0300, 0.1320, 2.4],
    [1.5250, 0.0842, -0.0674, 0.0310, 0.1270, 2.25],
    [1.5430, 0.0780, -0.0592, 0.0300, 0.1160, 2.1],
    [1.5600, 0.0665, -0.0450, 0.0280, 0.0970, 2.0],
    [1.5740, 0.0480, -0.0240, 0.0270, 0.0730, 2.0],
    [1.5820, 0.0260, -0.0010, 0.0260, 0.0500, 2.0],
    [1.5845, 0.0000, 0.0260, 0.0260, 0.0260, 2.0],
])
_t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(FILAS[:, :3], axis=0), axis=1))])
en_t = spline(_t, FILAS)
_tt = np.linspace(0, _t[-1], 6000)
_tz = np.maximum.accumulate(en_t(_tt)[:, 0])
t_de_z = lambda z: np.interp(z, _tz, _tt)

# Adelanto del perfil (hacia -y) en el eje: nariz y labios. z, cuánto
_nariz = spline(*np.array([[1.3600, 0], [1.3960, 0.0002], [1.4000, 0.0032], [1.4040, 0.0072], [1.4085, 0.0120], [1.4125, 0.0160], [1.4155, 0.0172],
                           [1.4185, 0.0152], [1.4235, 0.0105], [1.4300, 0.0058], [1.4380, 0.0022], [1.4460, 0.0004], [1.4600, 0], [1.60, 0]]).T)
_labios = spline(*np.array([[1.3500, 0], [1.3660, 0.0], [1.3720, 0.0006], [1.3762, 0.0032], [1.3800, 0.0054], [1.3832, 0.0050], [1.3860, 0.0036], [1.3885, 0.0062],
                            [1.3915, 0.0086], [1.3945, 0.0078], [1.3980, 0.0060], [1.4030, 0.0034], [1.4100, 0.0010], [1.4200, 0], [1.60, 0]]).T)


def rasgos(x, z):
    ax = np.abs(x)
    n = _nariz(z) * np.exp(-(ax / (0.0056 + 0.0022 * suave((1.4125 - z) / 0.010))) ** 1.8)
    l = _labios(z) * np.exp(-(ax / 0.0150) ** 2.2)
    cuenca = -0.0024 * np.exp(-((ax - 0.0440) / 0.022) ** 2 - ((z - 1.4490) / 0.014) ** 2)
    pomulo = 0.0014 * np.exp(-((ax - 0.0430) / 0.018) ** 2 - ((z - 1.4160) / 0.014) ** 2)
    return n + l + cuenca + pomulo


def frente(x, z, rel=1.0):
    """y de la cara en (x, z). Pasado el costado sigue en línea recta, para pestañas que sobresalen."""
    _, a, yf, ym, _, n = np.moveaxis(en_t(t_de_z(z)), -1, 0)
    ax, lim = np.abs(x), 0.90
    r = np.minimum(ax / np.maximum(a, 1e-6), lim)
    b = ym - yf
    y = ym - b * (1 - r**n) ** (1 / n)
    pend = np.minimum(b / np.maximum(a, 1e-6) * r ** (n - 1) * (1 - r**n) ** (1 / n - 1), 1.1)
    return y + pend * np.maximum(ax - lim * a, 0) - rel * rasgos(x, z)


# --- Ojos y boca: curvas en px del retrato (ojo del lado +x; el otro es espejo) ------------------------------------
OJO_SUP = px([[700, 470], [705, 462], [713, 455], [728, 449.5], [745, 447.5], [762, 447.5], [776, 450], [786, 457], [791, 470]])
OJO_INF = px([[700, 470], [706, 479], [718, 488], [735, 493], [752, 493.5], [768, 489], [780, 481], [787, 474], [791, 470]])
OJO_CER = px([[700, 473], [708, 480], [720, 485.5], [735, 488.5], [750, 488.5], [765, 485.5], [778, 479.5], [786, 473.5], [791, 469]])
BOCA_X = 0.0108
Z_BOCA, Z_RAN = 1.3860, 1.4470


def curva(p):
    """z(x) suave por los puntos."""
    f = spline(p[:, 0], p[:, 1])
    return lambda x: f(np.clip(x, p[0, 0], p[-1, 0]))


_sup, _inf, _cer = curva(OJO_SUP), curva(OJO_INF), curva(OJO_CER)


def parpados(x, forma=None):
    """z del borde de arriba y de abajo para |x| dentro del ojo. `forma`: función de x que los cambia (expresiones.py)."""
    return (_sup(x), _inf(x)) if forma is None else forma(x)


X1, X2 = OJO_SUP[0, 0], OJO_SUP[-1, 0]
_ae = float(en_t(t_de_z(Z_RAN))[1])
_am = float(en_t(t_de_z(Z_BOCA))[1])


def _tramo(a, b, n):
    return list(np.linspace(a, b, n, endpoint=False))


def columnas():
    f1, f2, fm = (np.arcsin(v) for v in (X1 / _ae, X2 / _ae, BOCA_X / _am))
    med = np.array(_tramo(0, fm, 10) + _tramo(fm, f1, 3) + _tramo(f1, f2, 22) + _tramo(f2, np.pi / 2, 9) + _tramo(np.pi / 2, np.pi, 12) + [np.pi])
    return np.concatenate([-med[:0:-1], med]), 10, 13, 35


def filas():
    z = np.concatenate([
        [1.35490, 1.35510, 1.35545, 1.35600, 1.35680, 1.35790, 1.35930, 1.36100, 1.36300, 1.36530, 1.36780, 1.37040, 1.37300, 1.37540, 1.37760, 1.37960, 1.38130, 1.38280, 1.38400, 1.38500],
        [Z_BOCA], [1.38700, 1.38810, 1.38940, 1.39090, 1.39260, 1.39440, 1.39630, 1.39820], np.arange(1.4000, 1.4445, 0.0018)[:-1], [1.4432, 1.4452],
        [Z_RAN], [1.4490, 1.4512, 1.4535, 1.4560], np.arange(1.4585, 1.5000, 0.0030), np.arange(1.5000, 1.5600, 0.0060), [1.5600, 1.5660, 1.5715, 1.5760, 1.5795, 1.5820, 1.58365, 1.5845]])
    return z, int(np.argmin(np.abs(z - Z_BOCA))), int(np.argmin(np.abs(z - Z_RAN)))


def _peso(s):
    s = np.clip(s, 0, 1)
    return (1 - s) ** 2 * (1 + 2 * s)


def en_piel(p, d, abajo, adel=0.0):
    """Puntos (N, 2) de la zona de la boca corridos `d`, apoyados en la piel: el relieve de los labios viaja con ellos."""
    x, z = p[:, 0] + d[0], p[:, 1] + d[1]
    return np.stack([x, frente(x, z, 0) - rasgos(p[:, 0], p[:, 1]) + .12 * np.maximum(-d[1], 0) * abajo - adel, z], -1)


def malla(ojo_l=None, ojo_r=None, boca=None):
    """Cabeza sin orejas ni cuello. Devuelve vértices, caras y uv; misma topología para cualquier expresión.
    ojo_*: ver parpados(). boca: función (q, arriba) → corrimiento (x, z) del labio, con q = -1..1 de comisura a comisura."""
    fi, jm, j1, j2 = columnas()
    zf, im, ie = filas()
    R, C, c0 = len(zf), len(fi), len(fi) // 2
    tt = t_de_z(zf)
    tt[0], tt[-1] = 0, _t[-1]
    z, a, yf, ym, yb, n = (v[:, None] for v in np.moveaxis(en_t(tt), -1, 0))
    fr = np.abs(fi) <= np.pi / 2 + 1e-9
    x0, z0 = a * np.sin(fi)[None], np.repeat(z, C, 1)
    xe = np.abs(_ae * np.sin(fi))
    # corrimiento vertical de cada columna por el ojo: adentro sigue el párpado, afuera se apaga
    dU, dL = np.zeros(C), np.zeros(C)
    for lado, forma in ((1, ojo_l), (-1, ojo_r)):
        m = fr & (np.sign(fi) == lado)
        u, l = parpados(np.clip(xe, X1, X2), forma)
        ap = np.exp(-(np.maximum(np.maximum(X1 - xe, xe - X2), 0) / 0.011) ** 2)
        dU[m], dL[m] = ((u - Z_RAN) * ap)[m], ((l - Z_RAN) * ap)[m]
    arriba = z0 + dU * _peso((z0 - Z_RAN) / 0.036)
    abajo = z0 + dL * _peso((Z_RAN - z0) / 0.032)
    zz = np.where(z0 >= Z_RAN - 1e-9, arriba, abajo)

    def punto(x, zc, j):
        """Frente por la superficie; atrás por la sección elíptica."""
        y = frente(x, zc)
        return np.stack([x, y, zc], -1)
    V = np.zeros((R, C, 3))
    V[:, fr] = punto(x0[:, fr], zz[:, fr], None)
    labio = V[im].copy()  # borde de abajo de la ranura de la boca
    if boca is not None:
        xm = _am * np.sin(fi)
        q, lat = np.clip(xm / BOCA_X, -1, 1), np.exp(-(np.maximum(np.abs(xm) - BOCA_X, 0) / .030) ** 2)  # ancho, para que el lunar viaje con la piel sin estirarse
        for arriba in (True, False):
            f = _peso((z0 - Z_BOCA) / .018 if arriba else (Z_BOCA - z0) / .030)
            dx, dz = boca(q, arriba)
            dx, dz = dx * lat * _peso(np.abs(z0 - Z_BOCA) / .045) * np.minimum(a / _am, 1), dz * lat
            # lejos del labio la piel no copia la forma de la boca: se mueve como una campana suave, y así no se pliega en las comisuras
            m = suave(np.abs(z0 - Z_BOCA) / .008)
            dz = (dz * (1 - m) + boca(np.zeros(1), arriba)[1][0] * np.exp(-(xm / .020) ** 2) * m) * f
            if not arriba:
                dz = dz - boca.mandibula * (1 - f) * np.exp(-(x0 / .040) ** 2)  # el mentón baja un poco
            m = fr[None] & ((np.arange(R) >= im) == arriba)[:, None] & (np.abs(z0 - Z_BOCA) < .040)
            P, k = en_piel(np.stack([x0[m], zz[m]], -1), (dx[m], dz[m]), not arriba), suave((1.378 - z0[m]) / .010)
            P[:, 1] += (V[m][:, 1] - P[:, 1]) * k  # el mentón baja entero, sin cambiar de forma
            V[m] = P
        dx, dz = boca(q, False)
        labio[fr] = en_piel(np.stack([x0[im, fr], zz[im, fr]], -1), (dx[fr], dz[fr]), True)
    at = ~fr
    V[:, at, 0], V[:, at, 2] = x0[:, at], z0[:, at]
    V[:, at, 1] = (ym + (yb - ym) * np.abs(np.cos(fi))[None])[:, at]
    if boca is not None:  # lo de abajo de la mandíbula acompaña al mentón y se funde hacia el cuello: quieto, hacía papada al abrir la boca
        for j in (jc for jc in range(C) if np.isclose(np.abs(fi[jc]), np.pi / 2)):
            baja = V[:, j, 2] - zz[:, j]
            lado = at & (np.sign(fi) == np.sign(fi[j]))
            V[:, lado, 2] += baja[:, None] * np.exp(-((V[:, lado, 1] - ym) / .030) ** 2)
    borde = np.isclose(np.abs(fi), np.pi / 2)
    V[:, borde, 1] = ym
    V[0], V[-1] = V[0].mean(0), V[-1].mean(0)
    uv = np.zeros((R, C, 2))
    uv[..., 0], uv[..., 1] = uv_de(V[..., 0], V[..., 2], fi[None] * np.ones((R, 1)), tt[:, None] * np.ones((1, C)))
    verts, uvs = [V.reshape(-1, 3)], [uv.reshape(-1, 2)]
    tot = R * C
    g = np.arange(tot).reshape(R, C)
    inf = {}  # (fila, columna) → índice de la copia de abajo de cada ranura
    ojos = [(c0 + j1, c0 + j2), (c0 - j2, c0 - j1)]
    for a_, b_ in ojos:
        js = np.arange(a_ + 1, b_)
        p = punto(x0[ie, js], (np.full(len(js), Z_RAN) + dL[js]), None)
        verts.append(p)
        uvs.append(np.stack(uv_de(p[:, 0], p[:, 2]), -1))
        inf.update({(ie, j): tot + k for k, j in enumerate(js)})
        tot += len(js)
    js = np.arange(c0 - jm + 1, c0 + jm)
    verts.append(labio[js])
    uvs.append(uv[im, js].copy())
    inf.update({(im, j): tot + k for k, j in enumerate(js)})
    tot += len(js)
    caras = []
    for i in range(R - 1):
        for j in range(C - 1):
            q = [g[i, j], g[i, j + 1], inf.get((i + 1, j + 1), g[i + 1, j + 1]), inf.get((i + 1, j), g[i + 1, j])]
            if i == 0:
                q = [q[0], q[2], q[3]]
            elif i == R - 2:
                q = [q[0], q[1], q[2]]
            caras.append(q)
    # borde del párpado: el anillo de la abertura entra hacia la cabeza
    for a_, b_ in ojos:
        an = [g[ie, j] for j in range(a_, b_ + 1)] + [inf[(ie, j)] for j in range(b_ - 1, a_, -1)]
        P, U = np.concatenate(verts)[an], np.concatenate(uvs)[an]
        c = P.mean(0)
        Q = P + (P - c) * [0.04, 0, 0.18] + [0, 0.0075, 0]
        verts.append(Q)
        uvs.append(U)
        m = len(an)
        caras += [[an[k], tot + k, tot + (k + 1) % m, an[(k + 1) % m]] for k in range(m)]
        tot += m
    return np.concatenate(verts), caras, np.concatenate(uvs)


def uv_de(x, z, fi=None, t=None):
    """uv de la piel: el frente ocupa el 84 % del ancho. Con solo (x, z) supone el frente."""
    if t is None or fi is None:
        t = t_de_z(z)
        fi = np.arcsin(np.clip(x / np.maximum(en_t(t)[..., 1], 1e-6), -1, 1))
    else:
        d = np.abs(fi) <= np.pi / 2
        t = np.where(d, t_de_z(z), t)
        t = np.where(np.asarray(z) >= FILAS[-1, 0] - 1e-6, _t[-1], t)
    g = np.abs(fi) / (np.pi / 2)
    u = 0.5 + np.sign(fi) * np.where(g <= 1, 0.42 * g, 0.42 + 0.08 * (g - 1))
    return u, 0.01 + 0.98 * t / _t[-1]


def mapa_uv(n):
    """Posición (x, y, z) del frente para cada texel de la textura de la cara (n×n, fila 0 = v 0)."""
    u, v = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n)
    t = np.clip((v - 0.01) / 0.98, 0, 1) * _t[-1]
    fi = np.clip((u - 0.5) / 0.42, -1, 1) * np.pi / 2
    z, a = en_t(t)[..., 0], en_t(t)[..., 1]
    x = a * np.sin(fi)
    return x, z


# --- Trazos: cintas finas apoyadas en la cara ----------------------------------------------------------------------
def cinta(sup, inf, adel=0.0012, vuelo=0.0, espejo=False, ala=None):
    """Tira entre dos curvas (N, 2) en (x, z). `vuelo`: cuánto más sale el borde de abajo. `ala`: pendiente
    con la que sigue pasada la comisura (el rabillo se despega de la sien para asomar entre el pelo)."""
    s = -1 if espejo else 1

    def f(p, o):
        x = p[:, 0] if ala is None else np.minimum(p[:, 0], X2 - 0.002)
        return np.stack([s * p[:, 0], frente(x, p[:, 1]) - o + (0 if ala is None else ala) * (p[:, 0] - x), p[:, 1]], -1)
    n = len(sup)
    V = np.concatenate([f(sup, adel), f(inf, adel + vuelo)])
    q = [[k, n + k, n + k + 1, k + 1] for k in range(n - 1)]
    return V, q if not espejo else [c[::-1] for c in q]


def remuestrear(p, n):
    p = np.asarray(p, float)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))])
    return spline(t, p)(np.linspace(0, t[-1], n))


def trazo(pts, anchos, n=24, cap=0):
    """Curva central en px + anchos en px → bordes de arriba y abajo en metros."""
    p = remuestrear(np.column_stack([pts, anchos]), n)
    c, w = p[:, :2], np.maximum(p[:, 2], 0)
    d = np.gradient(c, axis=0)
    nrm = np.stack([d[:, 1], -d[:, 0]], -1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    nrm *= np.where(nrm[:, 1:] > 0, -1, 1)  # hacia arriba en la imagen (y chica)
    return px(c + nrm * w[:, None] / 2), px(c - nrm * w[:, None] / 2)


PESTANA_INF = np.array([[686, 480], [696, 470], [705, 462], [715, 456.5], [729, 453], [746, 452], [764, 452.5], [780, 454.5], [794, 458], [805, 459], [814, 452.5], [829, 445]], float)
PESTANA_SUP = np.array([[686, 480], [692, 469], [700, 459.5], [711, 451], [727, 444.5], [745, 440.5], [764, 438.5], [782, 438.5], [797, 440], [807, 442], [816, 443.5], [829, 445]], float)
CUNA = ([[800, 449], [795.5, 460], [789, 472], [780, 485]], [22, 15, 8, 0])  # la cuña que baja por la comisura de afuera
PUNTAS = [([[716, 454], [705, 461], [697, 470], [693, 478]], [5, 5, 3, 0]), ([[708, 456], [697, 463], [689, 471]], [4, 3.5, 0])]
CEJA = ([[683, 414.5], [692, 409.5], [705, 406], [722, 402.5], [742, 399.5], [765, 397.8], [790, 399], [817, 402.5]], [2, 9, 9.8, 8.4, 6.8, 5.2, 3.2, 0.4])
PLIEGUE = ([[694, 452], [706, 444.5], [726, 437.5], [750, 434], [774, 433.8], [792, 436.5]], [0.6, 1.8, 2.0, 2.0, 1.8, 0.5])
BOCA = ([[627.5, 599.6], [636, 597.9], [645, 597.4], [651, 597.8], [657, 597.4], [666, 597.9], [674.5, 599.6]], [0.8, 2.4, 2.3, 2.1, 2.3, 2.4, 0.8])


def pestanas(forma=None, espejo=False):
    """Banda del delineado con rabillo, cuña y dos puntas adentro. Todo sigue al párpado; con el ojo cerrado se afina."""
    def baja(p):  # p en metros
        x = np.clip(p[:, 0], X1, X2)
        u, n, g = _sup(x), parpados(x, forma)[0], getattr(forma, 'grosor', 1.)
        q, d = p.copy(), p[:, 1] - u
        k = np.exp(-(np.maximum(p[:, 0] - X2, 0) / 0.02) ** 2)
        q[:, 1] = p[:, 1] + (n - u) * k + d * (np.where(d > 0, g, g * g * .6 if g < 1 else 1.) - 1) * k
        return q
    partes = [cinta(baja(px(remuestrear(PESTANA_SUP, 40))), baja(px(remuestrear(PESTANA_INF, 40))), 0.0012, 0.0016, espejo, ala=0.55)]
    for t in [CUNA] + PUNTAS:
        a, b = trazo(*t, n=14)
        partes.append(cinta(baja(a), baja(b), 0.0016, 0.0006, espejo, ala=0.55))
    return juntar(partes)


def juntar(partes):
    V, F, o = [], [], 0
    for v, f in partes:
        V.append(v)
        F += [[i + o for i in c] for c in f]
        o += len(v)
    return np.concatenate(V), F


# --- Globo del ojo e iris ------------------------------------------------------------------------------------------
IRIS_C, IRIS_R = px([742, 465]), 28.5 / ESC


def fondo_ojo(x, z):
    """y de la esclerótica: la cara lisa, hundida y un poco más plana que la piel."""
    ax = np.abs(x)
    return frente(x, z, 0) + 0.0066 - 0.0022 * suave((ax - 0.050) / 0.022)


def esclera(espejo=False, nx=22, nz=14, margen=1):
    """margen=0: solo lo que se ve con el ojo abierto (lo usa el pelo translúcido)."""
    s = -1 if espejo else 1
    X, Z = np.meshgrid(np.linspace(0.0195 - .0035 * margen, 0.0720 + .0035 * margen, nx), np.linspace(1.4310 - .003 * margen, 1.4640 + .0035 * margen, nz))
    X = np.minimum(X, en_t(t_de_z(Z))[..., 1] - 0.0050)  # la esquina de afuera asomaba por el pómulo
    V = np.stack([s * X, fondo_ojo(X, Z) + 0.0026 * margen, Z], -1).reshape(-1, 3)  # más hondo que el iris: si no, al mirar de costado lo recortaba
    g = np.arange(nx * nz).reshape(nz, nx)
    F = [[g[i, j], g[i, j + 1], g[i + 1, j + 1], g[i + 1, j]] for i in range(nz - 1) for j in range(nx - 1)]
    uv = np.stack([np.clip((X - 0.0195) / 0.0525, 0, 1) * 0.48 + 0.01, np.clip((Z - 1.4310) / 0.0330, 0, 1) * 0.96 + 0.02], -1).reshape(-1, 2)
    return V, F if not espejo else [f[::-1] for f in F], uv


def iris(espejo=False, na=48, nr=6):
    s = -1 if espejo else 1
    r = np.linspace(0, 1, nr + 1)[1:]
    an = np.arange(na) * 2 * np.pi / na
    P = np.concatenate([[[0, 0]], np.stack([np.outer(r, np.cos(an)), np.outer(r, np.sin(an))], -1).reshape(-1, 2)])
    X, Z = s * IRIS_C[0] + P[:, 0] * IRIS_R, IRIS_C[1] + P[:, 1] * IRIS_R
    V = np.stack([X, fondo_ojo(X, Z) - 0.0009, Z], -1)
    F = [[0, 1 + k, 1 + (k + 1) % na] for k in range(na)]
    F += [[1 + i * na + k, 1 + (i + 1) * na + k, 1 + (i + 1) * na + (k + 1) % na, 1 + i * na + (k + 1) % na] for i in range(nr - 1) for k in range(na)]
    uv = np.stack([0.75 + P[:, 0] * 0.24, 0.5 + P[:, 1] * 0.48], -1)
    return V, F, uv


# --- Orejas y cuello -----------------------------------------------------------------------------------------------
# contorno de la oreja en px de cabeza_6_vistas (perfil izquierdo), del frente arriba al frente abajo pasando por atrás
OREJA = np.array([[1017, 838], [1021, 828], [1028, 821.5], [1037, 819], [1046, 819.5], [1053, 825], [1058, 836], [1060, 849], [1057.5, 861], [1050, 871], [1040, 880.5], [1030, 885], [1021, 884], [1016.5, 878]], float)
OREJA_C = np.array([1031.0, 853.0])


def costado(y, z):
    """Medio ancho de la cabeza en (y, z), del ancho máximo hacia atrás."""
    _, a, _, ym, yb, _ = np.moveaxis(en_t(t_de_z(z * np.ones_like(y))), -1, 0)
    return a * np.sqrt(np.clip(1 - (np.maximum(y - ym, 0) / (yb - ym)) ** 2, 0, 1))


def oreja(espejo=False, na=44, nr=9):
    """Disco con borde levantado (hélix) y hueco (concha), girado hacia afuera y adelante."""
    s = -1 if espejo else 1
    cerrado = np.vstack([OREJA, OREJA[:1]])
    cont = remuestrear(cerrado, na + 1)[:-1]
    r = np.linspace(0, 1, nr + 1)[1:]
    P = np.concatenate([[OREJA_C], (OREJA_C + (cont - OREJA_C)[None] * r[:, None, None]).reshape(-1, 2)])
    rr = np.concatenate([[0], np.repeat(r, na)])
    e, f = (P[:, 0] - 1017) / 1090 * 1.10, (950 - P[:, 1]) / 1090 + 1.3548  # e: de adelante hacia atrás; f: altura
    f = 1.4600 + (f - 1.4750) * 0.88
    g = 0.0045 * np.exp(-((rr - 0.86) / 0.13) ** 2) - 0.0045 * np.exp(-(rr / 0.55) ** 2)
    y = 0.030 + e * 0.80
    # nace de la cabeza: adelante va metida 4 mm en la piel y atrás se separa hasta 16 mm
    x = 0.6 * costado(y, f) + 0.4 * costado(y, 1.435) - 0.004 + 0.020 * np.clip(e / 0.042, 0, 1) ** 1.3 + g
    V = np.stack([s * x, y, f], -1)
    # dorso: el borde vuelve hasta adentro de la cabeza, así no queda flotando
    D = V[1 + (nr - 1) * na:]
    y2, f2 = D[:, 1] + (V[0, 1] - D[:, 1]) * 0.25, D[:, 2] + (V[0, 2] - D[:, 2]) * 0.20
    D2 = np.stack([s * (costado(y2, f2) - 0.006), y2, f2], -1)
    F = [[0, 1 + k, 1 + (k + 1) % na] for k in range(na)]
    F += [[1 + i * na + k, 1 + (i + 1) * na + k, 1 + (i + 1) * na + (k + 1) % na, 1 + i * na + (k + 1) % na] for i in range(nr - 1) for k in range(na)]
    o, b = len(V), 1 + (nr - 1) * na
    F += [[b + k, o + k, o + (k + 1) % na, b + (k + 1) % na] for k in range(na)]
    # y va hacia atrás: visto desde afuera el contorno gira al revés en el lado +x
    if s < 0:
        F = [c[::-1] for c in F]
    uv = np.stack([(P[:, 0] - 1010) / 58 * 0.48 + 0.01, (890 - P[:, 1]) / 76 * 0.96 + 0.02], -1)
    return np.concatenate([V, D2]), F, np.concatenate([uv, uv[b:]])


CUELLO = np.array([  # z, centro y, radio x, radio y
    [1.4100, 0.0440, 0.0340, 0.0380], [1.3850, 0.0410, 0.0345, 0.0385], [1.3600, 0.0380, 0.0350, 0.0392], [1.3350, 0.0355, 0.0364, 0.0402],
    [1.3150, 0.0335, 0.0400, 0.0422], [1.3000, 0.0320, 0.0470, 0.0455], [1.2880, 0.0300, 0.0580, 0.0500], [1.2780, 0.0280, 0.0740, 0.0560]])  # más ancho que en la hoja y abierto hacia los hombros: calcado se veía fino y largo


def cuello(nf=20, nc=40):
    f = spline(-CUELLO[:, 0], CUELLO[:, 1:])
    z = np.linspace(CUELLO[0, 0], CUELLO[-1, 0], nf)
    c, rx, ry = f(-z).T
    an = np.linspace(-np.pi, np.pi, nc + 1)
    V = np.stack([rx[:, None] * np.sin(an), c[:, None] - ry[:, None] * np.cos(an), np.repeat(z[:, None], nc + 1, 1)], -1)
    g = np.arange(nf * (nc + 1)).reshape(nf, nc + 1)
    F = [[g[i + 1, j], g[i + 1, j + 1], g[i, j + 1], g[i, j]] for i in range(nf - 1) for j in range(nc)]
    uv = np.stack([0.51 + 0.48 * (an + np.pi) / (2 * np.pi) * np.ones((nf, 1)), 0.02 + 0.96 * (z[:, None] - z[-1]) / (z[0] - z[-1]) * np.ones(nc + 1)], -1)
    return V.reshape(-1, 3), F, uv.reshape(-1, 2)


if __name__ == '__main__':  # control: la topología no cambia con el parpadeo y la malla no se pliega
    V, F, U = malla()
    cierra = lambda x: (_cer(x), _cer(x))
    V2, F2, _ = malla(cierra, cierra)
    assert F == F2 and V.shape == V2.shape and np.isfinite(V).all() and np.isfinite(V2).all()
    assert U.min() >= 0 and U.max() <= 1
    print('cara ok', V.shape, len(F), V.min(0).round(4), V.max(0).round(4))
