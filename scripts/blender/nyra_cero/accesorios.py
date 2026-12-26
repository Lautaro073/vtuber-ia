"""Zapatillas y auriculares."""
import numpy as np
from cara import suave
from tela import _pinta_tris, atlas, cartas, curva, normales, rejilla, rellenar, superficie, tapa, unit
from ropa import COPAS, I, spline, tubo

GOMA, GOMA_S, GOMA_L = (206, 188, 194), (164, 144, 154), (228, 214, 218)
LONA, LONA_S, LONA_L, HILO = (66, 45, 76), (44, 29, 52), (92, 66, 102), (30, 19, 36)
CORDON, CORDON_S = (186, 168, 178), (128, 108, 122)
c_ = lambda v: np.array(v, np.float32) / 255

# --- Zapatilla, con la punta hacia adelante (-y) y el eje en x = 0 ----------------------------------------------------
_alto = curva([(-.142, .040), (-.131, .053), (-.115, .062), (-.095, .069), (-.075, .082), (-.055, .100), (-.030, .117), (0, .130), (.040, .134), (.085, .128), (.110, .105)])
PIE_X, ABRE = .087, np.radians(4)


def _planta(P, w=.0525):
    """1 en el borde de la suela mirada desde arriba."""
    u, y = np.abs(P[..., 0]), P[..., 1]
    ancho = w - .0105 * suave((y + .06) / .09)
    largo = np.where(y < -.06, (-.06 - y) / .081, np.maximum(y - .068, 0) / .041)
    return ((u / ancho) ** 2.4 + largo ** 2.4) ** (1 / 2.4)


PERFIL_SUELA = [(-.022, .0345), (-.0045, .0342), (-.0014, .0332), (0, .0305), (.0006, .0265), (.0006, .0070), (-.0004, .0026), (-.0030, .0002), (-.0060, 0), (-.030, 0)]  # hacia afuera del borde, altura


def suela(cols=72):
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    d, r = np.stack([np.sin(a), -np.cos(a)], -1), np.full(cols, .05)
    for _ in range(60):  # del centro hacia afuera, hasta el borde de la planta
        r = r - np.clip((_planta(np.concatenate([d * r[:, None] + [0, -.025], 0 * d[:, :1]], -1)) - 1) * .04, -.01, .01)
    o = np.array(PERFIL_SUELA)
    q = d * (r + o[:, 0, None])[..., None] + [0, -.025]
    z = np.repeat(o[:, 1, None], cols, 1) + .0055 * suave((-q[..., 1] - .10) / .05)  # la punta sube apenas
    V, F, uv = rejilla(np.concatenate([q, z[..., None]], -1), True)
    if np.mean((normales(V, F) * (V - [0, -.025, .017])).sum(-1)) < 0:
        F = F[:, ::-1]
    k, n = len(V), cols + 1
    V, F2 = tapa(V, F, np.arange(k - n, k))
    abajo = F2[len(F):]
    if normales(V, abajo)[k, 2] > 0:
        abajo = abajo[:, [1, 0, 2, 3]]
    return V, np.vstack([F, abajo]), np.vstack([uv, uv[-n // 2] + [0, .01]])


def capellada(P):
    h = _alto(P[..., 1])[0]
    r = (_planta(P, .0495) ** 2.3 + (np.maximum(P[..., 2] - .022, 0) / np.maximum(h - .022, .01)) ** 2.3) ** (1 / 2.3)
    return np.maximum((r - 1) * .034, .020 - P[..., 2])


def zapatilla():
    out = []
    V, F, uv = suela()
    out.append(('Suela', V, F, normales(V, F), dict(uv=uv)))
    V, F, N = superficie(capellada, (-.058, -.158, .016), (.058, .114, .142), .0062)
    out.append(('Capellada', V, F, N, {}))

    def arriba(x, y):
        z = np.full(np.shape(x), .16)
        for _ in range(40):
            z = z - np.clip(capellada(np.stack([x, y, z], -1)), -.02, .02) * .8
        return z
    k = 0
    for i in range(5):  # cordones cruzados
        y0 = -.080 + i * .0135
        for s in (1, -1):
            x = np.linspace(-s * .0195, s * .0195, 12)
            y = y0 + np.linspace(0, .0135, 12)
            z = arriba(x, y) + .0016 + .0012 * np.sin(np.linspace(0, np.pi, 12)) * (1 if s > 0 else .2)
            V, F, uv = tubo(np.stack([x, y, z], -1), .0027, 7)
            out.append((f'Cordon{k}', V, F, None, dict(uv=uv)))
            k += 1
    for s in (1, -1):  # moño
        p = np.array([(0, -.020, .004), (s * .012, -.030, .009), (s * .027, -.040, .006), (s * .034, -.034, .003), (s * .025, -.022, .006), (0, -.018, .005)])
        q = spline(np.linspace(0, 1, 6), p)(np.linspace(0, 1, 20))
        z = arriba(q[:, 0], q[:, 1]) + q[:, 2] * .7
        V, F, uv = tubo(np.stack([q[:, 0], q[:, 1], z], -1), .0025, 7)
        out.append((f'Cordon{k}', V, F, None, dict(uv=uv)))
        k += 1
    return out


def zapatillas():
    out, base = [], zapatilla()
    for lado in (1, -1):
        n, c = ('left', 'L') if lado > 0 else ('right', 'R')
        ca, sa = np.cos(ABRE * lado), np.sin(ABRE * lado)
        G = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.]])
        for nom, V, F, N, o in base:
            W = {n + '_toes': suave((-.066 - V[:, 1]) / .022)}
            W[n + '_foot'] = 1 - W[n + '_toes']
            P = V @ G.T + [lado * PIE_X, 0, 0]
            m = normales(P, F)
            if N is None:
                N2 = m if np.mean((m * (P - P.reshape(-1, 8, 3).mean(1).repeat(8, 0))).sum(-1)) > 0 else -m
                F2 = F if N2 is m else F[:, ::-1]
            else:
                N2, F2 = N @ G.T, F
            out.append(dict(nom=f'Zap{nom}{c}', V=P, F=F2, N=N2, W=W, tipo='zap' + (nom if nom in ('Suela', 'Capellada') else 'Cordon'), local=V, **o))
            if nom == 'Capellada':
                out[-1]['cartas'] = cartas(P, F2, N2, (0, 9), ((2, 1), (1, -1), (1, 1), (0, -1), (0, 1)))
    return out


# --- Auriculares ------------------------------------------------------------------------------------------------------
# contorno de la copa, del fondo del hueco al disco de afuera: radio, avance por el eje, zona
COPA = [(.0004, .0190, 'hueco'), (.0185, .0190, 'hueco'), (.0205, .0170, 'hueco'), (.0212, .0110, 'hueco'), (.0216, .0060, 'labio'), (.0236, .0018, 'labio'), (.0272, .0000, 'labio'), (.0316, .0010, 'labio'), (.0356, .0044, 'almohada'),
        (.0380, .0096, 'almohada'), (.0384, .0142, 'almohada'), (.0370, .0180, 'almohada'), (.0350, .0196, 'surco'), (.0350, .0208, 'surco'), (.0386, .0214, 'aro'), (.0410, .0228, 'aro'), (.0418, .0254, 'aro'), (.0416, .0288, 'aro'),
        (.0404, .0304, 'aro'), (.0390, .0309, 'surco'), (.0390, .0317, 'surco'), (.0402, .0322, 'cono'), (.0402, .0344, 'cono'), (.0384, .0386, 'cono'), (.0346, .0444, 'cono'), (.0306, .0496, 'cono'), (.0284, .0522, 'cono'),
        (.0274, .0528, 'surco'), (.0272, .0536, 'filo'), (.0264, .0548, 'filo'), (.0250, .0550, 'filo'), (.0242, .0540, 'surco'), (.0234, .0538, 'disco'), (.0222, .0546, 'disco'), (.0130, .0556, 'disco'), (.0004, .0559, 'disco')]
ZONAS = {z: k for k, z in enumerate(('hueco', 'labio', 'almohada', 'surco', 'aro', 'cono', 'filo', 'disco'))}
LARGO_COPA = .028
BRILLO = 1.95  # ángulo de la copa donde va el reflejo grande
_GRISES = [0, .25, .5, .75, 1], ((17, 36, 59, 108, 172), (13, 29, 50, 96, 160), (20, 42, 66, 119, 185))
gris = lambda t: np.stack([np.interp(np.clip(t, 0, 1), _GRISES[0], v) for v in _GRISES[1]], -1).astype(np.float32) / 255  # negro violáceo de la hoja


def cinta_gruesa(puntos, alto, grueso, n=48, m=20):
    """Banda de canto redondeado por puntos; `alto` y `grueso` por punto. Devuelve V, F, N, avance (0..1) y vuelta (0..1)."""
    p = np.asarray(puntos, float)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    k = np.linspace(0, t[-1], n)
    q, h, g = spline(t, p)(k), np.interp(k, t, alto), np.interp(k, t, grueso)
    T = unit(np.gradient(q, axis=0))
    A = unit(np.array([0, 0, 1.]) - T * T[:, 2:])
    B = unit(np.cross(T, A))
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    sup = lambda v: np.sign(v) * np.abs(v) ** .5
    V, F, uv = rejilla(q[:, None] + h[:, None, None] * sup(np.sin(a))[None, :, None] * A[:, None] + g[:, None, None] * sup(np.cos(a))[None, :, None] * B[:, None], True)
    N = normales(V, F)
    if np.mean((N * (V - np.repeat(q, m + 1, 0))).sum(-1)) < 0:
        F, N = F[:, ::-1], -N
    b = np.arange(n) * (m + 1)
    N[b] = N[b + m] = unit(N[b] + N[b + m])
    return V, F, N, uv, np.stack([np.repeat(np.linspace(0, 1, n), m + 1), np.tile(np.linspace(0, 1, m + 1), n)], -1)


def auriculares():
    out = []
    pecho = lambda V: {'upper_chest': np.ones(len(V))}
    r_, a_ = np.array([q[0] for q in COPA]), np.array([q[1] for q in COPA])
    for c, (cen, e) in COPAS.items():
        cen, e = np.array(cen), unit(np.array(e))
        A = unit(np.cross([0, 0, 1.], e))
        B = np.cross(e, A)  # hacia arriba
        H = np.array([-.42, -.30, .85])  # la luz viene de arriba a la izquierda: gira la copa para que el reflejo caiga ahí en las dos
        an = np.linspace(0, 2 * np.pi, 64, endpoint=False) + np.arctan2(H @ B, H @ A) - BRILLO
        P = cen + r_[:, None, None] * (np.cos(an)[None, :, None] * A + np.sin(an)[None, :, None] * B) + (a_ - LARGO_COPA)[:, None, None] * e
        V, F, uv = rejilla(P, True)
        uv = np.stack([np.tile(np.linspace(0, .26, 65), len(COPA)), uv[:, 1]], -1)
        m = normales(V, F)
        if np.mean((m * (V - cen)).sum(-1)) < 0:
            F, m = F[:, ::-1], -m
        b = np.arange(len(COPA)) * 65
        m[b] = m[b + 64] = unit(m[b] + m[b + 64])
        out.append(dict(nom='Copa' + c, V=V, F=F, N=m, W=pecho(V), uv=uv, tipo='copa', tira=np.stack([np.tile(np.linspace(0, 1, 65), len(COPA)), np.repeat(np.arange(len(COPA)), 65) / 100.], -1), escala=1.4))
        # bisagra: sale del aro, arriba y atrás, en dos tramos, y se agarra de la vincha
        s = -1 if c == 'R' else 1
        base = cen + .1 * LARGO_COPA * e
        p = [base + B * .030 + A * 0, base + B * .0415 + np.array([s * .002, .007, 0]), (s * .0600, -.0200, 1.3285), (s * .0670, -.0030, 1.3330), (s * .0715, .0150, 1.3370)]  # por dentro del mechón lima, que cae al costado
        V, F, N, uv, tira = cinta_gruesa(p, [.0085, .0098, .0122, .0146, .0162], [.0050, .0052, .0056, .0060, .0062], 40)
        out.append(dict(nom='Bisagra' + c, V=V, F=F, N=N, W=pecho(V), uv=uv, tipo='bisagra', tira=tira, escala=1.4))
    p = np.array([(-.0702, .0080, 1.3355), (-.0745, .0350, 1.3400), (-.0630, .0770, 1.3465), (-.0345, .1020, 1.3495), (0, .1095, 1.3505)])
    p = np.vstack([p, p[-2::-1] * [-1, 1, 1]])
    V, F, N, uv, tira = cinta_gruesa(p, np.full(9, .0155), np.full(9, .0050), 56)
    out.append(dict(nom='Vincha', V=V, F=F, N=N, W=pecho(V), uv=uv, tipo='vincha', tira=tira))
    return out


def pintar_copa(L, n, d):
    """Plástico negro satinado: base casi pareja, reflejos anchos de borde nítido arriba y uno débil abajo, como en la hoja."""
    i, zona = L[:, 1] * 100, np.array([ZONAS[q[2]] for q in COPA])
    k = np.clip(np.floor(i + 1e-3).astype(int), 0, len(COPA) - 2)
    f = i - k
    z = np.where(f < .5, zona[k], zona[k + 1])
    an = L[:, 0] * 2 * np.pi
    haz = lambda c, w, s=.10: suave((w - np.abs((an - c + np.pi) % (2 * np.pi) - np.pi)) / s)  # reflejo entre dos ángulos
    es = lambda *q: np.isin(z, [ZONAS[v] for v in q])
    t = .30 + .22 * d
    # almohada: cuero con fruncidos en el costado, liso y con brillo suave en la cara
    fr = (L[:, 0] * 34 + .10 * np.sin(an * 5)) % 1
    largo = .55 + .45 * np.sin(np.floor(L[:, 0] * 34) * 2.4)
    arruga = suave((.16 - np.abs(fr - .5)) / .10) * suave((i - 7.4 - 1.2 * largo) / .8) * suave((11.4 - i) / .8)
    t = np.where(es('almohada'), .33 + .26 * d - .24 * arruga + .10 * suave((.12 - np.abs(fr - .74)) / .10) * suave((i - 8) / 1), t)
    t = np.where(es('labio'), .27 + .20 * d + .16 * suave((1.1 - np.abs(i - 6.4)) / .9) * haz(np.pi / 2, 1.2, .8), t)
    t = np.where(es('hueco'), .10 * suave((i - 1.5) / 2.5), t)
    t = np.where(es('surco'), .02, t)
    borde = lambda c, w: suave((w - np.abs(i - c)) / (w * .8))
    t = np.where(es('aro'), .34 + .16 * d + .52 * haz(BRILLO, .34) * suave((i - 14.8) / .5) * suave((18.2 - i) / .5) + .16 * haz(1.35, .16) + .10 * haz(-1.2, .5) + .22 * borde(15.0, .5) * haz(1.6, 1.3, .6), t)
    t = np.where(es('cono'), .31 + .16 * d + .46 * haz(BRILLO, .30) * suave((i - 21.2) / .5) * suave((25.8 - i) / .8) + .14 * haz(1.40, .14) + .12 * haz(-1.1, .5, .3) + .24 * borde(21.2, .6) * haz(1.6, 1.4, .6), t)
    t = np.where(es('filo'), .40 + .20 * d + .28 * haz(1.9, .7, .5) + .14 * haz(-1.2, .5, .4), t)
    t = np.where(es('disco'), .31 + .10 * d + .11 * suave((-n[:, 0] - .3) / .4) + .10 * suave((n @ unit(np.array([-.35, -.55, .75])) - .45) / .5) * suave((i - 32) / 1.5), t)
    return gris(t)


def pintar_banda(L, d, bisagra):
    """Vincha y bisagra: satinadas, con costura en los cantos; la bisagra lleva dos cortes y un tornillo."""
    u, v = L[:, 0], L[:, 1] * 2 * np.pi  # v: 90° = canto de arriba, 0 y 180° = las dos caras
    alto = np.sin(v)
    centro, lados = suave((.24 - np.abs(u - .5)) / .20), suave((.09 - np.abs(np.minimum(u, 1 - u) - .07)) / .07)
    t = .36 + .10 * d + (.14 if bisagra else .36 * centro + .12 * lados) * suave((.60 - np.abs(alto - .15)) / .5)
    t = t - .16 * suave((.05 - np.abs(np.abs(alto) - .80)) / .04) + .10 * suave((.04 - np.abs(np.abs(alto) - .90)) / .03)
    if bisagra:
        t = t - .30 * suave((u - .972) / .010)  # donde la vincha entra en la bisagra
        for c in (.44, .74):
            t = t - .30 * suave((.012 - np.abs(u - c)) / .008) + .22 * suave((.010 - np.abs(u - c - .022)) / .008)
        r = np.hypot((u - .59) * 3.2, alto * .55)
        t = t + .20 * suave((.13 - r) / .03) - .25 * suave((.035 - np.abs(r - .13)) / .02)
    return gris(t)


def pintar(ps, tam):
    P, N, Z = atlas(ps, tam)
    N = unit(N)
    rgb = np.ones(Z.shape + (3,), np.float32) * .5
    luz = unit(np.array([-.42, -.62, .66]))
    for k, p in enumerate(ps):
        q = Z == k
        if not q.any():
            continue
        x, n = P[q], N[q]
        d = n @ luz
        tipo = p['tipo']
        if 'local' in p or 'tira' in p:
            dato = p['local'] if 'local' in p else np.concatenate([p['tira'], np.zeros((len(p['V']), 1))], 1)
            G, Q, Zq = np.zeros(Z.shape + (3,), np.float32), np.zeros(Z.shape + (3,), np.float32), np.full(Z.shape, -1, np.int16)
            _pinta_tris(G, Q, Zq, p['uv2'] * tam, dato[p['i']], p['N'][p['i']], p['F2'], 0)
            L = G[q]
        li = lambda v, g: np.clip((g / 2 - np.abs(v) * 1000) / .35 + .5, 0, 1)[:, None]
        if tipo == 'zapSuela':
            c = planos(n[:, 2] * .5 + .5 + .10 * (L[:, 2] > .026), (GOMA_S, GOMA, GOMA_L), (.30, .92))
            for h, g, a in ((.0265, .9, .55), (.0060, .8, .30)):
                kk = li(L[:, 2] - h - .0055 * suave((-L[:, 1] - .10) / .05), g) * (np.abs(n[:, 2]) < .8)[:, None] * a
                c = c * (1 - kk) + c_(HILO) * kk
        elif tipo == 'zapCapellada':
            c = planos(d + .10 * np.sin(L[:, 1] * 55), (LONA_S, LONA, LONA_L), (-.05, .88))
            borde = L[:, 1] + .092 + 5.5 * L[:, 0] ** 2  # puntera de goma
            goma = suave(-borde / .0012 + .5)[:, None]
            c = c * (1 - goma) + planos(d, (GOMA_S, GOMA, GOMA_L), (.05, .86)) * goma
            c = c * (1 - .8 * li(borde, 1.3)) + c_(HILO) * .8 * li(borde, 1.3)
            for dx, g, a, co in ((0, 1.0, .75, HILO), (.0022, .8, .45, LONA_L)):  # ojaleras y talón
                kk = li(np.abs(L[:, 0]) - .0265 - dx - .05 * (L[:, 1] + .09), g) * (suave((L[:, 1] + .086) / .003) * suave((.03 - L[:, 1]) / .01))[:, None] * a
                c = c * (1 - kk) + c_(co) * kk
            lengua = (suave((.0195 - np.abs(L[:, 0])) / .001) * suave((L[:, 1] + .084) / .002))[:, None] * .5
            c = c * (1 - lengua) + c_(LONA_S) * lengua
            kk = li(L[:, 1] - .055 - .5 * (L[:, 2] - .05), 1.0) * .6
            c = c * (1 - kk) + c_(HILO) * kk
        elif tipo == 'zapCordon':
            c = planos(d, (CORDON_S, CORDON, GOMA_L), (-.1, .85))
        elif tipo in ('vincha', 'bisagra'):
            c = pintar_banda(L, d, tipo == 'bisagra')
        else:
            c = pintar_copa(L, n, d)
        rgb[q] = c
    return rellenar(rgb, Z >= 0)


def planos(t, cols, cortes, aa=.06):
    r = np.ones((len(t), 3), np.float32) * c_(cols[0])
    for corte, col in zip(cortes, cols[1:]):
        k = np.clip((t - corte) / aa + .5, 0, 1)[:, None]
        r = r * (1 - k) + c_(col) * k
    return r


if __name__ == '__main__':
    juegos = zapatillas(), auriculares()
    ps = juegos[0] + juegos[1]
    for p in ps:
        assert abs(sum(p['W'].values()) - 1).max() < 1e-6, p['nom']
        assert (normales(p['V'], p['F']) * p['N']).sum(-1).mean() > .5, (p['nom'], (normales(p['V'], p['F']) * p['N']).sum(-1).mean())
    assert all(np.isfinite(pintar(j, 384)).all() for j in juegos)
    print('accesorios ok', len(ps), 'piezas', sum(len(p['V']) for p in ps), 'vértices')
