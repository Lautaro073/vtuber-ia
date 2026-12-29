"""Manos: palma con pulgar en una malla lisa y los otros cuatro dedos como tubos propios, para que cada uno tenga su línea
aunque se toquen. Todo en la pose T, alrededor de las articulaciones que usan los gestos; la derecha es el espejo."""
import numpy as np
from cara import suave
from pintar import PIEL, Lienzo
from tela import atlas, cartas, curva, normales, rejilla, spline, superficie, unir, unit

ARRIBA = np.array([0, 0, 1.])
# nudillo, falanges y punta; escala del grosor
DEDOS = {'index': ([(.6086, .0058, 1.2816), (.6418, .0064, 1.2816), (.6623, .0072, 1.2810), (.6850, .0080, 1.2800)], .97), 'middle': ([(.6095, .0234, 1.2816), (.6465, .0234, 1.2816), (.6694, .0234, 1.2816), (.6930, .0234, 1.2802)], 1.),
         'ring': ([(.6087, .0390, 1.2816), (.6431, .0390, 1.2816), (.6629, .0390, 1.2816), (.6855, .0392, 1.2802)], .96), 'little': ([(.6042, .0546, 1.2816), (.6356, .0546, 1.2816), (.6538, .0546, 1.2816), (.6735, .0545, 1.2804)], .84)}
PULGAR = np.array([(.5466, .0095, 1.2642), (.5820, -.0208, 1.2622), (.6046, -.0384, 1.2612), (.6243, -.0553, 1.2598)])
UNA_PULGAR = unit(np.array([.20, -.62, .75]))  # el pulgar está girado respecto de los otros: su uña mira bastante al costado
# a lo largo del dedo (nudillo = 0, articulaciones = 1 y 2, punta = 3): medio ancho, alto hacia el dorso, alto hacia la yema (mm)
PERFIL = [(-.45, 7.0, 7.2, 7.8), (-.12, 7.6, 7.7, 8.2), (.12, 7.75, 7.6, 8.2), (.5, 7.3, 6.9, 8.0), (.88, 7.4, 7.0, 7.4), (1, 7.6, 7.2, 7.1), (1.15, 7.4, 6.9, 7.2), (1.5, 7.0, 6.3, 7.3), (1.85, 6.9, 6.2, 6.5),
          (2, 7.0, 6.2, 6.2), (2.2, 6.85, 5.8, 6.4), (2.45, 6.6, 5.3, 6.3), (2.65, 6.15, 4.7, 5.8), (2.78, 5.6, 4.1, 5.1), (2.87, 4.7, 3.4, 4.1), (2.935, 3.5, 2.5, 2.9), (2.98, 2.0, 1.4, 1.6), (3, .2, .2, .2)]  # la punta termina redonda, como una yema
_perfil = curva(PERFIL)
PERFIL_PULGAR = curva([(0, 14.0, 12.4), (.35, 13.6, 12.2), (.7, 11.4, 10.7), (1, 9.8, 9.2), (1.4, 8.2, 8.2), (1.75, 8.0, 7.9), (2, 8.6, 7.6), (2.25, 8.6, 6.9), (2.5, 8.0, 6.1), (2.7, 6.8, 5.0), (2.85, 5.1, 3.7), (2.94, 3.3, 2.3), (3, .4, .4)])
# palma y muñeca por secciones: a lo largo, centro (y, z), medio ancho, medio alto
_palma = curva([(.424, .0258, 1.2742, .0258, .0222), (.470, .0258, 1.2742, .0246, .0206), (.505, .0258, 1.2742, .0232, .0187), (.530, .0260, 1.2742, .0224, .0168), (.5431, .0263, 1.2740, .0230, .0160), (.558, .0272, 1.2736, .0256, .0153),
                (.574, .0284, 1.2736, .0280, .0149), (.590, .0294, 1.2746, .0293, .0138), (.604, .0301, 1.2766, .0296, .0116), (.612, .0302, 1.2776, .0286, .0088), (.6165, .0302, 1.2780, .0268, .0050)])
# hasta dónde llega la palma entre los dedos: no es una línea recta, del lado del meñique baja más de 1 cm
BORDE = ([-.004, .006, .0146, .0312, .0390, .0468, .0560, .0620], [.6060, .6130, .6165, .6172, .6135, .6062, .6000, .5970])
borde = lambda y: np.interp(y, *BORDE)
ARRANQUE = {'index': -.003, 'middle': -.003, 'ring': -.0045, 'little': -.0110}


def avance(P, J):
    """Tramo y avance (0..3) sobre la línea del dedo, vector desde el eje y dirección del eje."""
    J = np.asarray(J, float)
    mejor, u, q, e = np.full(P.shape[:-1], 9.), np.zeros(P.shape[:-1]), np.zeros(P.shape), np.zeros(P.shape)
    for k in range(3):
        d = J[k + 1] - J[k]
        t = np.clip(((P - J[k]) @ d) / (d @ d), 0, 1)
        r = P - J[k] - t[..., None] * d
        m = np.linalg.norm(r, axis=-1)
        c = m < mejor
        mejor[c], u[c], q[c], e[c] = m[c], k + t[c], r[c], unit(d)
    return u, q, e


def campo_pulgar(P):
    u, q, e = avance(P, PULGAR)
    a, h = PERFIL_PULGAR(u)
    lado = unit(np.cross(e, UNA_PULGAR))
    alto = np.cross(lado, e)
    m = np.minimum(a, h) / 1000
    r = np.sqrt(((q * lado).sum(-1) / a * 1000) ** 2 + ((q * alto).sum(-1) / h * 1000) ** 2 + ((q * e).sum(-1) / m) ** 2)
    return (r - 1) * m


def campo_membrana(P):
    """La piel entre el pulgar y el índice: una lámina que se afina hacia un borde en arco. Sin ella el pulgar parecía un dedo pegado."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    e = unit(PULGAR[1] - PULGAR[0])[:2]
    e = e / np.linalg.norm(e)
    v = np.stack([x - PULGAR[0][0], y - PULGAR[0][1]], -1)
    fuera = -(v[..., 0] * -e[1] + v[..., 1] * e[0])  # más allá del eje del pulgar, hacia afuera
    arco = np.hypot(x - .6115, y + .0235) - .0236
    pasa = (x - .6115) * .871 - (y + .0235) * .491 + .0045  # del otro lado del arco ya no hay piel
    d = np.max([fuera, -arco, pasa, y - .016, .550 - x, x - .6035], 0)
    t = np.clip(-fuera / .022, 0, 1)
    h = .0046 + .0056 * suave(arco / .022)
    q = np.stack([d, np.abs(z - (1.2628 + .0100 * t)) - h], -1) + .003
    return np.linalg.norm(np.maximum(q, 0), axis=-1) - .003 + np.minimum(q.max(-1), 0)


def campo(P):
    cy, cz, a, h = _palma(P[..., 0])
    f = (((np.abs(P[..., 1] - cy) / a) ** 2.6 + (np.abs(P[..., 2] - cz) / h) ** 2.2) ** (1 / 2.4) - 1) * np.minimum(a, h)
    f = np.maximum(np.maximum(f, P[..., 0] - borde(P[..., 1])), .457 - P[..., 0])  # llega hasta adentro de la manga, que se corre
    q = (P - [.566, .0485, 1.2690]) / [.027, .0110, .0118]  # el canto carnoso del lado del meñique
    f = unir(f, (np.linalg.norm(q, axis=-1) - 1) * .0105, .010)
    f = unir(unir(f, campo_pulgar(P), .013), campo_membrana(P), .008)
    for nom, (J, esc) in DEDOS.items():  # arranque de cada dedo: acá se apoya el tubo
        r = np.stack([np.maximum(np.abs(P[..., 0] - J[0][0] - ARRANQUE[nom]) - .008, 0) / 1.1, (P[..., 1] - J[0][1]) / .97, P[..., 2] - J[0][2] + .0003], -1)
        f = unir(f, np.linalg.norm(r, axis=-1) - .0073 * esc, .006)
    return f


def aplanar(N, V):
    """Entre los dedos la luz sigue al dorso o a la palma: sin eso cada unión tenía su mancha."""
    k = 1 - .8 * suave((V[:, 0] - borde(V[:, 1]) + .0185) / .010)
    return unit(N * np.stack([k, k, np.ones(len(V))], -1))


def dedo(nom, cols=16):
    J, esc = DEDOS[nom]
    J = np.array(J)
    largo = np.linalg.norm(np.diff(J, axis=0), axis=1)
    cerca = lambda k, mm: [k + v / 1000 / (largo[min(k, 2)] if v > 0 or k == 0 else largo[k - 1]) for v in mm]
    s = np.array(cerca(0, (-14, -9, -5, -2.5, 0, 2.5, 5, 9)) + [.5, .7] + cerca(1, (-5, -2.5, 0, 2.5, 5)) + [1.5] + cerca(2, (-4.5, -2.2, 0, 2.2, 4.5)) + [2.35, 2.5, 2.62, 2.73, 2.82, 2.89, 2.945, 2.98, 3])
    k = np.clip(s.astype(int), 0, 2) * (s > 0)
    c = J[k] + (s - k)[:, None] * (J[k + 1] - J[k])
    w, u, d = (v * esc / 1000 for v in _perfil(s))
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False) - np.pi / 2  # la costura de la textura va del lado de la yema
    sup = lambda v: np.sign(v) * np.abs(v) ** .92
    alto = np.where(np.sin(a)[None] > 0, u[:, None], d[:, None])
    P = np.repeat(c[:, None], cols, 1)
    P[..., 1] += w[:, None] * sup(np.cos(a))
    P[..., 2] += alto * sup(np.sin(a))
    V, F, uv = rejilla(P, True)
    if np.mean((normales(V, F) * (V - np.repeat(c, cols + 1, 0))).sum(-1)) < 0:
        F = F[:, ::-1]
    N = normales(V, F)
    b = np.arange(len(s)) * (cols + 1)
    N[b] = N[b + cols] = unit(N[b] + N[b + cols])
    x = np.repeat(s, cols + 1)
    # en el arranque la luz sigue a la palma, así no se nota dónde se encuentran
    h = 1e-4
    G = unit(np.stack([campo(V + e) - campo(V - e) for e in np.eye(3) * h], -1))
    m = (1 - suave((x - .10) / .28))[:, None]
    return V, F, unit(N * (1 - m) + aplanar(G, V) * m), uv, x


def pesos_dedo(nom, x):
    """x: avance 0..3. Cada articulación se reparte en unos pocos mm para que el nudillo quede marcado."""
    a, b, c = suave((x + .17) / .34), suave((x - 1 + .13) / .26), suave((x - 2 + .16) / .32)
    partes = ('metacarpal', 'proximal', 'distal') if nom == 'thumb' else ('proximal', 'intermediate', 'distal')
    return {'left_hand': 1 - a, **{f'left_{nom}_{p}': w for p, w in zip(partes, (a * (1 - b), a * b * (1 - c), a * b * c))}}


def piezas():
    """La mano izquierda."""
    V, F, N = superficie(campo, (.453, -.070, 1.238), (.634, .068, 1.300), (.0027, .0022, .0021))
    N = np.where((V[:, 1] > -.004)[:, None], aplanar(N, V), N)
    k = suave((.580 - V[:, 0]) / .03) * (N[:, 2] < 0)  # el hueco entre el pulgar y la muñeca hacía una manchita
    N = unit(N * np.stack([1 - .75 * k, 1 - .35 * k, 1 + 0 * k], -1))
    W = {'left_hand': np.zeros(len(V))}
    # pulgar: se funde de a poco con la palma
    u, q, _ = avance(V, PULGAR)
    m = (1 - suave((np.linalg.norm(q, axis=-1) - .011) / .014)) * (1 - suave((V[:, 0] - .606) / .006) * (V[:, 1] > -.012))
    a, b, c = suave(u / .45), suave((u - 1 + .16) / .32), suave((u - 2 + .18) / .36)
    for p, w in zip(('metacarpal', 'proximal', 'distal'), (a * (1 - b), a * b * (1 - c), a * b * c)):
        W[f'left_thumb_{p}'] = w * m
    libre = 1 - sum(W.values())
    cual = np.argmin([np.abs(V[:, 1] - J[0][1]) for J, _ in DEDOS.values()], 0)
    for k, (nom, (J, _)) in enumerate(DEDOS.items()):
        W[f'left_{nom}_proximal'] = suave(((V[:, 0] - J[0][0]) / (J[1][0] - J[0][0]) + .17) / .34) * (cual == k) * libre
    M = np.stack(list(W.values()), -1)
    E = np.concatenate([F[:, [a_, b_]] for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0), (1, 0), (2, 1), (3, 2), (0, 3))])
    n = np.bincount(E[:, 0], minlength=len(V))[:, None]
    for _ in range(4):  # sin saltos de peso entre vecinos
        S = np.zeros_like(M)
        np.add.at(S, E[:, 0], M[E[:, 1]])
        M = M * .4 + S / n * .6
    W = dict(zip(W, M.T))
    W['left_hand'] = 1 - sum(v for h, v in W.items() if h != 'left_hand')
    ps = [dict(nom='Palma', V=V, F=F, N=N, W=W, cartas=cartas(V, F, N, (9, 9), ((2, 1), (2, -1))))]
    for nom in DEDOS:
        V, F, N, uv, x = dedo(nom)
        ps.append(dict(nom=nom, V=V, F=F, N=N, W=pesos_dedo(nom, x), uv=uv))
    for p in ps:
        # al girar la mano gira todo el antebrazo con ella, no solo la muñeca (se retorcía y quedaba finita): de eso se ocupa
        # un hueso que copia nada más que el giro. El doblez queda en la muñeca y lo demás, dentro del puño, sigue al antebrazo
        codo, giro = 1 - suave((p['V'][:, 0] - .462) / .030), 1 - suave((p['V'][:, 0] - .526) / .036)
        p['W'] = {**{h: w * (1 - codo) * (1 - giro) for h, w in p['W'].items()}, 'left_lower_arm': codo, 'left_hand_giro': (1 - codo) * giro}
        p['en_T'] = True
    return ps


def espejo(V, F, uv, N, W):
    """Las dos manos juntas; comparten la textura."""
    e, n = np.array([-1, 1, 1]), len(V)
    W2 = {h: np.concatenate([w, 0 * w]) for h, w in W.items()}
    W2.update({h.replace('left', 'right'): np.concatenate([0 * w, w]) for h, w in W.items()})
    return np.concatenate([V, V * e]), np.concatenate([F, F[:, ::-1] + n]), np.concatenate([uv, uv]), np.concatenate([N, N * e]), W2


def pintar(ps, tam):
    """Color de la piel y grosor del contorno (canal verde; 0 donde un dedo nace de la palma)."""
    P, N, Z = atlas(ps, tam)
    N = unit(N)
    c = lambda v: np.array(v, np.float32) / 255
    ROSA, RAYA, UNA, UNA_L = c((226, 160, 164)), c((176, 112, 122)), c((243, 200, 200)), c((255, 236, 234))
    rgb = np.ones(Z.shape + (3,), np.float32) * c(PIEL)
    linea = np.ones(Z.shape, np.float32)

    def mezcla(q, col, k):
        rgb[q] += (col - rgb[q]) * k[:, None]

    def una(q, u, v, dorso, ancho, centro=2.60, medio=.30):
        """Uña almendrada: u = avance por el dedo, v = lateral en medios anchos."""
        t = (u - centro) / medio
        r = ((np.abs(v) / (ancho * (1 - .22 * np.maximum(t, 0)))) ** 2.5 + np.abs(t) ** 2.5) ** (1 / 2.5)
        ok = dorso > .2
        mezcla(q, RAYA, suave((1.14 - r) / .10) * ok * .75)
        mezcla(q, UNA, suave((1 - r) / .08) * ok)
        mezcla(q, UNA_L, suave((.30 - np.abs(v + .22)) / .16) * suave((.72 - np.abs(t)) / .2) * ok * .75)
    for k, p in enumerate(ps):
        q = Z == k
        x, n = P[q], N[q]
        if p['nom'] == 'Palma':
            u, r, e = avance(x, PULGAR)
            en_pulgar = suave((.0125 - np.linalg.norm(r, axis=-1)) / .004) * (u > .9)
            mezcla(q, ROSA, suave((.10 - n[:, 2]) / .8) * .20 * suave((x[:, 0] - .515) / .055))  # la muñeca, de un solo color
            mezcla(q, ROSA, suave((u - 2.2) / .7) * en_pulgar * .34)
            lado = unit(np.cross(e, UNA_PULGAR))
            una(q, np.where(en_pulgar > .5, u, 0), (r * lado).sum(-1) / PERFIL_PULGAR(u)[0] * 1000, n @ UNA_PULGAR, .74, 2.58, .32)
            for J, _ in DEDOS.values():  # nudillos apenas rosados
                mezcla(q, ROSA, np.exp(-(((x[:, 0] - J[0][0] + .002) / .0075) ** 2 + ((x[:, 1] - J[0][1]) / .0065) ** 2)) * (n[:, 2] > 0) * .26)
            linea[q] = 1 - suave((x[:, 0] - borde(x[:, 1]) + .0125) / .004) * (x[:, 1] > .001) * (x[:, 1] < .0600)
            # líneas de la palma
            L = Lienzo(np.where(q & (N[..., 2] < -.1), P[..., 0] * 1e4, -1e6), P[..., 1] * 1e4, (0, 0, 0))
            L.rgb = rgb
            for pts in ([(5985, 28), (5920, 92), (5800, 180), (5650, 225), (5510, 215)], [(5992, 32), (5965, 100), (5900, 240), (5810, 410)], [(6110, 108), (6060, 165), (6005, 300), (5975, 450), (5968, 570)]):
                L.linea(pts, 7, (190, 128, 134), .62, 30)
            continue
        J, esc = DEDOS[p['nom']]
        J = np.array(J)
        largo = np.diff(J[:, 0])
        s = x[:, 0] - J[0, 0]
        u = np.interp(x[:, 0], J[:, 0], np.arange(4.))
        u = np.where(s < 0, s / largo[0], u)
        v = (x[:, 1] - np.interp(x[:, 0], J[:, 0], J[:, 1])) / (_perfil(u)[0] * esc / 1000)
        canto = {'index': -v, 'little': v}.get(p['nom'], 0 * v)  # en los bordes de la mano el contorno sigue de largo
        linea[q] = suave((u - .22 + .5 * suave((canto - .5) / .3)) / .14)
        mezcla(q, ROSA, suave((.10 - n[:, 2]) / .8) * .20)
        mezcla(q, ROSA, suave((u - 2.15) / .75) * .34)
        mezcla(q, ROSA, np.exp(-((u - 1) / .16) ** 2) * suave((n[:, 2] - .1) / .5) * .30)
        for j, mm in ((1, .8), (2, .7), (.17, .8)):  # pliegues del lado de la yema
            d = np.abs(u - j) * largo[min(int(j), 2)] * 1000
            mezcla(q, RAYA, np.clip((mm / 2 - d) / .3 + .5, 0, 1) * suave((-n[:, 2] - .25) / .3) * .45)
        for o in (-.05, .05):  # dos rayitas en la articulación del dorso
            d = np.abs(u - 1 - o) * largo[0] * 1000
            mezcla(q, RAYA, np.clip((.35 - d) / .3 + .5, 0, 1) * suave((.45 - np.abs(v)) / .2) * (n[:, 2] > .5) * .32)
        una(q, u, v, n[:, 2], .76)
    from tela import rellenar
    return rellenar(rgb, Z >= 0), rellenar(np.repeat(linea[..., None], 3, -1), Z >= 0)


if __name__ == '__main__':
    ps = piezas()
    for p in ps:
        assert abs(sum(p['W'].values()) - 1).max() < 1e-6, p['nom']
        assert (normales(p['V'], p['F']) * p['N']).sum(-1).mean() > .8, p['nom']
    rgb, linea = pintar(ps, 512)
    assert np.isfinite(rgb).all() and linea.min() < .05 < .95 < linea.max()
    print('manos ok', [(p['nom'], len(p['V'])) for p in ps], ps[0]['V'].min(0).round(3), ps[0]['V'].max(0).round(3))
