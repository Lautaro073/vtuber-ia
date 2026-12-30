"""Atlas del pelo: cada punta se pinta con su forma real (brillo en aro, sombra bajo los vecinos, filo claro, lima)."""
import zlib
import numpy as np
from cara import suave

LILA, RAIZ, PUNTA, CLARO, TENUE = (209, 184, 204), (184, 156, 186), (217, 195, 211), (253, 242, 245), (235, 215, 229)
MEDIO, HONDO, LINEA = (180, 150, 185), (122, 90, 134), (96, 66, 106)
LIMA, LIMA_CLARO, LIMA_MEDIO, LIMA_HONDO, CREMA = (214, 231, 136), (241, 249, 194), (184, 207, 106), (126, 147, 70), (229, 219, 190)
CENTRO = np.array([0, .045, 1.470])
NM = 1500  # mapa de direcciones (azimutal, centrado en la coronilla)


def esfera(P):
    d = P - CENTRO
    r = np.linalg.norm(d, axis=-1)
    return np.degrees(np.arctan2(d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2] / r, -1, 1))), r


def celda(az, el):
    a, e = np.radians(az), np.radians(el)
    k = np.sqrt(2 / np.maximum(1 + np.sin(e), .05)) * np.cos(e)
    f = lambda v: np.clip(((v / 1.95 + 1) / 2 * NM).astype(np.int32), 1, NM - 2)
    return f(k * np.sin(a)), f(-k * np.cos(a))


def cara_afuera(p, a, s):
    """Puntos de la cara de afuera del mechón para a (ancho) y s (largo), interpolando sus anillos."""
    from pelo import seccion
    f = lambda q: np.stack([np.interp(s, p['s'], q[:, k]) for k in range(q.shape[1])], -1)
    return seccion(dict(C=f(p['C']), w=np.interp(s, p['s'], p['w']), W=f(p['W']), N=f(p['N']), s=s, grueso=p['grueso']), a, True)


def ruido(rng, x, n, pico=False):
    """Ruido 1D en x ∈ [-1, 1] con n nudos; pico = dientes en punta en vez de ondas."""
    v = rng.uniform(-1, 1, n + 2)
    t = (np.clip(x, -1, 1) + 1) / 2 * n
    i = np.minimum(t.astype(int), n)
    f = t - i
    return v[i] * (1 - f) + v[i + 1] * f if pico else v[i] + (v[i + 1] - v[i]) * suave(f)


def atlas(piezas, tam):
    # los dos mechones de más afuera en cada dirección: con eso cada texel sabe si otro le hace sombra
    r1, r2, i1 = np.zeros((NM, NM), np.float32), np.zeros((NM, NM), np.float32), np.full((NM, NM), -1, np.int32)
    for k, p in enumerate(piezas):
        az, el, r = esfera(cara_afuera(p, np.linspace(-1, 1, 100), np.linspace(0.02, 1, 500)))
        e, a = celda(az, el)
        c = slice(max(e.min() - 1, 1), e.max() + 2), slice(max(a.min() - 1, 1), a.max() + 2)
        propio = np.zeros((c[0].stop - c[0].start, c[1].stop - c[1].start), np.float32)
        np.maximum.at(propio, (e - c[0].start, a - c[1].start), r.astype(np.float32))
        propio = np.maximum.reduce([propio] + [np.roll(propio, d, x) for d in (-1, 1) for x in (0, 1)])  # tapa agujeritos del muestreo
        arriba = propio > r1[c]
        r2[c] = np.where(arriba, r1[c], np.maximum(r2[c], propio))
        i1[c] = np.where(arriba, k, i1[c])
        r1[c] = np.maximum(r1[c], propio)
    tex = np.ones((tam, tam, 4), np.float32) * np.array((*MEDIO, 255), np.float32) / 255  # RGB y opacidad
    sombra = tex[::2, ::2, :3].copy()  # color de cada zona cuando no le da la luz: el lima oscurece a lima, no a gris
    for k, p in enumerate(piezas):
        x, y, a, b = p['rect']
        x0, y0 = int(x * tam), int(y * tam)
        T, lima, alfa = (q[:tam - y0, :tam - x0] for q in pintar(p, k, max(int(a * tam), 8), max(int(b * tam), 16), r1, r2, i1))
        tex[y0:y0 + T.shape[0], x0:x0 + T.shape[1], :3] = T
        tex[y0:y0 + T.shape[0], x0:x0 + T.shape[1], 3] = alfa
        O = (T * (np.array([.895, .860, .925]) * (1 - lima[..., None]) + np.array([.90, .93, .83]) * lima[..., None]))[y0 % 2::2, x0 % 2::2]
        sombra[(y0 + 1) // 2:(y0 + 1) // 2 + O.shape[0], (x0 + 1) // 2:(x0 + 1) // 2 + O.shape[1]] = O[:tam // 2 - (y0 + 1) // 2, :tam // 2 - (x0 + 1) // 2]
    return tex, sombra


def pintar(p, k, nu, nv, r1, r2, i1):
    semilla = zlib.crc32(p['nom'].encode())
    rng, o = np.random.default_rng(semilla), p['o']
    c = lambda v: np.array(v, np.float32) / 255
    u = ((np.arange(nu) + .5) / nu - .02) / .96
    s = np.clip(((np.arange(nv) + .5) / nv - .01) / .98, 0, 1)
    fuera = u <= .80
    a = np.clip(np.where(fuera, u / .80 * 2 - 1, 1 - (u - .80) / .20 * 2), -1, 1)
    P = cara_afuera(p, a, s)
    az, el, r = esfera(P)
    w = np.interp(s, p['s'], p['w'])[:, None] * 1000  # mm
    S, A = np.broadcast_to(s[:, None], az.shape), np.broadcast_to(a[None], az.shape)
    borde = w / 2 * (1 - np.abs(A))  # mm hasta el filo más cercano
    T = np.empty(az.shape + (3,), np.float32)
    T[:] = c(LILA)

    def mez(k_, col):
        nonlocal T
        k_ = np.clip(k_, 0, 1)[..., None]
        T = T * (1 - k_) + c(col) * k_
    hebra, fina = ruido(rng, a, 9, True)[None], ruido(rng, a, 23, True)[None]
    onda = ruido(rng, s * 2 - 1, 5)[:, None]
    hondo = o.get('hondo', 0)
    costado = p['nom'].rstrip('ab') in ('s3', 's4', 's5', 's6', 's6b', 's10', 's11', 'r2', 'r3', 'r4', 'r5', 'r6', 'r13', 'r14', 'cu1', 'cu2', 'cu3', 'a0d', 'a0i', 'b0d', 'b0i')  # se ven de frente: solo la sombra
    atras_ = p['nom'][0] in 'zydih'  # nuca y costados calcados: más contraste que el flequillo, como en la hoja
    # pegado a un hermano (mismo mechón ancho): ahí va solo una línea fina, no un filo entero
    corte = p.get('corte', 0)
    junto = np.where(A < 0, p.get('vec', (0, 0))[0], p.get('vec', (0, 0))[1]) * suave((corte - S) / .10 + .5)
    solo = 1 - junto
    # tono de base: raíz más oscura, punta apenas más clara
    mm = S * p['largo'] * 1000 - p['tapado']  # distancia desde donde el mechón asoma
    asoma = suave((mm - 4) / 26) if p['tapado'] else 1
    mez(1 - suave(mm / 50), RAIZ)
    mez(suave((S - .62) / .35) * .8, PUNTA)
    lado = A - ((.44 if atras_ and p['nom'].lstrip('h')[0] not in 'di' else .66) + .20 * onda + .08 * hebra - .22 * suave((S - .74) / .22))
    mez(suave(lado / .05 + .5) * suave((S - .04) / .10) * (.25 + .60 * solo), MEDIO)
    mez(suave((A - (.90 + .05 * onda)) / .04 + .5) * suave((S - .05) / .15) * .55 * solo, HONDO)
    mez((1 - suave(mm / 14)) * (.45 + .10 * hebra), HONDO)  # apenas más oscuro donde entra en la raya: más, y parece un pozo
    if atras_:
        cuna = suave((np.abs(A) - (.30 + 2.1 * S + .10 * hebra)) / .22 + .5) * (1 - suave((S - .20) / .12))  # cuña oscura entre uno y otro al salir del remolino
        mez(cuna * .75, (134, 100, 146))
        mez(suave(cuna * 1.6 - .9) * .7, (98, 68, 112))
        if p['nom'][0] == 'y':  # nacen tapados por los de arriba
            mez((1 - suave((S - .34) / .22)) * .85, (140, 106, 152))
    # pocas líneas de dibujo a lo largo
    for _ in range(int(np.clip(w.max() / 13, 1, 3))):
        ai, l0, l1, g = rng.uniform(-.60, .40), rng.uniform(.03, .45), rng.uniform(.55, .94), rng.uniform(.35, .75)
        t = np.clip((S - l0) / (l1 - l0), 0, 1)
        curva = ai + .10 * np.sin(t * 3 + rng.uniform(0, 6))
        mez(np.clip((g * np.sqrt(np.clip(4 * t * (1 - t), 0, 1)) / 2 - np.abs(A - curva) * w / 2) / .22 + .5, 0, 1) * (t > 0) * (t < 1) * .6, (152, 120, 164))
    # lima
    lima = np.zeros_like(A)
    if 'lima' in o:
        l0, l1 = o['lima']
        d0 = l0 + .075 * hebra + .045 * fina
        lima = suave((S - d0) / .035 + .5)
        if l1 < 1:
            lima = lima * suave((l1 + .085 * hebra + .05 * fina - S) / .035 + .5)
        pre = suave((S - d0 + .05) / .10) if l1 >= 1 else suave((S - d0 + .04) / .08) * suave((l1 + .06 * hebra - S) / .08 + .5)
        base = T.copy()
        T[:] = c(CREMA if o.get('crema') else LIMA)
        mez(suave((-A - .1) / .9) * .35, LIMA_CLARO)
        mez(suave(lado / .05 + .5) * (.25 + .55 * solo), (208, 192, 172) if o.get('crema') else LIMA_MEDIO)
        mez(suave((A - (.90 + .05 * onda)) / .04 + .5) * .5 * solo, (150, 140, 120) if o.get('crema') else LIMA_HONDO)
        for _ in range(2):
            ai, l2 = rng.uniform(-.6, .4), rng.uniform(l0, max(.8, l0 + .05))
            t = np.clip((S - l2) / .28, 0, 1)
            mez(np.clip((.7 * np.sqrt(4 * t * (1 - t)) / 2 - np.abs(A - ai) * w / 2) / .25 + .5, 0, 1) * (t > 0) * (t < 1) * .7, LIMA_MEDIO)
        ct = l0 + .16 if l1 >= 1 else (l0 + l1) / 2 - .05  # destellos claros donde arranca el color
        mez(suave((fina * .5 + hebra * .5 - .15) / .15) * np.exp(-((S - ct) / .07) ** 2) * .8, LIMA_CLARO)
        if o.get('crema'):
            mez(suave((S - .93) / .05) * .5, LIMA)
        T = base * (1 - lima[..., None]) + T * lima[..., None]
        T = T * (1 - (pre * (1 - lima) * .35)[..., None]) + c((222, 214, 180)) * (pre * (1 - lima) * .35)[..., None]
    # brillo: parches sueltos sobre un aro alrededor de la cabeza; cada hebra tiene el suyo, redondo arriba y con goteo abajo
    if atras_ and p['brillo'] and 'lima' not in o and w.max() > 14:
        ang = np.radians(az)
        d = el - (27 + 15 * np.sin(ang) ** 2) - 7 * (((semilla >> 8) % 89) / 89 - .5)  # cada mechón a su altura
        n1, n2 = max(int(w.max() / 11), 2), max(int(w.max() / 5), 3)
        arr = 3.0 + 2.6 * ruido(rng, a, n1, True) + 1.7 * ruido(rng, a, n2, True)  # lenguas para arriba y goteo largo para abajo
        aba = 2.3 + 4.0 * np.abs(ruido(rng, a, n1, True)) + 2.3 * ruido(rng, a, n2, True)
        dentro_ = suave((.80 - np.abs(A + .08)) / .14)
        for m_, col, f_ in ((1.5, TENUE, .85), (0, (251, 238, 242), .92)):
            mez(suave((arr[None] + m_ - d) / .5 + .5) * suave((d + aba[None] + m_) / .5 + .5) * dentro_ * f_, col)
    elif hondo < .5 and p['brillo'] and not atras_:
        ang = np.radians(az)
        d = el - (23 + 20 * np.sin(ang) ** 2 + 5 * (1 - np.cos(ang)) / 2)
        cruza = suave((np.abs(np.gradient(el, axis=0)) / np.maximum(np.hypot(np.gradient(el, axis=0), np.gradient(az, axis=0) * np.cos(np.radians(el))), 1e-6) - .35) / .3)
        cortes = np.cumsum(rng.uniform(3.5, 10, 60))
        cortes = cortes[:max(int(np.searchsorted(cortes, p['w'].max() * 1000)), 1) + 1]
        cortes = np.concatenate([[0], cortes]) / cortes[-1] * 2 - 1
        h = np.clip(np.searchsorted(cortes, a, side='right') - 1, 0, len(cortes) - 2)
        f = np.abs((a - cortes[h]) / (cortes[h + 1] - cortes[h]) * 2 - 1)  # 0 al medio de la hebra, 1 en la unión
        v = rng.uniform(0, 1, (len(cortes), 4))
        alto = .75 + .5 * (semilla % 97) / 97
        atras = (1 - np.cos(ang[nv // 2, nu // 3])) / 2  # en la nuca los parches van más desparejos: si no, el brillo parece una vincha
        cen = (v[h, 0] - .5) * 2.4 + (((semilla >> 8) % 89) / 89 - .5) * (4.4 + 3 * atras)
        arr = (cen + (1.3 + 1.3 * v[h, 1]) * alto * (1 - .55 * f ** 2.5) + .35 * fina[0])[None]
        aba = (-cen + (1.0 + .9 * v[h, 2]) * alto + (1 - f) ** 1.6 * 3.4 * v[h, 3] + .4 * fina[0])[None]
        tapa = cruza * (1 - lima) * (1 - hondo) * (A < .74)
        mez(suave((arr + .8 - d) / .7 + .5) * suave((d + aba + .8) / .7 + .5) * tapa * .8, TENUE)
        mez(suave((arr - d) / .45 + .5) * suave((d + aba) / .45 + .5) * tapa * (A < .64) * .92, CLARO)
    # sombra que tiran los mechones de encima
    som = np.zeros_like(A)
    desv = [(0, .4), (0, 1.0), (0, 1.8), (0, 2.8), (.9, .8), (-.9, .8), (1.8, 1.8), (-1.8, 1.8)]
    for da, de in desv:
        e, q = celda(az + da / np.maximum(np.cos(np.radians(el)), .35), el + de)
        otro = np.where(i1[e, q] == k, r2[e, q], r1[e, q])
        som += (otro > r + .0028) & (otro < r + .024)
    for eje in (0, 1, 0, 1):  # alisa el escalonado del mapa antes de cortar el borde
        som = (som + np.roll(som, 1, eje) + np.roll(som, -1, eje) + np.roll(som, 2, eje) + np.roll(som, -2, eje)) / 5
    som = suave((som / len(desv) - .50) / .20) * (1 - hondo)
    if atras_ or costado:  # la sombra cae también al costado del que tapa, y pegado a él es más oscura
        cerca = np.zeros((2,) + A.shape)
        for n_, rayos in enumerate(([(0, 1.2), (1.1, .5), (-1.1, .5), (0, 2.4), (2.2, 1.0), (-2.2, 1.0), (0, 4.2), (2.0, 3.0), (-2.0, 3.0)], [(0, .7), (.8, .3), (-.8, .3), (0, 1.5), (.9, 1.1), (-.9, 1.1)])):
            for da, de in rayos:
                e, q = celda(az + da / np.maximum(np.cos(np.radians(el)), .35), el + de)
                otro = np.where(i1[e, q] == k, r2[e, q], r1[e, q])
                cerca[n_] += ((otro > r + .0022) & (otro < r + .045)) / len(rayos)
            for eje in (0, 1, 0, 1):
                cerca[n_] = (cerca[n_] + np.roll(cerca[n_], 1, eje) + np.roll(cerca[n_], -1, eje) + np.roll(cerca[n_], 2, eje) + np.roll(cerca[n_], -2, eje)) / 5
        # de la mitad para adelante la sombra es la suave de siempre: con la profunda, de frente los costados se veían como orejas oscuras
        atras_y = suave((P[..., 1] - .012) / .030) if costado else .22 + .78 * suave((P[..., 1] - .055) / .055) if p['nom'].lstrip('h')[0] in 'di' else np.ones_like(A)
        # lo que está tapado del todo se deja a media sombra: al hamacarse el de arriba se destapa, y si era oscuro parecía una mancha
        tapado = np.zeros_like(A)
        for g_ in range(8):
            e, q = celda(az + 3.2 * np.cos(g_ * np.pi / 4) / np.maximum(np.cos(np.radians(el)), .35), el + 3.2 * np.sin(g_ * np.pi / 4))
            tapado += (np.where(i1[e, q] == k, r2[e, q], r1[e, q]) > r + .0015) / 8
        for eje in (0, 1, 0, 1):
            tapado = (tapado + np.roll(tapado, 1, eje) + np.roll(tapado, -1, eje) + np.roll(tapado, 2, eje) + np.roll(tapado, -2, eje)) / 5
        tapado = suave((tapado - .72) / .24)
        s1, s2 = suave((cerca[0] - .34) / .16) * atras_y * (1 - .45 * tapado), suave((cerca[1] - .52) / .20) * atras_y * (1 - .92 * tapado)
        mez(s1 * (1 - lima) * .80, (148, 114, 160))
        mez(s2 * (1 - lima) * .85, (96, 66, 111))
        mez(s1 * lima * .70, (158, 182, 88))
        mez(s2 * lima * .60, (104, 124, 66))
        if costado:  # y adelante, la sombra suave de siempre
            mez(som * (1 - atras_y) * (1 - lima) * .50, (146, 113, 156))
            mez(som * (1 - atras_y) * lima * .62, (150, 172, 82))
        som = np.maximum(som, s1)
    else:
        mez(som * (1 - lima) * .50, (146, 113, 156))
        mez(som * lima * .62, (150, 172, 82))
    # filos: línea clara arriba, línea oscura fina en los dos bordes
    med = suave((S - .08) / .10) * suave((.97 - S) / .06) * asoma
    g_ = np.minimum(.85, .048 * w)  # proporcional, para no blanquear los mechones finos
    filo = np.clip((g_ - np.abs(borde - g_ * 1.4)) / .25 + .5, 0, 1) * (A < 0) * med * (1 - som) * (1 - hondo) * solo
    mez(filo * (1 - lima) * .9, (255, 247, 249))
    mez(filo * lima * .8, LIMA_CLARO)
    mez(np.clip((.42 - borde) / .25, 0, 1) * suave((S - .04) / .1) * (.45 + .35 * solo) * asoma, LINEA)
    if hondo:
        mez(np.full_like(A, hondo * .78) * (1 - lima * .35), (98, 68, 112))
        mez(lima * hondo * .45, (120, 138, 76))
    # cara de adentro: en sombra
    ad = np.nonzero(~fuera)[0]
    li = (lima * suave((S - .70) / .16))[:, ad, None]
    dentro = suave((S[:, ad, None] - .45) / .4)  # hacia la punta la cara de adentro aclara: si no, los ganchos vistos de atrás parecen cuernos
    oscuro, claro = ((146, 114, 156), (174, 146, 182)) if p['nom'].lstrip('h')[0] in 'di' or p['nom'][:2] in ('a0', 'b0') else ((114, 84, 124), (158, 128, 166))  # los de la oreja muestran la cara de adentro al mirarla de frente
    T[:, ad] = ((c(oscuro) * (1 - dentro) + c(claro) * dentro) * (1 - li) + c((150, 172, 90)) * li)
    T[:, ad] *= (1 - .18 * suave((np.abs(A[:, ad]) - .5) / .5))[..., None]
    alfa = np.ones_like(A)
    if p.get('ojo'):  # por donde tapa el ojo se trasluce y el contorno va pintado, porque ahí no hay malla de contorno
        from pelo import translucido
        ve = translucido(P)
        filo = np.clip((1.0 - borde) / .35, 0, 1)
        mez(filo * suave(ve / .15), LINEA)
        alfa = 1 - ve * .62 * (1 - .75 * filo)
    return T, lima, alfa
