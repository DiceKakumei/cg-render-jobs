"""写実の頭(共通)。numpyだけで動く。単位m、前=-Y、上=+Z。下の端は body.py の首の輪に合わせる。
作り方: 水平に近い輪(LOOPS)を縦につないだ格子に、目と口の切れ目を入れ、鼻・まぶた・唇を式で足す。
表情は同じ格子を別の値で作り直すだけなので、そのまま shape key になる。 build(P, 表情) -> dict(V,F,reg,...)"""
import math
import numpy as np
import body

KC = [0, 15, 33, 48, 60, 69, 78, 88, 96]          # 輪の9点を置く列(0=前の真ん中、96=後ろの真ん中)
LOOPS = [  # 首の輪から上へ。x, y, z
    [(0, -.0700, 1.5765), (.018, -.0665, 1.5780), (.034, -.0525, 1.5840), (.0450, -.030, 1.594), (.0520, -.004, 1.605), (.0540, .020, 1.613), (.044, .048, 1.618), (.022, .060, 1.618), (0, .063, 1.618)],
    [(0, -.104, 1.5730), (.014, -.1015, 1.5737), (.0305, -.086, 1.5780), (.0435, -.057, 1.5865), (.0528, -.028, 1.5965), (.0590, -.002, 1.6090), (.058, .024, 1.636), (.036, .058, 1.642), (0, .069, 1.645)],
    [(0, -.1115, 1.5860), (.015, -.1085, 1.586), (.033, -.0915, 1.589), (.0478, -.060, 1.5965), (.0565, -.028, 1.6065), (.0615, -.001, 1.6205), (.061, .027, 1.648), (.040, .064, 1.660), (0, .076, 1.663)],
    [(0, -.1085, 1.5985), (.015, -.1060, 1.5985), (.033, -.0930, 1.600), (.0494, -.062, 1.605), (.0585, -.028, 1.613), (.0632, .000, 1.629), (.064, .030, 1.655), (.043, .067, 1.666), (0, .081, 1.670)],
    [(0, -.1120, 1.6110), (.015, -.1095, 1.611), (.033, -.0960, 1.611), (.0502, -.064, 1.616), (.0595, -.028, 1.628), (.0645, .001, 1.645), (.069, .037, 1.660), (.046, .071, 1.672), (0, .085, 1.676)],
    [(0, -.1125, 1.6350), (.016, -.1090, 1.635), (.035, -.0960, 1.635), (.0530, -.067, 1.637), (.0635, -.030, 1.644), (.0680, .001, 1.655), (.072, .038, 1.668), (.050, .077, 1.684), (0, .0925, 1.690)],
    [(0, -.1115, 1.6600), (.016, -.1085, 1.660), (.0355, -.0980, 1.660), (.0545, -.0735, 1.660), (.0655, -.036, 1.662), (.0690, .001, 1.668), (.074, .039, 1.680), (.053, .081, 1.700), (0, .097, 1.706)],
    [(0, -.1130, 1.6810), (.016, -.1060, 1.681), (.0350, -.0985, 1.681), (.0530, -.0790, 1.681), (.0635, -.042, 1.681), (.0695, .000, 1.684), (.0755, .039, 1.694), (.054, .083, 1.714), (0, .0995, 1.722)],
    [(0, -.1185, 1.7000), (.016, -.1165, 1.700), (.0345, -.1085, 1.700), (.0520, -.0870, 1.700), (.0635, -.050, 1.700), (.0710, .000, 1.702), (.0765, .039, 1.710), (.054, .083, 1.730), (0, .099, 1.738)],
    [(0, -.1180, 1.7250), (.017, -.1155, 1.725), (.0350, -.1055, 1.725), (.0525, -.0820, 1.725), (.0650, -.045, 1.725), (.0725, .000, 1.727), (.0755, .037, 1.732), (.053, .079, 1.746), (0, .0935, 1.752)],
    [(0, -.1040, 1.7530), (.0165, -.1015, 1.753), (.0325, -.0920, 1.753), (.0485, -.0710, 1.753), (.0600, -.037, 1.754), (.0670, .002, 1.755), (.0685, .035, 1.758), (.047, .070, 1.768), (0, .082, 1.772)],
    [(0, -.0790, 1.7780), (.0140, -.0770, 1.778), (.0275, -.0690, 1.778), (.0405, -.0520, 1.778), (.0495, -.025, 1.779), (.0540, .004, 1.780), (.053, .030, 1.781), (.036, .053, 1.784), (0, .061, 1.786)],
    [(0, -.0440, 1.7950), (.008, -.0425, 1.7950), (.0165, -.0375, 1.7950), (.0240, -.0270, 1.7950), (.0295, -.012, 1.7955), (.0320, .004, 1.7955), (.030, .018, 1.7955), (.019, .029, 1.796), (0, .034, 1.796)]]
POLE = (0, -.005, 1.8010)
ROWS = [5, 5, 7, 8, 10, 22, 22, 19, 17, 12, 9, 8, 6, 5]   # 輪と輪の間の段数
IM, IE = 5, 8                                             # 口・目の切れ目がある輪の番号(首の輪=0)

P0 = dict(girth=1., occ=1., crown=1., jaw=1., chin=0., cheek=0., hollow=0., face=1.,           # 首の太さ(体のgirthと同じ値), あごの幅, あご先の突き出し(m), 頬骨, 頬のこけ, 顔の幅
          ex=.0315, ey=-.0952, cin=16, cout=44, up=.0052, lo=.0044, tilt=.0018, lidpk=.88, lidfl=.75, bz=1.7035, crease=.0046, cdep=.0010, bag=.0004, sock=0.,
          tip=.0185, tipz=0., hump=0., nw=1., bw=1., alar=1., mw=24, ul=.0066, ll=.0085, lipb=1., mz=0., naso=.0006, brow=.0015, smile=0., wz=(), wx=(), wy=(), wn=(), rbf=(), ear=1., eart=(.0700, .006, 1.672), earo=27.)
EX = dict(blink=0., wide=0., jaw=0., grin=0., teeth=0., frown=0., raise_=0., smile=0.)   # 表情
KEYS = dict(close_eyes=dict(blink=1.), mouth_open=dict(jaw=1.), grin=dict(grin=1.), clench=dict(teeth=1., frown=1.), surprise=dict(wide=1., raise_=1., jaw=.55))
HINGE = np.array((0, -.034, 1.656))                       # あごの関節(耳の穴のすぐ前)

ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0., 1.))
ga = lambda x, c, s: np.exp(-((x - c) / s) ** 2)


def spline(xk, yk, x):
    """自然3次スプライン。ykは(K,...)"""
    xk, yk, x = np.asarray(xk, float), np.asarray(yk, float), np.asarray(x, float); n = len(xk); h = np.diff(xk); A = np.eye(n); b = np.zeros_like(yk)
    for i in range(1, n - 1): A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; b[i] = 6 * ((yk[i + 1] - yk[i]) / h[i] - (yk[i] - yk[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, b.reshape(n, -1)).reshape(yk.shape); i = np.clip(np.searchsorted(xk, x) - 1, 0, n - 2); e = (...,) + (None,) * (yk.ndim - 1); t, u, H = (x - xk[i])[e], (xk[i + 1] - x)[e], h[i][e]
    return (M[i] * u ** 3 + M[i + 1] * t ** 3) / (6 * H) + (yk[i] / H - M[i] * H / 6) * u + (yk[i + 1] / H - M[i + 1] * H / 6) * t


def neck_ring(m=None):
    """体の首の口(16点)を、細分化したあとの曲線で97点(右半分)に取り直す。3点ごとの位置は体のsubsurf 2段の縁と一致"""
    from collections import Counter
    m = m or body.build(); F = m["F"]; E = Counter(tuple(sorted((f[i], f[(i + 1) % 4]))) for f in F for i in range(4)); nb = {}
    for a, b in (e for e, c in E.items() if c == 1): nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    V = m["V"]; s = min(nb, key=lambda i: V[i][1]); r = [s, max(nb[s], key=lambda i: V[i][0])]
    while len(r) < len(nb): r.append(next(n for n in nb[r[-1]] if n != r[-2]))
    C = V[r]; assert len(C) == 16
    for _ in range(2): C = np.stack([(np.roll(C, 1, 0) + 6 * C + np.roll(C, -1, 0)) / 8, (C + np.roll(C, -1, 0)) / 2], 1).reshape(-1, 3)
    t = np.arange(97) / 3; i = t.astype(int); f = (t - i)[:, None]; return C[i % 64] * (1 - f) + C[(i + 1) % 64] * f


def grid(P):
    x, y, z = np.moveaxis(np.array(LOOPS, float), -1, 0); fr = ss(-y / .06)
    x = x * (1 + (P["jaw"] - 1) * ss((1.632 - z) / .035) * fr) * (1 + (P["face"] - 1) * fr)
    y = y - P["chin"] * ss((1.604 - z) / .016) * ss((-y - .05) / .05); x = x + P["cheek"] * ga(z, 1.662, .016) * ga(y, -.060, .030)
    y = np.where(y > 0, y * (1 + (P["occ"] - 1) * ss((z - 1.630) / .050)), y); z = np.where(z > 1.730, 1.730 + (z - 1.730) * P["crown"], z); pole = np.array((0, POLE[1], 1.730 + (POLE[2] - 1.730) * P["crown"]))   # 後頭部の奥行き・頭の高さ
    c = np.arange(97); kx = [-33, -15] + KC + [104, 114]; sy = lambda l: np.concatenate([l[[2, 1]] * (-1, 1, 1), l, l[[7, 6]] * (-1, 1, 1)]); K = np.array([neck_ring(body.build(P["girth"]))] + [spline(kx, sy(l), c) for l in np.stack([x, y, z], -1)])   # 真ん中をまたいで左右対称につなぐ
    K[:, [0, 96], 0] = 0; K = np.concatenate([K, pole + (K[-1:] - pole) * .06])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=2).mean(1))]; q, rows = [], {}
    for i, n in enumerate(ROWS):
        rows[i] = len(q); q += list(np.linspace(s[i], s[i + 1], n, endpoint=False))
        if i + 1 in (IM, IE): q.append(s[i + 1])       # 切れ目の段は2重にする(下の縁, 上の縁)
    G = spline(s, K, np.array(q + [s[-1]])); G[..., 0] = np.maximum(G[..., 0], 0); G[:, [0, 96], 0] = 0
    return G, rows[IM] - 1, rows[IE] - 1


def warp(P, V, k=1.):
    """顔立ちの寄せ。高さごとの 上下 wz・横の倍率 wx・前後 wy・鼻だけの前後 wn [(z, 値)..] のあと、目印の点へなめらかに引く rbf=[(点, 重み)..]。k=0(首の輪)は動かさない"""
    if len(P["wz"]):
        x, y, z = V.T; f = ss(-y / .05) * k; g = ss((-y + .02) / .05) * k
        def at(q): a = np.array(sorted(P[q])); return spline(a[:, 0], a[:, 1], np.clip(z, a[0, 0], a[-1, 0]))
        V = np.stack([x * (1 + (at("wx") - 1) * g), y + (at("wy") * np.exp(-(x / .060) ** 2) + (at("wn") * np.exp(-np.abs(x / .0125) ** 2.4) if len(P["wn"]) else 0)) * f, z + at("wz") * f], 1)
    for c, w in P["rbf"]: V = V + (phi(V, np.array(c)) @ np.array(w)) * (k if np.isscalar(k) else k[:, None])
    return V


phi = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / .024 ** 2) + .35 * np.exp(-((a[:, None] - b[None]) ** 2).sum(2) / .009 ** 2)   # 広い寄せと細かい寄せ


def lidline(P, e, u):
    u = np.clip(u, 0, 1); k, kl = np.sin(np.pi * u ** P["lidpk"]) ** P["lidfl"], np.sin(np.pi * u ** 1.12) ** .85
    up = P["up"] - .0006 * e["smile"] + .0026 * e["wide"] - .0010 * e["frown"]; lo = P["lo"] + .0008 * e["wide"] - .0016 * e["grin"] - .0011 * e["smile"] - .0010 * e["frown"]
    return (up * (1 - e["blink"]) - lo * .82 * e["blink"]) * k, -lo * kl


def build(P=None, e=None):
    P = {**P0, **(P or {})}; e = {**EX, **P.get("base", {}), **(e or {})}; G, rm, re = grid(P); R, C = G.shape[:2]; c = np.arange(C)[None]; r = np.arange(R)[:, None]
    X, Y, Z = (G[..., k].copy() for k in range(3)); X0, Z0 = X.copy(), Z.copy(); front = ss((-Y - .035) / .03); red = np.zeros_like(X)
    # 眼窩・眉の張り出し・頬・こけ
    Y += (.0030 + P["sock"]) * ga(X0, .024, .013) * ga(Z0, 1.6875, .0085) * front; Y -= P["brow"] * ga(X0, .026, .020) * ga(Z0, P["bz"], .0075) * front
    Y += .0012 * ga(X0, 0, .009) * ga(Z0, 1.6900, .006); Y -= .0016 * ga(X0, .037, .014) * ga(Z0, 1.6560, .012) * front
    # 頬骨の弓・こめかみのくぼみ・えら(横から見た面の起伏)
    yy = G[..., 1]; X += .0016 * ga(yy, -.050, .034) * ga(Z0, 1.664 + .12 * (yy + .05), .014) - .0026 * ga(yy, -.055, .024) * ga(Z0, 1.704, .018) - .0010 * ga(yy, -.030, .030) * ga(Z0, 1.636, .016)
    h = P["hollow"] * ga(X0, .050, .014) * ga(Z0, 1.626, .019) * front; X -= h * .8; Y += h * .6
    # 鼻。n=0が鼻の下、.2が鼻先、1が鼻の付け根
    n = (Z0 - 1.6365) / .0535; nk = [-.10, 0, .06, .13, .20, .28, .40, .60, .80, 1., 1.15]; nn = np.linspace(-.1, 1.15, 200); at = lambda x, v: np.interp(n.ravel(), x, v).reshape(n.shape)
    pr = at(nn, spline([-.10, 0, .035, .08, .13, .195, .32, .56, .80, 1., 1.15], [0, .0005, .0066, .0142, .0176, .0185, .0164, .0112, .0068, .0030, 0], nn)) * P["tip"] / .0185 + P["hump"] * ga(n, .68, .17)
    dz = at(nk, [0, .0002, -.0012, -.0027, -.0031, -.0022, -.0006, 0, 0, 0, 0]) + P["tipz"] * ga(n, .22, .2)
    w = at(nk, [.011, .0105, .0115, .0122, .0122, .0115, .0100, .0092, .0084, .0100, .012]) * (P["nw"] + (P["bw"] - P["nw"]) * ss((n - .2) / .35)); sh = np.exp(-(X0 / w) ** 2.4); Y -= pr * sh; Z += dz * sh
    al = ga(X0, .0135 * P["nw"], .0046) * ga(n, .17, .105) * P["alar"]; Y -= .0072 * al; X += .0016 * al
    Y += .0022 * ga(X0, .0205 * P["nw"], .0030) * ga(n, .16, .13); Y -= .0012 * ga(X0, .0045, .0035) * ga(n, .20, .06)
    no = ga(X0, .0066 * P["nw"], .0032) * ga(n, .075, .045); Z += .0085 * no; Y += .0018 * no; nos = no; red += .9 * no
    # 人中・ほうれい線・あごのくぼみ
    Y += .0011 * ga(X0, 0, .0026) * ga(Z0, 1.6270, .0062) - .0006 * ga(X0, .0050, .0022) * ga(Z0, 1.6270, .0062)
    nl = X0 - (.0205 + (1.640 - Z0) * .42); Y += (P["naso"] + .0022 * e["grin"] + .0012 * e["teeth"]) * ga(nl, 0, .0028) * ss((1.648 - Z0) / .010) * ss((Z0 - 1.604) / .012) * front
    Y -= (.5 * P["naso"] + .0022 * e["grin"] + .001 * e["teeth"]) * ga(nl, .009, .008) * ga(Z0, 1.645, .014) * front; Y += .0016 * ga(X0, 0, .016) * ga(Z0, 1.5985, .0042)
    # 目
    low = r <= re; u = (c - P["cin"]) / (P["cout"] - P["cin"]); ul, ll = lidline(P, e, u); dz0 = Z0 - 1.681; xc = .5 * (X0[re, P["cin"]] + X0[re, P["cout"]]); inx = ss((.0255 - abs(X0 - xc)) / .008)
    fall = np.where(low, ss(1 + dz0 / .0120), ss(1 - dz0 / (.0125 + .006 * e["blink"]))); edge = np.where(low, ll, ul)
    Z += (P["tilt"] * (X0 - xc) / .014 * inx * ga(dz0, 0, .014) + edge * fall) * front
    Dx, Dz = X - P["ex"], Z - 1.681; yl = P["ey"] - .0134 * np.sqrt(np.clip(1 - (Dx / .0190) ** 2 - (Dz / .0150) ** 2, .02, 1))   # まぶたは目の玉に沿わせる
    wl = (1 - ss((np.hypot((X0 - xc) / .0180, Dz / .0105) - .72) / .62)) * front; Y = Y * (1 - wl) + yl * wl
    iu = ss((u + .06) / .15) * ss((1.10 - u) / .15); dc = dz0 + edge * fall - edge
    Y += (P["cdep"] * (1 - .6 * e["blink"]) * ga(dc, P["crease"], .0011) - .0011 * ga(dc, P["crease"] + .0036, .0026)) * iu * ~low
    Y += ((.0005 + P["bag"]) * ga(dc, -.0085, .0016) - (P["bag"] + .0008 * e["grin"]) * ga(dc, -.0048, .0024)) * iu * low; red += .35 * iu * ga(dc, 0, .0022)
    # 唇
    mw = P["mw"]; lm = r <= rm; t = np.clip(c / mw, 0, 1); dm = Z0 - 1.611; cor = np.sqrt(1 - t ** 2); inl = (c < mw) * front
    H = np.where(lm, P["ll"] * cor ** .8, P["ul"] * cor ** .9 * (1 - .16 * ga(c, 0, 2.6) + .05 * ga(c, 5.5, 3))) + 1e-5; k = np.abs(dm) / H
    Y -= P["lipb"] * inl * cor * np.where(lm, .0036, .0030) * np.sin(np.pi * np.clip(k / 1.25, 0, 1) ** .62) + .0005 * inl * ga(k, 1.08, .10) * cor
    Y += inl * .0022 * ga(dm, 0, .0013) * cor + .0013 * ga(c, mw, 5) * ga(dm, 0, .0050); lip = inl * ss((1.10 - k) / .18) * (c < mw - .5)
    Z += (-.0011 * ga(c, 0, 5) * ga(dm, 0, .004) + P["smile"] * ga(c, mw, 7) * ga(dm, 0, .008) + P["mz"] * ga(dm, 0, .02)) * front
    # 表情
    d2 = lambda x0, z0, sx, sz: ga(X0, x0, sx) * ga(Z0, z0, sz) * front; g, th, f = e["grin"], e["teeth"], e["frown"]
    Z += np.where(lm, -.80, 1) * np.where(c <= mw, cor ** .7, 0) * (.0060 * g + .0055 * th) * ss(1 - np.abs(dm) / .022) * front
    kk = d2(.024, 1.611, .015, .016); X += (.0095 * g + .0050 * th) * kk; Z += (.0085 * g - .0015 * th) * kk; Y += (.0065 * g + .0030 * th) * kk + (.0015 * g + .001 * th) * d2(0, 1.611, .018, .012)
    ck = d2(.040, 1.652, .016, .015); Z += .0045 * g * ck; Y -= .0030 * g * ck
    side = np.where(c <= mw, t ** 3, 1.); far = 1 - ss(np.abs(dm) / .030)
    m_ = e["smile"]; kk = d2(.024, 1.611, .013, .013); X += .0030 * m_ * kk; Z += .0036 * m_ * d2(.027, 1.611, .020, .013); Y += .0018 * m_ * kk; ck = d2(.038, 1.655, .016, .014); Z += .0020 * m_ * ck; Y -= .0016 * m_ * ck
    wj = np.where(lm, 1 - .5 * side * far, .5 * side * far) * ss((-G[..., 1] - .012) / .050) * ss((r - 1) / 9.)
    a = math.radians(21) * e["jaw"] * wj; y_, z_ = Y - HINGE[1], Z - HINGE[2]; Y, Z = y_ * np.cos(a) - z_ * np.sin(a) + HINGE[1], y_ * np.sin(a) + z_ * np.cos(a) + HINGE[2]
    bz = ga(Z0, 1.702, .011) * front; Z += (.0065 * e["raise_"] - .0045 * f * ga(X0, .012, .012) + .003 * g * ga(X0, .038, .012)) * bz * ss((.060 - X0) / .012); X -= .0030 * f * ga(X0, .013, .009) * bz
    Y += (-.0016 * ga(X0, .009, .005) * bz + .0018 * ga(X0, .0045, .0017) * ga(Z0, 1.700, .009) * front) * f
    X[:, [0, 96]] = 0
    # 点と面(右半分)
    id_ = np.arange(R * C).reshape(R, C); se = (c[0] > P["cin"]) & (c[0] < P["cout"]); sm = c[0] < mw
    for a, on in ((re, se), (rm, sm)):
        id_[a + 1, ~on] = id_[a, ~on]
    Vl = [np.stack([X, Y, Z], -1).reshape(-1, 3)]; V = Vl[0]; reg = dict(red=red.ravel(), lip=lip.ravel(), nos=nos.ravel(), wl=wl.ravel(), idx=np.arange(R * C), row=np.broadcast_to(ss((r - 1) / 9.), (R, C)).ravel(), x0=X0.ravel(), z0=Z0.ravel(), y0=G[..., 1].ravel(), wj=wj.ravel(), inner=np.zeros(R * C)); Rg = {k: [v] for k, v in reg.items()}
    F = [(id_[a, b], id_[a, b + 1], id_[a + 1, b + 1], id_[a + 1, b]) for a in range(R - 1) if a not in (re, rm) for b in range(C - 1)]
    def add(p, like, inner):
        i0 = sum(map(len, Vl)); Vl.append(np.asarray(p, float))
        for k in Rg: Rg[k].append(reg[k][like] if k != "inner" else np.full(len(p), inner))
        return np.arange(i0, i0 + len(p))
    # まぶたの縁の厚みと裏
    cs = np.arange(P["cin"], P["cout"] + 1); L = len(cs); ring = np.r_[id_[re, cs], id_[re + 1, cs[1:-1][::-1]]]; prev = ring; sg = np.r_[-np.ones(L), np.ones(L - 2)]; sg[[0, L - 1]] = 0
    for back, grow, inn in ((.0009, 0, .25), (.0020, .0006, .5), (.0060, .0030, 1.), (.0110, .0050, 1.)):
        p = V[ring].copy(); p[:, 1] += back; p[:, 2] += sg * grow; cur = add(p, ring, inn); m_ = len(ring); F += [(prev[i], prev[(i + 1) % m_], cur[(i + 1) % m_], cur[i]) for i in range(m_)]; prev = cur
    # 口の中(袋)
    cs = np.arange(mw + 1); up_, lo_ = id_[rm + 1, cs], id_[rm, cs]; pu, pl = up_, lo_; zz = cor[0, cs] ** .5
    for back, gz, sx, inn in ((.0016, 0, 1., .15), (.0040, .0012, 1., .5), (.0075, .0060, .98, 1.), (.016, .0140, .95, 1.), (.034, .0160, .85, 1.), (.050, .0100, .55, 1.)):
        a, b = V[up_].copy(), V[lo_].copy(); a[:, 1] += back; b[:, 1] += back; a[:, 2] += gz * zz; b[:, 2] -= gz * zz; a[:, 0] *= sx; b[:, 0] *= sx
        ia = add(a, up_, inn); ib = add(b, lo_, inn); ib[-1] = ia[-1]
        for i in range(mw): F += [(pu[i + 1], pu[i], ia[i], ia[i + 1]), (pl[i], pl[i + 1], ib[i + 1], ib[i])]
        pu, pl = ia, ib
    F += [(pu[i + 1], pu[i], pl[i], pl[i + 1]) for i in range(mw)]
    top = add([V[id_[-1]].mean(0) * (0, 1, 1) + (0, 0, .0001)], id_[-1, :1], 0.)[0]; F += [(id_[-1, b], id_[-1, b + 1], top) for b in range(C - 1)]
    # 左右に写す
    V = np.concatenate(Vl); reg = {k: np.concatenate(v) for k, v in Rg.items()}; N = len(V); mir = np.where(np.abs(V[:, 0]) < 1e-9, np.arange(N), np.arange(N) + N)
    F += [tuple(mir[i] for i in reversed(q)) for q in list(F)]; V2 = np.concatenate([V, V * (-1, 1, 1)]); F = [q for q in F if len(set(q)) == len(q)]
    use = np.zeros(2 * N, bool); use[np.fromiter((i for q in F for i in q), int)] = True; new = np.cumsum(use) - 1
    V2 = warp(P, V2, np.tile(reg["row"], 2)); q = V2[:N]; w_ = reg["wl"][:R * C] * (reg["inner"][:R * C] == 0); y_ = P["ey"] - .0134 * np.sqrt(np.clip(1 - ((q[:R * C, 0] - P["ex"]) / .0190) ** 2 - ((q[:R * C, 2] - 1.681) / .0150) ** 2, .02, 1))
    dy = (y_ - q[:R * C, 1]) * w_ if len(P["rbf"]) else np.zeros(R * C); V2[:, 1] += np.tile(dy[reg["idx"].astype(int)], 2)   # 寄せたあと、まぶたを目の玉に沿わせ直す
    return dict(V=V2[use], F=[tuple(int(new[i]) for i in q) for q in F], reg={k: np.r_[v, v][use] for k, v in reg.items()}, P=P, e=e, id=new[id_], grid=(rm, re), eye=np.array((P["ex"], P["ey"], 1.681)), S=np.stack([X, Y, Z], -1))


def patch(P3):
    """(行,列,3)の格子 -> V,F(列方向は輪)"""
    n, m = P3.shape[:2]; return P3.reshape(-1, 3), [(i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j) for i in range(n - 1) for j in range(m)]


def join(ps):
    V, F, k = [], [], 0
    for v, f in ps: V.append(v); F += [tuple(i + k for i in q) for q in f]; k += len(v)
    return np.concatenate(V), F


def mirror(V, F): return join([(V, F), (V * (-1, 1, 1), [tuple(reversed(f)) for f in F])])


def ears(h):
    """耳。平面(a=後ろ, b=上)の輪郭の中に、耳輪・対耳輪・くぼみ・耳珠を高さで作り、裏を回して頭へ埋める"""
    size, out, at = (h["P"][k] for k in ("ear", "earo", "eart"))
    O = np.array([(2, -30), (10, -27), (15, -17), (20, -3), (24, 12), (22.5, 25), (13, 32.5), (2, 31), (-6, 23), (-9, 11), (-9, 0), (-9, -10), (-8, -20), (-4, -27), (2, -30)], float) * 1e-3
    t = np.arange(72) / 72 * 14; o = spline(np.arange(-3, 18), np.concatenate([O[-4:-1], O, O[1:4]]), t); ce = np.array((.004, .001)); r = np.linspace(.02, 1, 26)[:, None, None]; ab = ce + (o - ce) * r; a, b = ab[..., 0], ab[..., 1]; r = r[..., 0]
    an = np.arctan2(o[:, 1] - ce[1], o[:, 0] - ce[0]); back = ss((an + 1.0) / .7) * ss((2.75 - an) / .5); lobe = ga(b, -.026, .009)
    z = .0058 * ga(r, .93, .085) * back - .0026 * ga(r, .76, .075) * back + .0046 * ga(r, .57, .095) * ss((an + 1.3) / .6) * ss((1.9 - an) / .6) + .0022 * lobe
    z -= .0105 * np.exp(-((a - .0025) / .0078) ** 2 - ((b + .004) / .0110) ** 2) + .0030 * np.exp(-((a - .007) / .005) ** 2 - ((b - .0145) / .004) ** 2)
    z += .0050 * np.exp(-((a + .0062) / .0032) ** 2 - ((b + .0035) / .0052) ** 2) + .0038 * np.exp(-((a - .0055) / .0035) ** 2 - ((b + .0155) / .0032) ** 2) + .0030 * np.exp(-((b - .0075 - .3 * a) / .0024) ** 2) * ss((.006 - a) / .006) * ss((a + .010) / .004)
    z -= .0035 * ss((r - .96) / .04); R = [np.stack([a, b, z], -1)]
    for s_, d in ((1.0, .0062), (.96, .0078), (.86, .0085), (.72, .0100), (.62, .0200)): q = ce + (o - ce) * s_; R.append(np.stack([q[:, 0], q[:, 1], R[0][-1, :, 2] * (s_ > .9) - d], -1)[None])
    q = np.concatenate(R) * size; k = math.radians(out); A, B, H = q[..., 0], q[..., 1], q[..., 2]; A = A + .009 * size; A, B = A - .10 * B, B   # 少し後ろへ寝かせる
    X = at[0] + A * math.sin(k) + H * math.cos(k); Y = at[1] - .009 + A * math.cos(k) - H * math.sin(k) + .16 * B; V, F = patch(np.stack([X, Y, at[2] + B], -1)); F = [f[::-1] for f in F]
    v0 = len(V); V = np.concatenate([V, V[:72].mean(0)[None]]); F += [(v0, (j + 1) % 72, j) for j in range(72)]; c = V[:72].mean(0)
    return mirror(V, F)


def jaw_move(V, k):
    a = math.radians(21) * k; y, z = V[:, 1] - HINGE[1], V[:, 2] - HINGE[2]; return np.stack([V[:, 0], y * math.cos(a) - z * math.sin(a) + HINGE[1], y * math.sin(a) + z * math.cos(a) + HINGE[2]], 1)


def teeth(up=True, y0=-.1035, zc=1.6095):
    """歯14本(1列)と歯ぐき。返り値 (歯V,F),(歯ぐきV,F)。下の列は jaw_move で動かす"""
    wd = np.array([8.6, 6.8, 7.8, 7.0, 6.8, 10., 9.6] if up else [5.4, 5.9, 6.9, 7.0, 7.1, 11., 10.5]) * 1e-3; hh = np.array([10.2, 8.8, 10., 8.2, 7.8, 7.4, 7.] if up else [8.8, 9., 10., 8.4, 8., 7.4, 7.]) * 1e-3; th = np.array([5, 4.6, 6, 7.5, 7.8, 10, 10]) * 1e-3
    tt = np.linspace(0, 1, 400); wx, dy = (.0285, .046) if up else (.0262, .044); arc = np.stack([wx * np.sin(tt * np.pi / 2) ** .92, y0 + (0 if up else .0022) + dy * (1 - np.cos(tt * np.pi / 2)) ** .95], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]; sg = 1 if up else -1; ps, s = [], 0
    u = np.linspace(0, 2 * np.pi, 20, endpoint=False); pw = lambda v, e: np.sign(v) * np.abs(v) ** e
    for w, hgt, d in zip(wd, hh, th):
        m = s + w / 2; s += w * 1.0; p = np.array([np.interp(m, L, arc[:, k]) for k in (0, 1)]); q = np.array([np.interp(m + .001, L, arc[:, k]) for k in (0, 1)]) - p; q /= np.linalg.norm(q); nrm = np.array((-q[1], q[0])); g = []; low = 0 if up else .0035 * ss((m - .026) / .014)   # 下の奥歯は低く(口を開けたとき塊に見えない)
        for v, sc, dp in ((-.02, .30, .25), (.0, .72, .42), (.03, .90, .55), (.10, .975, .70), (.3, 1., .92), (.55, .975, 1.), (.8, .90, 1.), (1.05, .78, .9), (1.3, .6, .7)):
            x, y = pw(np.cos(u), .62) * w * .495 * sc, pw(np.sin(u), .75) * d * .5 * dp; c = p + nrm * (d * .5) + np.outer(x, q) + np.outer(y, nrm); g.append(np.c_[c, np.full(20, zc + sg * (v * hgt) - (0 if up else .0006) - low)])
        V, F = patch(np.array(g)); F.append(tuple(range(19, -1, -1))); F = F if up else [f[::-1] for f in F]; ps.append((V, [q_ for f in F for q_ in ([f] if len(f) < 5 else [(f[0], f[i], f[i + 1]) for i in range(1, 19)])]))
    gum = []; ms = np.linspace(-L[-1], L[-1], 97)
    for m in ms:
        am = abs(m); p = np.array([np.interp(am, L, arc[:, k]) for k in (0, 1)]); q = np.array([np.interp(min(am + .001, L[-1]), L, arc[:, k]) - np.interp(min(am, L[-1] - .001), L, arc[:, k]) for k in (0, 1)]); q /= np.linalg.norm(q) + 1e-12; nrm = np.array((-q[1], q[0])); e_ = np.r_[0, np.cumsum(wd)]; i = min(np.searchsorted(e_, am, side="right") - 1, 6); f = (am - e_[i]) / wd[i]; hz = np.interp(am, e_[:-1] + wd / 2, hh) * (.80 + .16 * math.sin(math.pi * min(max(f, 0), 1)) ** .7)
        r_ = [(.0004, hz), (-.0009, hz + .0012), (-.0016, hz + .004), (-.0008, hz + .010), (.010, hz + .012), (.013, hz + .003), (.0085, hz)]; gum.append([((p + nrm * d_)[0] * (1 if m >= 0 else -1), (p + nrm * d_)[1], zc + sg * z_ - (0 if up else .0035 * ss((am - .026) / .014))) for d_, z_ in r_])
    G = np.array(gum); V, F = patch(G); F = F if not up else [f[::-1] for f in F]
    return mirror(*join(ps)), (V, F)


def tongue(y0=-.096, zc=1.6035):
    u, v = np.meshgrid(np.linspace(.03, np.pi - .03, 16), np.arange(24) / 24 * 2 * np.pi, indexing="ij"); y = y0 + .026 - .026 * np.cos(u); x = np.interp(y - y0, (0, .006, .016, .030, .052), (.004, .0115, .0150, .0165, .0160)) * np.sin(u) ** .35 * np.cos(v); z = zc + .0030 * ss((y - y0) / .03) + .0075 * np.sin(u) ** .6 * np.sin(v) - .0022 * ga(x, 0, .003) * (np.sin(v) > 0) - .004 * np.cos(u)
    V, F = patch(np.stack([x, y, z], -1)); return V, [f[::-1] for f in F]


ER, IR = .0122, .0057                                  # 眼球の半径, 虹彩の半径
def eye(pupil=.0022):
    """眼球(中心が原点、前=-Y)。白目+虹彩の皿 と 角膜。返り値 [(V,F), (V,F)]、虹彩の範囲は半径IR"""
    rr = np.r_[np.linspace(.00001, IR, 22), IR + .00025, IR + .0006, np.linspace(IR + .0014, ER * .995, 12)]; d = np.sqrt(np.clip(ER ** 2 - rr ** 2, 0, None)); k = rr <= IR; ir = math.sqrt(ER ** 2 - IR ** 2)
    y = np.where(k, ir - .0011 + .0009 * (rr / IR) ** 2 - .0012 * ss((pupil - rr) / .0003), d); rb = np.r_[rr, ER * np.sin(np.linspace(np.pi / 2, .05, 12))]; yb = np.r_[y, -ER * np.cos(np.linspace(np.pi / 2, .05, 12))]
    rc = np.linspace(.0002, IR + .0009, 18); yc = np.sqrt(ER ** 2 - rc ** 2) + .0012 * (1 - ss(rc / (IR + .0009)) ** .9) + .00006
    a = np.arange(64) / 64 * 2 * np.pi; f = lambda r, y_: patch(np.stack([np.outer(r, np.cos(a)), -np.repeat(y_[:, None], 64, 1), np.outer(r, np.sin(a))], -1)); return [f(rb, yb), f(rc, yc)]


def caruncle(h):
    """目頭の赤い肉と目尻のふさぎ(まぶたと眼球のすきまを埋める小さな玉)"""
    u, v = np.meshgrid(np.linspace(.05, np.pi - .05, 10), np.arange(14) / 14 * 2 * np.pi, indexing="ij"); S = np.stack([np.sin(u) * np.cos(v), -np.cos(u), np.sin(u) * np.sin(v)], -1); re = h["grid"][1]; ps = []
    for c, r_, sx in ((h["P"]["cin"], (.0034, .0030, .0026), 1), (h["P"]["cout"], (.0036, .0034, .0024), -1)):
        p = h["V"][h["id"][re, c]]; V, F = patch(S * r_ + p + (sx * .0016, .0044, 0)); ps.append((V, [f[::-1] for f in F]))
    return mirror(*join(ps))


def check(h):
    from collections import Counter
    E = Counter(tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in h["F"] for i in range(len(f))); D = Counter((f[i], f[(i + 1) % len(f)]) for f in h["F"] for i in range(len(f)))
    r = dict(verts=len(h["V"]), faces=len(h["F"]), open=sum(c == 1 for c in E.values()), nonmanifold=sum(c > 2 for c in E.values()), flipped=sum(c > 1 for c in D.values()), nan=int(np.isnan(h["V"]).sum()))
    assert r["nonmanifold"] == 0 and r["flipped"] == 0 and r["nan"] == 0, r     # 開いた縁=首の輪192 + まぶたの裏
    return r


if __name__ == "__main__":
    b = build(); print(check(b))
    for k, e in KEYS.items(): assert len(build(e=e)["V"]) == len(b["V"]), k
