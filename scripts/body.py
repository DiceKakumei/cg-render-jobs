"""写実の成人男性の素体(共通)。numpyだけで動く。単位m、Tポーズ、前=-Y、上=+Z、足裏=z0、身長1.80。
寸法: ANSUR II TR-15/007 の男性平均を180cmに換算(細めに調整)。輪のつなぎ方は 動画編集w 体/scripts/body_build2.py を写実の比率に作り直したもの。
build(girth) -> dict(V, F, J, FINGERS)。girth は胴と手足の太さの倍率。"""
import math
import numpy as np

# 高さ, 半幅, 前のy, 後ろのy
TORSO = [(.912, .170, -.098, .128), (.945, .175, -.103, .126), (.985, .168, -.106, .110), (1.030, .154, -.107, .088), (1.080, .145, -.106, .078),
         (1.135, .147, -.109, .084), (1.190, .156, -.119, .100), (1.245, .167, -.131, .113), (1.300, .176, -.137, .121), (1.350, .179, -.133, .124),
         (1.402, .176, -.114, .121), (1.447, .170, -.085, .110), (1.482, .122, -.056, .092), (1.502, .080, -.046, .080)]
NECK = [(1.518, .0630, -.050, .074), (1.540, .0590, -.056, .066), (1.570, .0575, -.063, .060), (1.592, .0570, -.066, .058)]
ARM0 = 9                                                   # 腕を付ける段(9,10,11)、列3..5
SHO, ELB, WRI = (.175, .008, 1.440), (.465, .012, 1.436), (.735, .002, 1.436)
# 腕: x, 上の半分, 下の半分, 奥行きの半分, 中心yのずれ
ARM = [(.205, .045, .070, .066, .004), (.235, .048, .061, .063, .003), (.275, .046, .052, .056, .001), (.325, .043, .047, .051, -.002), (.375, .044, .044, .048, -.003),
       (.420, .040, .040, .044, .000), (.446, .038, .038, .042, .003), (.465, .037, .038, .042, .004), (.484, .038, .038, .043, .003),
       (.515, .039, .039, .046, .000), (.555, .037, .037, .045, -.001), (.605, .032, .032, .040, -.001), (.655, .027, .027, .035, 0.), (.700, .023, .022, .031, 0.), (.728, .021, .020, .0295, 0.)]
HIP, KNE, ANK, TOE = (.090, .008, .930), (.090, .004, .500), (.092, .030, .082), (.100, -.100, .028)
# 脚: 高さ, 中心x, 半幅, 前のy, 後ろのy
LEG = [(.868, .092, .0800, -.096, .116), (.845, .092, .0825, -.095, .108), (.815, .092, .0840, -.094, .100), (.750, .092, .0820, -.092, .092), (.680, .092, .0750, -.086, .082),
       (.610, .091, .0660, -.077, .072), (.560, .090, .0590, -.068, .064), (.532, .090, .0560, -.064, .060), (.500, .090, .0545, -.062, .056), (.468, .090, .0530, -.054, .058),
       (.430, .091, .0540, -.046, .068), (.375, .092, .0570, -.040, .079), (.320, .092, .0550, -.035, .078), (.255, .092, .0460, -.028, .069), (.190, .092, .0375, -.021, .058),
       (.135, .092, .0330, -.017, .054), (.100, .092, .0345, -.020, .058)]
# 足: 中心y, 中心z, 傾き(度), 中心x, 半幅, 上の長さ, 下の長さ
FOOT = [(.020, .070, 25, .0925, .0375, .046, .062), (-.018, .050, 62, .0945, .0410, .036, .054), (-.062, .034, 84, .0970, .0465, .033, .034), (-.105, .025, 90, .0990, .0515, .025, .025),
        (-.145, .020, 90, .1000, .0490, .018, .020), (-.176, .016, 90, .1000, .0380, .011, .0155)]
TS = [.10, .27, .36, .45, .56, .65, .74, .86, .95, 1.0]
HK = 1.43                                                  # 手: 元の手の図を、手の長さ19.8cmへ


def sgn(v, p): return math.copysign(abs(v) ** p, v)


def orient(F, V):
    """面の向きを外向きにそろえる(隣の面へ順に伝える)"""
    F, E = [tuple(f) for f in F], {}
    for n, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]): E.setdefault(frozenset((a, b)), []).append(n)
    seen, st = {0}, [0]
    while st:
        f = F[st.pop()]
        for a, b in zip(f, f[1:] + f[:1]):
            for m in E[frozenset((a, b))]:
                if m in seen: continue
                g = F[m]
                if (a, b) in zip(g, g[1:] + g[:1]): F[m] = g[::-1]
                seen.add(m); st.append(m)
    assert len(seen) == len(F), "つながっていない面がある"
    vol = sum(np.dot(V[f[0]], np.cross(V[f[a]], V[f[a + 1]])) for f in F for a in (1, 2))
    return F if vol > 0 else [f[::-1] for f in F]


def build(girth=1.0):
    V, F = [], []
    add = lambda p: (V.append(np.array(p, float)), len(V) - 1)[1]
    def bridge(a, b):
        for i in range(len(a)): j = (i + 1) % len(a); F.append((a[i], a[j], b[j], b[i]))
    g, K, T = girth, 9, []
    for r, (z, w, f, b) in enumerate(TORSO + NECK):
        k_ = g if r < len(TORSO) - 2 else 1 + (g - 1) * .5
        yc, d, e, ring = (f + b) / 2, (b - f) / 2 * k_, .80 if r < 12 else 1.0, []
        for k in range(K):
            t = math.pi * k / (K - 1)
            ring.append(add((0. if k in (0, K - 1) else w * k_ * math.sin(t) ** e, yc - sgn(math.cos(t), .88) * d, z)))
        T.append(ring)
    hole = {(r, k) for r in (ARM0, ARM0 + 1) for k in (3, 4)}
    for r in range(len(T) - 1):
        for k in range(K - 1):
            if (r, k) not in hole: F.append((T[r][k], T[r][k + 1], T[r + 1][k + 1], T[r + 1][k]))
    prev = [T[ARM0][3], T[ARM0][4], T[ARM0][5], T[ARM0 + 1][5], T[ARM0 + 2][5], T[ARM0 + 2][4], T[ARM0 + 2][3], T[ARM0 + 1][3]]
    az, ay = ELB[2], .006
    for x, up, dn, d, oy in ARM:
        ring = []
        for k in range(8):
            p = math.radians(315 - 45 * k); c, s = math.cos(p), math.sin(p); fan = {.446: -1, .484: 1}.get(x, 0) * .009 * (-c)
            ring.append(add((x + fan, ay + oy - sgn(c, .95) * d * g, az + sgn(s, .95) * (up if s > 0 else dn) * g)))
        bridge(prev, ring); prev = ring
    # 手: 手首8角 → 18角 → 指4本+親指
    HS, HX = .135 / 371 * HK, V[prev[0]][0]
    Hp = lambda u, v, w: np.array((HX + u, ay - v, az + w - .012 * min(1., max(0., u) / .18)))
    R = lambda px, py: ((px - 625) * HS, (py - 775) * HS)
    WEB = [R(800, 851), R(815, 808), R(818, 755), R(800, 709), R(788, 690)]; COL = []
    for (u0, v0), (u1, v1) in zip(WEB, WEB[1:]): COL += [(u0, v0), ((u0 + u1) / 2 + .004, (v0 + v1) / 2)]
    COL.append(WEB[4])
    def palm(spec):
        bot, top = [], []
        for j in range(9):
            e = .72 if j in (0, 8) else .92 if j in (1, 7) else 1.
            if spec is None: (u, v), th = COL[j], .0112 * (.8 if j in (0, 8) else 1.)
            else: u, a, b, th = spec; v = a + (b - a) * j / 8; th *= e
            bot.append(add(Hp(u, v, -th))); top.append(add(Hp(u, v, th)))
        return bot + top[::-1]
    PR = [palm(p) for p in ((.020, .0335, -.0300, .0185), (.042, .0400, -.0350, .0175), (.066, .0405, -.0385, .0150), None)]
    fine, st = PR[0], 0
    for k, n in enumerate((1, 3, 3, 3, 1, 3, 3, 1)):
        A, B = prev[k], prev[(k + 1) % 8]; f = [fine[(st + m) % 18] for m in range(n + 1)]; st += n
        if n == 1: F.append((A, f[0], f[1], B)); continue
        lerp = lambda a, b, t: a + (b - a) * t
        p, q = (add((lerp(V[A], V[B], t) + lerp(V[f[0]], V[f[3]], t)) / 2) for t in (1 / 3, 2 / 3))
        F.extend([(A, f[0], f[1], p), (p, f[1], f[2], q), (q, f[2], f[3], B), (A, p, q, B)])
    for r in range(3):
        for i in range(18):
            if i == 17 and r < 2: continue
            j = (i + 1) % 18; F.append((PR[r][i], PR[r][j], PR[r + 1][j], PR[r + 1][i]))
    def tube(root, base, tip, hw, hh, ts, side):
        d = (tip - base) / np.linalg.norm(tip - base); a = np.array((-d[1], d[0], 0.)); a /= np.linalg.norm(a)
        if a[side] > 0: a = -a
        n = np.cross(d, a); n *= 1 if n[2] >= 0 else -1; pr = root
        for t in ts:
            c = base + (tip - base) * t; s = .55 if t > .97 else .88 if t > .9 else 1.
            knuckle = 1 + .07 * math.exp(-((t - ts[2]) / .05) ** 2) + .05 * math.exp(-((t - ts[5]) / .05) ** 2)
            w, h = ((a0 + (a1 - a0) * t) * s * knuckle for a0, a1 in (hw, hh))
            ring = [add(c + a * (i * w) + n * (j * h)) for i, j in ((1, -.78), (0, -1), (-1, -.78), (-1, .78), (0, 1), (1, .78))]
            bridge(pr, ring); pr = ring
        F.extend([(pr[0], pr[1], pr[4], pr[5]), (pr[1], pr[2], pr[3], pr[4])])
    FI = {}
    for i, (nm, tip, w0, w1) in enumerate((("index", (962, 866), .0094, .0072), ("middle", (994, 782), .0097, .0074), ("ring", (970, 713), .0092, .0070), ("pinky", (897, 630), .0081, .0062))):
        j = 2 * i; root = [PR[3][j], PR[3][j + 1], PR[3][j + 2], PR[3][15 - j], PR[3][16 - j], PR[3][17 - j]]
        b, t = Hp(*COL[j + 1], 0), Hp(*R(*tip), -.001); tube(root, b, t, (w0, w1), (w0 * .98, w1 * .84), TS, 1); FI[nm] = (b, t)
    b, t = Hp(.049, .039, -.003), Hp((782 - 625) * HS, .092, -.020)
    tube([PR[0][0], PR[1][0], PR[2][0], PR[2][17], PR[1][17], PR[0][17]], b, t, (.0155, .0086), (.0130, .0070), [.22, .40, .48, .56, .66, .73, .80, .90, .96, 1.], 0); FI["thumb"] = (b, t)
    # 股 → 脚 → 足
    bot = T[0]; yf, yb = V[bot[0]][1], V[bot[-1]][1]
    prev = bot + [add((0., y, .868 + dz)) for y, dz in ((yb * .55, .012), ((yf + yb) / 2, 0.), (yf * .6, .008))]
    TH = [math.radians(a) for a in [-45 + 33.75 * i for i in range(9)] + [247.5, 270, 292.5]]
    for i, (z, cx, hw, f, b) in enumerate(LEG):
        yc, d, ring = (f + b) / 2, (b - f) / 2 * g, []
        for t in TH:
            s, c = math.sin(t), math.cos(t); x = cx + hw * g * sgn(s, .92)
            if i < 3 and s < -.5: x = (.0015, .003, .006)[i]
            dz = (.016, .012, .006)[i] * max(-.25, s) if i < 3 else {.532: 1, .468: -1}.get(z, 0) * .009 * max(0., c)
            ring.append(add((max(.0012, x), yc - d * sgn(c, .92), z + dz)))
        bridge(prev, ring); prev = ring
    for y, z, ph, cx, hw, up, dn in FOOT:
        p = math.radians(ph); ring = []
        for t in TH:
            s = sgn(math.cos(t), .8); e = up if s > 0 else dn
            ring.append(add((cx + hw * sgn(math.sin(t), .8), y - math.cos(p) * s * e, max(0., z + math.sin(p) * s * e))))
        bridge(prev, ring); prev = ring
    c = add((.100, -.187, .014))
    for i in range(0, 12, 2): F.append((prev[i], prev[(i + 1) % 12], prev[(i + 2) % 12], c))
    # 左右に写す
    mir = {i: i if abs(V[i][0]) < 1e-9 else add(V[i] * (-1, 1, 1)) for i in range(len(V))}
    F += [tuple(mir[i] for i in reversed(f)) for f in list(F)]
    F = orient(F, V)
    use = sorted({i for f in F for i in f}); re = {o: i for i, o in enumerate(use)}
    return dict(V=np.array([V[i] for i in use]), F=[tuple(re[i] for i in f) for f in F], FINGERS=FI,
                J=dict(SHO=SHO, ELB=(ELB[0], ay + .004, az), WRI=(WRI[0], ay, az), HIP=HIP, KNE=KNE, ANK=ANK, TOE=TOE))


def check(m):
    """閉じているか(首の口だけ開く)、寸法が実測の範囲か"""
    from collections import Counter
    V, F = m["V"], m["F"]; E = Counter(tuple(sorted((f[i], f[(i + 1) % 4]))) for f in F for i in range(4)); D = Counter((f[i], f[(i + 1) % 4]) for f in F for i in range(4))
    vol = sum(np.dot(V[f[0]], np.cross(V[f[a]], V[f[a + 1]])) / 6 for f in F for a in (1, 2))
    r = dict(verts=len(V), faces=len(F), nonmanifold=sum(c > 2 for c in E.values()), open=sum(c == 1 for c in E.values()), flipped=sum(c > 1 for c in D.values()), volume=round(vol, 4), span=round(float(np.ptp(V[:, 0])), 3),
             foot=round(float(np.ptp(V[V[:, 2] < .05][:, 1])), 3), hand=round(float(V[:, 0].max() - m["J"]["WRI"][0]), 3))
    assert r["nonmanifold"] == 0 and r["open"] == 16 and r["flipped"] == 0, r
    assert 1.80 < r["span"] < 1.92 and .26 < r["foot"] < .30 and .18 < r["hand"] < .215, r
    return r


if __name__ == "__main__": print(check(build()))
