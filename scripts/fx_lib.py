"""能力の効果(電気・影・粉じん/火花/瓦礫)。形は全部「時刻と種」だけで決まる純関数なので、どのコマからでも同じ絵になる。
使い方: fx = Stage() → コマごとに fx.bolts(形,...) / fx.shadow(形,...) / fx.rocks(形,...) / fx.sprites(カメラ, 粉じん,...) / fx.lights((位置,W),...)。
形 = (V, F, 点ごとの値)。電気の値=明るさ、影の値=濃さ0〜1(1未満は虫食いに溶ける)。座標はm、Z上。"""
import numpy as np
UP = np.array((0., 0., 1.))
sm = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
rnd = lambda *k: np.random.default_rng([int(x) & 0xffffffff for x in k])


def join(parts):
    V, F, S, n = [], [], [], 0
    for v, f, s in parts:
        if len(v): V.append(v); F += [tuple(int(i) + n for i in q) for q in f]; S.append(np.broadcast_to(s, len(v))); n += len(v)
    return (np.concatenate(V), F, np.concatenate(S)) if V else (np.zeros((0, 3)), [], np.zeros(0))


def tube(p, r, sides=4, val=1.):
    """折れ線に沿う角柱"""
    p = np.asarray(p, float); n = len(p); r = np.broadcast_to(r, n)
    if n < 2: return np.zeros((0, 3)), [], np.zeros(0)
    d = unit(np.gradient(p, axis=0)); a = np.cross(d[0], UP if abs(d[0][2]) < .9 else (1., 0, 0)); R = []
    for k in d: a = unit(a - k * (a @ k)); R.append((a, np.cross(k, a)))      # ねじれない枠を送る
    th = np.arange(sides) * 2 * np.pi / sides
    V = np.concatenate([p[i] + r[i] * (np.cos(th)[:, None] * R[i][0] + np.sin(th)[:, None] * R[i][1]) for i in range(n)])
    F = [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k) for i in range(n - 1) for k in range(sides)]
    F += [tuple(range(sides))[::-1], tuple(range((n - 1) * sides, n * sides))]
    return V, F, np.repeat(np.broadcast_to(val, n), sides)


def bez(a, b, c, n): u = np.linspace(0, 1, n)[:, None]; return (1 - u) ** 2 * np.asarray(a, float) + 2 * u * (1 - u) * np.asarray(b, float) + u * u * np.asarray(c, float)
def cut(p, u):
    """折れ線の頭から割合uまで"""
    k = np.clip(u, 0, 1) * (len(p) - 1); i = int(k); q = p[:i + 1]
    return np.vstack([q, p[i] + (p[i + 1] - p[i]) * (k - i)]) if i < len(p) - 1 and k > i else q


def lag(f, t, up=.2, down=.5, n=16):
    """影の育ち。光 f(t) を少し前から平均する。光より遅れて立ち(up秒)、ゆっくり沈む(down秒)"""
    return float(max(sm(1.15 * np.mean([f(t - w * k / (n - 1)) for k in range(n)])) for w in (up, down)))


def lining(g):
    """Bのコートの赤い裏地の光。g=影の育ち(lagの値をそのまま渡すと、影と同じ時刻に光り、同じ時刻に消える)。返り値: (発光の強さ, 照り返しの灯りW)"""
    return .03 + 3.5 * g ** 1.5, 3. * g ** 1.5


# ---- 電気 ----
def zig(a, b, rng, rough, lv=6):
    p = np.array([a, b], float)
    for _ in range(lv):
        m = (p[1:] + p[:-1]) / 2; L = np.linalg.norm(p[1:] - p[:-1], axis=1)[:, None]; m = m + rng.normal(size=m.shape) * L * rough
        q = np.empty((len(p) + len(m), 3)); q[::2], q[1::2] = p, m; p = q
    return p


def bolt(a, b, t, seed, e=40., r=.012, forks=5, rough=.11, hz=12):
    """aからbへの稲妻。大まかな道は種で固定し、細かい折れだけ毎秒hz回変える(明るさは変えないので点滅にならない)"""
    base = zig(a, b, rnd(seed), rough * .8, 3); g = rnd(seed, int(np.floor(t * hz + 1e-6)), 7)
    L = np.linalg.norm(np.subtract(b, a)); lv = int(np.clip(np.ceil(np.log2(L / 8 / .06)), 3, 6)); p = np.vstack([zig(x, y, g, rough, lv)[:-1] for x, y in zip(base[:-1], base[1:])] + [base[-1:]]); out = [tube(p, r, 4, e)]      # 長い稲妻も約6cmごとに折る(粗いと、寄りで太い棒に見える)
    for _ in range(forks):
        i = int(g.integers(len(p) // 8, len(p) * 7 // 8)); d = unit(unit(np.subtract(b, a)) + g.normal(size=3) * .55); q = zig(p[i], p[i] + d * L * g.uniform(.08, .22), g, rough, 4)
        out.append(tube(q, np.linspace(r * .55, r * .1, len(q)), 3, np.linspace(e * .5, e * .1, len(q))))
    return join(out)


def streaks(o, t, seed, n=11, v=7., reach=6., life=.45, e=9., aim=None, block=None):
    """地面を走る筋。t=当ててからの秒。aim=向き(無ければ全方向)。block(点列)->止まる番号 で壁に当たった所までにする。返り値: (形, 先頭の点列)"""
    out, heads = [], []
    for i in range(n):
        g = rnd(seed, i); th = 2 * np.pi * (i + g.uniform(-.3, .3)) / n if aim is None else aim + (i / (n - 1) - .5) * 1.1 + g.uniform(-.05, .05); m = int(reach * g.uniform(.75, 1.05) / .07)
        turn = np.cumsum(g.normal(size=m) * .22); turn = turn - np.linspace(0, turn[-1], m); turn += np.repeat(g.choice([-.55, .55], m // 3 + 1), 3)[:m]      # 角ばって折れながら進む
        p = np.cumsum(np.c_[np.cos(th + turn), np.sin(th + turn), np.zeros(m)] * .07, axis=0) + np.asarray(o, float); p[:, 2] = .012
        stop = block(p) if block else m; front = min(v * g.uniform(.85, 1.1) * t / .07, stop - 1); back = max(0., (t - life) * v / .07)
        if t <= 0 or back >= front - 1: continue
        q = p[int(back):int(front) + 1].copy()
        if len(q) > 2: q[1:-1, :2] += rnd(seed, i, int(t * 12)).normal(size=(len(q) - 2, 2)) * .012
        w = np.linspace(.25, 1, len(q)); out.append(tube(q, .002 + .006 * w, 4, e * w)); heads.append(q[-1])
        for j in range(6, len(q) - 2, 9):      # 枝
            s = rnd(seed, i, j + int(back)); a = th + s.choice([-1, 1]) * s.uniform(.5, 1.1); u = zig(q[j], q[j] + np.array((np.cos(a), np.sin(a), 0)) * s.uniform(.15, .5), s, .12, 3); u[:, 2] = .012
            out.append(tube(u, np.linspace(.0035, .0012, len(u)), 3, np.linspace(e * .6, e * .1, len(u))))
    return join(out), np.array(heads).reshape(-1, 3)


def aura(P, N, t, seed, n=14, e=25., r=.0045, size=(.10, .32), hz=10):
    """体にまとう放電。P,N=体の表面の点と向き。1本ずつ生まれる時刻をずらし、0.2秒ほどで消える"""
    out = []
    for i in range(n):
        ph = t * hz / 2 + i / n; k = int(ph); u = ph - k; g = rnd(seed, i, k); a = int(g.integers(len(P))); d = np.linalg.norm(P - P[a], axis=1); c = np.nonzero((d > size[0]) & (d < size[1]))[0]
        if not len(c): continue
        b = int(g.choice(c)); m = (P[a] + P[b]) / 2 + unit(N[a] + N[b]) * d[b] * .2; q = bez(P[a] + N[a] * .004, m, P[b] + N[b] * .004, 9); q[1:-1] += rnd(seed, i, k, int(t * 24)).normal(size=(7, 3)) * d[b] * .06
        out.append(tube(q, r, 3, e * np.sin(np.pi * np.clip(u, .05, .95))))
    return join(out)


# ---- 影 ----
def horn(base, d, side, size, val=1.):
    """枝角1本。d=伸びる向き、side=外へ開く向き"""
    d, side = unit(d), unit(side); b = np.asarray(base, float); p = bez(b, b + (d * .35 + side * .75) * size, b + (d * 1.15 + side * .55) * size, 8); out = [tube(p, np.linspace(.085, .004, 8) * size, 5, val)]
    for k, s in ((2, .42), (4, .36)): out.append(tube(bez(p[k], p[k] + (side * .3 + d * .1) * s * size, p[k] + (side * .35 + d * .75) * s * size, 5), np.linspace(.05, .003, 5) * size, 4, val))
    return join(out)


def hand(w, d, n, size, curl, val=1., mirror=1):
    """影の手。w=手首、d=指の向き、n=手のひらの向き、curl=曲げ0〜1。指は長く、先は尖る"""
    d = unit(d); n = unit(n - d * np.dot(n, d)); s = np.cross(d, n) * mirror; w = np.asarray(w, float); pal = [w, w + d * .18 * size, w + d * .5 * size]
    A = np.array([(1, .0), (.5, .8), (-.5, .8), (-1, .0), (-.5, -.8), (.5, -.8)]); V = np.concatenate([p + (A[:, :1] * s * h + A[:, 1:] * n * k) * size for p, h, k in zip(pal, (.15, .30, .34), (.13, .13, .09))])
    F = [(i * 6 + k, i * 6 + (k + 1) % 6, i * 6 + 6 + (k + 1) % 6, i * 6 + 6 + k) for i in range(2) for k in range(6)] + [tuple(range(6))[::-1], tuple(range(12, 18))]; out = [(V, F, np.full(18, val))]
    for i in range(5):
        th = i == 4; f = unit(s * .9 + d * .55 + n * .2) if th else unit(d + s * (i - 1.5) * .16 * (1 - curl)); p = [w + (s * .27 + d * .15 if th else d * .47 + s * (i - 1.5) * .19) * size]; ang = .15
        for l in (.36, .32, .3) if th else np.array((.42, .36, .34)) * (1, 1.12, 1.05, .85)[i]: ang += curl * (.55 if th else 1.); p.append(p[-1] + unit(f * np.cos(ang) + n * np.sin(ang)) * l * size)
        q = np.vstack([p[0], p[0] * .15 + p[1] * .85, p[1], p[2] * .85 + p[1] * .15, p[2], p[3]]); out.append(tube(q, np.array((.085, .066, .074, .05, .056, .003)) * size, 8, val))      # 関節を太くして骨ばらせる
    return join(out)


def arm(base, ctrl, wrist, n, size, g, seed, curl=.4, mirror=1, thorns=5, t=0., wisps=14):
    """床から伸びる影の腕と手。g=育ち0〜1(伸びる長さ・太さ・濃さが全部これで決まる)"""
    if g <= .02: return np.zeros((0, 3)), [], np.zeros(0)
    N = 30; r = rnd(seed); j = np.stack([np.interp(np.arange(N), np.linspace(0, N - 1, 7), np.r_[0, r.normal(size=5), 0]) for _ in range(3)], 1) * .07 * size; q = cut(bez(base, ctrl, wrist, N) + j, .12 + .88 * sm(g * 1.1)); u = np.linspace(0, 1, len(q)); val = sm(g * 1.3)
    R = (.42 - .27 * u ** .6) * size * (.35 + .65 * g) * (1 + .10 * np.sin(u * 19 + seed)); out = [tube(q, R, 12, val)]
    for _ in range(thorns):      # 腕の角
        i = 1 + int(r.integers(max(1, len(q) - 3))) if len(q) > 3 else 0; a = r.normal(size=3); dq = unit(q[min(i + 1, len(q) - 1)] - q[max(i - 1, 0)]); a = unit(a - dq * (a @ dq)); b = q[i] + a * R[i] * .6
        out.append(tube([b, b + (a * .28 + dq * .1) * size, b + (a * .5 + dq * .42) * size], np.array((.1, .055, .003)) * size * g, 6, val))
    for k in range(wisps if len(q) > 6 else 0):      # 腕からほどける煙の筋。tでゆっくり流れ、先ほど薄い
        life = (t * .9 + r.random()) % 1; i = 2 + int(r.integers(len(q) - 4)); a = r.normal(size=3); dq = unit(q[i + 1] - q[i - 1]); a = unit(a - dq * (a @ dq)); b = q[i] + a * R[i] * .7; L = size * r.uniform(.5, 1.1) * (.4 + .6 * life); w = np.linspace(0, 1, 9)
        p = bez(b, b + (a * .45 - dq * .3) * L, b + (a * .35 - dq * .9 + UP * .5) * L, 9) + np.sin(w * 7 + 6.3 * (t * .6 + k))[:, None] * np.cross(dq, a) * w[:, None] * .08 * size
        out.append(tube(p, (.085 * (1 - w) + .004) * size * g, 6, val * (.95 - .8 * w) * np.sin(np.pi * np.clip(life, .08, .92)) ** .5))
    d = unit(q[-1] - q[-2]); out.append(hand(q[-1] - d * .05 * size, d, np.asarray(n, float), size * (.3 + .7 * g), curl, val, mirror)); return join(out)


def wall(c, side, width, height, g, seed, n=17):
    """影の壁。角ばった板が真ん中から順に立つ。上の縁は角の形"""
    out = []; side = unit(side); f = np.cross(side, UP)
    for i in range(n):
        r = rnd(seed, i); x = (i + .5) / n * 2 - 1; h = sm(g * 1.9 - abs(x) * .9) * height * (1 - .45 * x * x) * r.uniform(.72, 1.12)
        if h < .02: continue
        w = width / n * 1.25; o = np.asarray(c, float) + side * x * width / 2 + f * r.uniform(-.07, .07); lean = side * (x * .22 + r.uniform(-.08, .08)); tip = o + UP * h * 1.28 + lean * h * 1.5; mid = o + UP * h + lean * h
        V = [o + side * w * a * .62 + f * b * .12 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [mid + side * w * a * .5 + f * b * .07 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [tip]
        out.append((np.array(V), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 8), (5, 6, 8), (6, 7, 8), (7, 4, 8)], np.full(9, sm(g * 1.4))))
    return join(out)


def giant(at, K, g, yaw=0., t=0., seed=5):
    """巨大な影(c62〜66)。Bの輪郭の仮の形: まとめ髪・肩掛けコートの広がり・マイクスタンド・角。K=実寸の何倍か、g=育ち。脚は作らない。足元は mist で煙にする。
    shortcut: 体とコートは仮の回転体。Bの体と服ができたら、そのメッシュの表面点に差し替える"""
    out = []; C = lambda V: sm(g * 2.3 - .95 * np.clip(V[:, 2] / 1.7, 0, 1)) * (.18 + .82 * sm((V[:, 2] - .05) / .55))      # 下から育つ。裾は薄い
    Z = np.array((0, .15, .35, .6, .85, 1.05, 1.2, 1.3, 1.36, 1.40, 1.43, 1.50)); RX = np.array((.78, .66, .55, .45, .37, .32, .29, .265, .22, .13, .055, .05)); z = np.linspace(0, 1.5, 44); M = 72; h = np.arange(M) * 2 * np.pi / M; rx = np.interp(z, Z, RX)
    fold = 1 + .10 * np.clip(1.25 - z, 0, 1)[:, None] * np.sin(9 * h + 2.2 * np.sin(2 * h + 1) + .35 * np.sin(t * 1.3)); sway = .05 * np.clip(1. - z, 0, 1) * np.sin(t * .9 + 2 * z)      # 裾へ行くほど深いひだ
    V = np.stack([np.cos(h) * rx[:, None] * .62 * fold, np.sin(h) * rx[:, None] * fold + sway[:, None], np.repeat(z[:, None], M, 1)], -1).reshape(-1, 3); out.append((V, [(i * M + k, i * M + (k + 1) % M, (i + 1) * M + (k + 1) % M, (i + 1) * M + k) for i in range(43) for k in range(M)], 1.))
    def ball(c, r, n=20): u, v = np.meshgrid(np.linspace(0, np.pi, n), np.arange(2 * n) * np.pi / n, indexing="ij"); return (np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1).reshape(-1, 3) * r + c, [(i * 2 * n + k, (i + 1) * 2 * n + k, (i + 1) * 2 * n + (k + 1) % (2 * n), i * 2 * n + (k + 1) % (2 * n)) for i in range(n - 1) for k in range(2 * n)], 1.)
    out += [ball((-.01, 0, 1.56), (.092, .076, .112)), ball((.05, 0, 1.715), (.064, .072, .058))] + [horn((-.02, y * .06, 1.63), (0, 0, 1), (0, y, .1), .34) for y in (-1, 1)]
    out += [tube([(-.34, -.5, 0), (-.34, -.5, 1.34)], .013, 8), tube([(-.34, -.5, 1.30), (-.345, -.5, 1.38)], (.016, .034), 16), ball((-.35, -.5, 1.42), (.05, .05, .062))]      # マイクスタンド
    out += [arm((-.05, y * .2, 1.27), (-.16, y * .52, 1.0), w, (-1, 0, -.2), .15, max(g, .03), seed + i, .55 if y < 0 else .25, -y, 3, t, 8) for i, (y, w) in enumerate(((-1, (-.33, -.44, 1.12)), (1, (-.3, .80, 1.34))))]
    V, F, S = join(out); S = S * np.where(S < .999, sm(g * 1.5), C(V)); Y = np.array(((np.cos(yaw), -np.sin(yaw), 0), (np.sin(yaw), np.cos(yaw), 0), (0, 0, 1))); return V @ Y.T * K + np.asarray(at, float), F, S


def mist(at, R, H, g, t, seed, n=70, size=.3, a=.95):
    """影の裾の黒い煙。at=中心、R=広がり、H=高さ。fx.smoke(カメラ, mist(...)) で置く"""
    r = rnd(seed); life = (t * .22 + r.random(n)) % 1; th = r.uniform(0, 2 * np.pi, n); k = R * np.sqrt(r.uniform(.15, 1.25, n)) * (1 - .35 * life); rad = size * R * r.uniform(.7, 1.3, n) * (.7 + .8 * life)
    p = np.stack([np.cos(th) * k, np.sin(th) * k, H * life * r.uniform(.4, 1, n) * g + rad * .35], 1) + np.asarray(at, float); return p, rad, a * sm(g * 2) * np.sin(np.pi * np.clip(life, .3, 1)) ** .7, r.uniform(0, 50, n) + t * .15


def grab(ankle, g, seed, size=.19, hands=3):
    """足首をつかむ影の手。g を上げると数が増える(handsは最大数)"""
    out = []; a = np.asarray(ankle, float)
    for i in range(hands):
        gi = sm(g * hands * .8 - i * .55) if hands > 1 else g; th = 2 * np.pi * i / hands + rnd(seed, i).uniform(-.3, .3); o = np.array((np.cos(th), np.sin(th), 0)); tg = np.array((-np.sin(th), np.cos(th), 0)); w = a + o * size * .52 - tg * size * .45 + UP * (.05 + .07 * i)
        b = a + o * size * 2.2 - tg * size * 1.2; b[2] = -.03; out.append(arm(b, (b + w) / 2 + UP * size * 1.5, w, -o, size, gi, seed + i, .25 + .6 * gi, thorns=2))
    return join(out)


def pinned(V, F, light, val=1., z=.006):
    """床に刺して留めた影。刺した瞬間の光の位置で1回だけ投影した形を渡し続ければ、光が動いても動かない"""
    V, l = np.asarray(V, float), np.asarray(light, float); k = l[2] / np.maximum(l[2] - V[:, 2], .15); P = l + (V - l) * k[:, None]; P[:, 2] = z; return P, F, np.full(len(V), val)


# ---- 粉じん・火花・瓦礫 ----
def fall(p, v, t, bounce=.35, hits=3, g=9.8):
    """放物線と床での跳ね返り。p,v=[N,3] t=[N] → (位置, 速度)。hits回はねたら止まる"""
    p, v, t = p.copy(), v.copy(), np.maximum(t, 0).copy(); rest = np.zeros(len(p), bool)
    for i in range(hits):
        T = (v[:, 2] + np.sqrt(v[:, 2] ** 2 + 2 * g * np.maximum(p[:, 2], 0))) / g; h = (t > T) & ~rest
        p[h] += v[h] * T[h, None] * (1, 1, 0); p[h, 2] = 0; v[h, 2] = (g * T[h] - v[h, 2]) * bounce; v[h, :2] *= .6; t[h] -= T[h]
        if i == hits - 1: rest = h; v[h] = 0
    q = p + v * t[:, None]; q[:, 2] = np.where(rest, 0, np.maximum(p[:, 2] + v[:, 2] * t - g * t * t / 2, 0)); w = v.copy(); w[:, 2] = np.where(rest, 0, v[:, 2] - g * t); return q, w


def spray(o, d, t, seed, n, speed=(2., 6.), spread=.6, emit=.05):
    g = rnd(seed); dt = g.uniform(0, emit, n); v = unit(np.asarray(d, float) + g.normal(size=(n, 3)) * spread) * g.uniform(*speed, n)[:, None]; p, w = fall(np.repeat([np.asarray(o, float)], n, 0), v, t - dt); return p, w, t - dt, g


def sparks(o, d, t, seed, n=60, e=30., life=.38, **k):
    """火花。進む向きに伸びた細い光"""
    p, w, age, g = spray(o, d, t, seed, n, **k); L = life * g.uniform(.4, 1, n)
    return join([tube([a - b * .016, a + b * .004], (.0008, .0032), 3, e * (1 - x / l)) for a, b, x, l in zip(p + (0, 0, .01), w, age, L) if 0 < x < l and np.linalg.norm(b) > .2])


def rocks(o, d, t, seed, n=40, size=(.015, .07), **k):
    """瓦礫の小片。転がって床に残る"""
    k.setdefault("speed", (1.5, 4.5)); p, w, age, g = spray(o, d, t, seed, n, **k); out = []; C = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float); F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for i in range(n):
        s = size[0] + (size[1] - size[0]) * g.random() ** 2.5; shape = C * g.uniform(.45, 1, (8, 3)) * (1, .8, .6); ax, sp, stop = unit(g.normal(size=3)), g.uniform(3, 12), .9 + .3 * g.random()
        if age[i] <= 0: continue
        a = sp * min(age[i], stop); K = np.cross(np.eye(3), ax); v = shape @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) * s + p[i]; v[:, 2] += max(0, -v[:, 2].min()); out.append((v, F, np.ones(8)))
    return join(out)


def dust(o, d, t, seed, n=16, size=(.25, .9), speed=(.8, 5.), spread=.8, life=2.2, a=.35, drag=2.5, rise=.12):
    """粉じん(板の集まり。ボリュームは使わない)。返り値: 中心[N,3]・半径[N]・濃さ[N]・模様のずれ[N]"""
    g = rnd(seed); age = t - g.uniform(0, .12, n); v = unit(np.asarray(d, float) + g.normal(size=(n, 3)) * spread) * g.uniform(*speed, n)[:, None]; v[:, 2] = np.abs(v[:, 2]); L = life * g.uniform(.6, 1, n); A = np.maximum(age, 0)
    p = np.asarray(o, float) + v * ((1 - np.exp(-drag * A)) / drag)[:, None] + UP * (rise * A)[:, None]; r = size[0] + (size[1] - size[0]) * (1 - np.exp(-1.6 * A)) * g.uniform(.6, 1, n)
    al = a * sm(age / .08) * (1 - sm(age / L)) * np.exp(-np.maximum(p[:, 2] - o[2], 0) / (2.5 * size[1])); p[:, 2] = np.maximum(p[:, 2], r * .6); k = al > .004; return p[k], r[k], al[k], g.uniform(0, 50, n)[k]


def settled(ground, cam, t, seed, G=1., avoid=(), n=(360, 90), patch=(9.5, 7.6)):
    """がれきの山のふもとと、割れた路面(±patch)にたまって流れる低い土煙 -> sprites 用の列。ground(x,y)=地面の高さ、cam=カメラの位置、G=全体の濃さ、avoid=隠さない人の胸の位置。
    1組目=ふもとで巻く煙、2組目=奥ほど濃くかすませる大きな板"""
    X, Y = np.meshgrid(np.arange(-36, 26, .5), np.arange(-12, 12.1, .5), indexing="ij"); X, Y = X.ravel(), Y.ravel(); h = np.array([ground(x, y) for x, y in zip(X, Y)]); W = np.where(h > .1, np.exp(-((h - .5) / .5) ** 2), .03) + .10 * ((abs(X) < patch[0]) & (abs(Y) < patch[1])); W = np.cumsum(W / W.sum()); cam = np.asarray(cam, float); O = []
    for j, (m, L, r0, r1, a) in enumerate(((n[0], 9., .7, 1.9, .9), (n[1], 17., 1.8, 2.8, .8))):
        g = rnd(seed + j); i = np.minimum(np.searchsorted(W, g.random(m)), len(W) - 1); q = (t / L + g.random(m)) % 1; x = X[i] + g.uniform(-.25, .25, m) + .35 * L * (q - .5); y = Y[i] + g.uniform(-.25, .25, m) + .3 * np.sin(t * .3 + g.uniform(0, 6, m)); r = (r0 + (r1 - r0) * q) * g.uniform(.8, 1.15, m)
        p = np.stack([x, y, np.array([ground(u, v) for u, v in zip(x, y)]) + .5 * r + .6 * q], 1); d = np.linalg.norm(p - cam, axis=1); al = G * a * np.sin(np.pi * q) * sm((d - r - 1.) / 4) * (sm((d - 5) / 14) if j else 1.) * (1 - sm(((p[:, 2] + .6 * r - cam[2]) / d - .12) / .2))      # 最後の項=見上げる位置の板は消す(空・看板にかけない)
        for c in avoid:      # 人の手前に来る板を消す(カメラと胸を結ぶ線からの距離で)
            v = np.asarray(c, float) - cam; k = np.clip((p - cam) @ v / (v @ v), 0, 1); al = al * np.where((p - cam) @ v > v @ v, 1., sm((np.linalg.norm(p - cam - k[:, None] * v, axis=1) - .6 * r) / (.5 * r + .3)))
        O.append((p, r, al, g.uniform(0, 50, m) + t * .06))
    return O

# ---- Blender ----
class Stage:
    """効果の入れ物。コマごとに形を入れ替える。光は8灯を使い回す"""
    def __init__(s, n_lights=8):
        import bpy
        s.bpy = bpy; s.ob = {}; s.L = []
        for k, f in (("bolt", s._bolt), ("shadow", s._shadow), ("dust", s._dust), ("smoke", lambda: s._dust((.004, .003, .006, 1), 2., (.15, .42, .72, 5))), ("rock", s._rock)):
            me = bpy.data.meshes.new("fx_" + k); o = bpy.data.objects.new("fx_" + k, me); bpy.context.scene.collection.objects.link(o); me.materials.append(f()); s.ob[k] = o
        for k in ("bolt", "dust", "smoke"): s.ob[k].visible_shadow = s.ob[k].visible_diffuse = False      # 照らすのは光源の役。細い発光面に照らさせるとザラつく
        for i in range(n_lights): o = bpy.data.objects.new(f"fx{i}", bpy.data.lights.new(f"fx{i}", "POINT")); bpy.context.scene.collection.objects.link(o); s.L.append(o)

    def _mat(s, n):
        m = s.bpy.data.materials.new("fx_" + n); m.use_nodes = True; t = m.node_tree; t.nodes.clear()
        def N(kind, **kw):
            x = t.nodes.new("ShaderNode" + kind)
            for a, b in kw.items():
                if a == "operation": x.operation = b
                else: x.inputs[a.replace("_", " ")].default_value = b
            return x
        at = N("Attribute"); at.attribute_name = "val"; return m, N, t.links.new, at.outputs["Fac"], N("OutputMaterial").inputs["Surface"]

    def _bolt(s):
        m, N, L, a, out = s._mat("bolt"); e = N("Emission", Color=(.34, .58, 1, 1)); L(a, e.inputs["Strength"]); L(e.outputs[0], out); return m

    def _shadow(s):
        """ほぼ黒。輪郭だけ縁どって夜でも形を読ませる(色は rim)"""
        m, N, L, a, out = s._mat("shadow"); b = N("BsdfPrincipled", Base_Color=(.0015, .001, .002, 1), Roughness=.85, Specular_IOR_Level=.2, Emission_Color=(.75, .02, .05, 1)); lw = N("LayerWeight", Blend=.18); p = N("Math", operation="POWER"); p.inputs[1].default_value = 3; q = N("Math", operation="MULTIPLY"); s.edge = (q.inputs[1], b.inputs["Emission Color"])
        L(lw.outputs["Facing"], p.inputs[0]); L(p.outputs[0], q.inputs[0]); ge = N("NewGeometry"); xyz = N("SeparateXYZ"); up = N("Math", operation="LESS_THAN"); up.inputs[1].default_value = .98; z = N("Math", operation="MULTIPLY"); L(ge.outputs["Normal"], xyz.inputs[0]); L(xyz.outputs["Z"], up.inputs[0]); L(up.outputs[0], z.inputs[0]); L(q.outputs[0], z.inputs[1]); L(z.outputs[0], b.inputs["Emission Strength"])
        no = N("TexNoise", Scale=9., Detail=6.); sc = N("VectorMath", operation="SCALE"); sc.inputs["Scale"].default_value = 1; s.grain = sc.inputs["Scale"]; L(N("NewGeometry").outputs["Position"], sc.inputs[0]); L(sc.outputs[0], no.inputs["Vector"]); mr = N("MapRange", From_Min=.3, From_Max=.7, To_Min=0., To_Max=.7); L(no.outputs[0], mr.inputs["Value"])
        fw = N("LayerWeight", Blend=.5); f2 = N("Math", operation="POWER"); f2.inputs[1].default_value = 2; f3 = N("Math", operation="MULTIPLY"); f4 = N("Math", operation="MULTIPLY_ADD"); f4.inputs[1].default_value = -.6; L(fw.outputs["Facing"], f2.inputs[0]); L(f2.outputs[0], f3.inputs[0]); L(up.outputs[0], f3.inputs[1]); L(f3.outputs[0], f4.inputs[0]); L(a, f4.inputs[2])      # 床に寝た影はほどかない
        d = N("Math", operation="SUBTRACT"); L(f4.outputs[0], d.inputs[0]); L(mr.outputs[0], d.inputs[1]); g = N("Math", operation="MULTIPLY"); g.inputs[1].default_value = 3.5; g.use_clamp = True; L(d.outputs[0], g.inputs[0]); x = N("MixShader"); L(g.outputs[0], x.inputs[0]); L(N("BsdfTransparent").outputs[0], x.inputs[1]); L(b.outputs[0], x.inputs[2]); L(x.outputs[0], out); return m

    def _dust(s, col=(.34, .32, .30, 1), top=.45, pat=(0., .34, .68, 3)):      # top=板1枚の濃さの上限。Cyclesは濃さが 1/(1+3×色) (この色で.51)を超えた所だけノイズ除去の手がかりを粉じんへ切り替え、そこが石のような輪郭になる
        m, N, L, a, out = s._mat("dust"); uv = N("UVMap"); uv.uv_map = "uv"; ln = N("VectorMath", operation="LENGTH"); L(uv.outputs[0], ln.inputs[0]); mr = N("MapRange", From_Min=pat[0], From_Max=1., To_Min=1., To_Max=0.); mr.interpolation_type = "SMOOTHSTEP"; L(ln.outputs["Value"], mr.inputs["Value"])
        of = N("Attribute"); of.attribute_name = "off"; no = N("TexNoise"); no.noise_dimensions = "4D"; no.inputs["Scale"].default_value = 1.6; no.inputs["Detail"].default_value = pat[3]; L(uv.outputs[0], no.inputs["Vector"]); L(of.outputs["Fac"], no.inputs["W"]); nr = N("MapRange", From_Min=pat[1], From_Max=pat[2], To_Min=0., To_Max=1.); nr.interpolation_type = "SMOOTHSTEP" if top < 1 else "LINEAR"; L(no.outputs[0], nr.inputs["Value"]); x = mr.outputs[0]
        for y in (nr.outputs[0], a): q = N("Math", operation="MULTIPLY"); L(x, q.inputs[0]); L(y, q.inputs[1]); x = q.outputs[0]
        q = N("Math", operation="SMOOTH_MIN"); q.inputs[1].default_value = top; q.inputs[2].default_value = .3; L(x, q.inputs[0]); x = q.outputs[0]
        ad = N("MixShader"); L(N("BsdfDiffuse", Color=col).outputs[0], ad.inputs[1]); L(N("BsdfTranslucent", Color=col).outputs[0], ad.inputs[2])
        mx = N("MixShader"); L(x, mx.inputs[0]); L(N("BsdfTransparent").outputs[0], mx.inputs[1]); L(ad.outputs[0], mx.inputs[2]); L(mx.outputs[0], out); return m

    def _rock(s): m, N, L, a, out = s._mat("rock"); L(N("BsdfPrincipled", Base_Color=(.16, .15, .14, 1), Roughness=.85).outputs[0], out); return m

    def put(s, kind, parts):
        V, F, S = join(parts); me = s.ob[kind].data; me.clear_geometry()
        if not len(V): return
        me.from_pydata(V.tolist(), [], F); me.attributes.new("val", "FLOAT", "POINT").data.foreach_set("value", np.asarray(S, "f"))
        if kind == "shadow": me.shade_smooth(); me.set_sharp_from_angle(angle=.9)
        me.update()
    def bolts(s, *p): s.put("bolt", p)
    def shadow(s, *p): s.put("shadow", p)
    def rocks(s, *p): s.put("rock", p)

    def rim(s, x, base=.07):
        """影の縁。x=電気の光の強さ0〜1。光ると青白く、消えると暗い赤がわずかに残る。base=赤い縁の強さ"""
        s.edge[0].default_value = base + .75 * x; s.edge[1].default_value = tuple(a + (b - a) * min(1, x * 2) for a, b in zip((.75, .03, .06), (.30, .52, 1.))) + (1,)

    def smoke(s, cam, *D): s.sprites(cam, *D, kind="smoke")
    def sprites(s, cam, *D, kind="dust"):
        """粉じんの板をカメラへ向けて置く"""
        me = s.ob[kind].data; me.clear_geometry()
        if not D or not sum(len(x[0]) for x in D): return
        p, r, a, w = [np.concatenate(x) for x in zip(*D)]; M = np.array(cam.matrix_world)[:3, :3]; C = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float); V = (p[:, None] + r[:, None, None] * (C[None, :, :1] * M[:, 0] + C[None, :, 1:] * M[:, 1])).reshape(-1, 3)
        me.from_pydata(V.tolist(), [], [tuple(range(i * 4, i * 4 + 4)) for i in range(len(p))]); me.uv_layers.new(name="uv").data.foreach_set("uv", np.tile(C, (len(p), 1)).ravel())
        for n, x in (("val", a), ("off", w)): me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.repeat(x, 4).astype("f"))
        me.update()

    def lights(s, *L):
        """(位置, W[, 半径])。余った灯りは消す"""
        assert len(L) <= len(s.L), "灯りが足りない"
        for i, o in enumerate(s.L):
            on = i < len(L) and L[i][1] > 0; o.hide_render = not on
            if on: o.location = L[i][0]; o.data.energy = L[i][1]; o.data.color = (.42, .64, 1); o.data.shadow_soft_size = L[i][2] if len(L[i]) > 2 else .03


def bloom(x, amount=.5):
    """明るい所のにじみ。線形のRGB[H,W,3]を受けて線形で返す"""
    h, w = x.shape[:2]; m = w // 6; H, W = h + m, w + m; f = np.fft.rfft2(np.pad(np.clip(x - 1, 0, 12), ((0, m), (0, m), (0, 0))), axes=(0, 1)); Y, X = np.ogrid[:H, :W]; d2 = np.minimum(Y, H - Y) ** 2 + np.minimum(X, W - X) ** 2; o = 0
    for s, a in ((w / 320, .55), (w / 90, .3), (w / 25, .15)): k = np.exp(-d2 / (2 * s * s)); o = o + a * np.fft.irfft2(f * np.fft.rfft2(k / k.sum())[..., None], s=(H, W), axes=(0, 1))
    return x + amount * np.maximum(o[:h, :w], 0)


def tone(x): x = np.maximum(x, 0); return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1) ** (1 / 2.2)


if __name__ == "__main__":      # 自己検査: 同じ時刻なら同じ形、数値が壊れない、床を抜けない、影は光より遅れる
    f = lambda t: float(.2 < t < .9); P = rnd(1).normal(size=(500, 3)); Nn = unit(P)
    mk = [lambda t: bolt((0, 0, 1), (4, 0, 1), t, 3), lambda t: streaks((0, 0, 0), t, 4)[0], lambda t: aura(P, Nn, t, 5), lambda t: arm((0, 0, 0), (0, 0, 2), (2, 0, 1), (0, 0, -1), .5, lag(f, t), 6), lambda t: wall((0, 0, 0), (0, 1, 0), 3, 2, lag(f, t), 7), lambda t: grab((0, 0, .1), lag(f, t), 8), lambda t: sparks((0, 0, 1), (1, 0, 1), t, 9), lambda t: rocks((0, 0, .1), (0, 0, 1), t, 10), lambda t: giant((0, 0, 0), 22, lag(f, t), .8, t)]
    for i, h in enumerate(mk):
        for t in (0, .1, .3, .5, 1., 3.):
            a, b = h(t), h(t); assert np.array_equal(a[0], b[0]) and np.isfinite(a[0]).all(), (i, t); assert not a[1] or max(map(max, a[1])) < len(a[0]), (i, t)
    assert mk[7](3.)[0][:, 2].min() >= -1e-6 and np.allclose(mk[7](6.)[0], mk[7](8.)[0]); assert lag(f, .25) < .3 < lag(f, .5) and lag(f, 1.5) == 0 and lag(f, .95) > 0; assert lining(0)[1] == 0 < lining(.5)[1] < lining(1)[1]
    D = lambda d: dust((0, 0, 0), d, .6, 11, n=200, spread=.01, speed=(4, 4)); a, b, c = D((0, 0, 1)), D((0, 0, 1)), D((1, 0, 0)); assert all(map(np.array_equal, a, b)) and a[2].mean() < .8 * c[2].mean() and not len(dust((0, 0, 0), (0, 0, 1), 0, 11)[0])      # 上へ飛んだ粉じんほど薄い
    hill = lambda x, y: max(.02, 2.5 - .8 * abs(abs(y) - 10)); K = lambda t, **k: settled(hill, (8, -4, 3), t, 12, **k); a, b, c = K(200.), K(200.), K(200.02); A0 = (-6, 0, 1.2); w = K(200., avoid=[A0])
    for (p, r, al, _), (p2, _, a2, _), (_, _, a3, _) in zip(a, b, w): assert np.array_equal(p, p2) and np.array_equal(al, a2) and (a3 <= al).all() and al.min() >= 0 and max(z - hill(x, y) for x, y, z in p) < 2.5      # 低い所だけ、人の前は薄くなるだけ
    assert max(np.abs(u[2] - v[2]).max() for u, v in zip(a, c)) < .05 and all(x[2].max() < .02 for x in settled(hill, (-9, -2, -30), 200., 12))      # 時間で飛ばない、見上げる位置には出ない
    print("ok", [len(h(.5)[0]) for h in mk])
