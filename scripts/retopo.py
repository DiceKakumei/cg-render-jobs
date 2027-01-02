"""表情用の張り板。四角形だけ、左右対称、A・B共通の番号。目と口は同心の輪。髪の無い頭のメッシュ(形の元)へ目印で合わせて吸い付ける。
流れ: cage()の粗い四角 → 3回分割 → 目印の曲線を固定してなめらかに → 元の面へ吸い付け。 表情は目印の移動量をなめらかに広げて作る。"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.spatial import cKDTree
import head as M

# 粗い点(右半分 x>=0)。目印が無い点は、ここの位置を目印の間で寄せて使う
C0 = dict(
    # 目の縁 e0=目頭 e4=目尻 (上回り)、目の外の輪 o
    e0=(.0175, -.099, 1.6785), e1=(.0225, -.104, 1.6835), e2=(.0300, -.106, 1.6862), e3=(.0380, -.103, 1.6850), e4=(.0445, -.096, 1.6800), e5=(.0375, -.101, 1.6770), e6=(.0300, -.104, 1.6755), e7=(.0230, -.103, 1.6760),
    o0=(.0125, -.1055, 1.6800), o1=(.0165, -.1120, 1.6980), o2=(.0300, -.1110, 1.7020), o3=(.0430, -.1030, 1.6995), o4=(.0520, -.0880, 1.6820), o5=(.0450, -.0960, 1.6660), o6=(.0320, -.1010, 1.6610), o7=(.0185, -.1060, 1.6650),
    # 鼻 n=真ん中 a=鼻筋の脇 b=小鼻の脇
    n0=(0, -.1120, 1.6385), n1=(0, -.1310, 1.6475), n2=(0, -.1260, 1.6610), n3=(0, -.1170, 1.6800), n4=(0, -.1190, 1.6980),
    a0=(.0065, -.1130, 1.6390), a1=(.0100, -.1230, 1.6450), a2=(.0070, -.1210, 1.6620), a3=(.0060, -.1140, 1.6800), a4=(.0080, -.1180, 1.6980), b0=(.0165, -.1080, 1.6395), b1=(.0200, -.1060, 1.6500),
    # 口 m=口の線(m0上の真ん中 m3口角 m6下の真ん中) l=唇の外 c=ほうれい線の輪 p=ほお・あごの輪
    m0=(0, -.1150, 1.6105), m1=(.0090, -.1135, 1.6105), m2=(.0175, -.1095, 1.6105), m3=(.0240, -.1030, 1.6100), m4=(.0175, -.1090, 1.6100), m5=(.0090, -.1130, 1.6100), m6=(0, -.1145, 1.6100),
    l0=(0, -.1155, 1.6170), l1=(.0065, -.1150, 1.6180), l2=(.0170, -.1100, 1.6145), l3=(.0265, -.1020, 1.6100), l4=(.0180, -.1070, 1.6045), l5=(.0090, -.1110, 1.6015), l6=(0, -.1120, 1.6010),
    c3=(.0360, -.0980, 1.6130), c4=(.0290, -.1000, 1.5930), c5=(.0150, -.1070, 1.5870), c6=(0, -.1090, 1.5870),
    p3=(.0480, -.0820, 1.6130), p4=(.0390, -.0850, 1.5850), p5=(.0190, -.1020, 1.5730), p6=(0, -.1080, 1.5710), k5=(.0500, -.0850, 1.6450), k6=(.0320, -.1000, 1.6480),
    # 顔のふち w(あごの下→えら→こめかみ→額)
    w0=(0, -.0880, 1.5720), w1=(.0200, -.0800, 1.5760), w2=(.0430, -.0570, 1.5840), w3=(.0560, -.0270, 1.5960), w4=(.0640, -.0220, 1.6300), w5=(.0660, -.0350, 1.6620), w6=(.0640, -.0450, 1.6900), w7=(.0620, -.0530, 1.7150), w8=(.0440, -.0880, 1.7300), w9=(.0260, -.1050, 1.7330), w10=(.0110, -.1110, 1.7340), w11=(0, -.1120, 1.7340),
    # 頭の後ろ g下から_前から
    g1_1=(.0630, .0020, 1.6120), g1_2=(.0660, .0300, 1.6280), g1_3=(.0550, .0580, 1.6400), g1_4=(.0320, .0780, 1.6460), g1_5=(0, .0830, 1.6480), g2_1=(.0710, .0150, 1.6720), g2_2=(.0750, .0420, 1.7050), g2_3=(.0580, .0750, 1.7250), g2_4=(.0320, .0880, 1.7380), g2_5=(0, .0940, 1.7420),
    g3_1=(.0710, -.0150, 1.7160), g3_2=(.0660, -.0100, 1.7570), g3_3=(.0480, -.0040, 1.7830), g3_4=(.0250, .0020, 1.7970), g3_5=(0, .0050, 1.8010))
R_ = lambda a, n0, n1: [f"{a}{i}" for i in range(n0, n1 + 1)]


def cage():
    """粗い四角の一覧(名前)。頭の後ろは 4x5 の格子 g[i][j](i=えらから上/前から後ろ)、首の輪 r0..r8"""
    Q = [(f"e{i}", f"e{(i + 1) % 8}", f"o{(i + 1) % 8}", f"o{i}") for i in range(8)]
    b = ["b0", "b1", "o7", "o0", "o1"]; Q += [(f"n{i}", f"a{i}", f"a{i + 1}", f"n{i + 1}") for i in range(4)] + [(f"a{i}", b[i], b[i + 1], f"a{i + 1}") for i in range(4)]
    N = ["n0", "a0", "b0", "c3", "c4", "c5", "c6"]; Q += [(f"m{i}", f"m{i + 1}", f"l{i + 1}", f"l{i}") for i in range(6)] + [(f"l{i}", f"l{i + 1}", N[i + 1], N[i]) for i in range(6)]
    Q += [("b0", "c3", "p3", "b1")] + [(f"c{i}", f"c{i + 1}", f"p{i + 1}", f"p{i}") for i in (3, 4, 5)] + [("b1", "k6", "o6", "o7"), ("k6", "k5", "o5", "o6"), ("b1", "p3", "k5", "k6")]
    I = ["p6", "p5", "p4", "p3", "k5", "o5", "o4", "o3", "o2", "o1", "a4", "n4"]; Q += [(I[i], I[i + 1], f"w{i + 1}", f"w{i}") for i in range(11)]
    Q += [(f"w{i}", f"w{i + 1}", f"r{i + 1}", f"r{i}") for i in range(3)]
    g = [[f"g{i}_{j}" for j in range(6)] for i in range(5)]; g[0] = R_("r", 3, 8); g[4] = R_("w", 6, 11)   # 下=首の輪、上=額
    for i in range(1, 4): g[i][0] = f"w{i + 2}"                 # 前の縁 = えらからこめかみ
    Q += [(g[i][j], g[i][j + 1], g[i + 1][j + 1], g[i + 1][j]) for i in range(4) for j in range(5)]
    done, rest = [Q[0]], Q[1:]                                  # 面の表裏をそろえる
    while rest:
        D = {(q[i], q[(i + 1) % 4]) for q in done for i in range(4)}; q = next(q for q in rest if any((q[i], q[(i + 1) % 4]) in D or (q[(i + 1) % 4], q[i]) in D for i in range(4))); rest.remove(q); done.append(q[::-1] if any((q[i], q[(i + 1) % 4]) in D for i in range(4)) else q)
    Q = done
    return Q, g, set(R_("n", 0, 4) + ["m0", "m6", "l0", "l6", "c6", "p6", "w0", "w11", "r0"] + [g[i][5] for i in range(5)])


def split(Q, edge, n):
    """1回分割。edge[(a,b)]=真ん中の点"""
    out = []
    for q in Q:
        e = []
        for i in range(4):
            k = tuple(sorted((q[i], q[(i + 1) % 4])))
            if k not in edge: edge[k] = n; n += 1
            e.append(edge[k])
        out += [(q[i], e[i], n, e[i - 1]) for i in range(4)]; n += 1
    return out, n


class Board:
    """張り板のつながり。A・B共通。half=右半分、all=両側"""
    def __init__(s, lv=3):
        Q, s.g, mid = cage(); names = sorted({a for q in Q for a in q}); s.name = {a: i for i, a in enumerate(names)}; F = [tuple(s.name[a] for a in q) for q in Q]; n = len(names); s.lv = lv; s.seg = {}; par = [{} for _ in range(lv)]
        for l in range(lv): F, n = split(F, par[l], n)
        s.n, s.F = n, F; u = np.tile(np.array(((0, 0), (1, 0), (1, 1), (0, 1)), float), (len(Q), 1, 1))   # 粗い四角ごとの貼り付け座標
        for l in range(lv): m_ = u.mean(1); u = np.stack([np.stack([u[:, i], (u[:, i] + u[:, (i + 1) % 4]) / 2, m_, (u[:, i - 1] + u[:, i]) / 2], 1) for i in range(4)], 1).reshape(-1, 4, 2)
        s.U = np.concatenate([u, u[:, ::-1]]); s.nq = 2 * len(Q); s.tile = np.repeat(np.arange(s.nq), 4 ** lv)
        def chain(a, b):                                       # 粗い辺の上に並ぶ点
            c = [s.name[a], s.name[b]]
            for p in par: c = [x for i in range(len(c) - 1) for x in (c[i], p[tuple(sorted(c[i:i + 2]))])] + [c[-1]]
            return c
        s.chain = lambda *ns: sum([chain(a, b)[:-1] for a, b in zip(ns, ns[1:])], []) + [s.name[ns[-1]]]
        s.eye = s.chain(*R_("e", 0, 7), "e0")[:-1]; s.mouth = s.chain(*R_("m", 0, 6)); s.lip = s.chain(*R_("l", 0, 6)); s.neck = s.chain(*R_("r", 0, 8))
        s.mid = sorted(set(s.chain("n0", "n1", "n2", "n3", "n4", "w11", *[s.g[i][5] for i in range(3, -1, -1)]) + s.chain("n0", "l0", "m0") + s.chain("m6", "l6", "c6", "p6", "w0", "r0")))
        # 目の縁から外の輪までの点
        near = set(s.eye); wall = set(s.chain(*R_("o", 0, 7), "o0"))
        while True:
            add = {i for f in F if any(j in near and j not in wall for j in f) for i in f} - near
            if not add: break
            near |= add
        s.patch_eye = np.array(sorted(near))
        # 隣どうし
        E = np.array(sorted({tuple(sorted((f[i], f[(i + 1) % 4]))) for f in F for i in range(4)})); s.E = E
        # 両側: 右の番号 i → 左の番号
        side = np.ones(n, bool); side[s.mid] = False; s.left = np.arange(n); s.left[side] = n + np.arange(side.sum()); s.side = np.nonzero(side)[0]; s.N = n + side.sum(); s.side_left = s.left[s.side]; s.FA = F + [tuple(int(s.left[i]) for i in reversed(f)) for f in F]
        EA = np.concatenate([E, s.left[E]]); EA = np.unique(np.sort(EA, 1), axis=0); w = np.ones(len(EA)); A = sp.coo_matrix((np.r_[w, w], (np.r_[EA[:, 0], EA[:, 1]], np.r_[EA[:, 1], EA[:, 0]])), (s.N, s.N)).tocsr(); s.Lap = sp.eye(s.N) - sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; s.EA = EA

    def both(s, V): return np.concatenate([V[:s.n], V[s.side] * (-1, 1, 1)])

    def fill(s, idx, val, soft=None):
        """idx の点を val に置き、残りをなめらかに補う(両側の番号)。soft=[(idx,val,重み)]"""
        K = s.Lap.T @ s.Lap + 1e-9 * sp.eye(s.N); B = np.zeros((s.N, val.shape[1])); d = np.zeros(s.N)
        for i, v, w in ([(idx, val, 1e4)] + (soft or [])): np.add.at(d, i, w); np.add.at(B, i, np.asarray(v) * np.reshape(w, (-1, 1)))
        return np.reshape(sl.spsolve((K + sp.diags(d)).tocsc(), B), B.shape)


def curve(P, n, closed=False):
    """点の間を弧の長さで n 等分でなく、点ごとに n 分割するなめらかな線"""
    P = np.asarray(P, float); m = len(P); k = 3
    if closed: q = np.concatenate([P[-k:], P, P[:k + 1]]); return M.spline(np.arange(-k, m + k + 1), q, np.arange(m * n) / n)
    q = np.concatenate([P[1:k][::-1] * (-1, 1, 1), P, P[-k:-1][::-1] * (-1, 1, 1)]) if abs(P[0, 0]) + abs(P[-1, 0]) < 1e-6 else P; o = k - 1 if len(q) > m else 0; return M.spline(np.arange(-o, len(q) - o), q, np.arange((m - 1) * n + 1) / n)


class Surf:
    """形の元。near(点, 向き) → いちばん近い面の上の点と向き"""
    def __init__(s, V, F, n=900000, seed=0):
        T = np.array([t for f in F for t in ((f[0], f[1], f[2]),) + (((f[0], f[2], f[3]),) if len(f) == 4 else ())]); a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1); ok = A > 1e-14; T, N, A = T[ok], N[ok], A[ok]
        vn = np.zeros_like(V); [np.add.at(vn, T[:, i], N) for i in range(3)]; vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-15
        g = np.random.default_rng(seed); t = T[g.choice(len(T), n, p=A / A.sum())]; r = np.sqrt(g.random(n)); q = g.random(n); w = np.stack([1 - r, r * (1 - q), r * q], 1); s.P = np.einsum("ij,ijk->ik", w, V[t]); s.N = np.einsum("ij,ijk->ik", w, vn[t]); s.N /= np.linalg.norm(s.N, axis=1)[:, None] + 1e-15; s.T = cKDTree(s.P)

    @classmethod
    def points(c, P, N): s = c.__new__(c); s.P, s.N, s.T = P, N, cKDTree(P); return s

    def near(s, X, N, k=24):
        """いちばん近い点。向きが逆の面(口の中や裏)は避ける"""
        d, i = s.T.query(X, k, workers=1); dot = np.einsum("ijk,ik->ij", s.N[i], N); c = d + .02 * np.clip(.5 - dot, 0, None); j = c.argmin(1); r = np.arange(len(X)); i = i[r, j]; return s.P[i], s.N[i], dot[r, j]


def finer(V, F, U=None):
    """Catmull-Clark 1回(開いた縁も)。U=(面,4,2)の貼り付け座標も同じ順で細かくする。子の順は split() と同じ"""
    F = np.asarray(F); n, m = len(V), len(F); E = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1); E, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(m, 4); fc = V[F].mean(1); mid = V[E].mean(1); s = np.zeros_like(mid); np.add.at(s, inv.ravel(), np.repeat(fc, 4, 0)); b = cnt == 1
    ep = np.where(b[:, None], mid, (mid * 2 + s) / 4); k = np.bincount(F.ravel(), minlength=n).astype(float); Q = np.zeros_like(V); np.add.at(Q, F.ravel(), np.repeat(fc, 4, 0)); R = np.zeros_like(V); ke = np.zeros(n); [(np.add.at(R, E[:, i], mid), np.add.at(ke, E[:, i], 1)) for i in (0, 1)]
    k, ke = np.maximum(k, 1)[:, None], np.maximum(ke, 1)[:, None]; nv = (Q / k + 2 * R / ke + (k - 3) * V) / k; eb = E[b]; B = np.zeros_like(V); [np.add.at(B, eb[:, i], mid[b]) for i in (0, 1)]; ib = np.unique(eb); nv[ib] = (B[ib] / 2 + V[ib]) / 2
    c = n + len(E) + np.arange(m); e = n + inv; F2 = np.stack([np.stack([F[:, i], e[:, i], c, e[:, i - 1]], 1) for i in range(4)], 1).reshape(-1, 4)
    if U is not None: um = U.mean(1); U = np.stack([np.stack([U[:, i], (U[:, i] + U[:, (i + 1) % 4]) / 2, um, (U[:, i - 1] + U[:, i]) / 2], 1) for i in range(4)], 1).reshape(-1, 4, 2)
    return np.concatenate([nv, ep, fc]), F2, U


def normals(V, F):
    F = np.array(F); n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); N = np.zeros_like(V); [np.add.at(N, F[:, i], n) for i in range(4)]; return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-15)


def neck(girth=1.):
    """体の首の上2段(z>1.54)は頭の側で受け持つ。体に残る縁(16点)につなぐ"""
    b = M.body.build(girth); z = b["V"][:, 2]; return M.neck_ring(dict(b, F=[f for f in b["F"] if z[list(f)].max() < 1.5405]))


def fit(B, surf, lm, ring, ear=None, steps=14):
    """lm: 名前→位置(元の面の上の目印、右半分)。ear=(中心, 半径): 耳の所は吸い付けず、なめらかに渡す"""
    n = 2 ** B.lv; t = np.linspace(0, 96, 8 * n + 1); nk = np.stack([np.interp(t, np.arange(97), ring[:, k]) for k in range(3)], 1)
    k0 = [a for a in C0 if a in lm]; S, D = np.array([C0[a] for a in k0]), np.array([np.subtract(lm[a], C0[a]) for a in k0]); mz = [0 if S[i, 0] < 1e-9 else 1 for i in range(len(S))]
    f = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2); SS = np.concatenate([S, S[np.array(mz) > 0] * (-1, 1, 1)]); DD = np.concatenate([D, D[np.array(mz) > 0] * (-1, 1, 1)]); W = np.linalg.solve(f(SS, SS) + 1e-6 * np.eye(len(SS)), DD)   # 標準の位置を目印へ寄せる
    P = {a: (np.array(lm[a]) if a in lm else np.array(p) + (f(np.array([p]), SS) @ W)[0]) for a, p in C0.items()}
    for i in range(9): P[f"r{i}"] = nk[i * n]
    for a in P:
        if B.name[a] in set(B.mid): P[a] = P[a] * (0, 1, 1)
    # 固定する線: 目の縁・唇の外・口の線・首の輪
    fx = {}; put = lambda ids, c: fx.update(zip(ids, c)); up = curve([P[f"m{i}"] for i in range(4)], n); put(B.neck, nk); put(B.eye, curve([P[f"e{i}"] for i in range(8)], n, True)); put(B.lip, surf.P[surf.T.query(curve([P[f"l{i}"] for i in range(7)], n), 12)[1]].mean(1) if hasattr(surf, "P") else curve([P[f"l{i}"] for i in range(7)], n)); put(B.mouth, curve([P[f"m{i}"] for i in range(7)], n))
    [fx.__setitem__(i, fx[i] * (0, 1, 1)) for i in np.intersect1d(B.mid, list(fx))]; i = np.array(list(fx)); v = np.array(list(fx.values())); hard = np.r_[i, B.left[i]]; hv = np.concatenate([v, v * (-1, 1, 1)]); nm = [a for a in P if B.name[a] not in fx]; j = np.array([B.name[a] for a in nm]); jv = np.array([P[a] for a in nm]); J, JV = np.r_[j, B.left[j]], np.concatenate([jv, jv * (-1, 1, 1)]); jw = np.array([5. if a in lm else .5 for a in nm] * 2)
    V = B.fill(hard, hv, [(J, JV, jw)]); F = B.FA; lidw = np.ones(B.N); near = np.array(B.eye)   # まつ毛のある縁の近くは弱く吸い付ける
    de = cKDTree(V[near]).query(V[:B.n])[0]; lidw[:B.n] = .02 + .98 * M.ss((de - .0011) / .0016); lidw[B.left[:B.n]] = lidw[:B.n]
    for s in range(steps):                                     # 吸い付け ⇄ なめらか
        N = normals(V, F); q, qn, dot = surf.near(V, N); w = np.where(dot > .2, 1., .02) * np.exp(-np.linalg.norm(q - V, axis=1) / (.030 if s < 4 else .012))
        w *= lidw
        if ear is not None: d = np.linalg.norm((np.abs(V[:, :1]) * (1, 0, 0) + V * (0, 1, 1) - ear[0]) / ear[1], axis=1); w *= M.ss((d - .8) / .4) + .0005
        V = B.fill(hard, hv, [(np.arange(B.N), q, w * (.15 if s < 5 else .6 if s < 10 else 3.)), (J, JV, jw * (0 if s > 7 else .3) + 1e-9)]); V[B.mid, 0] = 0; V = B.both((V[:B.n] + np.where(B.left[:, None] >= B.n, V[B.left] * (-1, 1, 1), V[:B.n])) / 2)
    return V


def inner(B, V):
    """まぶたの厚みと裏、口の中の袋を足す。足した点は、元になる点(src)と一緒に動かす"""
    Vl, F, src, k0 = [V], list(B.FA), [np.arange(B.N)], B.N
    def add(p, s_): nonlocal k0; i = np.arange(k0, k0 + len(p)); Vl.append(p); src.append(np.asarray(s_)); k0 += len(p); return i
    for L in (False, True):
        ring = B.left[B.eye] if L else np.array(B.eye); c = V[ring].mean(0); prev = ring; m = len(ring)
        for back, gr in ((.0008, 0), (.0020, .05), (.0060, .22), (.0110, .38)):
            p = V[ring] + (V[ring] - c) * (1, 0, 1) * gr; p[:, 1] += back; cur = add(p, ring); q = [(prev[i], cur[i], cur[(i + 1) % m], prev[(i + 1) % m]) for i in range(m)]; F += [f[::-1] for f in q] if L else q; prev = cur
    r = np.array(B.mouth); ring = np.r_[r, B.left[r[1:-1]][::-1]]; m = len(ring); prev = ring; up = V[ring, 2] * 0; h = len(r) - 1; a = np.arange(m); ang = np.where(a <= h, a, m - a) / h; sg = np.cos(np.pi * ang)
    for back, g_, sx in ((.0016, 0, 1.), (.0040, .0012, 1.01), (.0075, .0060, 1.08), (.016, .0150, 1.26), (.030, .0200, 1.34), (.044, .0160, 1.0)):
        p = V[ring] * (sx, 1, 1); p[:, 1] += back; p[:, 2] += g_ * sg; cur = add(p, ring); F += [(prev[i], prev[(i + 1) % m], cur[(i + 1) % m], cur[i])[::-1] for i in range(m)]; prev = cur
    F += [tuple(prev[j] for j in (i, i + 1, m - 1 - i, (m - i) % m))[::-1] for i in range(1, h - 1)]   # 奥のふた
    F += [(prev[0], prev[1], prev[m - 1])[::-1], (prev[h - 1], prev[h], prev[h + 1])[::-1]]
    return np.concatenate(Vl), F, np.concatenate(src)


# 表情。移動量は mm、右半分。E=目の縁8点 m=口の線7点 l=唇の外7点(曲線でつなぐ) ほか=粗い点の名前。jaw=あごの角度(度) blink=閉じる割合(右, 左)
Z = (0, 0, 0)
def _m(mid, q, cor, q2=None, mid2=None): q2, mid2 = q2 or q, mid2 or mid; h = lambda a, b, t: tuple(x * (1 - t) + y * t for x, y in zip(a, b)); return [mid, h(mid, q, .8), q, cor, q2, h(mid2, q2, .8), mid2]
SQ = [Z, Z, Z, Z, Z, (0, 0, 1.5), (0, 0, 1.8), (0, 0, .9)]   # ほおが上がって下まぶたが押される
POSE = dict(
    blink_R=dict(blink=(1, 0)), blink_L=dict(blink=(0, 1)),
    smile=dict(m=_m((0, .8, -.4), (2.0, 1.2, .9), (4.6, 2.8, 5.0)), l=_m((0, .8, -.1), (1.9, 1.1, 1.2), (4.6, 2.7, 5.0), (1.9, 1.2, .8), (0, .7, -.3)), E=SQ, c3=(3.6, -.8, 4.4), k6=(1.0, -3.2, 3.6), k5=(1.0, -1.4, 2.6), c6=Z),
    laugh=dict(m=_m((0, 1.6, 3.4), (2.8, 2.2, 4.0), (6.0, 4.6, 6.2), (2.6, 2.4, -.6), (0, 1.6, -2.2)), l=_m((0, 1.2, 3.2), (2.8, 2.0, 4.2), (6.0, 4.4, 6.2), (2.6, 2.2, .6), (0, 1.3, -1.0)), E=[Z, Z, (0, 0, -1.0), (0, 0, -.4), Z, (0, 0, 2.8), (0, 0, 3.4), (0, 0, 1.7)], c3=(4.8, -.6, 6.0), k6=(1.2, -4.2, 5.0), k5=(1.6, -2.2, 4.2), b0=(1.2, .4, .8), c6=Z, jaw=5.),
    clench=dict(m=_m((0, .8, 3.6), (2.2, 1.0, 3.2), (4.4, 2.6, .2), (2.2, 1.4, -3.4), (0, .8, -4.0)), l=_m((0, .5, 3.0), (2.0, .7, 2.8), (4.4, 2.4, .2), (2.0, 1.0, -2.6), (0, .5, -3.0)), E=[Z, (0, 0, -.8), (0, 0, -1.4), (0, 0, -1.0), Z, (0, 0, 1.2), (0, 0, 1.4), (0, 0, .8)], c3=(3.2, 1.0, 1.0), k6=(.4, -1.6, 1.8), b0=(1.0, 0, 1.4), b1=(.8, 0, 1.6), o1=(-2.2, -.8, -3.6), a4=(-1.4, -1.0, -3.0), n4=(0, -.6, -2.2), o2=(-.8, 0, -2.0), o3=(0, 0, .6), c6=(0, 0, .5)),
    shout=dict(m=_m((0, 1.0, 3.0), (1.0, 1.4, 2.6), (1.0, 2.4, 1.0), (1.2, 1.2, -1.2), (0, .8, -1.6)), l=_m((0, .6, 2.6), (1.0, 1.0, 2.4), (1.2, 2.2, 1.0), (1.2, 1.0, -.6), (0, .5, -.8)), E=[Z, (0, 0, -.6), (0, 0, -.9), (0, 0, -.6), Z, (0, 0, 1.0), (0, 0, 1.2), (0, 0, .6)], k6=(.3, -1.0, 1.4), b0=(.8, 0, 1.0), b1=(.6, 0, 1.0), o1=(-2.2, -.8, -3.4), a4=(-1.4, -1.0, -2.8), n4=(0, -.6, -2.0), o2=(-.6, 0, -1.4), o3=(0, 0, 1.2), cheek=(1.3, 1.1), jaw=24.),
    surprise=dict(m=_m((0, 0, .6), (-.8, 0, .5), (-1.6, -.6, 0)), E=[Z, (0, 0, 1.4), (0, .2, 2.2), (0, 0, 1.6), Z, (0, 0, -.5), (0, 0, -.7), (0, 0, -.4)], o1=(0, .3, 5.0), a4=(0, .2, 4.2), n4=(0, .2, 3.6), o2=(0, .4, 6.0), o3=(0, .4, 5.0), cheek=(.7, .7), jaw=12.),
    brow_up=dict(o1=(0, .3, 4.4), a4=(0, .2, 3.6), n4=(0, .2, 3.0), o2=(0, .4, 5.4), o3=(0, .4, 4.6)),
    brow_down=dict(o1=(-2.4, -.9, -3.8), a4=(-1.6, -1.1, -3.2), n4=(0, -.7, -2.4), o2=(-1.0, 0, -2.6), o3=(0, 0, -.6)),
    jaw_open=dict(cheek=(1.6, 1.6), jaw=20.))
ZERO = R_("n", 1, 3) + R_("w", 3, 11) + ["o0", "o4"] + [f"g{i}_{j}" for i in (1, 2, 3) for j in range(1, 6)]
JAW = {**dict.fromkeys(["m4", "m5", "m6", "l4", "l5", "l6", "c4", "c5", "c6", "p4", "p5", "p6"], 1.), **dict.fromkeys(["m0", "m1", "m2", "l0", "l1", "l2", "n0", "a0", "b0", "b1", "k5", "k6", "w4", "w5"] + ZERO, 0.), "m3": .48, "l3": .48, "c3": .42, "p3": .40, "w0": .65, "w1": .60, "w2": .45, "w3": .15}


def eye_center(B, V):
    """まぶたの縁が眼球の表面の少し外に乗る位置"""
    p = V[B.eye]; x, z = (p[0, 0] + p[32, 0]) / 2, (p[16, 2] + p[48, 2]) / 2; return np.array((x, np.median(p[:, 1] + np.sqrt(np.clip((M.ER + .0007) ** 2 - (p[:, 0] - x) ** 2 - (p[:, 2] - z) ** 2, 1e-8, None))), z))


def clear(B, X, c, gap=.0009):
    """まぶたが眼球にめり込んだ点を、表面の少し外まで押し出す"""
    X = X.copy()
    for s in (1, -1): d = X[:B.N] - np.asarray(c) * (s, 1, 1); q = np.linalg.norm(d, axis=1); m = (q < M.ER + gap) & (d[:, 1] < .002); X[:B.N][m] += (d / q[:, None] * (M.ER + gap - q)[:, None])[m]
    return X


def cheek(V, fold, hollow):
    """口を大きく開けたとき: 鼻の横から口角の外へのしわ(fold)と、ほおのへこみ(hollow)。素の顔の位置で決める"""
    x, y, z = np.abs(V[:, 0]) * 1e3, V[:, 1] * 1e3, (V[:, 2] - 1.6) * 1e3; L = np.array([(44, 15.5), (40, 19.5), (31, 25.), (20, 29.5), (9, 31.5), (2, 31.)])[::-1]; d = x - np.interp(z, L[:, 0], L[:, 1]); d = d * .88
    w = M.ss((z - 2) / 10) * M.ss((43 - z) / 7) * M.ss((-y - 80) / 10); a = fold * w * (-1.5 * np.exp(-(d / 2.6) ** 2) + 1.1 * np.exp(-((d - 6.5) / 4.) ** 2))   # 正=外へmm
    b = hollow * -3.2 * np.exp(-((x - 46) / 11) ** 2 - ((z - 20) / 15) ** 2) * M.ss((-y - 35) / 25); s = np.sign(V[:, 0]); return np.stack([s * (.40 * a + .75 * b), -.90 * a - .62 * b, 0 * a], 1) * 1e-3


def pose(B, V, name, k=1., hinge=M.HINGE, c=None):
    """表情の移動量(全点)。V=素の顔"""
    p = POSE[name]; n = 2 ** B.lv; D = np.zeros_like(V); nm = lambda d: [B.name[a] for a in d]; neck = np.r_[B.neck, B.left[B.neck]]; two = lambda i, v: (np.r_[i, B.left[i]], np.concatenate([v, v * (-1, 1, 1)]))
    def solve(hd): i = np.array(list(hd)); v = np.array(list(hd.values()), float); i, v = two(i, v); i, u = np.unique(i, return_index=True); return B.fill(i, v[u])
    if set(p) - {"jaw", "blink"}:
        h = {B.name[a]: Z for a in ZERO if a not in p}; h.update({i: Z for i in B.neck}); h.update({B.name[a]: np.array(v) * 1e-3 for a, v in p.items() if a in B.name})
        h.update(zip(B.eye, curve(np.array(p.get("E", [Z] * 8)) * 1e-3, n, True)))
        for key, ids in (("m", B.mouth), ("l", B.lip)):
            if key in p: h.update(zip(ids, M.spline(np.arange(7), np.array(p[key]) * 1e-3, np.arange(6 * n + 1) / n)))
        D = solve(h)
    if "cheek" in p: D = D + cheek(V, *p["cheek"])
    if "jaw" in p:
        i, v = np.array(nm(JAW)), np.array(list(JAW.values()))[:, None]; h = dict(zip(i, v)); h.update({i: (0.,) for i in B.neck}); mo = np.array(B.mouth); w_ = np.r_[np.zeros(3 * n), .48, np.ones(3 * n)]; t = np.abs(np.arange(6 * n + 1) - 3 * n) / (3 * n); w_ = np.where(np.arange(6 * n + 1) < 3 * n, .48 * (1 - t) ** 2, 1 - .52 * (1 - t) ** 2); h.update(zip(mo, w_[:, None]))
        i = np.array(list(h)); v = np.array([float(np.ravel(a)[0]) for a in h.values()])[:, None]; w = np.clip(B.fill(np.r_[i, B.left[i]], np.r_[v, v])[:, 0], 0, 1.02); X = V + D; a = np.radians(p["jaw"]) * w; y, z = X[:, 1] - hinge[1], X[:, 2] - hinge[2]
        D = np.stack([X[:, 0], y * np.cos(a) - z * np.sin(a) + hinge[1], y * np.sin(a) + z * np.cos(a) + hinge[2]], 1) - V
    for s, amt in enumerate(p.get("blink", ())):
        if not amt: continue
        e = np.array(B.eye); o = np.array(B.chain(*R_("o", 0, 7), "o0")); m = len(e); up, lo = e[1:m // 2], e[:m // 2:-1]; c = eye_center(B, V) if c is None else c; d = {i: Z for i in np.r_[o, e[0], e[m // 2]]}; meet = V[lo] + (V[up] - V[lo]) * .14
        d.update(zip(up, meet + (0, 0, .00004) - V[up])); d.update(zip(lo, meet - (0, 0, .00004) - V[lo])); others = np.setdiff1d(np.arange(B.n), B.patch_eye); d.update({i: Z for i in others}); i = np.array(list(d)); v = np.array(list(d.values()), float); G = B.fill(np.r_[i, B.side_left], np.concatenate([v, np.zeros((len(B.side_left), 3))]))[:B.n]
        q = B.patch_eye; X = V[q] + G[q] * amt - c; r0 = np.linalg.norm(V[q] - c, axis=1); r1 = np.linalg.norm(X, axis=1); rr = np.maximum(r1, np.minimum(r0, M.ER + .0009)); G[q] = X / r1[:, None] * rr[:, None] + c - V[q]; t = B.left[:B.n] if s else np.arange(B.n); ok = (t != np.arange(B.n)) if s else np.ones(B.n, bool); D[t[ok]] += G[ok] * ((-1, 1, 1) if s else (1, 1, 1))
    D = D * k; return clear(B, V + D, eye_center(B, V) if c is None else c) - V
