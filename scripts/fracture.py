"""凸な立体と面を、ボロノイの区画で割る(numpyだけ。Blenderなしで動く)。python fracture.py で自己検査。
立体=[(点(K,5)=x,y,z,u,v の多角形, 材質名)...]、面=同じ多角形が1枚。切り口には材質 cut を張る。"""
import math
import numpy as np


def clip(P, n, d, hit=None):
    """多角形 P を n・x<=d の側だけ残す。切った点は hit にためる"""
    s = P[:, :3] @ n - d
    if (s <= 1e-7).all(): return P
    if (s >= -1e-7).all(): return None
    out = []
    for i in range(len(P)):
        a, b, sa, sb = P[i - 1], P[i], s[i - 1], s[i]
        if sa * sb < 0 and min(abs(sa), abs(sb)) > 1e-9:
            q = a + (b - a) * (sa / (sa - sb)); out.append(q)
            if hit is not None: hit.append(q[:3])
        if sb <= 1e-9:
            out.append(b)
            if hit is not None and abs(sb) <= 1e-7: hit.append(b[:3])
    return np.array(out) if len(out) > 2 else None


def clip_solid(S, n, d, cut):
    V = np.concatenate([f[:, :3] for f, _ in S]); s = V @ n - d
    if (s <= 1e-7).all(): return S
    if (s >= -1e-7).all(): return None
    hit, out = [], []
    for f, m in S:
        q = clip(f, n, d, hit)
        if q is not None: out.append((q, m))
    if len(hit) >= 3 and out:
        H = np.array(hit); a = np.cross(n, (0, 0, 1.) if abs(n[2]) < .9 else (1., 0, 0)); a /= np.linalg.norm(a); b = np.cross(n, a); c = H.mean(0); u, v = (H - c) @ a, (H - c) @ b; o = np.argsort(np.arctan2(v, u)); K = []
        for i in o:
            if not K or np.linalg.norm(H[i] - H[K[-1]]) > 1e-5: K.append(i)
        if len(K) > 2 and np.linalg.norm(H[K[0]] - H[K[-1]]) <= 1e-5: K.pop()
        if len(K) > 2: out.append((np.column_stack([H[K], (H[K] - c) @ a, (H[K] - c) @ b]), cut))
    return out or None


def box(lo, hi, m, top=None):
    """軸に沿う箱 -> 立体。面の向きは外、UVはm"""
    lo, hi = np.array(lo, float), np.array(hi, float); S = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for s in (0, 1):
            P = np.zeros((4, 5)); Q = [(lo[b], lo[c]), (hi[b], lo[c]), (hi[b], hi[c]), (lo[b], hi[c])]; Q = Q if s else Q[::-1]
            for k, (x, y) in enumerate(Q): P[k, ax] = (lo, hi)[s][ax]; P[k, b] = x; P[k, c] = y; P[k, 3:] = x, y
            S.append((P, top if top and ax == 2 and s else m))
    return S


def volume(S):
    v = 0.
    for f, _ in S:
        for i in range(1, len(f) - 1): v += f[0, :3] @ np.cross(f[i, :3], f[i + 1, :3]) / 6
    return v


def cells(seeds, reach):
    """区画ごとの半空間 [(n, d)...] と、そのだいたいの範囲"""
    out = []
    for i, p in enumerate(seeds):
        D = np.linalg.norm(seeds - p, axis=1); H = []
        for j in np.argsort(D)[1:]:
            if D[j] > reach: break
            n = (seeds[j] - p) / D[j]; H.append((n, n @ (seeds[j] + p) / 2))
        out.append(H)
    return out


def shatter(seeds, solids, sheets, reach, cut='rubble'):
    """solids=[(組の名前, 立体)]、sheets=[(組の名前, 材質, V(N,4,3), UV(N,4,2))] -> {(区画, 組): [(多角形, 材質)...]}"""
    H = cells(seeds, reach); out = {}
    def near(lo, hi): return np.flatnonzero((np.linalg.norm(np.clip(seeds, lo, hi) - seeds, axis=1) < reach))
    HN = [(np.array([n for n, _ in h]).reshape(-1, 3), np.array([d for _, d in h])) for h in H]
    def cross(V, i):
        s = V @ HN[i][0].T - HN[i][1]; return None if (s >= -1e-7).all(0).any() else [H[i][k] for k in np.flatnonzero((s > 1e-7).any(0))]
    for g, S in solids:
        V = np.concatenate([f[:, :3] for f, _ in S])
        for i in near(V.min(0), V.max(0)):
            q = S; L = cross(V, i)                                                                   # この立体を切る面だけ。外なら None
            if L is None: continue
            for n, d in L:
                q = clip_solid(q, n, d, cut)
                if q is None: break
            if q: out.setdefault((int(i), g), []).extend(q)
    for g, m, V, UV in sheets:
        for v, uv in zip(V, UV):
            P = np.column_stack([v, uv]); own = {int(np.argmin(np.linalg.norm(seeds - x, axis=1))) for x in v}
            if len(own) == 1: out.setdefault((own.pop(), g), []).append((P, m)); continue       # 区画は凸なので、全部の角が同じ区画なら切らなくてよい
            for i in near(v.min(0), v.max(0)):
                q = P; L = cross(P[:, :3], i)
                if L is None: continue
                for n, d in L:
                    q = clip(q, n, d)
                    if q is None: break
                if q is not None: out.setdefault((int(i), g), []).append((q, m))
    return out


def quat(ax, a): ax = np.array(ax, float); return np.array([math.cos(a / 2), *(ax / np.linalg.norm(ax) * math.sin(a / 2))])


def qmul(a, b): w, x, y, z = a; W, X, Y, Z_ = b; return np.array([w * W - x * X - y * Y - z * Z_, w * X + x * W + y * Z_ - z * Y, w * Y - x * Z_ + y * W + z * X, w * Z_ + x * Y - y * X + z * W])


def qmat(q): w, x, y, z = q / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, t):
    d = float(a @ b); b = -b if d < 0 else b; d = min(1., abs(d)); th = math.acos(d)
    return b * t + a * (1 - t) if th < 1e-4 else (a * math.sin((1 - t) * th) + b * math.sin(t * th)) / math.sin(th)


def ease(t, a=0., b=1.): t = min(1., max(0., (t - a) / (b - a))); return t * t * (3 - 2 * t)


def M4(R, p): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M


def about(R, c, to): """点 c が to へ行く回転 R""" ; return M4(R, np.asarray(to, float) - R @ np.asarray(c, float))


def piece_pts(F): return np.concatenate([f[:, :3] for f, _ in F])


def pile(P, where, rng, sink=.25, lay=14., cell=.25, top=2.7, maps=None):
    """破片を1つずつ積む。P=[点の列]、where(i)->(x, y)。いちばん薄い向きを上にして寝かせ、高さの地図で下の破片の上に載せる -> [(四元数, 中心の位置)]"""
    X0, N = -60., 480; Hm = np.zeros((N, N)); out = [None] * len(P)
    for i in sorted(range(len(P)), key=lambda i: -np.prod(np.ptp(P[i], 0) + .2)):
        V = P[i] - P[i].mean(0); ax = int(np.argmin(np.ptp(V, 0))); e = np.zeros(3); e[ax] = rng.choice((-1, 1)); k = np.cross(e, (0, 0, 1.)); s = np.linalg.norm(k)
        q = quat(k, math.acos(np.clip(e[2], -1, 1))) if s > 1e-6 else (np.array([1., 0, 0, 0]) if e[2] > 0 else quat((1, 0, 0), math.pi))
        q = qmul(quat((0, 0, 1), rng.uniform(0, math.tau)), q); a = rng.uniform(0, math.tau); q = qmul(quat((math.cos(a), math.sin(a), 0), math.radians(abs(rng.normal(0, lay)))), q); W = V @ qmat(q).T; best = None
        for _ in range(14):                                                                              # 低い所を選ぶ
            x, y = where(i); I = ((W[:, :2] + (x, y) - X0) / cell).astype(int).clip(0, N - 1); lo, hi = I.min(0), I.max(0) + 1; h = np.quantile(Hm[lo[0]:hi[0], lo[1]:hi[1]], .5)
            if best is None or h < best[0]: best = h, x, y, lo, hi
        h, x, y, lo, hi = best; h = min(h, top); z = h - sink * min(1., np.ptp(W[:, 2])) - W[:, 2].min(); z = max(z, -W[:, 2].min() - .45); out[i] = q, np.array([x, y, z]); c = (lo + hi) // 2; r = np.maximum((hi - lo) * .36, 1).astype(int); Hm[c[0] - r[0]:c[0] + r[0], c[1] - r[1]:c[1] + r[1]] = np.maximum(Hm[c[0] - r[0]:c[0] + r[0], c[1] - r[1]:c[1] + r[1]], min(z + np.quantile(W[:, 2], .8), top + 1.))
    if maps is not None: maps.append((X0, cell, Hm))
    return out


def fall(t, t0, M0, c, q1, p1, g=9.81):
    """時刻 t0 に姿勢 M0 で離れ、重心 c が p1・向き q1 で止まるまで落ちる。t0 より前は None"""
    if t <= t0: return None
    R0 = M0[:3, :3]; a = R0 @ c + M0[:3, 3]; h = max(a[2] - p1[2], .05); T = math.sqrt(2 * h / g); s = (t - t0) / T; w = R0.trace()
    q0 = np.array([math.sqrt(max(0, 1 + w)) / 2, 0, 0, 0]) ; q0 = mat2q(R0)
    if s >= 1.18: return about(qmat(q1), c, p1)
    k = min(1., s); z = a[2] - h * k * k; r = min(1., s / 1.18); xy = a[:2] + (np.asarray(p1)[:2] - a[:2]) * (k * (1.25 - .25 * k) if k < 1 else 1.)
    if s > 1: z += .035 * h ** .5 * math.sin(math.pi * (s - 1) / .18)                                    # 小さく跳ねて止まる
    return about(qmat(slerp(q0, q1, r * r * (3 - 2 * r))), c, (*xy, z))


def mat2q(R):
    t = R.trace()
    if t > 0: s = math.sqrt(t + 1) * 2; return np.array([s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; s = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2; q = np.zeros(4); q[0] = (R[k, j] - R[j, k]) / s; q[i + 1] = s / 4; q[j + 1] = (R[j, i] + R[i, j]) / s; q[k + 1] = (R[k, i] + R[i, k]) / s; return q


def test():
    r = np.random.default_rng(1); sd = r.uniform(0, 10, (60, 3)); S = [('a', box((0, 0, 0), (10, 10, 10), 'w')), ('b', box((2, 2, 2), (3, 9, 2.5), 'w'))]; V = np.array([[[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5.]]])
    O = shatter(sd, S, [('s', 'g', V, V[:, :, :2])], 30.); va = sum(volume(F) for (i, g), F in O.items() if g == 'a'); vb = sum(volume(F) for (i, g), F in O.items() if g == 'b'); assert abs(va - 1000) < .01 and abs(vb - 3.5) < 1e-4, (va, vb)
    ar = sum(np.linalg.norm(np.cross(f[1, :3] - f[0, :3], f[k, :3] - f[0, :3])) * 0 + sum(np.linalg.norm(np.cross(f[j, :3] - f[0, :3], f[j + 1, :3] - f[0, :3])) / 2 for j in range(1, len(f) - 1)) for (i, g), F in O.items() if g == 's' for f, _ in F for k in (1,)); assert abs(ar - 100) < 1e-3, ar
    for _ in range(50): q = r.normal(size=4); q /= np.linalg.norm(q); assert np.allclose(qmat(mat2q(qmat(q))), qmat(q), atol=1e-9)
    P = [piece_pts(F) for (i, g), F in O.items() if g == 'a']; R = pile(P, lambda i: r.uniform(-6, 6, 2), r); lo = min((( p - p.mean(0)) @ qmat(q).T + c)[:, 2].min() for p, (q, c) in zip(P, R)); assert -.5 < lo < .05, lo
    c = P[0].mean(0); M0 = about(qmat(quat((1, 2, 3), .7)), c, (1, 2, 20)); q, p = R[0]; assert np.allclose(fall(1.0001, 1., M0, c, q, p), M0, atol=2e-2) and np.allclose(fall(9, 1., M0, c, q, p), fall(99, 1., M0, c, q, p)); print('fracture OK', round(va, 3), round(ar, 3), '底', round(lo, 3))


if __name__ == '__main__': test()
