"""毛の束をnumpyだけで作る。案内の毛(1束1本)を、頭の形に沿わせながら流れと重さで伸ばし、まわりに細い毛を足す。"""
import numpy as np
U = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Edge:
    """生え際。線ではなく幅のある帯で、額側ほどまばら。yz=横から見た(y, z)、dx=正面の(x, 高さの差m)、band=帯の幅m、amp=出入りの大きさm、back=うしろの(真うしろから測った角度, z)"""
    def __init__(s, yz, dx=((0, 0), (1, 0)), band=.014, seed=2, amp=.0015, back=None):
        g = np.random.default_rng(seed); y = np.linspace(-.14, .11, 501); z = np.interp(y, *np.asarray(yz, float).T); k = np.exp(-.5 * (np.arange(-40, 41) / 12.) ** 2); z = np.convolve(np.pad(z, 40, "edge"), k / k.sum(), "valid")   # 角をなくす(幅6mmでならす)
        s.y, s.z, s.dx, s.band, s.amp = y, z, np.asarray(dx, float), band, amp; s.b = None if back is None else np.asarray(back, float).T; s.w = [(U(g.normal(0, 1, 3)) * 2 * np.pi / L, g.uniform(0, 6.28), a) for L, a in ((.034, .9), (.021, .8), (.013, .7), (.0085, .6), (.006, .5))]
    def noise(s, q): return sum(a * np.sin(q @ k + p) for k, p, a in s.w) / 1.6
    def front(s, q): return np.clip((-q[..., 1] - .030) / .012, 0, 1)
    def rear(s, q): return 0. if s.b is None else np.clip((q[..., 1] - .005) / .006, 0, 1)
    def d(s, q):
        """生え際からの距離m(上が正)"""
        f = np.clip((q[..., 2] - 1.725) / .012, 0, 1) * np.clip((-q[..., 1] - .05) / .02, 0, 1); d = q[..., 2] - np.interp(q[..., 1], s.y, s.z) - f * np.interp(q[..., 0], *s.dx.T) - s.amp * s.noise(q) * s.front(q)
        if s.b is None: return d
        a = np.degrees(np.arctan2(np.abs(q[..., 0]), q[..., 1] + .010)); z = lambda a: np.interp(a, *s.b); k = (z(a + 3) - z(a - 3)) / .0063; w = s.rear(q); return d * (1 - w) + w * ((q[..., 2] - z(a)) / np.sqrt(1 + k * k) - .0035 * s.noise(q))   # 6度=約6.3mm。急な所も縁に直角の距離にする
    def grow(s, q, p=1.):
        """生える割合0-1。正面は帯の中でだんだん濃く、束の根元の間に地肌を残す"""
        f = s.front(q); b = s.band * f + .005 * (1 - f) + .013 * s.rear(q); t = np.clip((s.d(q) + .003 * f) / b, 0, 1); hole = np.clip(.78 + .45 * s.noise(q[..., [1, 2, 0]] * 1.7), .80, 1); return (t * t * (3 - 2 * t)) ** p * (hole + (1 - hole) * np.clip(t * 1.3 - .3, 0, 1) ** 2)
    def near(s, q, b=.012, lo=.25): return np.clip(s.d(q) / b, lo, 1)


class Skull:
    def __init__(s, V, F):
        s.V = V; T = np.array([t for f in F for t in ((f[0], f[1], f[2]),) + (((f[0], f[2], f[3]),) if len(f) == 4 else ())]); c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros_like(V)
        for i in range(3): np.add.at(N, T[:, i], c)
        s.T, s.A, s.N = T, np.linalg.norm(c, axis=1) / 2, U(N)
    def near(s, p, k=400):
        out = np.empty(len(p), int); sub = s.V[::3]                       # 近い点は3点に1つで十分(頭の点は約2mm間隔)
        for i in range(0, len(p), k): out[i:i + k] = ((p[i:i + k, None] - sub[None]) ** 2).sum(2).argmin(1)
        return out * 3
    def roots(s, n, mask, rng):
        w = s.A * mask(s.V[s.T].mean(1)); t = s.T[rng.choice(len(s.T), n, p=w / w.sum())]; a, b = rng.random((2, n)); f = a + b > 1; a[f], b[f] = 1 - a[f], 1 - b[f]; c = np.stack([1 - a - b, a, b], 1)[..., None]
        return (s.V[t] * c).sum(1), U((s.N[t] * c).sum(1))


def guides(sk, p, n, flow, length, lift, grav, high, flick=0., steps=16, stiff=.55):
    """flow(p)=流れの向き, high(p)=その場所での頭からの高さm。length/lift/grav/flick は1本ずつの値(長さm, 根元の立ち上がり0-1, 垂れ, 先の浮きm)"""
    P = [p]; st = (length / (steps - 1))[:, None]; v = U(flow(p) + n * lift[:, None]); q = p.copy()
    for i in range(1, steps):
        t = i / (steps - 1); v = U(v * stiff + flow(q) * (1 - stiff) * .8 + np.array((0, 0, -1)) * (grav * t)[:, None]); q = q + v * st
        j = sk.near(q); nn = sk.N[j]; h = ((q - sk.V[j]) * nn).sum(1); go = np.maximum(high(q) * min(1, t * 3.2) ** .7 + flick * t ** 3, .0012); q = q + nn * ((go - h) * np.where(h < .001, 1., .55))[:, None]; v = U(q - P[-1]); P.append(q)
    return np.stack(P, 1)


def strands(G, N, per, width, rng, taper=.25, frizz=.0012, stray=.05, lenj=.25, flat=.55):
    """束ごとに細い毛を足す。G=(束,段,3), N=根元の法線, width=根元の束の半径m。返り値 (毛,段,3), 束の番号"""
    g, s = G.shape[:2]; own = np.repeat(np.arange(g), per); m = len(own); T = U(np.gradient(G, axis=1)); B = U(np.cross(T, N[:, None])); C = np.cross(B, T); t = np.linspace(0, 1, s)[None, :, None]
    a = rng.random(m) * 2 * np.pi; r = np.sqrt(rng.random(m)); w = np.repeat(width, per); loose = (rng.random(m) < stray)[:, None, None]
    # 根元は散らばり、先へ行くほどまとまる。9本ほどの細い房にも寄せる
    sub = (np.arange(m) // 9) % max(per // 9, 1); sa = sub * 2.4 + own * 1.7; sr = .75 * np.sqrt((sub + .5) / max(per // 9, 1)); k = np.clip(t[:, :, 0] * 1.6, 0, 1) * .8
    u = (r * np.cos(a))[:, None] * (1 - k) + (sr * np.cos(sa))[:, None] * k; v_ = (r * np.sin(a))[:, None] * (1 - k) + (sr * np.sin(sa))[:, None] * k; sz = w[:, None] * (1 - (1 - taper) * t[0, :, 0] ** 1.5)
    ph = rng.random((m, 3)) * 6.28; fz = np.stack([np.sin(t[..., 0] * (5 + 3 * i) + ph[:, i:i + 1]) for i in range(3)], -1) * t * frizz * np.where(loose, 5., 1.)
    O = G[own] + B[own] * (u * sz)[..., None] + C[own] * (v_ * sz * flat)[..., None] + fz
    # 長さをばらす(先を切りつめる)
    L = 1 - lenj * rng.random(m) ** 1.5; x = np.linspace(0, 1, s)[None] * L[:, None] * (s - 1); i0 = np.minimum(x.astype(int), s - 2); f = (x - i0)[..., None]; ix = np.arange(m)[:, None]; return O[ix, i0] * (1 - f) + O[ix, i0 + 1] * f, own



def short(sk, p, nn, flow, rng, L, per, width, high, lift=.25, jit=.22, curl=.0008, flat=.4, steps=12, out=16):
    """細かい毛の層。太い束のすき間を埋める下地と、生え際のぼかしに使う。high(q)=頭からの高さm。out=そろえる段数"""
    n = len(p); o = np.ones(n); j = U(rng.normal(0, 1, (n, 3))); G = guides(sk, p, nn, lambda q: U(flow(q) + j * jit), L, o * lift, o * .15, high, steps=steps); i = np.linspace(0, steps - 1, out); a = np.minimum(i.astype(int), steps - 2); f = (i - a)[None, :, None]; G = G[:, a] * (1 - f) + G[:, a + 1] * f
    return strands(G, nn, per, width, rng, taper=.7, frizz=curl, stray=.06, lenj=.5, flat=flat)[0]


def fill(sk, E, flow, cap, rng, n=(5200, 2600, 1700), out=16, L=(.030, .050), mask=lambda q: 1.):
    """すき間埋め3層: 頭皮に沿う下地 / 中くらいの束 / 生え際の1本ずつの細い毛。生え際の近くほど細く短く低い"""
    p, nn = sk.roots(n[0], lambda q: E.grow(q) * mask(q), rng); a = E.near(p, .014, .22); k = rng.uniform(.15, .45, n[0]); A = short(sk, p, nn, flow, rng, rng.uniform(*L, n[0]) * (.35 + .65 * a), 9, rng.uniform(.0016, .0030, n[0]), lambda q: k * a * cap(q), out=out)
    p, nn = sk.roots(n[1], lambda q: E.grow(q, 1.6) * mask(q), rng); a = E.near(p, .016, .22); k2 = rng.uniform(.45, .98, n[1]); B_ = short(sk, p, nn, flow, rng, rng.uniform(*L, n[1]) * 1.15 * (.4 + .6 * a), 14, rng.uniform(.0010, .0026, n[1]) * (.5 + .5 * a), lambda q: k2 * a * cap(q), jit=.28, curl=.0014, out=out)
    p, nn = sk.roots(n[2], lambda q: E.front(q) * np.clip(1 - np.abs(E.d(q) - .0035) / .0095, 0, 1) * np.clip(.45 + .9 * E.noise(q * 2.3), .08, 1) * (q[:, 2] > 1.69), rng); h = rng.uniform(.04, .40, n[2]); C = short(sk, p, nn, flow, rng, .008 + .042 * rng.random(n[2]) ** 1.3, 3, np.full(n[2], .0016), lambda q: h * cap(q), lift=.25, jit=.42, curl=.0005, out=out)   # 縮れさせず、長さと間隔はばらつかせる
    return np.concatenate([A, B_, C])


if __name__ == "__main__":
    import head; h = head.build(); k = Skull(h["V"], h["F"]); g = np.random.default_rng(0); p, n = k.roots(50, lambda q: q[:, 2] > 1.75, g); o = np.ones(50)
    G = guides(k, p, n, lambda q: np.tile((0, 1., 0), (len(q), 1)), o * .08, o * .5, o * .2, lambda q: o * .003); S, w = strands(G, n, 18, o * .004, g); assert S.shape == (900, 16, 3) and np.isfinite(S).all(); print("ok")
