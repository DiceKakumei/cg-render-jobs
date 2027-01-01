"""毛の束をnumpyだけで作る。案内の毛(1束1本)を、頭の形に沿わせながら流れと重さで伸ばし、まわりに細い毛を足す。"""
import numpy as np
U = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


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


def strands(G, N, per, width, rng, taper=.25, frizz=.0012, stray=.05, lenj=.25):
    """束ごとに細い毛を足す。G=(束,段,3), N=根元の法線, width=根元の束の半径m。返り値 (毛,段,3), 束の番号"""
    g, s = G.shape[:2]; own = np.repeat(np.arange(g), per); m = len(own); T = U(np.gradient(G, axis=1)); B = U(np.cross(T, N[:, None])); C = np.cross(B, T); t = np.linspace(0, 1, s)[None, :, None]
    a = rng.random(m) * 2 * np.pi; r = np.sqrt(rng.random(m)); w = np.repeat(width, per); loose = (rng.random(m) < stray)[:, None, None]
    # 根元は散らばり、先へ行くほどまとまる。9本ほどの細い房にも寄せる
    sub = (np.arange(m) // 9) % max(per // 9, 1); sa = sub * 2.4 + own * 1.7; sr = .75 * np.sqrt((sub + .5) / max(per // 9, 1)); k = np.clip(t[:, :, 0] * 1.6, 0, 1) * .8
    u = (r * np.cos(a))[:, None] * (1 - k) + (sr * np.cos(sa))[:, None] * k; v_ = (r * np.sin(a))[:, None] * (1 - k) + (sr * np.sin(sa))[:, None] * k; sz = w[:, None] * (1 - (1 - taper) * t[0, :, 0] ** 1.5)
    ph = rng.random((m, 3)) * 6.28; fz = np.stack([np.sin(t[..., 0] * (5 + 3 * i) + ph[:, i:i + 1]) for i in range(3)], -1) * t * frizz * np.where(loose, 5., 1.)
    O = G[own] + B[own] * (u * sz)[..., None] + C[own] * (v_ * sz * .55)[..., None] + fz
    # 長さをばらす(先を切りつめる)
    L = 1 - lenj * rng.random(m) ** 1.5; x = np.linspace(0, 1, s)[None] * L[:, None] * (s - 1); i0 = np.minimum(x.astype(int), s - 2); f = (x - i0)[..., None]; ix = np.arange(m)[:, None]; return O[ix, i0] * (1 - f) + O[ix, i0 + 1] * f, own


if __name__ == "__main__":
    import head; h = head.build(); k = Skull(h["V"], h["F"]); g = np.random.default_rng(0); p, n = k.roots(50, lambda q: q[:, 2] > 1.75, g); o = np.ones(50)
    G = guides(k, p, n, lambda q: np.tile((0, 1., 0), (len(q), 1)), o * .08, o * .5, o * .2, lambda q: o * .003); S, w = strands(G, n, 18, o * .004, g); assert S.shape == (900, 16, 3) and np.isfinite(S).all(); print("ok")
