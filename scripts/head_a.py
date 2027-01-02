"""A(電気)の顔立ち・髪・色"""
import json, pathlib
import numpy as np
import hair
P = json.loads((pathlib.Path(__file__).parent / "head_a_shape.json").read_text())
LOOK = dict(skin=(.50, .285, .185), blush=(.50, .20, .13), shade=(.25, .14, .10), lip=(.42, .175, .15), beard=.55, iris=((.045, .020, .010), (.018, .008, .005)), brow_col=(.042, .028, .020), under=.22,
            brow_line=[(.0105, 1.6890, .0062), (.0180, 1.6918, .0080), (.0300, 1.6968, .0076), (.0400, 1.7000, .0058), (.0475, 1.6992, .0036), (.0530, 1.6962, .0016)], brow_n=1750, brow_len=.0062)
GIRTH = 1.
REST = dict(brow_down=.3)
HAIR = ((.0045, .0040, .0045), (1., .70, .34))
EDGE = np.array([(-.13, 1.749), (-.098, 1.749), (-.080, 1.742), (-.062, 1.722), (-.0560, 1.694), (-.0515, 1.656), (-.0425, 1.656), (-.0380, 1.700), (.004, 1.706), (.014, 1.690), (.022, 1.640), (.032, 1.618), (.045, 1.610), (.10, 1.608)])   # 生え際 (y, z)
E = hair.Edge(EDGE, ((-.060, 0), (-.046, -.001), (-.036, .003), (-.026, .0018), (-.014, .0010), (-.004, .0020), (.006, .0008), (.015, .0025), (.021, .0050), (.027, .0018), (.033, .0052), (.039, .0010), (.046, .0025), (.060, 0)), seed=2, amp=.0036, back=((0, 1.610), (14, 1.608), (32, 1.603), (46, 1.605), (57, 1.615), (66, 1.632), (73, 1.653), (80, 1.676), (85, 1.696), (95, 1.702)))   # 中央は浅く垂れ、両脇が上がる。左右で入り方が違う
LOOK["edge"] = EDGE
PART = -.026                                                         # 分け目のx


def zones(p):
    x, y, z = p.T; top = np.clip((z - 1.728) / .025, 0, 1); front = np.clip((-y - .035) / .03, 0, 1) * np.clip((z - 1.725) / .015, 0, 1); back = np.clip((y - .025) / .03, 0, 1); return top, front, back


CAP = np.array([(1.60, .0018), (1.62, .0030), (1.64, .0055), (1.68, .011), (1.72, .017), (1.76, .023), (1.79, .031), (1.84, .035)])   # 高さzごとの髪の厚み



def cap(q):
    """髪の厚み。てっぺんの前は、見本のように中央やや左(本人)が高い山になる"""
    return np.interp(q[:, 2], *CAP.T) + .009 * np.exp(-((q[:, 0] - .008) / .026) ** 2) * np.clip((q[:, 2] - 1.775) / .02, 0, 1) * np.clip((.035 - q[:, 1]) / .03, 0, 1) - .005 * np.clip((np.abs(q[:, 0]) - .045) / .02, 0, 1) * np.clip((q[:, 2] - 1.775) / .02, 0, 1)


def flow(p):
    x, y, z = p.T; top, front, back = zones(p); s = np.tanh((x - PART + .006 * np.sin(y * 140 + 1)) / .022); o = np.ones(len(p)); out = np.clip((np.abs(x) - .036) / .025, 0, 1)
    side = np.stack([.05 * np.sign(x), .62 * o, -.78 * o], 1); up = np.stack([.50 * s, .80 * o, .0 * o], 1); fr = np.stack([.85 * s * (1 - .7 * out), .50 - .35 * out, .12 - 1.1 * out], 1); r = np.clip(1.15 - E.d(p) / .016, 0, 1)[:, None]; fr = fr * (1 - r) + r * np.stack([1.35 * np.tanh((x + .022 + .008 * E.noise(p * .6)) / .016) * (1 - .4 * out) + .45 * E.noise(p * .8), .45 + .4 * out, .45 * (1 - out) - .15 * out], 1); bk = np.stack([.0 * o, .15 * o, -1. * o], 1)
    d = side * (1 - top)[:, None] + up * top[:, None]; d = d * (1 - back * (1 - .6 * top))[:, None] + bk * (back * (1 - .6 * top))[:, None]; return hair.U(d * (1 - front)[:, None] + fr * front[:, None])


def strands(h, seed=5, n=3600, per=30):
    """返り値 (毛, 金色の割合)"""
    g = np.random.default_rng(seed); sk = hair.Skull(h["V"], h["F"]); p, nn = sk.roots(n, lambda q: E.grow(q) * (1 - E.rear(q) * (E.d(q) < .010)), g); top, front, back = zones(p); R = lambda a, b: g.uniform(a, b, n)
    low = np.clip((1.67 - p[:, 2]) / .05, 0, 1); L = .044 + .030 * top + .030 * front + .006 * back - .034 * low; L = np.where((p[:, 1] < .004) & (p[:, 2] < 1.705), .024, L) * R(.6, 1.3); rear = E.rear(p); L *= 1 - rear * (1 - E.near(p, .030, .30))   # えり足は下ほど短い
    u = g.random(n) ** .75; jit = hair.U(g.normal(0, 1, (n, 3))); lift = (.35 + .6 * top + .8 * front * R(.6, 1.2)) * (1 - .35 * np.exp(-((p[:, 0] - PART) / .010) ** 2)); grav = .10 + .16 * front + .06 * top
    G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + jit * (.20 + .18 * top)[:, None]), L, lift, grav, lambda q: (.12 + .88 * u) * cap(q), flick=np.where(g.random(n) < .45, R(0, .013), 0) * (1 - low)); x = p[:, 0]; k = g.random(n)
    gold = np.zeros(n, bool); sb = np.clip((1.700 - p[:, 2]) / .045, 0, 1) * (p[:, 1] < -.036) * (p[:, 1] > -.064); near = E.near(p, .018 + .010 * (p[:, 1] > .02), .25); keep = g.random(n) > .62 * sb; G, nn, gold, sb, near = (q[keep] for q in (G, nn, gold, sb, near)); S, own = hair.strands(G, nn, per, g.uniform(.0014, .0044, len(G)) * (1 - .6 * sb) * near, g, taper=.38, frizz=.0012, stray=.04, lenj=.5, flat=.36); c = gold[own] * 1.
    S3 = hair.fill(sk, E, flow, cap, g, n=(5200, 2600, 2600), mask=lambda q: np.where((q[:, 1] < -.036) & (q[:, 2] < 1.69), .35, 1.) * (1 - E.rear(q) * (E.d(q) < .009))); 
    # えり足と耳のうしろ: 下ほどまばらで短い、まっすぐな細い毛を1本ずつ
    g2 = np.random.default_rng(9); m = 15000; p, nn = sk.roots(m, lambda q: E.rear(q) * np.clip((E.d(q) + .008) / .014, 0, 1) ** 1.5 * (E.d(q) < .022) * np.clip(.65 + .6 * E.noise(q * 2.1), .12, 1), g2); a = np.clip((E.d(p) + .008) / .024, .1, 1); v = flow(p) + g2.normal(0, .22, (m, 3)); v = hair.U(v - (v * nn).sum(1)[:, None] * nn); t = np.linspace(0, 1, 16)[None, :, None]; ln = ((.003 + .013 * a) * g2.uniform(.5, 1.3, m))[:, None, None]; S5 = p[:, None] + v[:, None] * ln * t + nn[:, None] * (.0004 + ln * (.16 * t - .05 * t * t))
    # 外へはねる束: てっぺん・横・うしろに散らす。先は細くとがる
    m = 520; p, nn = sk.roots(m, lambda q: E.grow(q) * (E.d(q) > .020) * (q[:, 2] > np.where(q[:, 1] > .02, 1.645, 1.69)) * (q[:, 1] > -.075) * (1 + 1.5 * (np.abs(q[:, 0]) > .05) + 1.6 * (q[:, 2] > 1.77)), g); R = lambda a, b: g.uniform(a, b, m); j = hair.U(g.normal(0, 1, (m, 3))); hi = R(.75, 1.20); tp = np.clip((p[:, 2] - 1.75) / .03, 0, 1)
    G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + j * .50), R(.030, .075) * (1 + .25 * tp), R(.4, .8), R(0, .16), lambda q: hi * cap(q), flick=R(.003, .013)); S4, _ = hair.strands(G, nn, 26, R(.0010, .0042), g, taper=.18, frizz=.0010, stray=.02, lenj=.35, flat=.5)
    # 金の房: 見本の正面で測った通り道(x, z)を、黒髪のいちばん手前の面に沿わせる。(通り道, 束の数, 太さm)。根元は黒い
    V = h["V"]; A = np.array; fr = np.nonzero((V[:, 1] < -.03) & (V[:, 2] > 1.72))[0]; Q = np.concatenate([S[:, ::2], S4[:, ::2], S3[::3, ::2]]).reshape(-1, 3); Q = Q[(Q[:, 1] < -.01) & (Q[:, 2] > 1.68)]; t = np.linspace(0, 1, 16); C, tone = [], []
    for way, m, wd in ((((-.025, 1.779), (-.007, 1.800), (.018, 1.806), (.040, 1.799)), 5, .0022), (((-.014, 1.767), (.0045, 1.786), (.036, 1.791), (.062, 1.771)), 9, .0040), (((-.001, 1.764), (.016, 1.776), (.046, 1.774), (.071, 1.744)), 6, .0026), (((.028, 1.759), (.045, 1.755), (.058, 1.733), (.067, 1.698)), 9, .0036), (((-.044, 1.761), (-.064, 1.757), (-.080, 1.741), (-.085, 1.722)), 4, .0020), (((-.045, 1.753), (-.060, 1.747), (-.0715, 1.731), (-.0765, 1.708)), 6, .0026)):
        way = A(way); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]; L = A([np.prod([(t - u[b] / u[-1]) / ((u[a] - u[b]) / u[-1]) for b in range(4) if b != a], axis=0) for a in range(4)]); xz = L.T @ way
        near = [((Q[:, [0, 2]] - q) ** 2).sum(1) < .005 ** 2 for q in xz]; y = A([np.percentile(Q[b, 1], 4) if b.sum() > 20 else np.nan for b in near]); ok = np.isfinite(y); y = np.interp(t, t[ok], y[ok]); y = np.convolve(np.pad(y, 3, "edge"), np.ones(7) / 7, "valid") - .0020
        r = V[fr[((V[fr][:, [0, 2]] - xz[0]) ** 2).sum(1).argmin()], 1]; y = y + (r - y[0]) * np.clip(1 - t / .22, 0, 1) ** 2; c0 = np.stack([xz[:, 0], y, xz[:, 1]], 1); o = g.normal(0, 1, (m, 1, 3)) * (1, .45, 1) * wd; fan = (.55 + .45 * t + .5 * t ** 3)[None, :, None]; e = t[None, :, None] * g.uniform(.72, 1., (m, 1, 1)) * 15
        c0 = c0 + o * fan + g.normal(0, .0016, (m, 1, 3)) * np.sin(t * np.pi)[None, :, None]; i0 = np.minimum(e.astype(int), 14); C.append(np.take_along_axis(c0, i0.repeat(3, 2), 1) * (1 - e + i0) + np.take_along_axis(c0, i0.repeat(3, 2) + 1, 1) * (e - i0)); tone.append(g.uniform(.75, 1., m))
    C = np.concatenate(C); tone = np.tile(np.concatenate(tone), 7); C = np.concatenate([C + g.normal(0, 1, (len(C), 1, 3)) * (.0008, .0008, .0008) for _ in range(7)]); dark = g.random(len(C)) < .12; C[dark] += (0, .0006, 0); S2, o2 = hair.strands(C, np.tile(hair.U(A((.1, -1, .4))), (len(C), 1)), 20, g.uniform(.0005, .0013, len(C)), g, taper=.35, frizz=.0014, stray=.06, lenj=.5, flat=.4); c2 = np.where(dark[o2], 0., tone[o2] * g.uniform(.8, 1., len(S2)))
    S = np.concatenate([S, S2, S3, S4, S5]); c = np.r_[c, c2, np.zeros(len(S3) + len(S4) + len(S5))]; q = S[:, [9, 12, 15]].reshape(-1, 3); i = np.nonzero((q[:, 1] > -.012) & (q[:, 1] < .035) & (q[:, 2] < 1.680))[0]; j = sk.near(q[i]); bad = (((q[i] - V[j]) * sk.N[j]).sum(1) > .0045) | (E.rear(q[i]) * E.d(q[i]) < -.011); ok = np.ones(len(S), bool); ok[i[bad] // 3] = False; S, c = S[ok], c[ok]   # 耳のうしろで宙に浮く毛を捨てる
    z = S[..., 2]; top = V[:, 2].max() + .052; S[..., 2] = np.where(z > top, top + .4 * (z - top), z)   # 1束だけ高く立つのをおさえる
    return S, c


if __name__ == "__main__":
    import head; h = head.build(P); S, c = strands(h, n=200, per=18); assert np.isfinite(S).all() and 0 < c.mean() < .5; print(S.shape, round(float(c.mean()), 3))
