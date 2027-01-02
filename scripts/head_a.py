"""A(電気)の顔立ち・髪・色"""
import json, pathlib
import numpy as np
import hair
P = json.loads((pathlib.Path(__file__).parent / "head_a_shape.json").read_text())
LOOK = dict(skin=(.50, .285, .185), blush=(.50, .20, .13), shade=(.25, .14, .10), lip=(.42, .175, .15), beard=.55, iris=((.060, .027, .013), (.022, .010, .006)), brow_col=(.042, .028, .020), under=.22,
            brow_line=[(.0105, 1.6890, .0062), (.0180, 1.6918, .0080), (.0300, 1.6968, .0076), (.0400, 1.7000, .0058), (.0475, 1.6992, .0036), (.0530, 1.6962, .0016)], brow_n=1750, brow_len=.0062)
GIRTH = 1.
REST = dict(brow_down=.3)
HAIR = ((.0045, .0040, .0045), (1., .80, .48))
EDGE = np.array([(-.13, 1.749), (-.098, 1.749), (-.080, 1.742), (-.062, 1.722), (-.0575, 1.692), (-.0535, 1.650), (-.0405, 1.650), (-.0365, 1.700), (.004, 1.706), (.014, 1.690), (.022, 1.640), (.032, 1.618), (.045, 1.610), (.10, 1.608)])   # 生え際 (y, z)
E = hair.Edge(EDGE, ((-.060, 0), (-.046, -.001), (-.036, .003), (-.026, .0035), (-.014, .001), (-.004, -.001), (.006, -.0003), (.016, .002), (.027, .004), (.037, .003), (.046, .001), (.060, 0)), seed=2)   # 中央は浅く垂れ、両脇が上がる。左右で入り方が違う
LOOK["edge"] = EDGE
PART = -.026                                                         # 分け目のx


def zones(p):
    x, y, z = p.T; top = np.clip((z - 1.728) / .025, 0, 1); front = np.clip((-y - .035) / .03, 0, 1) * np.clip((z - 1.725) / .015, 0, 1); back = np.clip((y - .025) / .03, 0, 1); return top, front, back


CAP = np.array([(1.60, .0018), (1.62, .0030), (1.64, .0055), (1.68, .011), (1.72, .017), (1.76, .024), (1.79, .036), (1.84, .042)])   # 高さzごとの髪の厚み


def flow(p):
    x, y, z = p.T; top, front, back = zones(p); s = np.tanh((x - PART + .006 * np.sin(y * 140 + 1)) / .022); o = np.ones(len(p)); out = np.clip((np.abs(x) - .036) / .025, 0, 1)
    side = np.stack([.05 * np.sign(x), .62 * o, -.78 * o], 1); up = np.stack([.50 * s, .80 * o, .0 * o], 1); fr = np.stack([.85 * s * (1 - .7 * out), .50 - .35 * out, .12 - 1.1 * out], 1); r = np.clip(1.15 - E.d(p) / .016, 0, 1)[:, None]; fr = fr * (1 - r) + r * np.stack([.80 * np.tanh((x - PART) / .03) * (1 - .5 * out) + .35 * E.noise(p * 1.5), .45 + .4 * out, .80 * (1 - out) - .15 * out], 1); bk = np.stack([.0 * o, .15 * o, -1. * o], 1)
    d = side * (1 - top)[:, None] + up * top[:, None]; d = d * (1 - back * (1 - .6 * top))[:, None] + bk * (back * (1 - .6 * top))[:, None]; return hair.U(d * (1 - front)[:, None] + fr * front[:, None])


def strands(h, seed=5, n=3600, per=30):
    """返り値 (毛, 金色の割合)"""
    g = np.random.default_rng(seed); sk = hair.Skull(h["V"], h["F"]); p, nn = sk.roots(n, E.grow, g); top, front, back = zones(p); R = lambda a, b: g.uniform(a, b, n)
    low = np.clip((1.67 - p[:, 2]) / .05, 0, 1); L = .044 + .030 * top + .030 * front + .006 * back - .034 * low; L = np.where((p[:, 1] < .004) & (p[:, 2] < 1.705), .024, L) * R(.75, 1.2)
    u = g.random(n) ** .75; jit = hair.U(g.normal(0, 1, (n, 3))); lift = (.35 + .6 * top + .8 * front * R(.6, 1.2)) * (1 - .35 * np.exp(-((p[:, 0] - PART) / .010) ** 2)); grav = .10 + .16 * front + .06 * top
    G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + jit * (.20 + .18 * top)[:, None]), L, lift, grav, lambda q: (.12 + .88 * u) * np.interp(q[:, 2], *CAP.T), flick=np.where(g.random(n) < .3, R(0, .010), 0) * (1 - low)); x = p[:, 0]; k = g.random(n)
    gold = np.zeros(n, bool); sb = np.clip((1.700 - p[:, 2]) / .045, 0, 1) * (p[:, 1] < -.036) * (p[:, 1] > -.064); near = E.near(p, .018 + .010 * (p[:, 1] > .02), .25); keep = g.random(n) > .40 * sb; G, nn, gold, sb, near = (q[keep] for q in (G, nn, gold, sb, near)); S, own = hair.strands(G, nn, per, g.uniform(.0014, .0044, len(G)) * (1 - .45 * sb) * near, g, taper=.38, frizz=.0012, stray=.04, lenj=.5, flat=.36); c = gold[own] * 1.
    # 金の房: 分け目から左へ流れる太い帯と、右のこめかみの短い束
    V = h["V"]; fr = np.nonzero((V[:, 1] < -.03) & (V[:, 2] > 1.72))[0]; w = np.linspace(0, 1, 16)[None, :, None]; C, A = [], lambda *q: np.array(q)
    for (x0, z0), p1, p2, p3, m in (((-.010, 1.757), A(.004, -.118, 1.802), A(.040, -.117, 1.794), A(.064, -.088, 1.735), 7), ((-.002, 1.754), A(.012, -.119, 1.784), A(.046, -.118, 1.770), A(.067, -.084, 1.712), 9), ((.014, 1.752), A(.024, -.118, 1.770), A(.052, -.118, 1.752), A(.066, -.086, 1.692), 7), ((.030, 1.750), A(.038, -.117, 1.766), A(.058, -.106, 1.745), A(.070, -.076, 1.700), 4), ((-.040, 1.748), A(-.050, -.112, 1.768), A(-.064, -.100, 1.745), A(-.071, -.072, 1.702), 7)):
        r = np.stack([x0 + R(-.006, .006)[:m], np.zeros(m), z0 + R(-.002, .007)[:m]], 1); r[:, 1] = [V[fr[((V[fr][:, [0, 2]] - q[[0, 2]]) ** 2).sum(1).argmin()], 1] + .001 for q in r]; w = np.linspace(0, 1, 16)[None, :, None] * R(.66, 1.)[:m, None, None]; o = g.normal(0, 1, (m, 1, 3)) * (.0021, .0020, .0021); C.append(r[:, None] * (1 - w) ** 3 + 3 * (p1 + o) * w * (1 - w) ** 2 + 3 * (p2 + o) * w ** 2 * (1 - w) + (p3 + o * (1.6, 1, 2.4)) * w ** 3)
    C = np.concatenate(C); C = np.concatenate([C + g.normal(0, 1, (len(C), 1, 3)) * (.0019, .0016, .0019) for _ in range(5)]); dark = g.random(len(C)) < .28; C[dark] += (0, .0004, 0); S2, o2 = hair.strands(C, np.tile(hair.U(A(.1, -1, .4)), (len(C), 1)), 15, g.uniform(.0005, .0013, len(C)), g, taper=.35, frizz=.0014, stray=.06, lenj=.65, flat=.4); c2 = np.where(dark[o2], 0., g.uniform(.8, 1., len(S2)))
    S3 = hair.fill(sk, E, flow, lambda q: np.interp(q[:, 2], *CAP.T), g, mask=lambda q: np.where((q[:, 1] < -.036) & (q[:, 2] < 1.69), .55, 1.)); 
    # 外へはねる束: てっぺん・横・うしろに散らす。先は細くとがる
    m = 200; p, nn = sk.roots(m, lambda q: E.grow(q) * (q[:, 2] > 1.69) * (q[:, 1] > -.075) * (1 + 1.5 * (np.abs(q[:, 0]) > .05)), g); R = lambda a, b: g.uniform(a, b, m); j = hair.U(g.normal(0, 1, (m, 3))); hi = R(.75, 1.05)
    G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + j * .42), R(.045, .078), R(.5, 1.1), R(0, .16), lambda q: hi * np.interp(q[:, 2], *CAP.T), flick=R(.004, .017)); S4, _ = hair.strands(G, nn, 16, R(.0010, .0022), g, taper=.18, frizz=.0010, stray=.02, lenj=.35, flat=.5)
    return np.concatenate([S, S2, S3, S4]), np.r_[c, c2, np.zeros(len(S3) + len(S4))]


if __name__ == "__main__":
    import head; h = head.build(P); S, c = strands(h, n=200, per=18); assert np.isfinite(S).all() and 0 < c.mean() < .5; print(S.shape, round(float(c.mean()), 3))
