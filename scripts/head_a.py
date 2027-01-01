"""A(電気)の顔立ち・髪・色"""
import json, pathlib
import numpy as np
import hair
P = json.loads((pathlib.Path(__file__).parent / "head_a_shape.json").read_text())
LOOK = dict(skin=(.50, .285, .185), blush=(.50, .20, .13), shade=(.25, .14, .10), lip=(.42, .175, .15), beard=.55, iris=((.060, .028, .014), (.022, .010, .006)), brow_col=(.010, .008, .007), under=.22,
            brow_line=[(.0105, 1.6890, .0062), (.0180, 1.6918, .0080), (.0300, 1.6968, .0076), (.0400, 1.7000, .0058), (.0475, 1.6992, .0036), (.0530, 1.6962, .0016)], brow_n=520, brow_len=.0080)
EDGE = np.array([(-.13, 1.749), (-.098, 1.749), (-.080, 1.742), (-.056, 1.722), (-.040, 1.690), (-.034, 1.657), (-.016, 1.655), (-.010, 1.690), (0, 1.702), (.020, 1.700), (.030, 1.680), (.036, 1.640), (.050, 1.612), (.10, 1.606)])   # 生え際 (y, z)
LOOK["edge"] = EDGE
PART = -.026                                                         # 分け目のx


def zones(p):
    x, y, z = p.T; top = np.clip((z - 1.728) / .025, 0, 1); front = np.clip((-y - .035) / .03, 0, 1) * np.clip((z - 1.725) / .015, 0, 1); back = np.clip((y - .025) / .03, 0, 1); return top, front, back


CAP = np.array([(1.60, .004), (1.64, .007), (1.68, .011), (1.72, .017), (1.76, .022), (1.80, .028), (1.84, .030)])   # 高さzごとの髪の厚み


def flow(p):
    x, y, z = p.T; top, front, back = zones(p); s = np.tanh((x - PART) / .012); o = np.ones(len(p)); out = np.clip((np.abs(x) - .036) / .025, 0, 1)
    side = np.stack([.05 * np.sign(x), .62 * o, -.78 * o], 1); up = np.stack([.50 * s, .80 * o, .0 * o], 1); fr = np.stack([.85 * s * (1 - .7 * out), .50 - .35 * out, .12 - 1.1 * out], 1); bk = np.stack([.0 * o, .15 * o, -1. * o], 1)
    d = side * (1 - top)[:, None] + up * top[:, None]; d = d * (1 - back * (1 - .6 * top))[:, None] + bk * (back * (1 - .6 * top))[:, None]; return hair.U(d * (1 - front)[:, None] + fr * front[:, None])


def strands(h, seed=5, n=1500, per=64):
    """返り値 (毛, 金色の割合)"""
    g = np.random.default_rng(seed); sk = hair.Skull(h["V"], h["F"]); p, nn = sk.roots(n, lambda q: q[:, 2] > np.interp(q[:, 1], *EDGE.T), g); top, front, back = zones(p); R = lambda a, b: g.uniform(a, b, n)
    low = np.clip((1.67 - p[:, 2]) / .05, 0, 1); L = .044 + .030 * top + .030 * front + .006 * back - .020 * low; L = np.where((p[:, 1] < .004) & (p[:, 2] < 1.705), .024, L) * R(.75, 1.2)
    u = g.random(n) ** .75; jit = hair.U(g.normal(0, 1, (n, 3))); lift = .35 + .6 * top + .8 * front * R(.6, 1.2); grav = .10 + .16 * front + .06 * top
    G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + jit * (.20 + .18 * top)[:, None]), L, lift, grav, lambda q: (.12 + .88 * u) * np.interp(q[:, 2], *CAP.T), flick=np.where(g.random(n) < .3, R(0, .010), 0) * (1 - low)); x = p[:, 0]; k = g.random(n)
    gold = (front > .5) & (u > .35) & (((x > -.022) & (k < .55)) | ((x < -.040) & (k < .75))); gold |= (k > .985) & (p[:, 1] > -.03); S, own = hair.strands(G, nn, per, R(.0028, .0050), g, taper=.20, frizz=.0012, stray=.04, lenj=.35); return S, (gold * R(.75, 1.))[own]


if __name__ == "__main__":
    import head; h = head.build(P); S, c = strands(h, n=200, per=18); assert np.isfinite(S).all() and 0 < c.mean() < .5; print(S.shape, round(float(c.mean()), 3))
