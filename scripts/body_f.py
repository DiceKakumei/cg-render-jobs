"""大人の女性の素体(168cm、ヒールで+4.5cm。B の体格)。組み方・面の数・首の輪の点の数・骨53本の名前と親子は body.py と同じ。
形の表は男性と同じ関節位置の「共通の空間」で書き、最後に warp で女性の寸法へ写す。重みは unwarp で共通の空間へ戻して rig.weights をそのまま使う。
服も共通の空間で作って warp すれば、そのまま着せられる。寸法を変えるときは build(joints=...) に高さと腕の節目を渡す。"""
import numpy as np
import body
# 節目: 共通の空間 → 女性の実寸(m)。Z=足首 膝 股関節 腰 肩 首の上 頭頂 / X=肩 肘 手首 指先
Z = [(0, 0), (.082, .073), (.500, .470), (.930, .885), (1.080, 1.022), (1.440, 1.345), (1.592, 1.488), (1.800, 1.680)]
X = [(0, 0), (.175, .150), (.465, .412), (.735, .657), (.925, .828)]
LIFT = .045                                                     # ヒールで上がる高さ。足は休止姿勢から傾けておく(足首の骨の高さも上がる)
TORSO = [(.912, .190, -.092, .124), (.945, .194, -.096, .125), (.985, .180, -.092, .108), (1.030, .156, -.088, .092), (1.080, .134, -.084, .080), (1.135, .126, -.084, .080), (1.190, .143, -.098, .092),
         (1.245, .149, -.102, .098), (1.300, .152, -.102, .101), (1.350, .158, -.100, .105), (1.402, .163, -.090, .104), (1.447, .158, -.068, .095, 0, .024), (1.482, .110, -.048, .078, 0, .010), (1.502, .070, -.039, .068)]
NECK = [(1.518, .0580, -.044, .062), (1.540, .0545, -.049, .056), (1.570, .0535, -.054, .051), (1.592, .0530, -.056, .049)]
ARM = [(x, u * k, d * k, w * k, o) for (x, u, d, w, o), k in zip(body.ARM, (.86, .82, .80, .79, .79, .80, .81, .82, .82, .81, .80, .81, .83, .85, .86))]
LEG = [(.868, .092, .0880, -.092, .114), (.845, .092, .0900, -.091, .106), (.815, .092, .0905, -.090, .097), (.750, .092, .0880, -.087, .088), (.680, .092, .0810, -.081, .077), (.610, .091, .0710, -.072, .066), (.560, .090, .0630, -.063, .058), (.532, .090, .0595, -.059, .054),
       (.500, .090, .0575, -.056, .051), (.468, .090, .0560, -.049, .053), (.430, .091, .0570, -.041, .062), (.375, .092, .0595, -.035, .071), (.320, .092, .0570, -.030, .070), (.255, .092, .0480, -.023, .062), (.190, .092, .0390, -.017, .053), (.135, .092, .0345, -.013, .050), (.100, .092, .0355, -.016, .053)]
FOOT = [(.020 + (y - .020) * .915, z, a, cx, hw, u, d) for y, z, a, cx, hw, u, d in body.FOOT]
MUSCLE = [((.212, .004, 1.492), (.050, .055, .040), 5), ((.097, -.105, 1.272), (.066, .080, .060), 62), ((.097, -.110, 1.252), (.058, .075, .042), 20), ((.094, -.100, 1.335), (.066, .075, .056), 13), ((.088, -.050, 1.474), (.070, .035, .008), 5), ((.072, -.045, 1.494), (.036, .030, .010), -4),
          ((.085, .110, 1.365), (.045, .050, .060), 3), ((0, .095, 1.22), (.016, .060, .180), -5), ((.082, .120, .905), (.060, .055, .062), 13), ((0, -.085, 1.10), (.012, .050, .100), -1.5), ((.160, 0, .945), (.040, .070, .060), 4),
          ((.150, -.030, .720), (.035, .060, .110), 4), ((.090, -.055, .500), (.024, .030, .026), 3), ((.066, .064, .365), (.030, .040, .065), 5), ((.118, .060, .380), (.028, .040, .058), 4)]


def smooth(k):
    """節目を通る、折れない単調な写し(PCHIPと同じ傾きの決め方)。逆写しは細かい表から引く"""
    x, y = np.array(k, float).T; h = np.diff(x); s = np.diff(y) / h; d = np.concatenate([[s[0]], 2 / (1 / s[:-1] + 1 / s[1:]), [s[-1]]])
    def f(t):
        t = np.asarray(t, float); i = np.clip(np.searchsorted(x, t) - 1, 0, len(h) - 1); u = (t - x[i]) / h[i]; c = np.clip(u, 0, 1)
        q = y[i] * (1 + 2 * c) * (1 - c) ** 2 + h[i] * d[i] * c * (1 - c) ** 2 + y[i + 1] * c * c * (3 - 2 * c) + h[i] * d[i + 1] * c * c * (c - 1); return q + (u - c) * h[i] * np.where(u > 1, d[i + 1], d[i])
    g = np.linspace(x[0] - .3, x[-1] + .3, 20001); return f, lambda v: np.interp(v, f(g), g)


def warps(z=Z, x=X, hand=.90, ay=.006, az=1.436, lift=LIFT, flat=False):
    """flat=True: 足先でも一様に持ち上げる(ズボンの裾用)"""
    fz, iz = smooth(z); fx, ix = smooth(x); sm = lambda t: (lambda c: c * c * (3 - 2 * c))(np.clip(t, 0, 1)); G = (lambda y, h: np.ones_like(h)) if flat else (lambda y, h: np.maximum(sm((h - .10) / .12), sm((y + .095) / .13))); k = lambda a: 1 - (1 - hand) * np.clip((a - .62) / .10, 0, 1)
    def warp(P):
        P = np.array(P, float); a = np.abs(P[:, 0]); q = k(a); return np.stack([np.sign(P[:, 0]) * fx(a), ay + (P[:, 1] - ay) * q, fz(az + (P[:, 2] - az) * q) + lift * G(P[:, 1], P[:, 2])], 1)
    def unwarp(P):
        P = np.array(P, float); a = ix(np.abs(P[:, 0])); q = k(a); y = ay + (P[:, 1] - ay) / q; h = P[:, 2].copy()
        for _ in range(40): h = az + (iz(P[:, 2] - lift * G(y, h)) - az) / q
        return np.stack([np.sign(P[:, 0]) * a, y, h], 1)
    return warp, unwarp


def build(girth=1.0, joints=None):
    """joints=dict(z=[(共通, 実寸)..], x=[..])。J と FINGERS は共通の空間のまま(実際の関節は rig.bones(m) か骨組みから読む)"""
    w, u = warps(**(joints or {})); m = body.build(girth, TORSO=TORSO, NECK=NECK, ARM=ARM, LEG=LEG, FOOT=FOOT, toe_tip=(.100, -.169, .014)); m.update(V=w(m["V"]), warp=w, unwarp=u, flat=warps(**(joints or {}), flat=True), muscle=MUSCLE); return m


def check(m): return body.check(m, (1.60, 1.72), (.22, .26), (.155, .185))


def girths(m):
    """布のメジャーで測った周り(cm)。細分化の代わりに四角を等分して起伏を足す"""
    V, F = m["V"], [f for f in m["F"] if all(m["lab"][i][0] in "TCL" for i in f)]; u = np.linspace(0, 1, 13); a, b = (x.ravel() for x in np.meshgrid(u, u)); w = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1); P = np.concatenate([w @ V[list(f)] for f in F]); N = []
    for f in F: n = np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[1]]); N.append(np.repeat((n / np.linalg.norm(n))[None], len(w), 0))
    P = body.sculpt(P, np.concatenate(N), m=m); out = {}
    for k, z0, z1, pick in (("under", 1.150, 1.170, min), ("top", 1.20, 1.30, max), ("waist", 1.04, 1.13, min), ("hip", .88, .98, max)):
        g = []
        for z in np.arange(z0, z1 + 1e-6, .01):
            q = P[abs(P[:, 2] - z) < .008][:, :2]; c = [q[q[:, 0].argmin()]]                     # 凸包(ギフト包装)の長さ
            while len(c) < 2 or not np.allclose(c[0], c[-1]):
                d = q - c[-1]; d = d[np.linalg.norm(d, axis=1) > 1e-9]; n = d[0]
                for e in d:
                    k_ = n[0] * e[1] - n[1] * e[0]
                    if k_ < -1e-15 or abs(k_) <= 1e-15 and e @ e > n @ n: n = e
                c.append(c[-1] + n)
                if len(c) > 500: break
            g.append(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() * 100)
        out[k] = round(float(pick(g)), 1)
    return out


if __name__ == "__main__":
    import rig
    m = build(); print(check(m)); P = m["V"]; assert np.abs(m["warp"](m["unwarp"](P)) - P).max() < 2e-5
    a, b = rig.bones(body.build()), rig.bones(m); assert [(x[0], x[3]) for x in a] == [(x[0], x[3]) for x in b] and len(b) == 53
    s = sum(rig.weights(P, m).values()); assert np.allclose(s, 1, atol=1e-6); c = [i for i, l in enumerate(m["lab"]) if l == ("T", 17)]; assert len(c) == 16
    print("周りcm", girths(m)); print("首の上の輪", len(c), "点, 高さ", round(float(P[c, 2].mean()), 4), "半幅", round(float(P[c, 0].max()), 4))
