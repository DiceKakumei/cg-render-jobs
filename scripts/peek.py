"""手元で形だけ見る簡易の絵(Blender不要)。面を細かい点にして奥行きを比べるだけ。 python peek.py 保存先 [head_a|head_b]"""
import numpy as np
from PIL import Image


def tris(F): return np.array([t for f in F for t in ((f[0], f[1], f[2]),) + (((f[0], f[2], f[3]),) if len(f) == 4 else ())])


def max_edge(t): return np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1)


def shot(parts, yaw=0, pitch=0, at=(0, -.02, 1.685), px=.00045, size=(620, 760), light=(-.55, .8, .75), dist=2.2, sh=0., flat=False):
    """yaw=正で顔の左側(+X)から見る。light=(右, 手前, 上)"""
    a, b = np.radians(yaw), np.radians(pitch); f = np.array((-np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b))); rt = np.array((np.cos(a), np.sin(a), 0)); up = np.cross(rt, f)
    L = light[0] * rt - light[1] * f + light[2] * up; L /= np.linalg.norm(L); W, H = size; zb = np.full(W * H, 1e9); im = np.tile(np.array((205, 209, 212), float), (W * H, 1))
    for V, F, col in parts:
        T0 = tris(F); fn = np.cross(V[T0[:, 1]] - V[T0[:, 0]], V[T0[:, 2]] - V[T0[:, 0]]); N = np.zeros_like(V)
        for i in range(3): np.add.at(N, T0[:, i], fn)
        N /= np.linalg.norm(N, axis=1)[:, None] + 1e-15; C = np.broadcast_to(np.asarray(col, float), V.shape); ed = max_edge(V[T0]) / px; kk = np.clip(np.ceil(ed * 1.5), 2, 60).astype(int); kk = 2 ** np.ceil(np.log2(kk)).astype(int)
        for k in np.unique(kk):
            T = T0[kk == k]; bc = np.array([(1 - (i + j) / k, i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]); mix = lambda A: np.einsum('kb,tbd->tkd', bc, A[T]).reshape(-1, 3)
            p, n, q = mix(V) - at, mix(N), mix(C); d = p @ f; s = dist / (dist + d); x = np.round(W / 2 + p @ rt * s / px).astype(int); y = np.round(H / 2 - p @ up * s / px + sh).astype(int)
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H); i, d, n, q = (y * W + x)[ok], d[ok], n[ok], q[ok]; o = np.argsort(-d); i, d, n, q = i[o], d[o], n[o], q[o]
            g = 1. if flat else (.28 + .72 * np.clip(n @ L, 0, 1) + .10 * np.clip(n @ -f, 0, 1))[:, None]; near = d < zb[i]; im[i[near]] = (q * g)[near] * 255; zb[i[near]] = d[near]
    return Image.fromarray(np.clip(im, 0, 255).astype('u1').reshape(H, W, 3))


def row(ims):
    o = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims))); x = 0
    for i in ims: o.paste(i, (x, 0)); x += i.width
    return o


def parts(h):
    import head as M
    g = h["reg"]; sk = np.array((.80, .70, .64)); col = sk * (1 - .45 * g["lip"][:, None] * (0, .6, .5)) * (1 - .6 * np.clip(g["inner"], 0, 1))[:, None]; o = [(h["V"], h["F"], col), (*M.ears(h), sk)]
    E, Cn = M.eye(); r = np.hypot(E[0][:, 0], E[0][:, 2]); ec = np.where((r < M.IR)[:, None], np.where((r < .0022)[:, None], .03, .30) * np.ones(3), .9)
    for s in (1, -1): o.append((E[0] + h["eye"] * (s, 1, 1), E[1], ec))
    for up in (1, 0):
        for (V, F), c in zip(M.teeth(bool(up)), ((.93, .90, .82), (.75, .42, .42))): V = M.warp(h["P"], V); o.append((V if up else M.jaw_move(V, h["e"]["jaw"]), F, c))
    V, F = M.tongue(); return o + [(M.jaw_move(M.warp(h["P"], V), h["e"]["jaw"]), F, (.78, .42, .42))]


if __name__ == "__main__":
    import sys, head
    out = sys.argv[1]; P = __import__(sys.argv[2]).P if len(sys.argv) > 2 else {}; b = head.build(P); print(head.check(b))
    row([shot(parts(b), y) for y in (0, 40, 90)]).save(out + "/neutral.png")
    row([shot(parts(head.build(P, e)), 12, px=.0006, size=(420, 520)) for e in head.KEYS.values()]).save(out + "/expr.png")
