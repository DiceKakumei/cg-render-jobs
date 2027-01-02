"""細かいがれきの形と散らし方(numpy だけ。python debris.py で自己検査)。単位m。
石=平面で割った、角のとがった多面体。全部まとめて1つのメッシュにする(置いたあとは動かない)。"""
import math, os, sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fracture as fr


def grid(n):
    """立方体の面を n×n に分けた向き -> (単位の向き(K,3), 四角の面)。外向き"""
    V, Q, I = [], [], {}
    def idx(p):
        k = tuple(np.round(p, 6))
        if k not in I: I[k] = len(V); V.append(p / np.linalg.norm(p))
        return I[k]
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for s in (-1., 1.):
            for i in range(n):
                for j in range(n):
                    q = []
                    for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)): p = np.zeros(3); p[ax] = s; p[b] = 2 * u / n - 1; p[c] = 2 * v / n - 1; q.append(idx(p))
                    Q.append(q if s > 0 else q[::-1])
    return np.array(V), np.array(Q)


def tri(Q): Q = np.asarray(Q); return Q if Q.shape[1] == 3 else np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def chunk(r, cuts, nicks=0):
    """割れたコンクリートの欠片(いちばん長い所=1)。箱を平面で切っていくので、面は平ら、角はとがる。半分は塊、残りは平たい欠片と、とがった形"""
    k = r.random(); S = fr.box(-(d := np.array([1., *((r.uniform(.6, .95), r.uniform(.45, .8)) if k < .5 else (r.uniform(.5, .9), r.uniform(.14, .30)) if k < .8 else (r.uniform(.35, .55), r.uniform(.25, .45)))]) / 2), d, 'm')
    for i in range(cuts + nicks):                                              # nicks=ふちの浅い欠け
        n = r.normal(size=3); n /= np.linalg.norm(n); s = max((f[:, :3] @ n).max() for f, _ in S); S = fr.clip_solid(S, n, s * (r.uniform(.45, .85) if i < cuts else r.uniform(.84, .95)), 'm') or S
    V, Q, n = [], [], 0
    for f, _ in S: V.append(f[:, :3]); Q += [(n, n + j, n + j + 1) for j in range(1, len(f) - 1)]; n += len(f)
    V = np.concatenate(V); V = V - (V.max(0) + V.min(0)) / 2; return V / np.ptp(V, 0).max(), np.array(Q)


def soft(A, s):
    """ガウスぼかし(s=升の数)"""
    fx, fy = np.fft.fftfreq(A.shape[0])[:, None], np.fft.rfftfreq(A.shape[1])[None]; return np.fft.irfft2(np.fft.rfft2(A) * np.exp(-2 * (math.pi * s) ** 2 * (fx ** 2 + fy ** 2)), A.shape)


_L = np.random.default_rng(5).random((32, 32, 32))


def noise3(P, size):
    """立体のむら(-1〜1)。向きの偏りが無いので、急な斜面でも縦の筋にならない"""
    q = np.asarray(P) / size; i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); out = 0.
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): out = out + _L[(i[..., 0] + a) % 32, (i[..., 1] + b) % 32, (i[..., 2] + c) % 32] * abs(1 - a - f[..., 0]) * abs(1 - b - f[..., 1]) * abs(1 - c - f[..., 2])
    return out * 2 - 1


def bent(r, seg, th, k):
    """曲がった細い棒(長さ1、太さ th)"""
    p, d, P = np.zeros(3), np.array([1., 0, 0]), []
    for _ in range(seg + 1): P.append(p); p = p + d / seg; d = d + r.normal(0, k, 3) * (1, 1, .4); d /= np.linalg.norm(d)
    P = np.array(P) - np.mean(P, 0); o = np.array([(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]) * th / 2; V = (P[:, None] + o).reshape(-1, 3); Q = [[i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j] for i in range(seg) for j in range(4)] + [[3, 2, 1, 0], [seg * 4 + j for j in range(4)]]; return V, np.array(Q)


def sizes(r, n, lo, hi, p=2.3):
    """小さい物ほど多い大きさの列(個数が 大きさ^-p に比例)"""
    u = r.random(n); a, b = lo ** (1 - p), hi ** (1 - p); return (a + u * (b - a)) ** (1 / (1 - p))


def turn(q):
    """四元数の列 -> 回転行列の列"""
    w, x, y, z = (q / np.linalg.norm(q, axis=1)[:, None]).T; return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1), np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def lay(r, n, tilt=.12):
    """平たい物を、面の法線 n に沿って寝かせる回転(少し傾ける)"""
    z = n + r.normal(0, tilt, n.shape); z /= np.linalg.norm(z, axis=1)[:, None]; a = r.normal(size=n.shape); x = np.cross(a, z); x /= np.linalg.norm(x, axis=1)[:, None]; return np.stack([x, np.cross(z, x), z], -1)


def merge(T, k, R, s, p):
    """型 T[k] を 回転 R・大きさ s・位置 p で並べて1つに -> (頂点, 三角の面)"""
    V, Q, n = [], [], 0; T = [(v, tri(q)) for v, q in T]
    for j, (v, q) in enumerate(T):
        i = np.flatnonzero(k == j)
        if len(i): V.append((np.einsum('nab,vb->nva', R[i], v) * s[i, None, None] + p[i, None]).reshape(-1, 3)); Q.append((q[None] + (np.arange(len(i)) * len(v))[:, None, None] + n).reshape(-1, 3)); n += len(i) * len(v)
    return np.concatenate(V), np.concatenate(Q)


def test():
    r = np.random.default_rng(1)
    for n in (2, 4, 9):
        V, Q = chunk(r, n, 2); w = np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]]); ok = np.linalg.norm(w, axis=1) > 1e-6; assert len(Q) < 80 and abs(np.ptp(V, 0).max() - 1) < 1e-9 and ((w[ok] * (V[Q].mean(1) - V.mean(0))[ok]).sum(1) > 0).all(), '面の向き'
    N = noise3(r.uniform(-9, 9, (9000, 3)), .7); assert abs(N.mean()) < .1 and .2 < N.std() < .5; A = np.zeros((40, 50)); A[20, 20] = 1; assert abs(soft(A, 2.).sum() - 1) < 1e-9
    s = sizes(r, 20000, .02, .4); assert s.min() >= .02 and s.max() <= .4 and (s < .05).mean() > .6 and .002 < (s > .2).mean() < .1, (s < .05).mean()
    V, Q = merge([(B := grid(1)), grid(2)], np.array([0, 1, 0]), turn(r.normal(size=(3, 4))), np.array([.1, .2, .3]), np.array([[0, 0, 0], [5, 0, 0], [9, 0, 0.]])); assert len(Q) == 72 and len(V) == 8 + 26 + 8 and Q.max() == len(V) - 1 and abs(V[8:16, 0] - 9).max() < .35 and len(B[1]) == 6
    L = lay(r, np.tile([0, 0, 1.], (50, 1)), .05); assert (L[:, 2, 2] > .9).all() and np.allclose(np.linalg.det(L), 1); print('debris OK 5cm未満の割合', round((s < .05).mean(), 2))


if __name__ == '__main__': test()
