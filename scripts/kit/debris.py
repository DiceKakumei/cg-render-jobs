"""細かいがれきの形と散らし方(numpy だけ。python debris.py で自己検査)。単位m。
石=割れ面の平らな凸の形に、欠けとざらつきを足した物。全部まとめて1つのメッシュにする(置いたあとは動かない)。"""
import math
import numpy as np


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


def stone(r, n, rough=.05, flat=None):
    """割れた石1つ(いちばん長い所がおよそ1)。平面で切った形なので面と角が立つ"""
    D, Q = grid(n); a = np.array(flat or sorted(r.uniform(.45, 1., 3))[::-1]); N = r.normal(size=(9, 3)); N /= np.linalg.norm(N, axis=1)[:, None]; N = np.concatenate([N, np.eye(3), -np.eye(3)]); d = np.concatenate([r.uniform(.62, 1., 9), np.full(6, .8)]); c = D @ N.T; R = np.where(c > .05, d / np.maximum(c, .05), 9.).min(1) * (1 + r.normal(0, rough, len(D))); V = D * R[:, None] * a; return V / np.ptp(V, 0).max(), Q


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
    """型 T[k] を 回転 R・大きさ s・位置 p で並べて1つに -> (頂点, 四角の面)"""
    V, Q, n = [], [], 0
    for j, (v, q) in enumerate(T):
        i = np.flatnonzero(k == j)
        if len(i): V.append((np.einsum('nab,vb->nva', R[i], v) * s[i, None, None] + p[i, None]).reshape(-1, 3)); Q.append((q[None] + (np.arange(len(i)) * len(v))[:, None, None] + n).reshape(-1, 4)); n += len(i) * len(v)
    return np.concatenate(V), np.concatenate(Q)


def test():
    r = np.random.default_rng(1)
    for n, f in ((1, 6), (2, 24), (3, 54)):
        V, Q = stone(r, n); c = V[Q].mean(1); w = np.cross(V[Q[:, 1]] - V[Q[:, 0]], V[Q[:, 2]] - V[Q[:, 0]]); assert len(Q) == f and abs(np.ptp(V, 0).max() - 1) < 1e-9 and ((w * c).sum(1) > 0).mean() > .9, '面の向き'
    s = sizes(r, 20000, .02, .4); assert s.min() >= .02 and s.max() <= .4 and (s < .05).mean() > .6 and .002 < (s > .2).mean() < .1, (s < .05).mean()
    V, Q = merge([stone(r, 1), stone(r, 2)], np.array([0, 1, 0]), turn(r.normal(size=(3, 4))), np.array([.1, .2, .3]), np.array([[0, 0, 0], [5, 0, 0], [9, 0, 0.]])); assert len(Q) == 36 and len(V) == 8 + 26 + 8 and Q.max() == len(V) - 1 and abs(V[8:16, 0] - 9).max() < .35
    L = lay(r, np.tile([0, 0, 1.], (50, 1)), .05); assert (L[:, 2, 2] > .9).all() and np.allclose(np.linalg.det(L), 1); print('debris OK 5cm未満の割合', round((s < .05).mean(), 2))


if __name__ == '__main__': test()
