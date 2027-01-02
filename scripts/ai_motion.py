"""Kimodo(文章→体の動き .npz)と Handcraft(指の動き hands.glb)を、cg_retarget の Rig で使えるようにする。
体: c = load_kimodo(path) は load_clip と同じ Clip を返す。指: h = Hands(glb, R); h.apply(W, P, 時間割の fingers, 区間の頭からの秒)
Handcraft: https://github.com/kevintngo/handcraft (MIT)。軸の合わせ方は同 retarget/adapter.js と同じ。"""
import json, math, struct
import numpy as np
from mathutils import Vector, Quaternion, Matrix
import cg_retarget as T
import cg_hands as H

DIGITS = ("index", "middle", "ring", "pinky", "thumb")


def _soma():
    """SOMA 77関節の (名前, 親の番号)。順番は kimodo/skeleton/definitions.py の SOMASkeleton77"""
    names = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye"]
    par = [None, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6]
    for s in ("Left", "Right"):
        k = len(names)
        names += [s + "Shoulder", s + "Arm", s + "ForeArm", s + "Hand"]; par += [3, k, k + 1, k + 2]
        for f, n in (("Thumb", 3), ("Index", 4), ("Middle", 4), ("Ring", 4), ("Pinky", 4)):
            for i in range(n + 1):
                par.append(k + 3 if i == 0 else len(names) - 1)
                names.append(f"{s}Hand{f}{i + 1 if i < n else 'End'}")
    for s in ("Left", "Right"):
        k = len(names)
        names += [s + x for x in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")]; par += [0, k, k + 1, k + 2, k + 3]
    return names, par


SOMA, PARENT = _soma()
# {Mixamoの骨: SOMAの関節}。SOMAの Index1〜Pinky1 は手のひらの中の骨なので、1つずらす
NAMES = dict(Hips="Hips", Spine="Spine1", Spine2="Chest", Neck="Neck1", Head="Head")
for _s in ("Left", "Right"):
    for _a, _b in dict(Shoulder="Shoulder", Arm="Arm", ForeArm="ForeArm", Hand="Hand", UpLeg="Leg", Leg="Shin", Foot="Foot", ToeBase="ToeBase").items():
        NAMES[_s + _a] = _s + _b
    for _i in (1, 2, 3):
        NAMES[f"{_s}HandThumb{_i}"] = f"{_s}HandThumb{_i}"
        for _f in ("Index", "Middle", "Ring", "Pinky"): NAMES[f"{_s}Hand{_f}{_i}"] = f"{_s}Hand{_f}{_i + 1}"


def kimodo_arrays(path):
    """(世界回転 [T,77,3,3], 位置 [T,77,3], 休止(Tポーズ)の位置 [77,3])。Blenderの向き(前=-Y、上=+Z)・m"""
    d = np.load(path)
    R, p = d["global_rot_mats"].astype(float), d["posed_joints"].astype(float)
    if p.shape[1] != 77: raise ValueError(f"{path}: 77関節のnpzではない({p.shape[1]}関節)")
    C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    R, p = C @ R @ C.T, p @ C.T
    rest = np.zeros((77, 3))
    for j, a in enumerate(PARENT):
        if a is not None: rest[j] = rest[a] + np.einsum("tji,tj->ti", R[:, a], p[:, j] - p[:, a]).mean(0)
    feet = [SOMA.index("LeftFoot"), SOMA.index("RightFoot")]
    down = d["foot_contacts"][:, [0, 3]] > .5   # かかとが床に着いているコマの足首の高さ=立っているときの高さ
    z = p[:, feet, 2]
    rest[:, 2] += (np.median(z[down]) if down.any() else z.min()) - rest[feet, 2].mean()
    return R, p, rest


def load_kimodo(path, fps=30):
    R, p, rest = kimodo_arrays(path)
    ix = {k: SOMA.index(v) for k, v in NAMES.items()}
    foot = {"L": ix["LeftFoot"], "R": ix["RightFoot"]}
    frames = [dict(q={k: Matrix(R[t, j].tolist()).to_quaternion() for k, j in ix.items()}, hips=Vector(p[t, 0] - rest[0]),
                   ankle={s: float(p[t, j, 2] - rest[j, 2]) for s, j in foot.items()}) for t in range(len(p))]
    return T.Clip(fps, frames, dict(pos={k: Vector(rest[j]) for k, j in ix.items()}))


def arms_out(R, W, P, deg):
    """下ろした腕を外へ開く(厚い上着に手がめり込むのを防ぐ)。真下で最大、水平より上では0"""
    for s, side in (("L", -1), ("R", 1)):
        down = max(0.0, -(P["hand." + s] - P["upper_arm." + s]).normalized().z)
        H.turn(R, W, P, "upper_arm." + s, Quaternion((0, 1, 0), side * np.radians(deg) * down))


ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
PART = {**{f"{b}.{d}": f"{k}.{d}" for d in "LR" for k, bs in (("foot", ("foot", "toe")), ("leg", ("thigh", "shin")), ("hand", ("hand", *(f"{f}{i}" for f in DIGITS for i in (1, 2, 3))))) for b in bs}, "hips": "trunk", "spine": "trunk", "chest": "trunk"}


class Shell:
    """床・体との当たりを測るための表面の点。X=休止の位置[n,3]、G={骨: 重み[n]}"""
    def __init__(s, X, G, R):
        al = {"forearm_tw": "forearm", "upper_arm_sw": "upper_arm", "thigh_sw": "thigh", "hem_f": "thigh", "hem_b": "thigh"}; D = {}
        for n, w in G.items(): a, _, d = n.partition("."); n = f"{al.get(a, a)}.{d}" if d else n; D[n] = D.get(n, 0) + w
        N = [n for n in D if n in R.head and n in R.parent]; w = np.stack([np.broadcast_to(D[n], len(X)) for n in N], 1); ok = w.sum(1) > .9; X, w = X[ok], w[ok] / w[ok].sum(1, keepdims=True)
        top = np.array([PART.get(N[j], "") for j in w.argmax(1)]); kn = R.head["shin.L"].z; k = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3), -1).reshape(-1, 3); k = k / np.maximum(1, np.linalg.norm(k, axis=1))[:, None]; s.sets = {}
        for p in sorted(set(top) - {""}):
            i = np.nonzero((top == p) & (~np.char.startswith(top, "leg") | (abs(X[:, 2] - kn - .02) < .17)))[0]; ax, h = dict(foot=(1, .03), hand=(0, .02)).get(p[:4], (2, .04)); b = np.round(X[i, ax] / h); i = np.unique(np.concatenate([i[b == q][(X[i[b == q]] @ k.T).argmax(0)] for q in np.unique(b)])); u = w[i].max(0) > 1e-3; s.sets[p] = X[i], [n for n, q in zip(N, u) if q], w[i][:, u]      # 輪切りごとに、26方向のいちばん外の点だけ
        s.maps = [s._map(X[np.isin(top, ("trunk", "leg.L", "leg.R"))], "hips", (0., .006), .80, 1.08), s._map(X[top == "trunk"], "chest", (0., .006), 1.08, 1.40)] + [s._map(X[top == "leg." + d], "thigh." + d, tuple(R.head["thigh." + d])[:2], kn + .04, .88) for d in "LR"] + [s._map(X[top == "leg." + d], "shin." + d, tuple(R.head["shin." + d])[:2], kn - .30, kn + .04) for d in "LR"]

    def _map(s, X, bone, c, a, b):
        """骨の軸のまわりの、向き・高さごとのいちばん外の半径"""
        q = X[:, :2] - c; r = np.hypot(*q.T); nz = int((b - a) / .025) + 1; M = np.zeros((nz, 36)); i, j = np.round((X[:, 2] - a) / .025).astype(int), np.round(np.arctan2(q[:, 1], q[:, 0]) / (np.pi / 18)).astype(int) % 36; on = (i >= 0) & (i < nz); np.maximum.at(M, (i[on], j[on]), r[on])
        for _ in range(12): M = np.where(M > 0, M, np.maximum.reduce([np.roll(M, 1, 1), np.roll(M, -1, 1), np.r_[M[1:], M[-1:]], np.r_[M[:1], M[:-1]]]) * (M == 0))
        return bone, np.array(c), a, b, M

    def put(s, p, R, W, P):
        X, N, w = s.sets[p]; return sum(w[:, j, None] * ((X - np.array(R.head[n])) @ np.array(W[n].to_matrix()).T + np.array(P[n])) for j, n in enumerate(N))

    def push(s, R, W, P, q, gap=.006):
        """点qのうち体にいちばん深く入った点を、外へ出す向きと量"""
        best = np.zeros(3)
        for bone, c, a, b, M in s.maps:
            m = np.array(W[bone].to_matrix()); x = (q - np.array(P[bone])) @ m + np.array(R.head[bone]); h = x[:, :2] - c; r = np.hypot(*h.T) + 1e-9; z = (x[:, 2] - a) / .025; t = np.arctan2(h[:, 1], h[:, 0]) / (np.pi / 18); i, j = np.clip(np.floor(z).astype(int), 0, len(M) - 2), np.floor(t).astype(int); u, v = np.clip(z - i, 0, 1), t - j
            rad = (1 - u) * ((1 - v) * M[i, j % 36] + v * M[i, (j + 1) % 36]) + u * ((1 - v) * M[i + 1, j % 36] + v * M[i + 1, (j + 1) % 36]); d = np.where((x[:, 2] > a) & (x[:, 2] < b), rad + gap - r, 0.); k = int(d.argmax())
            if d[k] > np.linalg.norm(best): best = m @ np.array((*(h[k] / r[k] * d[k]), 0.))
        return best


def shell(obs, R):
    """骨につないだ物体(休止の形)から Shell を作る"""
    X, G, n = [], {}, 0
    for o in obs:
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); X.append(v.reshape(-1, 3)); nm = [g.name for g in o.vertex_groups]
        for i, q in enumerate(o.data.vertices, n):
            for g in q.groups:
                if nm[g.group][0] != "_": G.setdefault(nm[g.group], []).append((i, g.weight))
        n += len(X[-1])
    for k, a in G.items(): w = np.zeros(n); i, v = zip(*a); w[list(i)] = v; G[k] = w
    return Shell(np.concatenate(X), G, R)


def _wide(x, n=3):
    """山をけずらずにならす(前後nコマのいちばん大きい値→平均。+と-は別々に)"""
    f = lambda x: np.convolve(np.pad([x[max(0, i - n):i + n + 1].max() for i in range(len(x))], n, "edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid"); return f(np.maximum(x, 0)) - f(np.maximum(-x, 0))


def between(X, K):
    """止まっている区間 K=[(頭, 終わり)] の値はそのまま、その間は前と次の値をなめらかにつなぐ"""
    X = X.copy(); E = [None, *K, None]
    for a, b in zip(E, E[1:]):
        i, j = a[1] if a else 0, b[0] if b else len(X) - 1; x, y = X[i if a else j].copy(), X[j if b else i].copy()
        X[i:j + 1] = (x + (y - x) * ss(np.linspace(0, 1, j - i + 1))[:, None]) if a or b else 0.
    return X


def runs(on):
    """真が続く区間 [(頭, 終わり)]"""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(on, int), 0])); return [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2])]


class Ground:
    """1本の動きの、床と体への当たりの直し。全コマを先に見て、コマごとの補正(腰の上下・足首・ひざ・手首)を表にし、apply で当てる。床=リグの z0。
    足: 止まっている間は床の同じ点に置く。ひざ・胴・手: 床に沈む分だけ上げる。手は胴・腰の袋・ももの外へ出す"""
    def __init__(s, R, sh, clip, fingers=lambda W, P, t: None):
        s.R, s.sh, s.fps = R, sh, clip.fps; Q = []
        for f in clip.frames:
            W, hips, P = R.pose(clip, f); fingers(W, P, len(Q) / clip.fps); Q.append((W, P))
        way = lambda W, P: (*P["hips"], *(W["hips"] @ Vector((0, -1, 0))), *H.grip_at(R, W, P, "R"), *P["upper_arm.L"], *P["upper_arm.R"], *P["foot.L"], *P["toe.L"], *P["foot.R"], *P["toe.R"]); s.way = np.array([way(*q) for q in Q]).reshape(-1, 9, 3)      # 腰・正面の向き・右手で握る点・肩・足(stand が先の動きを見るのに使う)
        n = len(Q); s.up, s.dn = np.zeros(n), np.zeros(n); s.foot, s.hand, s.knee, s.arm = ({d: np.zeros((n, 3)[:k]) for d in "LR"} for k in (2, 2, 1, 2)); put = lambda p, W, P: sh.put(p, R, W, P); cp = lambda q: (dict(q[0]), {k: v.copy() for k, v in q[1].items()})
        for d in "LR":
            S = np.stack([put("foot." + d, *q) for q in Q]); z = S[..., 2].min(1); low = S[..., 2] < np.maximum(z, 0)[:, None] + .015; D = np.diff(S[..., :2], axis=0); v = np.where(low[1:] & low[:-1], np.linalg.norm(D, axis=2), 9.); j = v.argmin(1); v = v.min(1) * s.fps; on = (v < .45) & (z[1:] < .05) & (z[:-1] < .05)
            K = []
            for i, e in runs(on):
                if e - i >= 2: o = -np.r_[[[0, 0]], np.cumsum(D[np.arange(i, e + 1), j[i:e + 1]], 0)]; K.append((i, e + 1, o - (o.min(0) + o.max(0)) / 2))
            T_ = s.foot[d]; T_[:, 2] = -z
            for i, e, o in K: T_[i:e + 1, :2] = o
            T_[:] = between(T_, [k[:2] for k in K]); T_[:, 2] = np.maximum(T_[:, 2], -z)
            for (_, i, _), (j, _, _) in zip([(0, 0, 0), *K], [*K, (n - 1, 0, 0)]): go = (Q[j][1]["foot." + d] - Q[i][1]["foot." + d]).length; T_[i:j + 1, 2] = np.maximum(T_[i:j + 1, 2], .04 * min(1., go / .15) * np.sin(np.linspace(0, np.pi, j - i + 1)).clip(0) ** .6 - z[i:j + 1])      # 踏み出す足は、床をこすらないよう、すぐ最大4cmまで浮かす
        s.near = {d: np.array([1 - float(ss((put("hand." + d, *q)[:, 2].min() - .02) / .18)) for q in Q]) for d in "LR"}      # 床についた手は、腰を上げても床に残す
        s.rest = {}      # 床についた手が止まっている区間。体から出すときも、区間の間は同じ向き・同じ量にして、手を床の同じ点に置く
        for d in "LR":
            p = np.array([q[1]["hand." + d] for q in Q])[:, :2]; v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)] * s.fps; s.rest[d] = [k for k in runs((s.near[d] > .99) & (v < .6)) if k[1] - k[0] >= 4]
            for i, e in s.rest[d]:
                x = np.arange(n); c_ = np.clip(x, i, e); w = ss(1 - abs(x - c_) / 8)[:, None]; s.hand[d][:, :2] += w * ((p[i:e + 1].min(0) + p[i:e + 1].max(0)) / 2 - p[c_])
                a = (s.way[i:e + 1, 3] - s.way[i:e + 1, 4]).mean(0) * (1, 1, 0) * (1 if d == "L" else -1); a /= np.linalg.norm(a) + 1e-9; hit = lambda u: np.array([sh.push(R, *Q[j], put("hand." + d, *Q[j]) + (*s.hand[d][j, :2], 0.) + a * u) for j in range(i, e + 1)])
                if (hit(0.) @ a).mean() < -.02:      # 体の下を横切って反対側へ出る手は、腕が体を貫く。肩のある側の床につき、ひじも外へ向け、離れて0.5秒たってから1秒かけて元の動きへ戻す
                    u = next((u for u in np.arange(0., .6, .02) if abs(hit(u)).max() < .001), 0.); w = ss(1.5 - abs(x - c_) / s.fps)[:, None]; s.hand[d] += w * a * (u + .05); s.arm[d] += w * (a + (0, 0, .5)) * .5
        way_ = {}
        for r_ in range(6):      # 当てて測り直し、残りを足す。最後の2回は、ひざを回しても残った分だけ腰を上げる
            up, dn, kn, hd = np.zeros(n), np.zeros(n), {d: np.zeros(n) for d in "LR"}, {d: np.zeros((n, 3)) for d in "LR"}
            for i, q in enumerate(Q):
                W, P = cp(q); s.at(W, P, i); tz = put("trunk", W, P)[:, 2].min(); up[i] = max(0., -tz)
                for d in "LR":
                    A, K_, F = (P[f"{b}.{d}"] for b in ("thigh", "shin", "foot")); L = (A - K_).length + (K_ - F).length; to = q[1]["foot." + d] + Vector(s.foot[d][i]); h = A - to; x = math.sqrt(max(0., (L * .999) ** 2 - h.x ** 2 - h.y ** 2)); dn[i] = max(dn[i], min(h.z - x, max(0., tz)))
                    need = -put("leg." + d, W, P)[:, 2].min()
                    if need > .002:      # 低く寝た姿勢はひざを横へ回す。腰が高い(ひざをつく)ときは腰を上げる
                        lie = (1 - float(ss((A.z - .22) / .12))) * (r_ < 4); ax = (F - A).normalized(); o = K_ - A; o = o - ax * o.dot(ax); t_ = ax.cross(o).z; c_ = math.copysign(1, t_) * min(.35, need / max(.05, abs(t_))); kn[d][i] = c_ * lie; lo, hi = 0., .4
                        la, lb = (K_ - A).length, (F - K_).length; o = o.normalized()
                        def kz(u): v = F - A - Vector((0, 0, u)); l = min(v.length, la + lb - 1e-4); e = v.normalized(); cs = (la * la + l * l - lb * lb) / (2 * la * l); g = (o - e * o.dot(e)).normalized(); return A.z + u + e.z * la * cs + g.z * la * math.sqrt(max(0., 1 - cs * cs))
                        for _k in range(9): mid = (lo + hi) / 2; lo, hi = (lo, mid) if kz(mid) >= K_.z + need else (mid, hi)
                        up[i] = max(up[i], hi * (1 - lie))
                    h = put("hand." + d, W, P); z = h[:, 2].min(); o = sh.push(R, W, P, h); o[2] = -z if any(a <= i <= b for a, b in s.rest[d]) else max(-z, o[2] * (1 - s.near[d][i])); hd[d][i] = o      # 床についた手は、上でなく横へ出す
            for d in "LR":
                for k in s.rest[d]:
                    i, e = k; o = hd[d][i:e + 1, :2]; m = hd[d][max(0, i - 8):e + 9, :2].sum(0)
                    if r_ == 0: way_[d, k] = m / (np.linalg.norm(m) + 1e-9)      # 出す向きは、前後のコマも入れて最初に1つ決める(毎回変えると手が行き来して飛ぶ)
                    o[:] = way_[d, k] * max(0., (o @ way_[d, k]).max())
            s.up = s.up + _wide(up); s.dn = s.dn + _wide(dn)
            for d in "LR": s.knee[d] = s.knee[d] + _wide(kn[d]); s.hand[d] = s.hand[d] + np.stack([_wide(m) for m in hd[d].T], 1)

    def at(s, W, P, x, lock=1.):
        """xコマ目(小数可)の補正を W・P に当て、腰を上げた量を返す"""
        R = s.R; x = min(max(x, 0.), len(s.up) - 1.); i = min(int(x), len(s.up) - 2); g = lambda a: a[i] + (a[i + 1] - a[i]) * (x - i); u = float(g(s.up) - g(s.dn)); F = {d: P["foot." + d].copy() for d in "LR"}; h = {d: P["hand." + d].copy() for d in "LR"}
        for n in P: P[n].z += u
        for d in "LR":
            H.limb(R, W, P, "thigh." + d, "shin." + d, "foot." + d, F[d] + Vector(g(s.foot[d]) * (lock, lock, 1.)), float(g(s.knee[d]))); w, o = float(g(s.near[d])), g(s.hand[d])
            if w * abs(u) + np.abs(o).max() > 1e-4: H.limb(R, W, P, "upper_arm." + d, "forearm." + d, "hand." + d, h[d] + Vector((0, 0, u * (1 - w))) + Vector(o), pole=Vector(g(s.arm[d])))
        return u


TUBE, BASE, TILT, FRONT = (.83, 1.11), .1215, .2, .14      # 握れる柄の高さ(床から)、台座の半径、高く持ち上げたとき台座を前へ振る角度と手を前へ出す長さ(柄を頭と太ももに当てない)


def stand(way, mode, fwd=None, z=None, ax=None):
    """1カット分の手の動き way から、マイクスタンドの置き場を決める。返り値: コマごとの(台座の中心[n,3], 軸[n,3], 握る高さ[n])。
    床に立っている間、台座は床の同じ点から動かさない(手のほうが柄に合わせる)。歩くときと、手が高く上がるときだけ床から離す"""
    n = len(way); h, F, c, S = way[:, 0], way[:, 1] * (1, 1, 0), way[:, 2], way[:, 3:5]; F = F / np.linalg.norm(F, axis=1)[:, None]; side = [0] if mode[-1] == "L" else [1] if mode[-1] == "R" else [0, 1]; feet = np.concatenate([way[:, i] + (way[:, i + 1] - way[:, i]) * k for i in (5, 7) for k in (0, .5, 1, 1.5)])[:, :2]; A = np.array((0, 0, 1.)); up, g = np.zeros(n), np.full(n, 1.016)
    if mode.startswith("hand"):
        l = np.maximum(0, c[:, 2] - TUBE[1]); up = l; g = np.clip(c[:, 2], *TUBE); w = ss(l / .3)[:, None]; A = A * np.cos(TILT * w) - F * np.sin(TILT * w); c = c + F * FRONT * w; up = np.maximum(0, c[:, 2] - g * A[:, 2]); B = c[:, :2] - A[:, :2] * g[:, None]; K = [k for k in runs(l < .005) if k[1] - k[0] > 4 or k[0] == 0]
    else:
        L = np.stack([-F[:, 1], F[:, 0], 0 * F[:, 0]], 1); both = mode == "both"; f = fwd or (.30 if both else .31); walk = np.ptp(h[:, :2], 0).max() > .35
        if walk: w = np.ones(15) / 15; h, F, L = (np.stack([np.convolve(np.pad(x, 7, "edge"), w, "valid") for x in v.T], 1) for v in (h, F, L))
        if ax: m = F.mean(0); A = m / np.linalg.norm(m) * ax[0] + A * ax[1]; A = A / np.linalg.norm(A); g = np.full(n, (z or 1.016) / A[2])
        B = (h + F * f + (0 if both else L * (.29 + .09 * walk) * (1 if side == [0] else -1)))[:, :2] - A[:2] * g[0]; K = [] if walk else [(0, n - 1)]; up = np.full(n, .06 * walk)
    A = np.broadcast_to(A, (n, 3))
    def wrist(p, s, f): d = (p - s) * (1, 1, 0); d = d / (np.linalg.norm(d, axis=2)[..., None] + 1e-9) + f; return d / (np.linalg.norm(d, axis=2)[..., None] + 1e-9) * .077      # 握る点から手首まで(hold の手の向き)
    X = np.zeros((n, 2)); u = np.linspace(-.35, .35, 29); G = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
    for a, b in K:      # 肩から手が届き、靴に当たらない所のうち、元の位置にいちばん近い所
        r = slice(a, b + 1); m = (B[r].min(0) + B[r].max(0)) / 2; q = m + G; p = np.c_[q, 0 * q[:, 0]][:, None] + (A[r] * g[r][:, None])[None]; far = sum(np.maximum(0, np.linalg.norm(p - wrist(p, S[r, i], F[r]) - S[r, i][None], axis=2) - .49).max(1) for i in side)
        i = np.arange(len(feet)) % n; near = np.linalg.norm(q[:, None] - feet[(i >= a) & (i <= b)][None], axis=2).min(1); X[r] = q[(np.linalg.norm(G, axis=1) + 12 * far + 12 * np.maximum(0, BASE + .065 - near)).argmin()] - B[r]
    return np.c_[B + between(X, K), up + BASE * np.hypot(A[:, 0], A[:, 1])], A, g


def _basis(x, radial):
    x = x.normalized(); z = x.cross(radial).normalized()
    return Matrix((x, z.cross(x), z)).transposed().to_quaternion()


def _axes(p):
    """手首+指15関節の位置(人差し指→親指、付け根→先) → 骨ごとの軸(x=指先の向き、y=親指側)"""
    palm = _basis((p[4] + p[7]) / 2 - p[0], p[1] - p[10])
    y = palm @ Vector((0, 1, 0))
    return [palm] + [_basis(p[i + 1] - p[i] if i % 3 else p[i] - p[i - 1], y) for i in range(1, 16)]


def read_glb(path): b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]


class Hands:
    def __init__(self, glb, R):
        self.g, self.bin = read_glb(glb); g = self.g
        self.R, self.clips, self.side = R, {a["name"]: a for a in g["animations"]}, {}
        node = {x.get("name"): x for x in g["nodes"]}
        quat = lambda v: Quaternion((v[3], v[0], v[1], v[2]))
        for s in "LR":
            src = [f"{d}_0{i}_{s.lower()}" for d in DIGITS for i in (1, 2, 3)]
            pos, rot = [Vector()], [Quaternion()]
            for i, name in enumerate(src, 1):
                a = 0 if (i - 1) % 3 == 0 else i - 1
                pos.append(pos[a] + rot[a] @ Vector(node[name]["translation"]))
                rot.append(rot[a] @ quat(node[name].get("rotation", (0, 0, 0, 1))))
            dst = [f"{d}{i}.{s}" for d in DIGITS for i in (1, 2, 3)]
            f, t = _axes(pos), _axes([R.head["hand." + s]] + [R.head[x] for x in dst])
            self.side[s] = dict(src=src, dst=dst, align=t[0] @ f[0].inverted(), fix=[rot[i].inverted() @ f[i] @ t[i].inverted() for i in range(16)])

    def _acc(self, i):
        a = self.g["accessors"][i]; v = self.g["bufferViews"][a["bufferView"]]; n = {"SCALAR": 1, "VEC4": 4}[a["type"]]
        return np.frombuffer(self.bin, "<f4", a["count"] * n, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, n)

    def _sample(self, name, t, loop):
        if name not in self.clips: raise KeyError(f"Handcraftに無い動き: {name}(一覧: {' '.join(sorted(k[:-2] for k in self.clips if k.endswith('_r')))})")
        a, out = self.clips[name], {}
        for c in a["channels"]:
            s = a["samplers"][c["sampler"]]; ts, v = self._acc(s["input"])[:, 0], self._acc(s["output"])
            x = t % float(ts[-1]) if loop else t
            i = int(np.clip(np.searchsorted(ts, x) - 1, 0, len(ts) - 2)); u = min(1.0, max(0.0, float((x - ts[i]) / (ts[i + 1] - ts[i]))))
            q = [Quaternion((float(k[3]), *map(float, k[:3]))) for k in v[i:i + 2]]
            out[self.g["nodes"][c["target"]["node"]]["name"]] = q[0].slerp(q[1], u)
        return out, float(ts[-1])

    def deltas(self, clip, s, t, loop=False):
        """手の休止から見た、指の骨ごとの回転と、動きの長さ"""
        S = self.side[s]; q, dur = self._sample(f"{clip}_{s.lower()}", t, loop)
        rot, out = [Quaternion()], {}
        for i, name in enumerate(S["src"], 1):
            rot.append(rot[0 if (i - 1) % 3 == 0 else i - 1] @ q[name])
            out[S["dst"][i - 1]] = S["align"] @ rot[i] @ S["fix"][i]
        return out, dur

    def apply(self, W, P, spec, t, fade=.2):
        """spec={"R":{"clip":"Wave","t":1.5,"loop":false,"speed":1,"wrist":false}}。t=区間の頭から何秒で始めるか。前後はfade秒で元の指へなじませる。hold=動きのその秒で止めて、そのまま保つ"""
        for s, c in spec.items():
            x = (t - c.get("t", 0)) * c.get("speed", 1.0); loop, hold = c.get("loop", False), c.get("hold")
            D, dur = self.deltas(c["clip"], s, min(max(0.0, x), hold or 1e9), loop)
            w = min(1.0, x / fade, 1.0 if loop or hold else (dur - x) / fade)
            if w <= 0: continue
            w = w * w * (3 - 2 * w); hand = "hand." + s
            if c.get("wrist"):
                q, _ = self._sample(f"{c['clip']}_{s.lower()}_wrist", x, loop); A = self.side[s]["align"]
                H.turn(self.R, W, P, hand, W[hand] @ Quaternion().slerp(A @ q["hand_" + s.lower()] @ A.inverted(), w) @ W[hand].inverted())
            for n, d in D.items(): H.turn(self.R, W, P, n, W[n].slerp(W[hand] @ d, w) @ W[n].inverted())

    def check(self):
        """全部の動き・両手で、指の曲がり(隣の骨との角度)が元の手と一致するか。ずれの最大(度)を返す"""
        worst = 0.0
        for name in [k[:-2] for k in self.clips if k.endswith("_r")]:
            for s in "LR":
                S = self.side[s]
                for t in (0.0, .8, 1.6):
                    q, _ = self._sample(f"{name}_{s.lower()}", t, False); D, _ = self.deltas(name, s, t)
                    for i in range(0, 15, 3):
                        h = [self.R.head[x] for x in S["dst"][i:i + 3]]
                        a = (D[S["dst"][i]] @ (h[1] - h[0])).angle(D[S["dst"][i + 1]] @ (h[2] - h[1]))
                        v = Vector(self.g["nodes"][next(j for j, x in enumerate(self.g["nodes"]) if x.get("name") == S["src"][i + 1])]["translation"])
                        u = Vector(self.g["nodes"][next(j for j, x in enumerate(self.g["nodes"]) if x.get("name") == S["src"][i + 2])]["translation"])
                        worst = max(worst, abs(np.degrees(a - v.angle(q[S["src"][i + 1]] @ u))))
        return worst
