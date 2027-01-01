"""Kimodo(文章→体の動き .npz)と Handcraft(指の動き hands.glb)を、cg_retarget の Rig で使えるようにする。
体: c = load_kimodo(path) は load_clip と同じ Clip を返す。指: h = Hands(glb, R); h.apply(W, P, 時間割の fingers, 区間の頭からの秒)
Handcraft: https://github.com/kevintngo/handcraft (MIT)。軸の合わせ方は同 retarget/adapter.js と同じ。"""
import json, struct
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


def _basis(x, radial):
    x = x.normalized(); z = x.cross(radial).normalized()
    return Matrix((x, z.cross(x), z)).transposed().to_quaternion()


def _axes(p):
    """手首+指15関節の位置(人差し指→親指、付け根→先) → 骨ごとの軸(x=指先の向き、y=親指側)"""
    palm = _basis((p[4] + p[7]) / 2 - p[0], p[1] - p[10])
    y = palm @ Vector((0, 1, 0))
    return [palm] + [_basis(p[i + 1] - p[i] if i % 3 else p[i] - p[i - 1], y) for i in range(1, 16)]


class Hands:
    def __init__(self, glb, R):
        b = open(glb, "rb").read(); n = struct.unpack("<I", b[12:16])[0]
        self.g = g = json.loads(b[20:20 + n]); self.bin = b[28 + n:]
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
        """spec={"R":{"clip":"Wave","t":1.5,"loop":false,"speed":1,"wrist":false}}。t=区間の頭から何秒で始めるか。前後はfade秒で元の指へなじませる"""
        for s, c in spec.items():
            x = (t - c.get("t", 0)) * c.get("speed", 1.0); loop = c.get("loop", False)
            D, dur = self.deltas(c["clip"], s, max(0.0, x), loop)
            w = min(1.0, x / fade, 1.0 if loop else (dur - x) / fade)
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
