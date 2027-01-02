"""B(女性)の服: 濃紺のダブルのスーツ・グレーのシャツ・紺のネクタイ・ワイドパンツ・革手袋・パンプス・肩掛けの黒いコート。
スーツまでは共通の空間(body_f.py)で作って骨につなぎ、最後に warp で168cmの体へ写す。コートは実寸のまま作り、裾と袖を骨の鎖で揺らす(swing を毎コマ呼ぶ)。
裏地の光: 材質 B_lining の中の値ノード GLOW(0=消灯、3前後=鮮やかな赤)。glow(3.) で変えられる。"""
import bpy, math
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import body, body_f, rig, sew, cloth as C
S2 = (1, -1)
base = body_f.build
# 上着(ダブル)。胸の丸みは BUST で足す(左右の間も埋めて、布が谷に張り付かないように)
JK = [(.866, .215, -.126, .150), (.905, .212, -.124, .147), (.950, .204, -.119, .137), (1.000, .186, -.112, .116), (1.060, .158, -.105, .099), (1.125, .143, -.102, .094), (1.190, .151, -.108, .104), (1.250, .158, -.113, .110), (1.310, .165, -.111, .116),
      (1.350, .169, -.107, .119), (1.402, .175, -.097, .117), (1.452, .188, -.078, .108, 0, .043), (1.490, .128, -.058, .094, 0, .022), (1.510, .082, -.050, .084, .016, .006)]
BUST = [((.090, -.110, 1.268), (.080, .095, .070), 56), ((0, -.110, 1.262), (.058, .095, .074), 46), ((0, -.110, 1.200), (.120, .095, .040), 9), ((.094, -.100, 1.335), (.078, .080, .058), 13)]
SV = [(x, u * .98, d * .94, w * .94, o) for x, u, d, w, o in [(.205, .049, .066, .060, .004), (.235, .050, .058, .056, .003), (.275, .047, .051, .052, .001), (.325, .044, .047, .048, -.001), (.375, .042, .044, .046, -.001), (.420, .041, .043, .045, 0), (.446, .041, .042, .045, .001), (.465, .0405, .042, .045, .001), (.484, .040, .042, .045, .001),
                                                          (.515, .040, .041, .044, 0), (.555, .039, .040, .043, 0), (.605, .038, .039, .042, 0), (.655, .037, .038, .041, 0), (.700, .0365, .0375, .0405, 0), (.716, .0365, .0375, .0405, 0)]]
SH = [(z, w - .008, f + .008, b - .006, *e) for z, w, f, b, *e in JK]
PT = [(.912, .184, -.108, .134), (.945, .186, -.108, .131), (.985, .172, -.103, .113), (1.030, .150, -.095, .094)] + JK[4:]
PL = [(z, .091 + .005 * max(0, (.45 - z) / .38), h, f, b) for z, h, f, b in [(.868, .0930, -.110, .126), (.845, .0925, -.109, .121), (.815, .0920, -.107, .115), (.750, .0910, -.102, .106), (.680, .0875, -.095, .097), (.610, .0845, -.088, .089), (.560, .0825, -.083, .084), (.532, .0818, -.081, .082), (.500, .0812, -.079, .081), (.468, .0812, -.078, .081),
                                            (.430, .0818, -.077, .081), (.375, .0834, -.077, .082), (.320, .0853, -.077, .083), (.255, .0876, -.078, .084), (.190, .0898, -.079, .085), (.120, .0918, -.080, .086), (.070, .0930, -.081, .087)]]
SF = [(.020, .070, 25, .0925, .0365, .046, .0625), (-.018, .050, 62, .0945, .0400, .036, .0535), (-.062, .034, 84, .0970, .0440, .033, .0335), (-.110, .025, 90, .0990, .0470, .024, .0245), (-.160, .0185, 90, .0995, .0365, .0155, .018), (-.212, .0135, 90, .0985, .0165, .0095, .0125)]
VEE = lambda z: float(np.interp(z, [1.188, 1.30, 1.40, 1.452, 1.49, 1.51], [0, .026, .050, .060, .070, .076]))
TOPL = lambda y: np.interp(y, [-.132, -.118, -.095, -.02, .03, .075], [.090, .054, .041, .041, .052, .071])   # パンプスの履き口

# ---- コート(実寸)。u=前の端0→後ろの中央1、v=首-.2→肩の縁0→すそ1
ip = lambda *k: (lambda a: lambda z: np.interp(z, a[:, 0], a[:, 1]))(np.array(sorted(k)))
CA = ip((.438, .305), (.65, .290), (.87, .258), (1.10, .232), (1.30, .212), (1.43, .226)); CF = ip((.438, .200), (.87, .200), (1.08, .212), (1.20, .215), (1.30, .185), (1.395, .132), (1.43, .110)); CB = ip((.438, .225), (.87, .195), (1.10, .170), (1.30, .152), (1.395, .125), (1.43, .110))
TH0 = ip((.438, .82), (.65, .90), (.87, .95), (1.08, .74), (1.23, .62), (1.40, .60), (1.50, .66))
SIM = True                                                      # コートを布の計算の形にする(False=前の作り方)
COLS = ("B_jacket", "B_slacks", "B_gloves")                     # コートが当たる相手
HANG = __import__("pathlib").Path(__file__).resolve().parents[1] / "assets" / "B_coat_hang.npz"   # 落ち着いた形(元の形が変わったら計算し直す)
WEAR = None
CH, NSEG, HEM = dict(f=.04, m=.30, b=.60, c=.88), 5, .390


def coat(u, v, s=1, off=0.):
    if off:
        e = 1e-3; p = coat(u, v, s); a, b = coat(u + e, v, s) - coat(u - e, v, s), coat(u, v + e, s) - coat(u, v - e, s); n = np.cross(a, b); n /= np.linalg.norm(n) + 1e-12; return p + n * off * (1 if n @ (p - (0, .01, p[2] - .12)) > 0 else -1)
    vv = max(v, 0.); zz = 1.43 - vv * (1.43 - HEM); th = TH0(zz) + (math.pi - TH0(zz)) * u; c, q = math.cos(th), math.sin(th); zr = 1.460 - .060 * abs(c) ** 1.5; z = zr - vv * (zr - HEM); fl = vv ** .8 * ((.028 if SIM else .013) * math.cos(th * 7 + .4) + .006 * math.cos(th * 13 + 1.9)) * (.35 + .65 * min(1, u * 5))
    p = np.array((s * (CA(z) + fl) * abs(q) ** .85 * (1 if q > 0 else -1), .004 - c * ((CF(z) if c > 0 else CB(z)) + fl), z))
    if v < 0: w = -v / .2; n = np.array((s * .088 * q, .008 - c * (.078 if c > 0 else .086), 1.494 - .018 * max(0, c))); p = p * (1 - w) + n * w + (0, 0, .010 * abs(c) * math.sin(math.pi * w))   # 真横(c=0)は、えりから肩先までまっすぐ(肩パッド)。布になじんだ後で16〜18度
    return p


def slv(v, a, s=1, off=0.):
    """垂れた空の袖。v=肩0→袖口1、a=周りの角度(0=外)"""
    k = min(1, .45 + .55 * math.sqrt(min(1, v / .05))); hx, hy = (.024 - .006 * v) * k + off, (.080 - .018 * v) * k + off; c = scen(v, s); wr = .0045 * math.sin(a * 3 + v * 5) * min(1, v * 3) + .004 * math.sin(a * 2 + v * 17) * math.exp(-((v - .55) / .2) ** 2)
    return c + (s * (hx + wr) * math.cos(a), hy * math.copysign(abs(math.sin(a)) ** .9, math.sin(a)), 0)
def scen(v, s=1): return np.array((s * (np.interp(v, [0, .05, .3, .6, 1], [.197, .205, .233, .262, .296])), .004 - .022 * v ** 2, 1.428 - .559 * v))


def bones(arm):
    """今ある骨はそのまま、コートの骨だけ足す"""
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode="EDIT"); E = arm.data.edit_bones
    for s, n in ((1, "L"), (-1, "R")):
        a = E[f"shoulder.{n}"]; b = E.new(f"coat_s1.{n}"); b.head, b.tail, b.roll, b.parent = a.head, a.tail, a.roll, E["chest"]   # 肩先の骨。動きは pad()
        for k in [*CH, "w"]:
            f = (lambda t: scen(t, s)) if k == "w" else (lambda t: coat(CH[k], t, s)); N = 4 if k == "w" else NSEG; pr = E[f"coat_s1.{n}" if k in "mw" else "chest"]
            for i in range(N): b = E.new(f"coat_{k}{i + 1}.{n}"); b.head, b.tail = f(i / N), f((i + 1) / N); b.parent = pr; b.align_roll(Vector((s, 0, 0))); pr = b
        for i in (1, 2): b = E.new(f"coat_h{i}.{n}"); b.head, b.tail = (s * .2, 0, 1.2), (s * .2, 0, 1.1)   # 上げた腕に布を乗せる骨(上腕・袖山)。位置は follow() が毎コマ決める
    bpy.ops.object.mode_set(mode="OBJECT")


def hem_bones(arm):
    """上着のすその骨。ももの振り(thigh_sw)を読み、35度までは前へ押し出すだけですそを水平に保ち、それより深く曲げたら太ももの上へ折り返す。後ろはお尻に沿わせる"""
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode="EDIT"); E = arm.data.edit_bones
    for s in "LR":
        for k in "fb": t, b = E[f"thigh.{s}"], E.new(f"hem_{k}.{s}"); b.head, b.tail, b.roll, b.parent = t.head, t.tail, t.roll, t.parent
    bpy.ops.object.mode_set(mode="OBJECT"); r = math.radians
    for s, k in (("L", 1), ("R", -1)):
        for h, to, a, b, ax, v, z in (("f", "LOCATION", 0, 35, "z", .05, 0), ("f", "LOCATION", 35, 105, "z", -.05, 0), ("f", "ROTATION", 0, 35, "x", r(5), .5), ("f", "ROTATION", 35, 105, "x", r(90), 0), ("b", "LOCATION", 30, 105, "x", .03 * k, 0), ("b", "ROTATION", 30, 105, "x", r(35), .3)):
            c = arm.pose.bones[f"hem_{h}.{s}"].constraints.new("TRANSFORM"); c.target, c.subtarget = arm, f"thigh_sw.{s}"; c.owner_space = c.target_space = "LOCAL"; c.map_from, c.map_to, c.from_rotation_mode = "ROTATION", to, "XYZ"; c.from_min_x_rot, c.from_max_x_rot = r(a), r(b)
            if to == "LOCATION": c.mix_mode = "ADD"; setattr(c, f"map_to_{ax}_from", "X"); setattr(c, f"to_max_{ax}", v)
            else: c.mix_mode_rot = "ADD"; c.map_to_x_from, c.map_to_y_from, c.map_to_z_from = "XYZ"; c.to_max_x_rot = v; c.from_min_z_rot, c.from_max_z_rot, c.to_min_z_rot, c.to_max_z_rot = r(-90), r(90), r(-90) * z, r(90) * z


def put(ob, arm, G):
    for nm, d in G.items(): g = ob.vertex_groups.new(name=nm); [g.add([i], w, "REPLACE") for i, w in d.items() if w > 1e-3]
    md = ob.modifiers.new("rig", "ARMATURE"); md.object = arm; md.use_deform_preserve_volume = True; ob.parent = arm; ob["coat"] = 1; return ob


def bind_coat(ob, arm, uv, k=None):
    """uv=[(u, v, 左右)]。となりの鎖・節へなめらかに配る。k='w' は袖"""
    ks = list(CH); us = [CH[i] for i in ks]; G = {}; n_ = len(ob.data.vertices); uv = uv * (n_ // len(uv)) if len(uv) > 1 else uv * n_; assert len(uv) == n_, (ob.name, n_, len(uv))
    for i, (u, v, s) in enumerate(uv):
        n, o = ("L", "R") if s > 0 else ("R", "L"); N = 4 if k else NSEG
        if k: col = {"w." + n: 1.}
        else:
            f = float(np.interp(u, us, range(4))); a = min(int(f), 2); f -= a; f = f * f * (3 - 2 * f); col = {ks[a] + "." + n: 1 - f, ks[a + 1] + "." + n: f}
            if u > CH["c"]: q = .5 * (u - CH["c"]) / (1 - CH["c"]); col = {"c." + n: 1 - q, "c." + o: q}
        t = np.clip(v, 0, .9999) * N - .5; j = math.floor(t); g = t - j; top = float(np.clip(v / .07, 0, 1)) if not k else 1.
        for c, w in col.items():
            for jj, ww in ((j, 1 - g), (j + 1, g)): nm = f"coat_{c[0]}{min(max(jj, 0), N - 1) + 1}{c[1:]}"; G.setdefault(nm, {}).setdefault(i, 0); G[nm][i] += w * ww * top
        if top < 1: sh = (1 - top) * .8 * math.exp(-((u - .33) / .22) ** 2) * float(np.clip(1 + v / .16, 0, 1)); G.setdefault(f"coat_s1.{n}", {})[i] = sh; G.setdefault("chest", {})[i] = 1 - top - sh
    return put(ob, arm, G)


def sheet(name, P, mt, inner, t, flip, uvk=None):
    """点の格子[行][列]を、表が外を向く布にする"""
    G = np.asarray(P, float); n, m = G.shape[:2]; F = [(a * m + b, a * m + b + 1, (a + 1) * m + b + 1, (a + 1) * m + b) for a in range(n - 1) for b in range(m - 1)]; F = [f[::-1] for f in F] if flip else F
    l = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1); ob = C.mesh(name, G.reshape(-1, 3), F, mt, np.stack([l.ravel() + 5, G[..., 2].ravel() + 5], 1)); return C.thick(ob, t, inner) if inner else C.thick(ob, t)


def core(arm, pin_=.10):
    """布の計算をする1枚の芯(コート本体+左右の袖)。えりぐりと肩を骨に留める"""
    nu, rv = 30, np.concatenate([np.linspace(-.2, 0, 9)[:-1], np.linspace(0, 1, 56)]); us = np.concatenate([np.linspace(0, 1, nu + 1), np.linspace(1, 0, nu + 1)[1:]]); ss = [1] * (nu + 1) + [-1] * nu; L = [([(u, v, s) for v in rv for u, s in zip(us, ss)], len(us), 0)]
    L += [([(a, v, s) for v in np.linspace(0, 1, 34) for a in np.linspace(0, 2 * math.pi, 21)[:-1]], 20, s) for s in S2]; O = []; mt = bpy.data.materials["B_coatwool"]
    for q, n, k in L:
        P = np.array([slv(v, a, s) for a, v, s in q] if k else [coat(*x) for x in q]); r = len(q) // n; F = [(a * n + b, a * n + (b + 1) % n, (a + 1) * n + (b + 1) % n, (a + 1) * n + b) for a in range(r - 1) for b in range(n if k else n - 1)]; o = C.mesh(f"core{k}", P, F, mt); bind_coat(o, arm, [(0, v, s) for a, v, s in q] if k else q, "w" if k else None)
        v = np.array([x[1] for x in q]); sew.group(o, "pin", 1 - rig.sm((v - .015) / pin_)); sew.group(o, "noself", v < .14); o.data.attributes.new("part", "INT", "POINT").data.foreach_set("value", [k] * len(q)); O.append(o)
    bpy.ops.object.select_all(action="DESELECT"); [o.select_set(True) for o in O]; bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.join(); o = O[0]; o.name = "core_B_coat"; o["fab"] = "coat"; o.hide_render = True; X = C.co(o)
    o.shape_key_add(name="Basis"); k = o.shape_key_add(name="rest"); k.value = 0.; k.data.foreach_set("co", X.ravel()); return o


def start(arm):
    """布の計算の始まりの立ち姿(腕は下ろす)"""
    for pb in arm.pose.bones: pb.matrix_basis = Matrix(); pb.rotation_mode = "QUATERNION"
    sew.stand(arm, 83, 0); return sew.grab(arm)


def hang(arm, c):
    """手を体の前(前あきの間)に置いて布を落ち着かせ、それから手を横へ下ろす"""
    s = start(arm); [sew.reach(arm, n, (k * .10, -.17, .84)) for n, k in (("L", 1), ("R", -1))]; f = sew.grab(arm); P = []
    for i in range(36): t = rig.sm(i / 35); sew.blend(arm, f, s, t); P.append(sew.grab(arm))
    return sew.bake(arm, c, COLS, [f] * 30 + P + [s] * 34, f, run=0, wide=True)[-1]


def drape(arm, obs):
    """コートの部品を、肩で留めて垂らした形にする"""
    ck = [o for o in obs if "coat" in o]
    for o in ck: n = o.name; o["part"] = 0 if not n.startswith("B_cs") else -1 if "-1" in n else 1; o["rigid"] = int(n.startswith(("B_cb",)) or n.startswith("B_cs") and not n.startswith("B_csleeve")); o.data.attributes.new("design", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", C.co(o).ravel())
    c = core(arm); X = C.co(c); H = None
    if HANG.exists(): z = np.load(HANG); H = z["core"][-1] if z["design"].shape == X.shape and abs(z["design"] - X).max() < 1e-4 else None
    if H is None: H = hang(arm, c); HANG.parent.mkdir(exist_ok=True); np.savez_compressed(HANG, design=X.astype("f4"), core=H[None])
    for pb in arm.pose.bones: pb.matrix_basis = Matrix()
    sew.Wear(ck, c).put(H); C.setco(c, H); c.data.shape_keys.key_blocks["Basis"].data.foreach_set("co", np.asarray(H, "f4").ravel()); c.data.update()


def on_arm(D, pin, part, s, ze, both=False):
    """腕(s=±1)を横へ上げるときの留め方。D=芯の元の形、pin=今の留める強さ、ze=立ち姿のひじの高さ。返り値 (新しい pin, 上腕の骨に付ける割合, 袖山の骨に付ける割合)
    上腕の外側の筋(ひじの12cm手前まで)だけを腕に留め、その先は布のまま垂らす。肩先の元の留めは、上げた腕の中に埋まるのでやめる。反対側と背中の真ん中は胸の高さまで元の場所に留め、布が横へ流れないようにする"""
    sm = rig.sm; x, y, z = D[:, 0] * s, D[:, 1], D[:, 2]; b = part == 0
    p = b * (x > 0) * sm((1.39 - z) / .04) * sm((z - ze - .12) / .05) * sm((.075 - abs(y - .004)) / .05); r = np.maximum(p, b * sm((x - .13) / .04) * sm((.13 - abs(y - .004)) / .05))
    return np.maximum(np.maximum(pin * (1 - r), p), b * .5 * sm((z - .95) / .40) * sm((.08 - (abs(x) if both else x)) / .16)), r, (part == s) * 1.


def pad(arm):
    """コートの肩先(肩パッド)を今の姿勢に合わせる。胸に付いて行き、肩の骨が前後・上へ動いた分だけ動く。下がった分は無視する(腕を出すと肩の骨が3〜5cm下がり、なで肩になるため)"""
    bpy.context.view_layer.update(); PB = arm.pose.bones; c = PB["chest"]; H = c.matrix @ c.bone.matrix_local.inverted()
    for s in "LR": b = PB[f"upper_arm.{s}"]; d = H.inverted() @ b.head - b.bone.head_local; d.z = max(d.z, 0.); b = PB[f"coat_s1.{s}"]; b.matrix = H @ Matrix.Translation(d) @ b.bone.matrix_local


def lift(arm, sides):
    """on_arm の留め方にした芯の写しと、毎コマの骨合わせを返す"""
    c0 = bpy.data.objects["core_B_coat"]; c = c0.copy(); c.data = c0.data.copy(); bpy.context.scene.collection.objects.link(c); start(arm); bpy.context.view_layer.update(); PB = arm.pose.bones; n = len(c.data.vertices); g = c.vertex_groups; ip = g["pin"].index
    D = np.array([k.co[:] for k in c.data.shape_keys.key_blocks["rest"].data]); part = np.empty(n, int); c.data.attributes["part"].data.foreach_get("value", part); M0 = {}; C0 = PB["chest"].matrix.inverted()
    for s in sides:
        W = [{e.group: e.weight for e in v.groups if g[e.group].name != "noself"} for v in c.data.vertices]; pin, r, w = on_arm(D, np.array([a.get(ip, 0.) for a in W]), part, 1 if s == "L" else -1, PB[f"forearm.{s}"].head.z, len(sides) > 1); h = [g.new(name=f"coat_h{i}.{s}") for i in (1, 2)]
        for i, a in enumerate(W):
            g["pin"].add([i], float(pin[i]), "REPLACE"); u = float(max(r[i], w[i]))
            if u < .01: continue
            [g[k].add([i], e * (1 - u), "REPLACE") for k, e in a.items() if k != ip]; h[0 if r[i] else 1].add([i], u, "REPLACE")
        M0[s] = PB[f"upper_arm_sw.{s}"].matrix.inverted()
    def follow():
        bpy.context.view_layer.update(); Q = (PB["chest"].matrix @ C0).to_quaternion()
        for s, inv in M0.items():
            M = PB[f"upper_arm_sw.{s}"].matrix @ inv; a = Q.inverted() @ M.to_quaternion(); k = min(1., a.angle / 1.4) if a.angle < math.pi else 1.; o = Vector(scen(.03, 1 if s == "L" else -1)); q = Q @ Quaternion((0, 0, 1), math.radians(60) * k * (1 if s == "L" else -1)) @ Quaternion().slerp(a, .45)   # 空の袖: 付け根は肩先に乗せ、向きは後ろへ倒して、腕の後ろへ垂らす
            PB[f"coat_h1.{s}"].matrix = M @ PB[f"coat_h1.{s}"].bone.matrix_local; PB[f"coat_h2.{s}"].matrix = Matrix.Translation(M @ o) @ q.to_matrix().to_4x4() @ Matrix.Translation(-o) @ PB[f"coat_h2.{s}"].bone.matrix_local
    return c, follow


def calm(arm, poses, keep=.25):
    """肩掛けのまま歩くカット用: 腕の振りを keep 倍まで小さくし、手をコートの内側に残す。描くときも、この返り値の姿勢を使う"""
    s = start(arm); A = [f"{b}.{k}" for b in ("shoulder", "upper_arm", "forearm", "hand") for k in "LR"]
    return [{**p, **{n: (p[n][0], s[n][1].slerp(p[n][1], keep)) for n in A}} for p in poses]


def gate(arm, pose, wide=False):
    """コートの外へ出ている手の、助走の通り道 {骨: [(助走の割合, 向き)]}。下ろした手はコートの内側にあるので、まっすぐ上げると布を突き抜ける。体の中央の前あきを通して前へ出し、それから目的の位置へ(前身頃は腕の外側へ押しのけられる)。wide=腕を前に伸ばしたまま横へ回してから、ひじを引く"""
    sew.blend(arm, {}, pose, 1.); bpy.context.view_layer.update(); PB = arm.pose.bones; h, c = PB["hips"], PB["chest"]; L = c.matrix.to_3x3() @ c.bone.matrix_local.to_3x3().inverted() @ Vector((1, 0, 0)); L.z = 0; L.normalize(); F = L.cross(Vector((0, 0, 1)))   # 前は胸の左右の向きから出す(深いおじぎでは、胸の前が真下や後ろを向く)
    O = []; K = {}
    for n in "LR":
        d = PB[f"hand.{n}"].head - h.head; f = d @ F
        if f > .10 and math.hypot(d @ L / .24, f / .17) > 1: O.append(n)   # .24・.17=垂れたコートの横・前の内寸。下ろした手は、前へ .10 か 1 のどちらかに届かない(film の動き45カットの頭で確認)
    for t, x, y, z in ((.35, .08, -.20, .95), (.60, .06, -.36, 1.04), *(((.82, .26, -.34, 1.04),) if wide else ())) if O else ():
        start(arm); [sew.reach(arm, n, (x if n == "L" else -x, y, z)) for n in O]; [K.setdefault(f"{b}.{n}", []).append((t, PB[f"{b}.{n}"].rotation_quaternion.copy())) for n in O for b in ("upper_arm", "forearm")]
    print("@前あきを通す手", "".join(O) or "なし"); return K


def bare(arm, core, X, s):
    """上腕・ひじのうち、コートの布に覆われていない割合。腕の中心から体の外向き(横〜真後ろ)へ線を飛ばす。前あきから前へ出た部分は数えない。めり込みの検査は、布が腕の反対側へ抜けると見つけられない"""
    PB = arm.pose.bones; t = BVHTree.FromPolygons(np.asarray(X, float).tolist(), [p.vertices[:] for p in core.data.polygons]); c = PB["chest"]; H = c.matrix.to_3x3() @ c.bone.matrix_local.to_3x3().inverted(); k = 1 if s == "L" else -1
    o, b = H @ Vector((k, 0, 0)), H @ Vector((0, 1, 0)); o.z = b.z = 0; o.normalize(); b.normalize(); S, E, W = (PB[f"{n}.{s}"].head.copy() for n in ("upper_arm", "forearm", "hand")); r = []
    for p in [S.lerp(E, f) for f in np.linspace(.3, 1, 8)] + [E.lerp(W, .15)]:
        if (p - c.head).dot(b) < -.14: continue
        for a in (0, 30, 60, 90): d = o * math.cos(math.radians(a)) + b * math.sin(math.radians(a)); r.append(t.ray_cast(p + d * .024, d)[0] is None)
    return float(np.mean(r)) if r else 0.


def pierce(arm, core, X, s):
    """手袋の点のうち、ひじ→手首→指の骨→その点 とたどる途中で布を横切る(布の外へ突き抜けている)割合。布の端より外に出ている手は、途中で布を横切らないので0"""
    PB = arm.pose.bones; t = BVHTree.FromPolygons(np.asarray(X, float).tolist(), [p.vertices[:] for p in core.data.polygons]); g = bpy.data.objects["B_gloves"]; nm = [v.name for v in g.vertex_groups]; N = {f"forearm.{s}": False}; r = []
    def hit(a, b): return (b - a).length > 1e-6 and t.ray_cast(a, b - a, (b - a).length)[0] is not None
    def way(n):                                                 # 骨 n の頭までに、布を横切ったか
        if n not in N: q = PB[n].parent; N[n] = way(q.name) or hit(q.head, PB[n].head)
        return N[n]
    for v, q in zip(g.data.vertices, sew.ev(g)):
        W = [(e.weight, nm[e.group]) for e in v.groups if nm[e.group].endswith("." + s) and nm[e.group] in PB]
        if not W or v.co.x * (1 if s == "L" else -1) < 0: continue
        n = max(W)[1]; b = PB[n]; q = Vector(q); u = b.tail - b.head; c = b.head + u * min(1., max(0., (q - b.head).dot(u) / u.length_squared)); r.append(way(n) or hit(b.head, c) or hit(c, q))
    return float(np.mean(r))


def see(arm, core, X, up="", say=""):
    """今の姿勢で、布 X の外へ出てしまっている ひじ(bare。上げた腕は除く)と 手(pierce)の割合を出力し、最大を返す"""
    e, h = {s: round(bare(arm, core, X, s), 2) for s in "LR" if s not in up}, {s: round(pierce(arm, core, X, s), 2) for s in "LR"}; print("@ひじの見え", e, "@手の突き抜け", h, say); return max(*e.values(), *h.values(), 0.)


def bake(arm, poses, path, f0=1, run=24, hands=True, up=""):
    """1カットぶんのコートを計算して焼く。poses=[sew.grab(arm)...](1コマ1つ)。hands=False は手との当たりを外す(歩き・走り)。up="L"・"R"・"LR": 横へ上げる腕。その腕の上に布を乗せて留める"""
    via = gate(arm, poses[0]) if hands and not up else {}; c, hold = lift(arm, up) if up else (bpy.data.objects["core_B_coat"], lambda: None); best = None
    for run_, q, wide in ((max(run, 32) if via else run, 8, False), (48, 16, False), (48, 16, True))[:3 if via else 2]:   # ひじや手が布を突き抜けたら、細かく・ゆっくり、次に前から回して、計算し直す
        if wide: via = gate(arm, poses[0], True)
        X = sew.bake(arm, c, COLS if hands else COLS[:2], poses, start(arm), f0, None, run_, q, follow=lambda: (pad(arm), hold()), via=via); m = 0.
        for i in sorted({0, len(poses) // 2, len(poses) - 1}) if hands else ():
            sew.blend(arm, {}, poses[i], 1.); bpy.context.view_layer.update(); m = max(m, see(arm, c, X[i], up, f"コマ {i} 助走 {run_} 細かさ {q}" + " 前から回す" * wide))
        if best is None or m < best[0]: best = (m, X)
        if m <= .05: break
    if path: np.savez_compressed(path, f0=f0, core=best[1])
    if up: bpy.data.objects.remove(c)
    return best[1]


def shot(arm, obs, poses, path, f0=1, pre=0, walk=False, up=""):
    """film 用: 1カットの姿勢の列を渡すと、コートを焼いて使える状態にし、描くときに当てる姿勢の列(助走を除く)を返す。
    poses=[sew.grab(arm)...](1コマ1つ)。頭の pre コマは、カットの前の動き(助走)。f0=カットの最初のコマ番号。walk=歩き・走り(腕の振りを抑え、手との当たりを外す)。up=横へ上げる腕。
    助走の目安(30fps): 止まった姿 pre=0、歩き・走り pre=24。立ち姿から最初の姿勢・速さまでの24コマ(歩き・腕を上げるカットは36コマ、手がコートの外へ出ているカットは前あきを通して32コマ。自動)は、ここで別に足す。使い方の例は t_coat.py の cut"""
    assert 0 <= pre < len(poses); poses = calm(arm, poses) if walk else list(poses); bake(arm, poses, path, f0 - pre, 36 if up or walk else 24, not walk, up); use(obs, path); return poses[pre:]


def use(obs, path):
    """焼いた布を使う。以後 swing() は骨の鎖の代わりに、今のコマの布を当てる。path=None で鎖に戻す"""
    global WEAR
    WEAR = sew.Wear([o for o in obs if "coat" in o], bpy.data.objects["core_B_coat"], path) if path else None


def swing(arm, st, dt=1 / 24, steps=4, wind=(0, 0, 0)):
    """コートの揺れ(毎コマ呼ぶ)。st={} を使い回す。重さ・元の形へ戻る力・脚と胴と腕との当たりで鎖を動かし、骨の姿勢を書く。腕は布の下に入る(腕の上に布が乗る)"""
    if WEAR: return WEAR(bpy.context.scene.frame_current)
    PB = arm.pose.bones; A = lambda p: np.array(p); cap, arms = [], []; Hm = lambda b: b.matrix @ b.bone.matrix_local.inverted()
    for n in "LR":
        for a, r0, r1 in (("thigh", .098, .085), ("shin", .085, .082)): b = PB[f"{a}.{n}"]; cap.append((A(b.head), A(b.tail), r0, r1))
        b, f, h = PB[f"upper_arm.{n}"], PB[f"forearm.{n}"], PB[f"hand.{n}"]; d = A(h.tail) - A(h.head); arms += [(A(b.head), A(b.tail), .050, .042), (A(f.head), A(f.tail), .042, .036), (A(h.head), A(h.head) + d / np.linalg.norm(d) * .16, .038, .030)]
    cap.append((A(PB["hips"].head), A(PB["chest"].head), .125, .105)); cap.append((A(PB["chest"].head), A(PB["chest"].tail) - (A(PB["chest"].tail) - A(PB["chest"].head)) * .35, .115, .115)); g = A(arm.matrix_world.to_3x3().inverted() @ Vector((0, 0, -1))); g = g / np.linalg.norm(g) * 9.8 / arm.scale[0]; up = -g / np.linalg.norm(g); cz = A(PB["chest"].head)
    for n in "LR":
        for k in [*CH, "w"]:
            N = 4 if k == "w" else NSEG; B = [PB[f"coat_{k}{i + 1}.{n}"] for i in range(N)]; par = B[0].parent; Hr = Hm(par); rest = A([Hr @ p for p in [B[0].bone.head_local] + [b.bone.tail_local for b in B]]); ln = np.linalg.norm(np.diff(rest, axis=0), axis=1); gap = .012 if k == "w" else .008; g0 = A(Hr.to_3x3() @ Vector((0, 0, -1))) * 9.8 / arm.scale[0]; dn = g / np.linalg.norm(g)
            P, O = st.get((k, n), (rest.copy(), rest.copy())); h = dt / steps; stiff = np.array([1, .16, .05, .025, .015, .012])[:N + 1, None] * .5
            for _ in range(steps):
                v = (P - O) * .96; O = P.copy(); P = P + v + (g - g0 * .96 + A(wind)) * h * h * 1.5; P = P + (rest - P) * stiff; P[0] = rest[0]
                for _ in range(6):
                    for a, b, r0, r1 in cap:
                        ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1); d = P - a - t[:, None] * ab; L = np.linalg.norm(d, axis=1) + 1e-9; R = r0 + (r1 - r0) * t + gap; hit = L < R; P[hit] += (d * ((R - L) / L)[:, None])[hit]
                    for a, b, r0, r1 in arms:                    # 腕の軸に直角な「上(下げた腕なら外)」の側へ布を逃がす
                        ab = b - a; e = ab / np.linalg.norm(ab); nn = up - (up @ e) * e; q = np.linalg.norm(nn); ou = (a - cz) - ((a - cz) @ up) * up; nn = nn + (1 - min(1, q * 2)) * (ou - (ou @ e) * e) / (np.linalg.norm(ou) + 1e-9); nn /= np.linalg.norm(nn) + 1e-9
                        t = (P - a) @ ab / (ab @ ab); R = r0 + (r1 - r0) * np.clip(t, 0, 1) + gap; d = P - a - t[:, None] * ab; hh = d @ nn; lat = np.linalg.norm(d - hh[:, None] * nn, axis=1); need = np.sqrt(np.maximum(0, R * R - lat * lat)); hit = (lat < R) & (t > -.05) & (t < 1.05) & (hh < need) & (hh > -.13); P[hit] += ((need - hh)[:, None] * nn)[hit]
                    P[0] = rest[0]
                    for i in range(N):
                        d = P[i + 1] - P[i]; d = d + dn * max(0, .12 * ln[i] - d @ dn); rd = rest[i + 1] - rest[i]; rd = rd / np.linalg.norm(rd); d = d / (np.linalg.norm(d) + 1e-9); c = d @ rd; lim = .34                  # 元の向きから70度まで
                        if c < lim: e = d - c * rd; d = rd * lim + e / (np.linalg.norm(e) + 1e-9) * math.sqrt(1 - lim * lim)
                        P[i + 1] = P[i] + d * ln[i] / (np.linalg.norm(d) + 1e-9)
            st[(k, n)] = (P, O); M_, pr = par.matrix.copy(), par.bone.matrix_local
            for i, b in enumerate(B):
                M0 = Hr @ b.bone.matrix_local; q = (M0.to_3x3() @ Vector((0, 1, 0))).rotation_difference(Vector(P[i + 1] - P[i])); M = Matrix.Translation(Vector(P[i])) @ (q.to_matrix() @ M0.to_3x3().normalized()).to_4x4(); b.matrix_basis = (M_ @ pr.inverted() @ b.bone.matrix_local).inverted() @ M; M_, pr = M, b.bone.matrix_local


def cut(ob, keep):
    import bmesh
    k = keep(C.co(ob)); bm = bmesh.new(); bm.from_mesh(ob.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not k[v.index]], context="VERTS"); bm.to_mesh(ob.data); bm.free(); ob.data.update(); return ob


# ---- 折り目の表(画像で付ける細い折り目)。設定画の前を拡大して読んだもの: 仕立てたスーツは面が平らで、折れはそでのひじ・わき・ボタン・股・すそだけ。見えない後ろは、力のかかる所(腰・尻の下・ひざ裏)に少し。書き方は C.crease_list、番号は cloth_a.py と同じ
pi = math.pi
FOLD_J = [
    ("T", 0, [f for k in S2 for f in (("fan", 3, .30 * k, 1.144, 90 - 90 * k - 14 * k, 90 - 90 * k + 40 * k, .010, .085, .017, .0022), (2, .62 * k, .935, .16, .020, 90 - 7 * k, 5, .070, .018, .0014), (3, 1.55 * k, 1.325, .14, .020, 90 - 32 * k, 12, .060, .014, .0024), (1, 2.45 * k, 1.290, 0, 0, 90 - 9 * k, 3, .115, .024, .0022), (3, 2.70 * k, 1.110, .30, .030, 7 * k, 9, .090, .018, .0024))]),
    ("A", 0, [(4, 1.45, .440, .60, .036, 28, 10, .080, .017, .0032), (3, -1.7, .400, .50, .042, -35, 10, .085, .017, .0030), (3, 2.9, .238, .60, .020, 62, 12, .070, .015, .0028), (3, -.1, .224, .60, .006, 90, 8, .034, .011, .0012), (4, 0, .676, 3.0, .012, 4, 14, .060, .012, .0017), (2, .6, .570, .50, .030, 50, 12, .060, .014, .0013)]),
    ("A", 1, [("zig", 3, 1.57, .462, .85, .044, 11, .105, .020, .0058), ("fan", 3, 1.05, .465, 152, 208, .018, .170, .022, .0046), ("fan", 3, 2.10, .465, -28, 28, .018, .170, .022, .0046), ("fan", 3, -1.57, .465, 40, 140, .030, .080, .014, .0015)]),
    ("A", 2, [("zig", 4, 0, .238, .75, .030, 9, .065, .014, .0036)]), ("T", 2, [f for k in S2 for f in (("fan", 3, 1.42 * k, 1.340, -90 - 70 * k, -90 - 12 * k, .018, .130, .020, .0032), ("fan", 3, 1.85 * k, 1.340, -90 + 8 * k, -90 + 72 * k, .018, .180, .021, .0038))]),
    ("A", 3, [("zig", 4, 1.40, .222, .62, .022, 13, .055, .013, .0036)]), ("T", 3, [("fan", 3, 1.90 * k, 1.350, -90 + 30 * k, -90 + 100 * k, .018, .190, .022, .0036) for k in S2]),
    ("T", 1, [("zig", 3, .80 * k, 1.090, .64, .046, 8, .145, .022, .0050) for k in S2]), *[("T", c, [(8, 0, 1.085, pi, .070, a, 9, .130, .017, .0024)]) for c, a in ((4, 34), (5, -34))]]
FOLD_P = [
    ("L", 0, [("fan", 4, -1.20, .848, -50, -4, .010, .080, .015, .0028), (3, -.35, .795, .40, .025, -8, 10, .070, .016, .0020), (1, .35, .745, 0, 0, 62, 4, .110, .022, .0018), (3, 2.95, .835, .40, .020, -22, 8, .095, .019, .0032), (2, .05, .505, .45, .020, -24, 10, .085, .019, .0020), (4, 3.05, .500, .60, .042, 10, 12, .080, .017, .0025), (2, 2.2, .420, .30, .030, 66, 8, .090, .018, .0015), (3, .1, .128, 1.0, .020, 8, 12, .090, .019, .0026), (3, 3.1, .122, .90, .020, -6, 12, .090, .019, .0026)]),
    ("L", 1, [("zig", 3, 3.14, .500, .85, .052, 10, .130, .022, .0060), ("fan", 3, 2.35, .500, 150, 210, .016, .190, .025, .0050), ("fan", 3, -2.35, .500, -30, 30, .016, .190, .025, .0050), ("fan", 4, 0, .560, 50, 130, .020, .090, .016, .0018)]),
    ("L", 2, [("zig", 3, -.15, .812, .92, .044, 8, .165, .027, .0062), ("fan", 3, -1.15, .845, -72, -14, .018, .210, .026, .0050), ("fan", 2, 1.25, .810, 200, 245, .018, .180, .025, .0044), ("fan", 3, 2.9, .850, -128, -52, .022, .200, .025, .0042), ("fan", 3, -1.95, .825, 160, 215, .010, .120, .017, .0028)])]


def calm_j(P):
    """上着の折り目を消す所: 胸の前・肩の上・すそのふち・袖付けの縫い目"""
    sm, x = rig.sm, np.abs(P[:, 0]); t = (x < .182) | (P[:, 2] < 1.2); return 1 - (1 - .95 * t * (P[:, 1] < -.02) * sm((P[:, 2] - 1.185) / .02)) * (1 - t * sm((P[:, 2] - 1.400) / .03)) * sm((P[:, 2] - .868) / .012) * (1 - (P[:, 2] > 1.32) * (1 - sm(np.abs(x - .182) / .010)))


def calm_p(P):
    sm = rig.sm; return 1 - (1 - sm((P[:, 2] - .915) / .020)) * (1 - sm((P[:, 2] - .850) / .012) * (1 - sm(np.abs(P[:, 0]) / .016))) * sm((P[:, 2] - .076) / .008)


def relax_j(P):
    sm, x = rig.sm, np.abs(P[:, 0]); a = (x > .182) & (P[:, 2] > 1.2); return np.column_stack([a * .8 * sm((x - .36) / .05) * sm((P[:, 1] - .012) / .03), 0 * x, 0 * x])


def relax_p(P): sm = rig.sm; z = P[:, 2]; return np.column_stack([.8 * sm((.02 - P[:, 1]) / .04) * sm((z - .36) / .05) * sm((.66 - z) / .05), .8 * sm((P[:, 1] - .015) / .04) * sm((z - .55) / .05), 0 * z])


def glow(x): bpy.data.materials["B_lining"].node_tree.nodes["GLOW"].outputs[0].default_value = x


def lining():
    m = C.mat("B_lining", (50, 10, 19), .46, bump=.00003, spec=.28, weave_="satin"); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); v = nt.nodes.new("ShaderNodeValue"); v.name = v.label = "GLOW"; v.outputs[0].default_value = 0.
    b.inputs["Emission Color"].default_value = C.lin((255, 14, 26)); nt.links.new(v.outputs[0], b.inputs["Emission Strength"]); return m


def build(arm, mf):
    m = body.build(TORSO=body_f.TORSO, NECK=body_f.NECK, ARM=body_f.ARM, LEG=body_f.LEG, FOOT=body_f.FOOT, toe_tip=(.100, -.169, .014)); m["muscle"] = body_f.MUSCLE; warp, unwarp, flat = mf["warp"], mf["unwarp"], mf["flat"][0]
    suit = C.mat("B_suit", (9, 14, 26), .92, bump=.0002, spec=.12, weave_="suiting"); tr = C.mat("B_trouser", (8, 13, 24), .92, bump=.0002, spec=.12, weave_="suiting"); shirt = C.mat("B_shirt", (128, 132, 136), .8, bump=.00008, spec=.25, weave_="poplin"); tie = C.mat("B_tie", (9, 13, 26), .60, bump=.00012, spec=.16, weave_="suiting"); btn = C.mat("B_button", (12, 25, 44), .50, .002, .00001, .04, spec=.18); hole = C.mat("B_hole", (2, 2, 3), .9, spec=.05)
    wool = C.mat("B_coatwool", (8, 8, 9), .97, bump=.00010, spec=.08, weave_="wool"); red = lining(); glove = C.mat("B_glove", (15, 15, 17), .38, .0018, .00010, .12, spec=.45); shoe = C.mat("B_pump", (13, 13, 15), .24, .004, .00002, .06, coat=.35); th = C.mat("B_thread", (15, 16, 27), .9, spec=.2); cb = C.mat("B_cbutton", (16, 15, 16), .32, .004, .00001, .05); nylon = C.mat("B_stocking", (72, 54, 48), .48, .0008, .00003, .08, sheen=.25)
    obs, real = [], []; add = lambda host, *o, rigid=None: [obs.append(C.bind(x, arm, m, host, rigid)) for x in o]; U = lambda x, z: unwarp([[x, 0, z]])[0]   # 実寸の(横, 高さ)→共通
    def shape(P, N): n = N * (.25, 1, .25); return body.sculpt(P, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9), m=dict(muscle=BUST))   # 前へ押す(横へ押すと前あきの端が重なる)
    F = lambda a, b, w, h: [((a[0] * s, *a[1:]), (b[0] * s, *b[1:]), w, h) for s in S2]
    # ---- 上着
    jf = F((.20, -.05, 1.40), (.15, -.10, 1.36), .013, .003) + F((.30, .05, 1.42), (.38, -.04, 1.43), .012, .003) + F((.42, .04, 1.46), (.48, -.05, 1.43), .010, .005) + F((.44, .04, 1.42), (.50, -.04, 1.40), .010, .004) + F((.46, -.04, 1.46), (.53, .04, 1.44), .010, .004) + F((.60, .04, 1.42), (.67, -.04, 1.44), .011, .003) + F((.04, -.11, 1.13), (.15, -.04, 1.16), .012, .0025) + F((.05, -.11, 1.10), (.14, -.05, 1.09), .011, .002) + F((.08, .11, 1.15), (.15, .05, 1.18), .013, .003) + F((.11, .11, 1.38), (.16, .09, 1.28), .015, .003)
    hem_bones(arm); jk = C.garment("B_jacket", body.build(TORSO=JK, ARM=SV, front=VEE), suit, dict(T=(0, 13), A=(0, 14)), 3, lambda P, N: C.folds(shape(P, N), N, [(a, b, w, h * 1.7) for a, b, w, h in jf], 2., .0020)); bv = C.tree(jk)
    # しわ: 梳毛のスーツは引っ張りが中心で、細かいしわは少ない。コートが当たる形は変えないよう、全部を形(シェイプキー)に入れ、外へは1.5mmまで。胸の前は静かに
    on = lambda s: lambda P: rig.sm((P[:, 0] * s - .165) / .03); tk = lambda s: lambda P: (1 - rig.sm((np.abs(P[:, 0]) - .165) / .03)) * rig.sm(P[:, 0] * s / .03 + .5); J = []
    for s, k in ((1, "L"), (-1, "R")):
        J += [("elbow." + k, [("A", s, on(s), 41 + s, [("zig", 4, 1.57, .462, .90, .045, 13, .080, .0100, -.0066), ("fan", 4, -1.57, .465, -145, -35, .025, .110, .0095, -.0036), ("fan", 3, -1.57, .465, 40, 140, .025, .090, .0095, -.0030)])], lambda P, s=s: .8 * rig.sm((P[:, 0] * s - .36) / .05) * rig.sm((P[:, 1] - .012) / .03), lambda P: 1 - .6 * rig.sm((.02 - P[:, 1]) / .04) * np.exp(-((np.abs(P[:, 0]) - .465) / .032) ** 2)),
              ("lift." + k, [("A", s, on(s), 43 + s, [("zig", 3, 0, .235, .80, .030, 8, .075, .0105, -.0060)]), ("T", s, tk(s), 45 + s, [("fan", 4, 1.35, 1.345, -165, -100, .012, .150, .0110, -.0042), ("fan", 4, 1.90, 1.345, -85, -5, .012, .180, .0110, -.0044)])], None),
              ("reach." + k, [("A", s, on(s), 47 + s, [("zig", 3, 1.40, .222, .65, .022, 12, .065, .0095, -.0056)]), ("T", s, tk(s), 49 + s, [("fan", 5, 1.90, 1.350, -60, 12, .010, .200, .0115, -.0042)])], None)]
    tw_ = lambda a, sd: [("T", 1, lambda P: (1 - rig.sm((np.abs(P[:, 0]) - .165) / .03)), sd, [(3, 0, 1.060, .9, .070, a, 6, .300, .0230, -.0062), (2, math.pi, 1.100, .6, .050, a, 6, .300, .0230, -.0062)], (1.5, 1.3, .7))]
    C.rumple(jk, [*[("A", s, on(s), 11 + s, [(3, 1.50, .455, .8, .035, 14, 16, .100, .0120, -.0054), (2, 0, .670, 3.1, .016, 0, 14, .090, .0095, -.0024), (3, 2.9, .225, .7, .020, 62, 16, .100, .0110, -.0036)]) for s in S2], *[("T", s, tk(s), 15 + s, [("fan", 3, .30, 1.144, -14, 42, .020, .170, .0140, -.0054), (2, 1.95, 1.290, .20, .040, -62, 14, .110, .0110, -.0030), (2, 2.7, 1.100, .4, .030, 0, 14, .140, .0120, -.0026)]) for s in S2]],   # ひじ・そで口の上・わき / 留めたボタンから・腰のしぼり・背中の腰
             quiet=lambda P: np.maximum(.85 * (P[:, 1] < -.02) * rig.sm((P[:, 2] - 1.185) / .02) * rig.sm((1.36 - P[:, 2]) / .02) * (np.abs(P[:, 0]) < .165), .8 * rig.sm((P[:, 2] - 1.41) / .03) * (np.abs(P[:, 0]) < .2)), big=.0005, keyed=True, cap=.0015, wave=.45,
             pose=[*J, ("bend", [("T", s, tk(s), 51 + s, [("zig", 4, .80, 1.090, .80, .050, 9, .130, .0115, -.0072)]) for s in S2], None), ("twist.L", tw_(32, 55), None), ("twist.R", tw_(-32, 56), None)])
    m.update(yoke=.012, skirt=.12); C.bind(C.thick(jk, .0018), arm, m); m.pop("yoke"); m.pop("skirt"); obs.append(jk)
    def tx(x, z):
        lo, hi = 0., 1.55                                       # 横の位置 x になる角度
        for _ in range(14): t = (lo + hi) / 2; lo, hi = (t, hi) if C.wrap(bv, t, z)[0] < abs(x) else (lo, t)
        return math.copysign((lo + hi) / 2, x)
    at = lambda x, z, o=.0: C.wrap(bv, tx(x, z), z, o); R = lambda x, z: (lambda q: (float(q[0]), float(q[2])))(U(x, z)); tr_ = lambda x, z: (lambda q: (tx(*q), q[1]))(R(x, z))
    def face(x, z, o):                                          # 正面から見た (x, z) を面に落とす。前あきの中では、いちばん近い端の奥行きにする
        for k in range(60):
            h, n, _, _ = bv.ray_cast(Vector((x + math.copysign(.002 * k, x), -1, z)), Vector((0, 1, 0)), 1.1)
            if h is not None: break
        h, n = np.array((x, h[1], z)), np.array(n); return h + n * (o if n[1] < 0 else -o)
    # 前の重なり(着る人の左が上)。端は下えりの合わせ目からすそへ
    ov = [[at(a * (1 - u) + b * u, z, .0022 * min(1, 8 * u) - .0022 * max(0, 1 - 8 * u)) for u in np.linspace(0, 1, 12)] for z, a, b in [*((z_, -.02, b_) for z_, b_ in zip((1.214, 1.205, 1.196), (.006, .016, .028))), *zip(np.linspace(1.186, .868, 26), np.linspace(-.02, -.02, 26), np.interp(np.linspace(0, 1, 26), [0, .15, 1], [.040, .055, .062]))]]; add(jk, C.fix(C.grid("B_overlap", np.array(ov)[:, ::-1], suit, .0016, 1)))
    C.follow(obs[-1], [(jk, C.co(jk), {})], *C.cling(jk, C.co(obs[-1])))      # 骨の重みは上着の面から取る(別々に決めると、腰をひねったとき下の上着と交互に重なって縦の筋が出る)
    for s in S2:
        # 下えり。s=-1(着る人の右)が上で、中心を越えて反対側のボタンまで斜めに下りる。s=+1 はその下へ入り、V字の下端のすき間をふさぐ
        b0 = .046 if s > 0 else -.030; vs = np.linspace(0, 1, 18); z0, z1 = 1.180, 1.500; inn = lambda v: ((lambda w: (b0 - .006) * (1 - w) + (VEE(z0 + (z1 - z0) * v) + .002) * w)(float(rig.sm(v / .24))), z0 + (z1 - z0) * v); k = [0, .30, .62, .80, .84, 1]; outp = [(b0, 1.178), (.070, 1.262), (.108, 1.365), (.131, 1.432), (.122, 1.446), (.106, 1.487)]
        rows = []
        for v in vs:
            a, b = np.array((float(np.interp(v, [0, .13, .19], [.026, .002, inn(.19)[0]])), inn(v)[1]) if s > 0 and v < .19 else inn(v)), np.array([np.interp(v, k, [p[i] for p in outp]) for i in (0, 1)]); rows.append([face(*((lambda q: (s * q[0], q[1]))(a * (1 - u) + b * u)), .0050 + .0035 * math.sin(math.pi * min(1, u * 1.1)) * (1 - .6 * v) + (.0038 * (1 - float(rig.sm((v - .12) / .28))) if s < 0 else 0.)) for u in np.linspace(0, 1, 10)])
        G = np.array(rows); add(jk, C.fix(C.grid(f"B_lapel{s}", G[:, ::s], suit, .0022, 2)))
        for i, (x, z) in enumerate(((.101, 1.231), (.048, 1.144), (.048, 1.050))): p, n = C.wrap(bv, tr_(s * x, z)[0], R(x, z)[1], .0042 if x < .06 else .0016, full=True); add(jk, *C.button(f"B_b{s}{i}", p, n, .0112, .0042, btn, hole), rigid=p)
        q = [tr_(s * x, z) for x, z in ((.080, 1.086), (.142, 1.084), (.144, 1.040), (.080, 1.042))]; add(jk, C.patch(f"B_flap{s}", bv, C.quad(*q, 10, 5), suit, .0022, .0020, .0015), C.tubes(f"B_jet{s}", [C.path(bv, [q[0], q[1]], 20, .0030)], .0022, suit))
        add(jk, C.tubes(f"B_seam{s}", [C.path(bv, [(tx(s * .150, 1.37), 1.37), (tx(s * .105, 1.27), 1.27), (tx(s * .090, 1.13), 1.13), (tx(s * .110, .88), .88)], 60, .0003), C.path(bv, [(s * 2.45, 1.40), (s * 2.60, 1.25), (s * 2.66, 1.10), (s * 2.55, .88)], 60, .0003), C.path(bv, [(-1.5, .22), (-1.6, .46), (-1.6, .71)], 60, .0003, "A", s)], .0007, th))
        for i in range(3): p, n = C.wrap(bv, -2.0, .655 + .018 * i, .0012, "A", s, True); add(jk, *C.button(f"B_sb{s}{i}", p, n, .0062, .0026, btn, hole), rigid=p)
        add(jk, C.band(f"B_cuff{s}", [(.700, -.004), (.7300, -.0035), (.7320, -.0050), (.7300, -.0068), (.700, -.0068)], (.0345, .0355, .0375), shirt, s=s))
    add(jk, C.tubes("B_backseam", [C.path(bv, [(math.pi, 1.49), (math.pi, 1.20), (math.pi, .868)], 60, .0003)], .0007, th), C.tubes("B_vent", [C.path(bv, [(math.pi - .012, .965), (math.pi - .012, .867)], 20, .0010)], .0018, th), C.patch("B_welt", bv, C.quad(tr_(.085, 1.312), tr_(.128, 1.318), tr_(.128, 1.306), tr_(.085, 1.300), 6, 2), suit, .0012, .0016))
    def ring(u, w=.079, f=.052, b=.082, z=1.500, drop=.026, a0=2.35): t = -a0 + 2 * a0 * u; c = math.cos(t); return (w * math.copysign(abs(math.sin(t)) ** .95, t), (b if c > 0 else f) * c + .001, z - drop * max(0, -c)), np.array((math.sin(t), c * .9, 0)) / math.hypot(math.sin(t), c * .9)
    def cprof(u): e = abs(2 * u - 1); h = .026 * (1 - .75 * e ** 3); d = .017 + .033 * e ** 3; return [(0, -.008), (-.004, h * .5), (-.003, h), (.002, h + .003), (.008, h * .85), (.006 + d * .45, h * .05), (.004 + d, -.030 - .004 * e)]
    add(jk, C.collar("B_collar", ring, cprof, suit, bv, .0020, 44, 2, .006))
    # ---- シャツ・ネクタイ
    sh = C.garment("B_shirtbody", body.build(TORSO=SH), shirt, dict(T=(5, 13)), 3, lambda P, N: C.folds(shape(P, N), N, [], 5., .0008)); cut(sh, lambda P: (P[:, 1] < -.01) & ((abs(P[:, 0]) < .082) | (P[:, 2] > 1.44) & (abs(P[:, 0]) < .11)) | (P[:, 2] > 1.485) & (abs(P[:, 0]) < .098)); sb = C.tree(sh); m["yoke"] = .012; C.bind(C.thick(sh, .0010), arm, m); m.pop("yoke"); obs.append(sh)
    def sring(u): t = math.pi * (2 * u - 1); c = math.cos(t); return (.0655 * math.copysign(abs(math.sin(t)) ** .95, t), (.074 if c > 0 else .056) * c + .002, 1.500 - .020 * max(0, -c) ** 2), np.array((math.sin(t), c * .9, 0)) / math.hypot(math.sin(t), c * .9)
    def sprof(u): e = abs(2 * u - 1); h = .046 - .010 * e ** 4; return [(.002, -.010), (0, h * .5), (-.003, h), (.0005, h + .0025), (.0045, h * .93), (.0075, h * .5), (.0105 + .009 * e ** 5, h * .10 - .046 * e ** 6)]
    add(sh, C.collar("B_scollar", sring, sprof, shirt, None, .0014, 44, 2)); zk = 1.492; kn = np.array((0, -.0675, zk))   # えりは前の中心で閉じ、結び目はえりの折り山の約1cm下まで上げて、閉じたえりの前に置く
    T_ = []
    for z in np.linspace(zk - .008, 1.150, 30):
        w = float(np.interp(z, [1.15, 1.25, 1.40, zk - .008], [.036, .034, .024, .0135])); q = C.wrap(sb, 0, z); y = min(q[1], float(np.interp(z, [1.430, 1.438, 1.498], [0, -.0725, -.0610]))); T_.append([(x * w, y - .0030 - float(np.interp(z, [1.15, 1.38, zk - .03, zk - .008], [.0050, .0075, .0110, .0085])) * (1 - abs(x) ** 2.4), q[2]) for x in np.linspace(-1, 1, 9)])   # 閉じたえりの先より前を通す
    add(sh, C.fix(C.grid("B_tie", np.array(T_), tie, .0022, 1))); V = []
    for i, x in enumerate(np.linspace(0, 1, 7)):                 # 結び目: 上が広い台形
        w, d, z = .0215 - .0095 * x, .010 - .002 * x, zk + .017 - .036 * x; k = .72 if i in (0, 6) else 1; V.append([kn + (w * k * math.copysign(abs(math.cos(a)) ** .8, math.cos(a)), -d * k * math.sin(a), z - zk) for a in np.arange(20) * math.pi / 10])
    V = np.array(V); add(sh, C.sub(C.fix(C.mesh("B_knot", V.reshape(-1, 3), [(i * 20 + j, i * 20 + (j + 1) % 20, (i + 1) * 20 + (j + 1) % 20, (i + 1) * 20 + j) for i in range(6) for j in range(20)] + [tuple(range(20)), tuple(120 + j for j in range(20))], tie, V.reshape(-1, 3)[:, [0, 2]])), 1), rigid=kn)
    # ---- ワイドパンツ
    pf = []
    for s in S2: pf += [((s * .03, -.10, .86), (s * .13, -.08, .83), .012, .003), ((s * .04, .09, .80), (s * .14, .07, .76), .013, .003), ((s * .05, .07, .50), (s * .14, .05, .46), .016, .003), ((s * .14, -.05, .55), (s * .10, -.08, .42), .016, .002), ((s * .15, .02, .30), (s * .12, .07, .18), .018, .003), ((s * .02, -.09, .87), (s * .09, -.11, .80), .012, .004), ((s * .03, .08, .47), (s * .14, .06, .50), .013, .004), ((s * .04, -.08, .53), (s * .13, -.07, .49), .013, .003)]
    def crease(P, N):                                           # 前後の折り目を形で立て、しわを股・ひざ・裾へ
        a = np.abs(P[:, 0]); c = .091 + .005 * np.clip((.45 - P[:, 2]) / .38, 0, 1); k = np.exp(-np.abs(a - c) / .013) * (rig.sm((-N[:, 1] - .6) / .3) * rig.sm((.88 - P[:, 2]) / .06) + .8 * rig.sm((N[:, 1] - .6) / .3) * rig.sm((.80 - P[:, 2]) / .08)); return C.folds(P, N, [(a_, b, w, h * 1.7) for a_, b, w, h in pf], 6., .0030) + N * (.0055 * k)[:, None]
    pt = C.garment("B_slacks", body.build(TORSO=PT, LEG=PL), tr, dict(T=(0, 3), C=(0, 0), L=(0, 16)), 3, crease); pb = C.tree(pt); J = []
    for s, k in ((1, "L"), (-1, "R")):
        lg = lambda P, s=s: rig.sm(P[:, 0] * s / .012) * rig.sm((.885 - P[:, 2]) / .03)
        J += [("knee." + k, [("L", s, lg, 61 + s, [("zig", 3, 3.14, .505, 1.05, .048, 11, .160, .0150, -.0140), ("fan", 4, 2.25, .505, 150, 210, .005, .130, .0110, -.0044), ("fan", 4, -2.25, .505, -30, 30, .005, .130, .0110, -.0044), ("fan", 4, 0, .530, 45, 135, .030, .140, .0110, -.0036)])], None),
              ("hip." + k, [("L", s, lg, 63 + s, [("zig", 3, -.15, .790, 1.05, .050, 10, .190, .0180, -.0140), ("fan", 4, -1.15, .825, -75, -12, .010, .230, .0170, -.0100), ("fan", 5, 2.9, .850, -130, -50, .010, .230, .0175, -.0085)], (1.15, 1.2, .75))], lambda P, s=s: .8 * rig.sm((P[:, 0] * s) / .01) * rig.sm((P[:, 1] - .015) / .04) * rig.sm((P[:, 2] - .55) / .05))]
    C.rumple(pt, [("L", s, lambda P, s=s: rig.sm(P[:, 0] * s / .012) * rig.sm((.885 - P[:, 2]) / .03), 21 + s, [("fan", 3, -1.25, .838, -40, 15, .015, .130, .0110, -.0034), ("fan", 3, -1.95, .835, 155, 210, .015, .140, .0115, -.0038), (3, 3.14, .500, .8, .035, 0, 14, .120, .0125, -.0051), (2, .55, .330, .25, .040, 86, 4, .260, .0180, -.0045), (2, -.60, .320, .25, .040, 94, 4, .260, .0180, -.0045), (3, 0, .130, 3.1, .030, 0, 16, .130, .0120, -.0034)]) for s in S2], big=.0005, keyed=True, cap=.0015, wave=.45, pose=J)   # 股から・ひざ裏・すその折れ
    C.bind(C.thick(pt, .0016), arm, m); obs.append(pt)
    pa = [C.tubes("B_crease", [C.path(pb, [(0, .84), (0, .5), (0, .072)], 70, .0006, "L", s) for s in S2] + [C.path(pb, [(math.pi, .74), (math.pi, .4), (math.pi, .072)], 60, .0004, "L", s) for s in S2], .0011, tr), C.tubes("B_side", [C.path(pb, [(1.62, .86), (1.60, .5), (1.58, .072)], 60, .0003, "L", s) for s in S2], .0007, th)]; add(pt, *pa); lift = {pt.name, *(o.name for o in pa)}
    # ---- パンプス(履き口で切る)・ヒール・ストッキング
    so = C.garment("B_pumps", body.build(LEG=body_f.LEG[:15] + [(.135, .092, .0365, -.016, .054), (.100, .092, .0385, -.020, .0575)], FOOT=SF, floor=.0016, toe_tip=(.0980, -.246, .011)), shoe, dict(L=(16, 16), F=(0, 6)), 4); import bmesh; bm = bmesh.new(); bm.from_mesh(so.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > TOPL(v.co.y)], context="VERTS")
    for v in bm.verts:
        if v.is_boundary: v.co.z = float(TOPL(v.co.y))
    for _ in range(4): bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if v.is_boundary], factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(so.data); bm.free(); so.data.update(); C.thick(so, .0014); C.bind(so, arm, m); obs.append(so)
    for s in S2:
        V = []; hc = warp([[s * .0925, .060, .012]])[0]          # ヒール: 実寸で作って共通へ戻す
        for t in np.linspace(0, 1, 9): w = .0050 + .0150 * t ** 2.2; V += [hc * (1, 0, 0) + (w * math.cos(a) * .95, .060 - .008 * t ** 2 + w * (1.15 if math.sin(a) < 0 else .8) * math.sin(a), (hc[2] + .010) * t) for a in np.arange(20) * math.pi / 10]
        V = np.array(V); he = C.fix(C.mesh(f"B_heel{s}", unwarp(V), [(i * 20 + j, i * 20 + (j + 1) % 20, (i + 1) * 20 + (j + 1) % 20, (i + 1) * 20 + j) for i in range(8) for j in range(20)] + [tuple(range(20)), tuple(160 + j for j in range(20))], shoe, V[:, [0, 2]])); add(so, he, rigid=np.array((s * .0925, .060, .02)))
    st = C.body_part("B_stocking", m, nylon, lambda P: (P[:, 2] < .22) & (P[:, 2] > TOPL(P[:, 1]) - .007) & (P[:, 1] > -.12)); rig.skin(st, arm, m); obs.append(st)
    # ---- 手袋と首
    gl = C.body_part("B_gloves", m, glove, lambda P: abs(P[:, 0]) > .700); C.setco(gl, C.co(gl) + C.nrm(gl) * .0012); C.thick(gl, .0012); rig.skin(gl, arm, m); obs.append(gl); gt = C.tree(gl)
    gr = C.tubes("B_gloveribs", [[np.array(gt.ray_cast(Vector((s * x, y0 + (x - .77) * sp, 1.60)), Vector((0, 0, -1)), .4)[0] or (s * x, y0, 1.455)) + (0, 0, .0006) for x in np.linspace(.772, .808, 12)] for s in S2 for y0, sp in ((-.014, -.12), (.001, 0), (.016, .12))], .0009, glove); rig.skin(gr, arm, m); obs.append(gr)
    sk = C.body_part("B_body", m, C.skin_mat((206, 172, 154)), lambda P: (P[:, 2] > 1.492) & (abs(P[:, 0]) < .09)); sk.data.color_attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.zeros(4 * len(sk.data.vertices), "f4")); rig.skin(sk, arm, m); obs.append(sk)
    nm = {o.name: o for o in obs}; C.fold_sheet("B_fold_jacket", suit, arm, [(nm["B_jacket"], 1.), (nm["B_overlap"], 1.), *((nm[f"B_flap{s}"], .7) for s in S2)], C.fold_plan([("T", 1, .855, 1.46), ("A", 1, .170, .740), ("A", -1, .170, .740)], 2), FOLD_J, 81, lambda c: np.where((np.abs(c[:, 0]) < .182) | (c[:, 2] < 1.2), 0, np.where(c[:, 0] > 0, 1, 2)), calm_j, relax_j, ("bend", "elbow", "lift", "reach"), .182, (.20, .07, .25, .10))
    C.fold_sheet("B_fold_slacks", tr, arm, [(nm["B_slacks"], 1.)], C.fold_plan([("L", 1, .055, .945), ("L", -1, .055, .945)], 1), FOLD_P, 82, lambda c: np.where(c[:, 0] > 0, 0, 1), calm_p, relax_p, ("", "knee", "hip", ""), tone_=(.20, .07, .25, .10))
    C.flex(obs, arm, lambda o: flat if o.name in lift else warp)
    # ---- コート(ここから実寸)
    bones(arm); nu, rowsv = 56, np.concatenate([np.linspace(-.2, 0, 15)[:-1], np.linspace(0, 1, 60)]); us = np.concatenate([np.linspace(0, 1, nu + 1), np.linspace(1, 0, nu + 1)[1:]]); ss = np.array([1] * (nu + 1) + [-1] * nu)
    G = np.array([[coat(u, v, s) for u, s in zip(us, ss)] for v in rowsv])
    for _ in range(1): H = G.copy(); H[1:-1] = .25 * G[:-2] + .5 * G[1:-1] + .25 * G[2:]; G[8:24] = H[8:24]                                     # 肩の縁の角を丸める
    Q = [(u, v, s) for v in rowsv for u, s in zip(us, ss)]; co_ = sheet("B_coat", G, wool, red, .0042, False); i = G.shape[1] * 40 + 28; n = np.array(C.nrm(co_)[i])
    if n @ (G[40, 28] * (1, 1, 0)) < 0: bpy.data.objects.remove(co_); co_ = sheet("B_coat", G, wool, red, .0042, True)
    for f in co_.data.polygons:                                 # 裏地: 肩の上と、上げた腕の下に当たる脇は黒(布がめくれても赤が表に出ない)
        x, y, z = f.center
        if z > 1.40 or abs(x) > .20 and abs(y) < .055 and 1.17 < z < 1.21: f.material_index = 0
    obs.append(bind_coat(co_, arm, Q)); ct = C.tree(co_)
    for s in S2:
        # 下えり(前の端から外へ折り返す)・ポケットのふた・袖・ボタン
        vs = np.linspace(-.185, .30, 26); wd = lambda v: float(np.interp(v, [-.2, -.10, -.085, 0, .15, .30], [.15, .23, .285, .255, .150, .004])); q = [(wd(v) * w, v, s) for v in vs for w in np.linspace(0, 1, 9)]; P = np.array([coat(u, v, s_, .0075 + .006 * math.sin(math.pi * min(1, u / (wd(v) + 1e-6)))) for u, v, s_ in q]).reshape(26, 9, 3); obs.append(bind_coat(C.fix(sheet(f"B_clapel{s}", P, wool, None, .0030, s < 0)), arm, q))
        q = [(u, v, s) for v in np.linspace(.375, .425, 5) for u in np.linspace(.15, .29, 10)]; obs.append(bind_coat(C.fix(sheet(f"B_cflap{s}", np.array([coat(*x, .0035) for x in q]).reshape(5, 10, 3), wool, None, .0026, s < 0)), arm, q))
        an = np.linspace(0, 2 * math.pi, 41); vv = np.concatenate([np.linspace(0, .07, 7)[:-1], np.linspace(.07, 1, 40)]); q = [(0, v, s) for v in vv for a in an]; P = np.array([slv(v, a, s) for v in vv for a in an]).reshape(len(vv), 41, 3); sl = sheet(f"B_csleeve{s}", P, wool, red, .0032, s > 0); [setattr(f, "material_index", 0) for f in sl.data.polygons if f.center.z > 1.]; obs.append(bind_coat(sl, arm, q, "w"))
        for i in range(3): a = 2.0; p = slv(.90 + .026 * i, a, s, .001); n = np.array((s * .35, .9, 0)); obs.append(bind_coat(C.knob(f"B_cs{s}{i}", p, n, .0078, .003, cb), arm, [(0, .92, s)], "w"))
    us_ = np.linspace(.2, .8, 61); um = float(us_[np.argmin([abs(coat(u, -.10, 1)[1] - .004) for u in us_])]); ln = [[(1., v, 1) for v in np.linspace(-.18, .97, 90)], *[[(.80, v, s) for v in np.linspace(.03, .97, 80)] for s in S2], *[[(um, v, s) for v in np.linspace(-.19, -.01, 24)] for s in S2]]      # 背の中心・背の左右・肩の縫い目
    obs.append(bind_coat(C.tubes("B_cline", [[coat(*x, .0006) for x in l] for l in ln], .0014, wool, 6), arm, [x for l in ln for x in l for _ in range(6)]))
    for i, v in enumerate((.315, .435)): p = coat(.035, v, 1, .002); n = coat(.035, v, 1, .01) - p; obs.append(bind_coat(C.knob(f"B_cb{i}", p, n, .0125, .0045, cb), arm, [(.035, v, 1)]))
    def kring(u): t = -2.42 + 4.84 * u; c = math.cos(t); return (.084 * math.copysign(abs(math.sin(t)) ** .95, t), .008 + (.084 if c > 0 else .074) * c, 1.490 - .020 * max(0, -c)), np.array((math.sin(t), c * .9, 0)) / math.hypot(math.sin(t), c * .9)
    def kprof(u): e = abs(2 * u - 1); h = .016 * (1 - .5 * e ** 3); d = .026 + .044 * e ** 3; return [(0, -.006), (-.004, h * .5), (-.003, h), (.003, h + .004), (.010, h * .85), (.008 + d * .5, -.010), (.008 + d, -.042 - .002 * e)]
    k = C.collar("B_ccollar", kring, kprof, wool, ct, .0034, 44, 2, .008); obs.append(bind_coat(k, arm, [(.5, -.2, 1)]))
    if SIM: drape(arm, obs)
    return obs


if __name__ == "__main__":                                      # コートの形の検査(bpy不要の所だけ)
    P = np.array([[coat(u, v) for u in np.linspace(0, 1, 30)] for v in np.linspace(0, 1, 20)]); assert (np.diff(P[..., 2], axis=0) < 0).all() and .28 < P[..., 0].max() < .34 and abs(P[-1, :, 2] - HEM).max() < 1e-6; print("コートOK", P.min((0, 1)), P.max((0, 1)))
