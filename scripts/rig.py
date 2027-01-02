"""素体・服に共通の骨と重み。位置だけで決まるので、体と服を同じ式で動かせる。
動かす骨の名前51本はKimodo/Handcraftの読み込み(ai_motion.py)に合わせる。forearm_tw は手首のひねりを半分受ける枝の骨(主骨の間には挟まない)。
upper_arm_sw・thigh_sw は、肩・股のねじれだけを受けない枝の骨(向きは上腕・ももと同じ)。付け根のねじれを、ひじ・ひざまでの長さ全体に散らす。"""
import numpy as np
NF = ("index", "middle", "ring", "pinky", "thumb")
CUT = {f: (.04, .36, .65, 1.) for f in NF}; CUT["thumb"] = (.15, .48, .73, 1.)
SPREAD = True                                                   # 肩・股のねじれを散らす(False=前の版。比べるとき用)
TWIST = .75                                                     # 手首のひねりのうち、前腕の半ばから先が受ける割合
sm = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def bones(m):
    """[(名前, 頭, 尾, 親, ロールの向き)]。左(+X)を作って右へ写す"""
    J = m["J"]; S, E, W, H, K, A, T = (np.array(J[k], float) for k in ("SHO", "ELB", "WRI", "HIP", "KNE", "ANK", "TOE"))
    B = [("hips", (0, .012, .955), (0, .012, 1.05), None, (0, -1, 0)), ("spine", (0, .012, 1.05), (0, .004, 1.22), "hips", (0, -1, 0)), ("chest", (0, .004, 1.22), (0, .022, 1.50), "spine", (0, -1, 0)),
         ("neck", (0, .022, 1.50), (0, .004, 1.60), "chest", (0, -1, 0)), ("head", (0, .004, 1.60), (0, .004, 1.80), "neck", (0, -1, 0))]
    for s, sx in (("L", 1), ("R", -1)):
        q = lambda p: (sx * float(p[0]), float(p[1]), float(p[2])); up, n = (0, 0, 1), lambda x: f"{x}.{s}"
        B += [(n("shoulder"), q((.022, -.005, 1.462)), q(S), "chest", up), (n("upper_arm"), q(S), q(E), n("shoulder"), up), (n("upper_arm_sw"), q(S), q(E), n("shoulder"), up), (n("forearm"), q(E), q(W), n("upper_arm"), up),
              (n("forearm_tw"), q((E + W) / 2), q(W), n("forearm"), up), (n("hand"), q(W), q(W + (.08, 0, -.005)), n("forearm"), up)]
        for f in NF:
            b, t = m["FINGERS"][f]
            for i in range(3): B.append((f"{f}{i + 1}.{s}", q(b + (t - b) * CUT[f][i]), q(b + (t - b) * CUT[f][i + 1]), n("hand") if i == 0 else f"{f}{i}.{s}", up))
        B += [(n("thigh"), q(H), q(K), "hips", (0, -1, 0)), (n("thigh_sw"), q(H), q(K), "hips", (0, -1, 0)), (n("shin"), q(K), q(A), n("thigh"), (0, -1, 0)), (n("foot"), q(A), q(T), n("shin"), up), (n("toe"), q(T), q((T[0], -.18, .016)), n("foot"), up)]
    if "warp" in m: B = [(n, *(tuple(map(float, p)) for p in m["warp"]([h, t])), pa, r) for n, h, t, pa, r in B]   # 体格ちがい(body_f.py): 関節の位置だけ写す
    return B


def weights(P, m, hand=True):
    """点ごとの重み {骨: [N]}。hand=Falseは服用(指の重みを付けない)"""
    P = m["unwarp"](P) if "unwarp" in m else np.asarray(P, float); x, y, z = P.T; a = np.abs(x); J, N = m["J"], len(P); W = {}
    def put(k, v, side=False):
        if not side: W[k] = W.get(k, 0) + v; return
        for s, on in (("L", x >= 0), ("R", x < 0)): W[f"{k}.{s}"] = W.get(f"{k}.{s}", 0) + v * on
    def chain(t, knots):
        w = {knots[0][0]: np.ones(N)}
        for k, at, wid in knots[1:]:
            f = sm((t - at) / wid + .5); w = {n: v * (1 - f) for n, v in w.items()}; w[k] = w.get(k, 0) + f
        return w
    yk = m.get("yoke", 0.)                                      # 上着: 肩の縫い目の角を立てる(境目を外へ、混ぜる幅を狭く)
    top = sm((z - 1.43) / .05)                                  # 肩の上は広く、脇は狭く混ぜる(腕を上げたときの折れ目をなだらかに)
    arm = sm((a - .172 - (.020 + yk) * top) / (.095 + (.055 - 3 * yk) * top) + .5) * np.maximum(sm((z - 1.285) / .095), sm((a - .205) / .04) * sm((z - 1.25) / .05))
    back = sm(y / .06); zc = .905 + .045 * sm((a - .02) / .12) - (.04 if SPREAD else .055) * back; wid = .075 + (.14 if SPREAD else .06) * back   # お尻は広く混ぜて、しゃがんだときの伸びを散らす
    if "skirt" in m: zc, wid = zc + .02, wid + .06              # 上着はズボンより上から早めに動かす(太ももの付け根が突き抜けない)
    leg = sm((zc - z) / wid + .5) * (1 - .5 * sm((.025 - a) / .025) * sm((z - .84) / .05)) * (1 - arm)
    body = 1 - arm - leg
    sh = (.6 + .3 * top) * sm((a - .04) / .11) * sm((z - 1.36) / .08)
    for k, v in chain(z, [("hips", 0, 0), ("spine", 1.045, .11), ("chest", 1.20, .13), ("neck", 1.505, .05), ("head", 1.592, .035)]).items(): put(k, v * body * (1 - sh))
    put("shoulder", sh * body, True)
    A = chain(a, [("upper_arm", 0, 0), ("forearm", J["ELB"][0], .075), ("forearm_tw", (J["ELB"][0] + J["WRI"][0]) / 2, .20), ("hand", J["WRI"][0], .045)])
    fin = np.zeros(N)
    if hand:
        q = np.stack([a, y, z], 1); best = np.full(N, np.inf); own = np.full(N, -1); tt = np.zeros(N)
        for i, f in enumerate(NF):
            b, t = m["FINGERS"][f]; u = np.clip((q - b) @ (t - b) / ((t - b) @ (t - b)), -.3, 1); d = np.linalg.norm(q - b - np.clip(u, 0, 1)[:, None] * (t - b), axis=1)
            r, lo = (.024, .12) if f == "thumb" else (.0155, 0.)
            ok = (u > lo) & (d < r) & (d < best); best[ok], own[ok], tt[ok] = d[ok], i, u[ok]
        for i, f in enumerate(NF):
            k2, k3, st, sw = (.48, .73, .28, .28) if f == "thumb" else (.36, .65, .08, .16); on = own == i
            for k, v in chain(tt, [("hand", 0, 0), (f + "1", st, sw), (f + "2", k2, .09), (f + "3", k3, .09)]).items(): put(k, v * on * arm, True)
            fin += on
    f = np.clip((a - .19) / .23, 0, 1) if SPREAD else 1.; A["upper_arm_sw"] = A["upper_arm"] * (1 - f); A["upper_arm"] = A["upper_arm"] * f
    for k, v in A.items(): put(k, v * arm * (1 - fin), True)
    h = m.get("skirt", .02)                                       # 同じく、脚の間がとがって下がらないよう、左右を広くなだらかに混ぜる
    left = sm((x + h) / (2 * h))
    if SPREAD and "skirt" not in m: left = .5 + .5 * np.sign(x) * sm((a + np.maximum(0, .868 - z)) / .06)   # 股の縫い目からの遠さで混ぜ、6cm下で反対側の脚を0にする(混ぜると内ももが裂けたように伸びる)
    if "skirt" in m:                                            # 上着のすそは脚に直に付けず、すそ用の骨(前・後ろ)に付ける
        f = 1 - sm((y + .07) / .09)
        for s, l in (("L", left), ("R", 1 - left)): W[f"hem_f.{s}"], W[f"hem_b.{s}"] = leg * l * f, leg * l * (1 - f)
        return W
    for k, v in chain(-z, [("thigh", -9, 0), ("shin", -J["KNE"][2], .10 if hand or not SPREAD else .15), ("foot", -J["ANK"][2] + .012, .06)]).items():
        toe = sm((J["TOE"][1] + .01 - y) / .04 + .5) * (k == "foot")
        for s, l in (("L", left), ("R", 1 - left)):
            W[f"{k}.{s}"] = W.get(f"{k}.{s}", 0) + v * (1 - toe) * leg * l
            if k == "foot": W[f"toe.{s}"] = v * toe * leg * l
    f = np.clip((.90 - z) / .32, 0, 1) if SPREAD else 1.
    for s in "LR": W[f"thigh_sw.{s}"] = W[f"thigh.{s}"] * (1 - f); W[f"thigh.{s}"] = W[f"thigh.{s}"] * f
    return W


def skin(obj, arm, m, hand=True, smooth=None, iters=12):
    """Blenderの物体に重みを付けて骨につなぐ。smooth=ならす範囲(点の条件)"""
    import bpy
    me = obj.data; n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    W = weights(co, m, hand); names = list(W); M = np.stack([np.broadcast_to(W[k], n) for k in names], 1).astype(float)
    e = np.empty(len(me.edges) * 2, int); me.edges.foreach_get("vertices", e); e = e.reshape(-1, 2); a = np.abs(co[:, 0]); z = co[:, 2]
    mask = ((z > .78) & (a < .30)) if smooth is None else smooth(co)
    deg = np.bincount(e.ravel(), minlength=n)[:, None].clip(1)
    for _ in range(iters):
        acc = np.zeros_like(M); np.add.at(acc, e[:, 0], M[e[:, 1]]); np.add.at(acc, e[:, 1], M[e[:, 0]]); M[mask] = (.5 * M + .5 * acc / deg)[mask]
    cut = np.sort(M, 1)[:, -5][:, None]; M[M < cut] = 0; M /= M.sum(1, keepdims=True)
    for j, k in enumerate(names):
        g = obj.vertex_groups.new(name=k)
        for i in np.nonzero(M[:, j] > 1e-3)[0]: g.add([int(i)], float(M[i, j]), "REPLACE")
    hook(obj, arm, m, co)


def hook(obj, arm, m, co):
    """骨につなぐ。体積を保つ変形は脇で外へふくらむので、肩まわりだけ普通の変形へなめらかに混ぜる(点の組 _lbs)"""
    q = m["unwarp"](co) if "unwarp" in m else co; w = .85 * (1 - sm((np.linalg.norm((np.abs(q) * (1, 0, 1) - (.185, 0, 1.385)) / (.085, 1, .135), axis=1) - .45) / .75))
    w = np.maximum(w, .5 * (1 - sm((np.abs(q[:, 2] - .50) - .05) / .08)))                   # ひざ: 深く曲げたとき丸い球にならないように
    md = obj.modifiers.new("rig", "ARMATURE"); md.object = arm; md.use_deform_preserve_volume = True; obj.parent = arm
    if w.max() > .01:
        g = obj.vertex_groups.new(name="_lbs"); [g.add([int(i)], float(w[i]), "REPLACE") for i in np.nonzero(w > .01)[0]]
        m2 = obj.modifiers.new("rig2", "ARMATURE"); m2.object = arm; m2.use_multi_modifier = True; m2.vertex_group = "_lbs"


def armature(m, name="rig"):
    import bpy
    from mathutils import Vector
    d = bpy.data.armatures.new(name); o = bpy.data.objects.new(name, d); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT")
    for n, h, t, p, r in bones(m):
        b = d.edit_bones.new(n); b.head, b.tail = h, t; b.align_roll(Vector(r)); b.parent = d.edit_bones[p] if p else None
    bpy.ops.object.mode_set(mode="OBJECT")
    for s in "LR":
        c = o.pose.bones["forearm_tw." + s].constraints.new("COPY_ROTATION"); c.target, c.subtarget = o, "hand." + s; c.use_x = c.use_z = False; c.owner_space = c.target_space = "LOCAL"; c.influence = TWIST
        for a, b in (("upper_arm", "forearm"), ("thigh", "shin")): c = o.pose.bones[f"{a}_sw.{s}"].constraints.new("DAMPED_TRACK"); c.target, c.subtarget, c.track_axis = o, f"{b}.{s}", "TRACK_Y"
    return o


if __name__ == "__main__":
    import body
    m = body.build(); W = weights(m["V"], m); s = sum(W.values()); names = {b[0] for b in bones(m)}
    assert np.allclose(s, 1, atol=1e-6), (s.min(), s.max()); assert set(W) <= names, set(W) - names
    used = {k for k, v in W.items() if np.max(v) > .9}; print("骨", len(names), "重みが9割を超える点の無い骨", sorted(names - used))
