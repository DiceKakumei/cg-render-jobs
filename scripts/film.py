"""全85カットの配置表と描画。 -- <part> [幅] [サンプル]
part: c01 (決めコマ) / c01@1.5 (カット内の秒) / 「+」でつなぐ / all3of12 (決めコマを12組に分けた3組目)
座標: 交差点の中心=原点、+X=画面の右(B側)、-X=左(A側)、カメラは -Y 側。人の向き yaw: 90=+X、-90=-X、0=-Y(手前)、180=+Y(奥)"""
import bpy, bmesh, json, math, re, sys, time, pathlib
import numpy as np
from mathutils import Matrix, Vector, Quaternion
H = pathlib.Path(__file__).parent; sys.path[:0] = [str(H)]; import ab_city as ab, fx_lib as X, ai_motion as AM, cg_retarget as T, cg_hands as HA, body, rig, cloth_a, cloth_bf, sew, head_a, head_bl, face_bl, mic_stand
PART, *opt = sys.argv[sys.argv.index("--") + 1:]; RW = int(opt[0]) if opt else 640; SP = int(opt[1]) if len(opt) > 1 else 12
SEC = [4, 3, 4, 3, 4, 3, 4, 4, 3, 3, 4, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 4, 4, 2, 3, 4, 4, 2, 3, 4, 5, 4, 3, 2, 3, 5, 2, 2, 4, 3, 4, 5, 4, 4, 2, 3, 4, 2, 4, 4, 3, 4, 3, 4, 3, 4, 4, 5, 4, 4, 6, 4, 2, 4, 5, 4, 5, 3, 5, 3, 3, 3, 3, 4, 4, 4, 3, 2, 4, 4, 4, 3, 3, 3, 5]
IDS = [f"c{i + 1:02d}" for i in range(85)]; START = dict(zip(IDS, np.cumsum([0] + SEC).tolist())); assert sum(SEC) == 300
A_ = lambda p: np.array(p, float); UP = Vector((0, 0, 1)); sm = lambda t, a, b: float(X.sm((t - a) / (b - a))); lerp = lambda a, b, k: A_(a) + (A_(b) - A_(a)) * k
PICK = json.loads((H.parent / "motion/picks.json").read_text()); PICK.update(c11="motion/gpx/gp_1a.npz")

NECK = .028      # Aの頭を下げる量。あご先から鎖骨のくぼみまで、男性の平均は身長の約4.9%(ANSUR II)。元は約6.3%で首が長かった


class Char:
    def __init__(s, who):
        K, HM = (cloth_a, head_a) if who == "A" else (cloth_bf, None); m = getattr(K, "base", body.build)(); s.who, s.K = who, K; s.arm = a = rig.armature(m, who); s.obs = K.build(a, m); O = s.O = {}
        if who == "A": O.update(face_bl.build(who, HM.LOOK, rest=getattr(HM, "REST", {}))); G, g = HM.strands(O["_h"]); O["hair"] = head_bl.curves("hair_" + who, G, g, head_bl.hair_mat("hair_" + who, *getattr(HM, "HAIR", ((.011, .010, .011), (.72, .43, .17)))))
        s.fit = s.neck(O, a, m)
        s.all = [o for o in [*s.obs, *[v for k, v in O.items() if not k.startswith("_")]] if o.type != "ARMATURE"]; s.R = T.Rig(a); s.S = a.scale[0]; s.st = {}; s.clips = {}; s.skin = [o for o in s.obs if o.type == "MESH" and len(o.data.vertices) > 2000]; a.hide_render = True; a.rotation_mode = "XYZ"
        me = bpy.data.meshes.new("horn"); V, F, _ = X.join([X.horn((x, -.01, 1.77), (0, 0, 1), (x * 12, 0, .1), .34) for x in (-.05, .05)]); me.from_pydata(V.tolist(), [], F); s.horn = h = bpy.data.objects.new("horn_" + who, me); bpy.context.scene.collection.objects.link(h); h.parent, h.parent_type, h.parent_bone = a, "BONE", "head"; b = a.data.bones["head"]
        h.matrix_parent_inverse = (a.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted() @ s.fit; h.visible_camera = h.visible_glossy = h.visible_diffuse = False; h.hide_render = True      # 落ちる影にだけ出る角

    def neck(s, O, a, m):
        """A=頭の面を、えりの中(z=1.42)まで延ばして1枚にする(別々の面を突き合わせると、色と曲がり方がずれて継ぎ目が見える)。B=頭は無い。首はえりの縁の少し下で切り、中は真っ黒"""
        o = bpy.data.objects[s.who + "_body"]
        if s.who == "B":
            K = bpy.data.objects["B_scollar"]; k = A_([v.co for v in K.data.vertices]); c = (k.min(0) + k.max(0)) / 2; ka = np.arctan2(k[:, 1] - c[1], k[:, 0] - c[0]); kr = np.hypot(*(k - c).T[:2]); H_ = np.arange(72) * np.pi / 36; R_ = []
            for h in H_: n = abs((ka - h + np.pi) % (2 * np.pi) - np.pi) < .14; z = k[n, 2].max() - .012; R_.append((kr[n & (abs(k[:, 2] - z) < .009)].min() + .0015, z))
            R_ = A_(R_)
            for _ in range(3): R_ = .25 * np.roll(R_, 1, 0) + .5 * R_ + .25 * np.roll(R_, -1, 0)
            V = np.c_[c[0] + R_[:, 0] * np.cos(H_), c[1] + R_[:, 0] * np.sin(H_), R_[:, 1]]; V = np.r_[V, [V.mean(0) - (0, 0, .02)]]; me = bpy.data.meshes.new("B_void"); me.from_pydata(V.tolist(), [], [(i, (i + 1) % 72, 72) for i in range(72)]); print("えりの中 半径", R_[:, 0].min().round(4), R_[:, 0].max().round(4), "高さ", R_[:, 1].min().round(3), R_[:, 1].max().round(3), flush=True)
            o.data = me; me.materials.append(head_bl.plain("void", (0, 0, 0), 1., 0.)); next(q for q in me.materials[0].node_tree.nodes if q.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = 0.
            for i, v in enumerate(V):
                for g in K.data.vertices[int(((k - v) ** 2).sum(1).argmin())].groups: q = K.vertex_groups[g.group].name; (o.vertex_groups.get(q) or o.vertex_groups.new(name=q)).add([i], g.weight, "REPLACE")
            return Matrix.Translation(m["warp"](np.array([(0, .0035, 1.54)]))[0]) @ Matrix.Scale(.923, 4) @ Matrix.Translation((0, -.005, -1.54))      # 影にだけ出る角の位置
        from mathutils.bvhtree import BVHTree
        from mathutils.kdtree import KDTree
        bm = bmesh.new(); bm.from_mesh(o.data); tree = BVHTree.FromBMesh(bm); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > 1.5405 and abs(v.co.x) < .3], context="VERTS"); bm.to_mesh(o.data); bm.free()
        hd = O["head"]; bm = bmesh.new(); bm.from_mesh(hd.data); sk = list(bm.verts)[-384:]; assert max(v.co.z for v in sk) < 1.5405; bmesh.ops.delete(bm, geom=sk, context="VERTS")      # 継ぎ目をかくす帯は要らなくなる
        rp, SH, dz = bm.verts.layers.float_vector["rp"], bm.verts.layers.shape.values(), Vector((0, 0, NECK))
        E = [v for v in bm.verts if v.is_boundary and v.co.z < 1.5405]
        for v in bm.verts:
            v.co -= dz
            for l in SH: v[l] = v[l] - dz
        for k_, q in O.items():
            if not k_.startswith("_") and q is not hd: q.location.z -= NECK
        assert len(E) == 128, len(E); c = sum((v.co for v in E), Vector()) / 128; E.sort(key=lambda v: math.atan2(v.co.y - c.y, v.co.x - c.x)); K = A_([v.co for v in E]); u = (K - A_(c)) * (1, 1, 0); r0 = np.hypot(*u.T[:2]); u /= r0[:, None]
        def ring(z, old): h = [tree.ray_cast(Vector((c.x, c.y, z)), Vector(q), .11)[3] for q in u]; return A_([b if a is None else a for a, b in zip(h, old)])
        zt = 1.540 - NECK; rb = ring(zt - .005, r0); k = r0 / rb; print("首の輪 頭/体の半径", k.min().round(3), k.max().round(3), flush=True); Z = np.linspace(zt - .006, 1.420, 20); Q = [K]; r = rb
        for z in Z: r = ring(z, r); Q.append(A_((c.x, c.y, 0)) + u * (r * (1 + (k - 1) * sm(z, zt - .055, zt)))[:, None] + (0, 0, z))
        Q = np.stack(Q)
        for _ in range(4): Q[1:-1] = .25 * Q[:-2] + .5 * Q[1:-1] + .25 * Q[2:]
        cl, zn = (bm.verts.layers.float_color[n] for n in ("col", "zone")); C0 = A_([v[cl] for v in E]); C1 = C0.mean(0); rows = [E]
        for v in bm.verts:
            if v.co.z < zt + .04: q = v[zn].copy(); q[2] *= sm(v.co.z, zt, zt + .04); v[zn] = q      # 写真の肌から1色の肌へ、ふちの上4cmで移す
        for i, q in enumerate(Q[1:]):
            rows.append([bm.verts.new(p) for p in q])
            for v, a_ in zip(rows[-1], C0 + (C1 - C0) * min(1, i / 6)):
                v[cl] = a_; v[zn] = (0, 0, 0, 1); v[rp] = v.co + dz
                for l in SH: v[l] = v.co
        for a_, b in zip(rows, rows[1:]):
            for i in range(128): f = bm.faces.new((a_[i - 1], b[i - 1], b[i], a_[i])); f.smooth = True
        N_ = [v for v in bm.verts if zt - .025 < v.co.z < zt + .035 and not v.is_boundary]; C_ = [v.co.copy() for v in N_]; w_ = [sm(v.co.z, zt + .035, zt + .015) for v in N_]      # うなじの深い横じわが継ぎ目に見えるので、ふちの前後をならす
        for _ in range(12): bmesh.ops.smooth_vert(bm, verts=N_, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v, q, w in zip(N_, C_, w_):
            dl = (v.co - q) * w; v.co = q + dl
            for l in SH: v[l] = v[l] + dl
        bm.verts.index_update(); ri, pi = [v.index for v in E], A_([[v.index for v in w] for w in rows[1:]]).astype(int); bm.to_mesh(hd.data); bm.free(); hd.data.update(); head_bl.attach(O, a, m, low=NECK)
        kd = KDTree(len(o.data.vertices)); [kd.insert(v.co, v.index) for v in o.data.vertices]; kd.balance(); gn = lambda ob, i: {ob.vertex_groups[g.group].name: g.weight for g in ob.data.vertices[i].groups}; RW_ = [gn(hd, i) for i in ri]
        for w, z in zip(pi, Z):
            f = sm(z, zt - .05, zt)
            for i, e in zip(w, RW_):
                i = int(i); b = gn(o, kd.find(hd.data.vertices[i].co)[1]); [g.remove([i]) for g in hd.vertex_groups]
                for n in {*b, *e}: (hd.vertex_groups.get(n) or hd.vertex_groups.new(name=n)).add([i], b.get(n, 0) * (1 - f) + e.get(n, 0) * f, "REPLACE")
        bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x) < .3], context="VERTS"); bm.to_mesh(o.data); bm.free(); return Matrix()

    def show(s, on): [setattr(o, "hide_render", not on) for o in s.all]; s.horn.hide_render = True

    def pose(s, u, t, clip, t0=0., at=(0, 0), yaw=0., mic=None, face=None, hd=0., path=None, tilt=(0, 0), ride=None, hands={}, hold=None, still=True, level=None, raw=False, **_):
        """clip=picks.json のキー、t0=カットの頭で動きの何秒目か(関数なら、カットのu秒目に動きの何秒目を見せるか)、at=そのときの立ち位置、path(u)=位置の上書き、hold=その秒で動きを止める、ride(t)=乗っている物の動き、hd=動き自体の向きのずれ、hands=HANDS の書き方の指の動き"""
        c = s.clips.get(clip) or s.clips.setdefault(clip, AM.load_kimodo(str(H.parent / PICK[clip]))); R = s.R; T_ = lambda v: max(0., min(t0(v) if callable(t0) else t0 + v, hold or 1e9, c.dur)); f = c.at(T_(u)); p = A_(path(u)) if path else A_(at); u0 = 0.; tilt = tilt(u) if callable(tilt) else tilt
        if path:      # 置き場所が動いている間は動きの側の移動を消し、止まっている間はそのまま使う(足が滑らない)
            u0 = u
            while u0 > min(0., u) + 1e-6 and abs(A_(path(u0 - 1 / 30))[:2] - p[:2]).max() < 1e-4: u0 = max(u0 - 1 / 30, min(0., u))
            if u0 > min(0., u) + 1e-6:      # 止まった時刻をきっちり出す(コマごとにずれると、足が震える)
                lo = u0 - 1 / 30
                for _ in range(12): m_ = (lo + u0) / 2; lo, u0 = (lo, m_) if abs(A_(path(m_))[:2] - p[:2]).max() < 1e-4 else (m_, u0)
        r0 = c.at(T_(u0))["hips"]; f["hips"] = f["hips"] - Vector((r0.x, r0.y, 0)); W, hips, P = R.pose(c, f); k = (clip, repr(hands)); fg = lambda W, P, t: [s.hc.apply(W, P, q, t) for q in ({d: REST[d] for d in hands}, hands)]      # 力を抜いた手の上に、そのカットの手の動きを重ねる
        if not hasattr(s, "sh"): s.sh = AM.shell([o for o in s.obs if o.type == "MESH" and "coat" not in o], R); s.gr = {}; s.hc = AM.Hands(GLB, R)
        g = s.gr.get(k) or s.gr.setdefault(k, AM.Ground(R, s.sh, c, fg)); hips = hips + Vector((0, 0, g.at(W, P, T_(u) * c.fps, min(1., (u - u0) * 5) if path and u0 > min(0., u) + 1e-6 and abs(A_(path(u0 - 1 / 30))[:2] - p[:2]).max() < 1 else 1.))); z = p[2] if len(p) > 2 else ab.ground(p[0], p[1]) if t >= 153.5 else .0
        if level is not None: HA.level_head(R, W, P, level)
        s.arm.location = (p[0], p[1], z); s.arm.rotation_euler = (math.radians(tilt[0]), math.radians(tilt[1]), math.radians(yaw - hd)); bpy.context.view_layer.update()
        if ride: s.arm.matrix_world = Matrix(ride(t)) @ s.arm.matrix_world.copy()
        fg(W, P, T_(u))
        if s.who == "B": n = SEC[int(np.searchsorted(list(START.values()), t + 1e-6, "right")) - 1]; s.cut = g, T_(0) * c.fps, T_(n) * c.fps, T_(u) * c.fps, r0; grip(s, W, P, mic)
        R.apply(W, hips); bpy.context.view_layer.update()
        if raw: return sew.grab(s.arm)
        head_bl.express(s.O, **(face or {}))
        if s.who == "B":
            i = min(max(0, round((u - s.u0) * 30)), len(s.P) - 1); bpy.context.scene.frame_set(1 + i); sew.blend(s.arm, {}, s.P[i], 1.); M = s.arm.matrix_world.copy(); M.translation -= M.to_3x3() @ s.arm.data.bones["hips"].matrix_local.to_3x3() @ s.off[i]; s.arm.matrix_world = M; bpy.context.view_layer.update(); s.K.swing(s.arm, {})
            bpy.context.view_layer.update()

    def coat(s, c, a, b, t, spec):
        """カットcの a〜b秒のコートを布で計算する。shortcut: 置き場所の移動(path・ride)で受ける風は入れていない。投げ飛ばされるカットで足りなければ風を足す"""
        if getattr(s, "key", None) == c and s.u0 <= a + .02 and b <= s.u1 + .02: return
        n = 24 + round(30 * max(0., spec.get("t0", 0))) if c in BOW else 24; P = [s.pose(a + (i - n) / 30, t, raw=True, **spec) for i in range(n + 1 + round((b - a) * 30))]; h = [p["hips"][0] for p in P]; o = Vector(); s.off = []      # 瞬間移動(c69)のコマは布に見せない。ずらした分は描くときに置き場所で戻す
        for i, x in enumerate(h[:]):
            if i and (x - h[i - 1]).length * s.S > .25: o = o + h[i - 1] - x
            s.off.append(o.copy())
        for p, d in zip(P, s.off): p["hips"] = (p["hips"][0] + d, p["hips"][1])
        s.off = s.off[n:]; h = [p["hips"][0] for p in P]; v = max((h[i + 12] - h[i]).length for i in range(len(h) - 12)) / .4 * s.S
        s.arm.location = s.arm.rotation_euler = (0, 0, 0); bpy.context.view_layer.update(); walk = v > .6 and not spec.get("mic"); s.P = s.K.shot(s.arm, s.obs, P, str(out / f"coat_{c}.npz"), 1, n, walk); s.key, s.u0, s.u1 = c, a, b; (out / f"coat_{c}.npz").unlink(); print("コート", c, "腰の速さm/s", round(v, 2), "歩き" if walk else "", flush=True)

    def at(s, b, k=0.): q = s.arm.pose.bones[b]; return A_(s.arm.matrix_world @ q.head.lerp(q.tail, k))
    def palm(s, d="R"): return s.at("middle1." + d)
    def surf(s, n=5000):
        """今の表面の点と向き(世界)。電気をまとわせる所"""
        dg = bpy.context.evaluated_depsgraph_get(); P, N = [], []
        for o in s.skin:
            e = o.evaluated_get(dg); q = e.to_mesh(); v = np.empty(len(q.vertices) * 3, "f"); w = v.copy(); q.vertices.foreach_get("co", v); q.vertex_normals.foreach_get("vector", w); M = A_(e.matrix_world); i = np.random.default_rng(1).integers(0, len(q.vertices), n // len(s.skin)); P.append(v.reshape(-1, 3)[i] @ M[:3, :3].T + M[:3, 3]); N.append(w.reshape(-1, 3)[i] @ M[:3, :3].T); e.to_mesh_clear()
        return np.concatenate(P), np.concatenate(N)


def stand(at, axis=(0, 0, 1)): MIC.matrix_world = Matrix.Translation(at) @ UP.rotation_difference(Vector(axis)).to_matrix().to_4x4(); bpy.context.view_layer.update()


def grip(s, W, P, mic):
    """マイクスタンド。"L"/"R"=片手で立てて持つ、"both"=両手を重ねる、"handR"=手の動きについていく、("stuck",x,y,傾き)=刺さったまま。("L",前へ,上へ,軸)で位置と傾き。置き場は AM.stand が1カット分まとめて決める"""
    if mic is None: return
    m, *a = mic if isinstance(mic, tuple) else (mic,)
    if m == "stuck": x, y, ax = a; return stand((x, y, ab.ground(x, y) + 1.0), ax)
    g, lo, hi, x, r0 = s.cut; i, j = int(lo), max(int(lo) + 1, math.ceil(hi)); k = (id(g), i, j, mic); B, ax, h = s.gr.get(k) or s.gr.setdefault(k, AM.stand(g.way[i:j + 1], m, *a)); x = min(max(x - i, 0.), len(B) - 1.); n = min(int(x), len(B) - 2); at = lambda v: v[n] + (v[n + 1] - v[n]) * (x - n)
    b = Vector(at(B)) - Vector((r0.x, r0.y, 0)); ax = Vector(at(ax)).normalized(); h = float(at(h)); F = W["hips"] @ Vector((0, -1, 0)); F.z = 0; F.normalize()
    for d in "LR" if m == "both" else m[-1]: HA.hold(s.R, W, P, d, b + ax * (h + (.034 - .05 * (1 if d == "L" else -1) if m == "both" else 0)), ax, F, P["forearm.R"] - P["upper_arm.R"] if m == "handR" else None)
    w = s.arm.matrix_world; stand(w @ (b + ax * 1.016), w.to_3x3() @ ax)


# ---------------------------------------------------------------- 車・標識(街のモデルは止まったままなので、ここで動かす)
def track(K, t):
    """K=[(秒, x, y, z, 前後の傾き, 横の回転, 向き, 山の高さ)]。山は次の点までに描く弧"""
    for a, b in zip(K, K[1:]):
        if t <= b[0]: k = max(0., (t - a[0]) / (b[0] - a[0])); e = k if b[7] else X.sm(k); q = lerp(a[1:7], b[1:7], e); q[2] += 4 * b[7] * k * (1 - k); return q
    return A_(K[-1][1:7])
CAR = {  # 1台目=よけられて後ろで転がる、2台目=影の手が受けて脇へ→A へ、3台目=投げ返されて半分に割れる
    "AB_car1": [(57., -19.5, 6.2, 0, 0, 0, 90, 0), (59.6, -19.5, 5.2, 2.3, 6, -8, 90, 0), (60.3, -19.5, 4.6, 2.3, 4, -4, 90, 0), (61., 0, 2.5, 1.0, 0, 40, 95, .8), (61.5, 9, 3.4, .6, 0, 220, 110, .6), (62.3, 17, 4.4, 0, 0, 360, 128, .3)],
    "AB_car2": [(57.2, -26.6, 6.25, 0, 0, 0, 90, 0), (59.8, -26.6, 4.5, 2.6, -5, 6, 90, 0), (63.3, -26.6, 4.5, 2.6, -5, 6, 90, 0), (64.3, 5.2, 1.9, 1.5, 0, 12, 84, 1.2), (65.2, 5.3, 1.9, 1.5, 0, 8, 82, 0), (66.5, 5.2, 5.8, 0, 0, 0, 70, 0), (79.2, 5.2, 5.8, 0, 0, 0, 70, 0), (80., 2.5, 3.5, 1.8, 0, 6, 75, 0), (81., -32.6, -5.2, .7, 0, 30, 60, 1.), (81.5, -33.8, -12.2, .3, 0, 20, 20, 0), (82.4, -34.2, -13.6, 0, 0, 6, 12, 0)],
    "AB_car3": [(57.4, -33, 6.2, 0, 0, 0, 90, 0), (60., -33, 3.6, 3.0, 5, 5, 90, 0), (70.2, -33, 3.6, 3.0, 5, 5, 90, 0), (71.2, 5.2, .4, 1.5, 0, -10, 100, 1.2), (72.2, 5.4, .4, 1.7, 0, -20, 130, 0), (73.9, -24, -.6, 1.5, 0, 0, 180, 1.), (74.6, -31.5, -.6, 1.2, 0, 0, 180, 0)]}
SIGN = [(48.2, 11.1, 9.5, 0, 0, 0, 0, 0), (48.8, 9, 8, 2.2, 0, 0, 0, 0), (49.5, -3, 4, 1.6, 0, 0, 0, .6), (49.8, -3, 4, -.35, 0, 6, 0, 0), (52.4, -3, 4, -.35, 0, 8, 0, 0), (53.6, -3, 4, -.2, 0, 84, 0, 0)]
CAR0 = {}


def props(t):
    for n, K in {**CAR, "AB_sign": SIGN}.items():
        o = ab.S.cars.get(n) or bpy.data.objects[n]; r = CAR0.setdefault(n, o.matrix_world.copy())
        if t < K[0][0]: o.matrix_world = r; continue
        q = track(K, t); o.matrix_world = Matrix.Translation(q[:3]) @ Matrix.Rotation(math.radians(q[5]), 4, "Z") @ Matrix.Translation((0, 0, .7)) @ Matrix.Rotation(math.radians(q[4]), 4, "Y") @ Matrix.Rotation(math.radians(q[3]), 4, "X") @ Matrix.Translation((0, 0, -.7)) if n != "AB_sign" else Matrix.Translation(A_(q[:3])) @ Matrix.Rotation(math.radians(q[4]), 4, "Y") @ r.to_3x3().to_4x4()
    cut = t > 74.6; ab.S.cars["AB_car3"].hide_render = cut; u = t - 74.6
    for n, s in (("AB_car3_F", 1), ("AB_car3_R", -1)):
        o = ab.S.cars[n]; o.hide_render = not cut
        if cut: k = min(u, 1.3); o.matrix_world = Matrix.Translation((-31.5 - 9 * k + 1.5 * k * k, -.6 + s * (.25 + 3.6 * k - .6 * k * k), max(0., 1.2 + .5 * k - 2.2 * k * k))) @ Matrix.Rotation(math.radians(180 + 50 * s * k), 4, "Z") @ Matrix.Rotation(math.radians(-25 * s * k), 4, "X")
    bpy.context.view_layer.update()
def box(o, n=900, seed=3):
    """物の表面の点と外向き。車などに火花をまとわせる"""
    M = A_(o.matrix_world); V = np.empty(len(o.data.vertices) * 3, "f"); o.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3)[np.random.default_rng(seed).integers(0, len(V) // 3, n)]; N = V - V.mean(0); return V @ M[:3, :3].T + M[:3, 3], X.unit(N) @ M[:3, :3].T


# ---------------------------------------------------------------- 効果。E に足していき、最後にまとめて置く
class Fx:
    def __init__(s, u, t, a, b): s.u, s.t, s.a, s.b = u, t, a, b; s.B, s.S, s.R, s.D, s.M, s.L = [], [], [], [], [], []; s.rim, s.lin, s.lamp, s.red = 0., 0., 1.6, 0.
    def aura(s, n=12, e=22., W=40., c=None, size=(.1, .32)):      # Aの体をまとう放電と、体が照らす光
        P, N = c or s.a.surf(); s.B.append(X.aura(P, N, s.t, 31, n=int(n), e=e, size=size, r=.0022 * size[1] / .32)); W and s.L.append((P.mean(0) + (0, -.9, .4), W * .5, .1))
    def zap(s, a, b, seed=1, e=42., r=.014, W=300., n=1, **k):      # aからbへの稲妻と、両端の光
        for i in range(n): s.B.append(X.bolt(a, b, s.t, seed + i, e=e, r=r, **k))
        d = X.unit(A_(b) - A_(a)); s.L += [(A_(a) + d * .25, W * .25, .05), (A_(b) - d * .3, W, .05)]; s.rim = max(s.rim, .8)
    def hand(s, base, ctrl, to, n, size, g, seed, curl=.45, m=1): s.S.append(X.arm(base, ctrl, to, n, size, g, seed, curl, m, t=s.t)); s.lin = max(s.lin, g)
    def hit(s, o, d, t, seed=5, k=1.):      # 当たった所の火花・石・粉じん
        if t > 0: s.B.append(X.sparks(o, d, t, seed, n=int(80 * k))); s.R.append(X.rocks(o, d, t, seed + 1, n=int(40 * k))); s.D.append(X.dust(o, d, t, seed + 2, n=int(26 * k), size=(.3 * k, 1.1 * k)))
    def put(s, cam):
        assert len(s.L) <= 8, len(s.L); fx.rim(s.rim); fx.bolts(*s.B); fx.shadow(*s.S); fx.rocks(*s.R); fx.sprites(cam, *s.D); fx.smoke(cam, *s.M); fx.lights(*s.L); cloth_bf.glow(.03 * X.lining(s.lin)[0] * (s.lin > 0)); LAMP.default_value = s.lamp; RED.data.energy = s.red or X.lining(s.lin)[1]
        RED.location = MICTOP.matrix_world.translation if s.red else Vector(s.b.at("chest")) + Vector((0, 0, -.3))


# ---------------------------------------------------------------- 配置表
def rel(who, az, H_, h=None, el=4., bone="head", dz=.02, dist=None):
    """人に合わせたカメラ。az=顔の正面から左手側へ何度、H_=画面に入る高さm、h=足元からの高さ(無ければ bone を中心に)"""
    def f(c, u):
        s, sp = (CH[who], c[who]); y = math.radians(sp.get("yaw", 0) - 90 + az); e = math.radians(el); p = s.at(bone, .5) + (0, 0, dz) if h is None else A_((*s.at("hips")[:2], s.arm.matrix_world.translation.z + h)); D = dist or max(1.1, 2.1 * H_); d = A_((math.cos(y) * math.cos(e), math.sin(y) * math.cos(e), math.sin(e))); return p + d * D, p, math.degrees(2 * math.atan(H_ / 2 / D))
    f.fix = True
    return f
def fixed(f): f.fix = True; return f      # 人の位置から決めるが、カットの間は動かさない
# 指の動き(Handcraft)。体の動き(picks.json のキー)ごとに、手→動き。t=体の動きの何秒目から、speed=速さ、hold=指の動きのその秒で止めて保つ。書いていない手は REST
GLB = str(H.parent / "motion/hands.glb"); h_ = lambda clip, t=0., **k: dict(clip=clip, t=t, **k); two = lambda clip, t=0., **k: dict(R=h_(clip, t, **k), L=h_(clip, t - .07, **k))      # 両手は少しずらす
REST = dict(R=h_("Rest", -1., loop=True), L=h_("Rest", -2.3, loop=True)); FIST, PALM, OFFER, PLANT = dict(hold=2.1), dict(hold=1.), dict(hold=1.35), dict(t=-.4, speed=.75)      # 握ったまま、手のひらを張ったまま、差し出したまま、床に手をつく
HANDS = {
 "c06": dict(R=h_("Halt", -.3, **PALM)), "c07": dict(R=h_("Easy", .3, **OFFER)), "c11": dict(R=h_("Resolve", 2.7, speed=2.5, **FIST)), "c15": dict(R=h_("Point", -.1, hold=1.4)), "c16": two("Halt", -9, **PALM), "c17": two("Halt", .6),
 "c21": dict(R=h_("Flick", .1)), "c22": dict(R=h_("Toss", .6)), "c23": two("Halt", 2., **PALM), "c25": two("Flinch", 1.9), "c26": dict(R=h_("Easy", .3, **OFFER)), "c27": two("Sloper", **PLANT), "c28": dict(R=h_("Halt", -.1, **PALM)),
 "c31": two("Halt", -9, **PALM), "c34": dict(R=h_("Pinch", -.4, hold=1.3)), "c35": two("TakeHold", 0., hold=1.45), "c36": dict(R=h_("Circle", -.6, speed=.7)), "c39": dict(R=h_("Halt", .9, **PALM)), "c40": two("Flinch", .9),
 "c42": two("Halt", .1, **PALM), "c43": two("Toss", 2.9), "c45": two("Fatigue"), "c48": two("Sloper", -9, hold=1.3), "c49": two("Resolve", .8), "c50": dict(R=h_("Swipe", .2)), "c54": dict(R=h_("Easy", -.2, **OFFER)), "c55": two("TakeHold", .5, hold=1.45),
 "c57": two("Fan", -9, hold=.8), "c59": dict(R=h_("Halt", .9, hold=1.5)), "c61": two("Sloper", -9, hold=1.2), "c65": two("Halt", -9, **PALM), "c67": two("Flinch", .7), "c68": two("Sloper", **PLANT), "c70": dict(R=h_("Resolve", .9, speed=2., **FIST)),
 "c72_0": two("Resolve", -9, **FIST), "c72_1": dict(L=h_("Rail", -1.)), "c73": two("LeaveHold"), "c74": dict(R=h_("Stretch", .4, loop=True), L=h_("Resolve", .3, speed=2., **FIST)), "c75": two("Resolve", 0., speed=1.5, **FIST), "c76": two("Hesitate"),
 "c77": dict(R=h_("Easy", 0., **OFFER)), "c79": two("Resolve", .2, speed=1.5, **FIST), "c80": two("Fatigue")}
GRIP = {"L": "L", "R": "R", "both": "LR", "handR": "R"}; held = lambda mic: GRIP.get(mic[0] if isinstance(mic, tuple) else mic, "")      # Handcraftの例外: スタンドを握る手。柄の太さ(16mm)に指の面を合わせた cg_hands.hold を使う
P = lambda clip, t0=0., at=(0, 0), yaw=0., hands={}, **k: dict(clip=clip, t0=t0, at=at, yaw=yaw, hands={d: {**REST, **HANDS.get(clip, {}), **hands}[d] for d in "LR" if d not in held(k.get("mic"))}, **k)
a0, b0, aD, bD, RF, EF = (-12, 0), (0, 0), (-9, 0), (-6.2, 0), (-14, -15, 34.44), (-31, -15.2, 30.94)      # 最初の間合い、最後の間合い、Aが立つ屋上2つ
TOP = ((0, 0, 40), (0, 0, 0), 19); AXIS = ((15, -2.5, 9.5), (-30, 0, 13.5), 55); SIDE = ((-7.6, -7.2, 1.35), (-7.6, 0, 1.12), 25); DW = ((36., 5, 9), (-14, -9, 17), 50)
up_ = lambda t: ab.rigid(t)      # 投げるビルの上半分の動き
on = lambda d=14.: (lambda t: (lambda M: Matrix.Translation((Matrix(M) @ Vector((0, 0, 199 - d))) + Vector((0, 0, ab.hwz(199 - d) + .15))))(ab.lance(t)))      # 槍の先からd mの所に立つ
LA = lambda clip, t0=0., **k: P(clip, t0, (0, 0, 0), 90, ride=on(), **k)
DOWN = (0, 0, -1); PWR = lambda E, n=14, e=24., W=60.: E.aura(n, e, W)


def beams(E): return [A_(bpy.data.objects[f"AB_beam{i}"].matrix_world.translation) for i in range(10)]
def e04(E):      # 手首から袖の下へ、筋が順に光る
    V, N = near(E.a, "forearm.R", .2, 90000); p, q = E.a.at("forearm.R"), E.a.at("forearm.R", 1.); f = (V - p) @ (q - p) / ((q - p) @ (q - p)); g = sm(E.u, .3, 2.3); i = (np.linalg.norm(V - p - f[:, None] * (q - p), axis=1) < .065) & (f > 1.1 - 1.3 * g) & (((A_(cam.matrix_world.translation) - V) * N).sum(1) > 0); j = np.random.default_rng(2).permutation(np.nonzero(i)[0]); b = (f[j] * 12).astype(int); i = np.concatenate([j[b == k][:60] for k in np.unique(b)]) if len(j) else j      # 点は袖口に集まるので、腕の長さ方向に同じ数ずつ取る
    if len(i) > 40: E.B.append(X.aura(V[i], N[i], E.t, 32, n=int(6 + 14 * g), e=20, r=.0012, size=(.03, .11))); E.L.append((E.a.at("forearm.R", 1 - g) + (.1, -.35, .1), 6 * g))
def near(s, bone, r, n=9000): V, N = s.surf(n); i = np.linalg.norm(V - s.at(bone, .5), axis=1) < r; return V[i], N[i]
def e06(E): PWR(E, W=24); p = E.a.palm(); E.zap(p, (-1, 0, 1.3), 11, W=40, r=.004)
def e07(E): p = A_(MICTOP.matrix_world.translation); E.zap((-11, 0, 1.4), p, 11, W=90); E.zap(p, (*A_(MICFLOOR.matrix_world.translation)[:2], .02), 14, W=50); E.hit((*A_(MICFLOOR.matrix_world.translation)[:2], .03), (-.3, -.5, .8), E.u - 1.1, k=.5)
def e08(E): k = math.exp(-abs(E.u - 1.2) / .25); HORN.data.energy = 9e5 * k; sc.view_settings.exposure -= 1.5 * k; HORN.location.z = .25; FIG.location.z = 0; E.rim = .6
def e11(E):
    h = E.u - 2.97; p = E.a.palm(); p[2] = .03; PWR(E, 16 if h > 0 else 8, W=24)
    if h > 0: st, hd = X.streaks(p, h + .18, 21, n=19, reach=8., life=.7, e=14.); E.B.append(st); E.L += [(p + (.3, -.3, .12), 55 * math.exp(-h / .5), .05), *[(q + (0, 0, .15), 12) for q in hd[:3]]]; E.hit(p, (0, 0, 1), h, 23, .6)
def e12(E):
    g = sm(E.u, .2, 1.4); E.L.append(((-9.5, -.3, .5), 2600, .05)); E.rim = .5; E.S.append(X.wall((1.6, 0, 0), (0, 1, 0), 3.4, 2.1, g, 41)); E.lin = g; E.M.append(X.mist((1.8, 0, 0), 1.8, 1.2, g, E.t, 42))
def e13(E):
    for i, y in enumerate((-.55, .55)): E.hand((2.2, y * 1.6, -.05), (1.6, y * 2.4, 1.0), (.42, y * .4, .78), (0, 0, 1), .6, 1., 51 + i, .2, 1 if y > 0 else -1)
    st, hd = X.streaks((-5, 0, .03), .12 + E.u % .6, 22, n=13, reach=9., life=.9, aim=0., e=14.); E.B.append(st); E.L += [((-1.5, -.6, .3), 180, .05), ((2, -.9, .3), 120, .05)]; E.rim = .7
def e14(E): PWR(E, 18, W=200); [E.zap(E.a.palm(d), (x, y, .05), 15 + i, W=900, r=.03) for i, (d, x, y) in enumerate((("R", -2, 7), ("L", 1.6, 10)))]; E.hit((-2, 7, .05), (0, 0, 1), .25, 18)
def sgn(z=2.5): return A_(bpy.data.objects["AB_sign"].matrix_world @ Vector((0, 0, z)))
def e15(E): [E.hand((3.5 + i, 7 + i, -.05), (1.5 + i * .6, 8, 3.2), sgn(1.2 + .8 * i), (0, -1, 0), .8, sm(E.u, .0, .5), 61 + i, .7, 1 - 2 * i) for i in (0, 1)]; E.L.append(((-3, 1.5, 3), 250, .2)); E.rim = .5; E.hit((-3, 4, .05), (0, 0, 1), E.u - 1.8, k=.5)
def e16(E): PWR(E, 18, W=200); [E.zap(E.a.palm(d), sgn(2.6), 15 + i, W=1500, r=.035) for i, d in enumerate("RL")]; E.hit(sgn(2.5), (0, -1, .6), .15)
def cars(E, *n): [E.aura(26, 26, 0, box(ab.S.cars[q]), (.3, 1.)) or E.L.append((A_(ab.S.cars[q].matrix_world.translation) + (0, -1.6, -.1), 220, .2)) for q in n]
def e17(E): PWR(E, 22, 26, 120); E.D.append(X.dust((-37, 2.5, .05), (0, 0, .4), E.u - .6, 7, n=26, a=.3))
def e18(E): PWR(E, 22, 26, 120); cars(E, *[c for i, c in enumerate(CAR) if E.u > .2 * i])
def e19(E): cars(E, "AB_car1"); E.rim = .4
def e20(E, n="AB_car2"):
    cars(E, n); o = A_(ab.S.cars[n].matrix_world.translation); E.rim = .8
    for i, (x, y, z, s) in enumerate(((1.4, -1.3, .3, -1), (1.5, 1.3, .2, 1), (.9, -.2, 1.7, 1), (1.3, .6, -.3, -1))): E.hand((o[0] + 2.8 + i * .7, y * 2, -.05), (o[0] + 1.5, y * 2.4, 3. + z), o + (x, y, z + .5), (-1, -.3 * y, 0), 1.15, 1., 71 + i, .5, s)
def e23(E): PWR(E, 20, W=100); v = E.u - .6; o = A_((-31.5, -.6, 1.6)); v < .35 and E.zap(E.a.palm("R"), o + (0, 0, .8), 24, W=700, r=.03); [E.B.append(X.sparks(o + (-3 * max(v, 0), s * 1.2, 0), (0, s, .4), v, 25 + s, n=90)) for s in (-1, 1)]; E.hit(o, (-.3, 0, .6), v, 28)
def e24(E): o = A_(ab.S.cars["AB_car2"].matrix_world.translation); [E.hand((8, 3 + 2.4 * i, -.05), (7.6, 3 + 2.2 * i, 2.), o + (.75, -1.2 + 1.2 * i, .9), (-1, 0, -.3), .9, sm(E.u, .0, .7), 81 + i, .6, 1 - 2 * (i % 2)) for i in range(3)]; E.L.append(((-5, 0, 2.2), 1500, .05)); E.rim = .9
def e25(E): PWR(E, 8); E.hit((-39.1, -13, 1.3), (-.2, -1, .4), E.u - 1.25, k=1.2); E.L.append(((-31, -6, 2.5), 200, .2))
def e27(E): E.aura(3, 8, 3); E.L += [((-39.2, -12.9, 2.5), 300, .5), ((-42.5, -13.5, 2.7), 260, 1.)]
def e28(E): E.L += [((-39., -14.6, 2.3), 60, .4), ((-38.2, -12.6, 2.7), 260, 1.)]; h = E.u - .9; h > 0 and [E.zap(E.a.palm(), A_((-40.2, -15.6, 1.4)) + np.random.default_rng(i).normal(0, .12, 3), 30 + i, W=50, r=.006) for i in range(2)]; E.aura(4 + 16 * sm(E.u, .9, 1.8), 20, 14)
def e30(E): PWR(E, 26, 28, 300)
def shots(E, *to, W=4000, p=(22, 26, 160)):      # 屋上のふちを越えてから落とす(まっすぐ結ぶと、ビルの壁を突き抜ける)
    PWR(E, *p)
    for i, (d, q) in enumerate(zip("RL", to)): a = E.a.palm(d); v = X.unit((A_(q) - a) * (1, 1, 0)); w = a + v * 2.2 + (0, 0, .35); E.zap(a, w, 33 + i, W=W, r=.012); E.B.append(X.bolt(w, q, E.t, 43 + i, e=42, r=.03))
def pool(E, at, R=1.3, g=1.): E.M.append(X.mist((*at, 0), R, .5, g, E.t, 44, size=.35)); E.lin = max(E.lin, .5 * g)
def e32(E): g = sm(E.u, .2, 1.6); pool(E, (3, 8), 1.5, g); E.L.append(((-7, -6, 16), 9000, .2)); E.rim = .5; E.b.horn.hide_render = False
def horned(E, at, K, yaw, light): V, F, S = X.giant((*at, 0), K, 1., yaw, E.t); E.S.append(X.pinned(V, F, light))
def e33(E): x = lerp((3, 8), (9.5, 5.5), sm(E.u, .2, 2.6)); horned(E, x, 1.5, 0, (x[0] - 3.5, x[1] - 3, 4.5)); E.L.append(((-7, -6, 22), 9000, .2))
def e34(E): pool(E, (9.5, 5.5), 1.2, 1 - .6 * sm(E.u, .8, 1.8)); E.L.append(((4, -2, 7), 700, .3)); E.rim = .4
def e35(E): PWR(E, 24, 26, 160); [E.zap(E.a.palm(d), A_(bpy.data.objects[n].matrix_world.translation), 35 + i, W=5000, r=.05) for i, (d, n) in enumerate((("R", "AB_crane"), ("L", "AB_board")))]
def e36(E): Q = beams(E); E.L.append(((0, -2, 12), 5000, .2)); E.rim = .8; [E.hand((12 - i, 9.5 - i, -.05), (11 - i, 9, 5 + i), Q[2 * i] + (.3, .6, .2), (-.4, -.6, -.6), 1.1, 1., 91 + i, .7, 1 - 2 * (i % 2)) for i in range(4)]
def e38(E): h = E.u - .9; E.S.append(X.join([X.arm((x, 5.5, -.05), (x + .4, 4.8, .5), (x - .3, 4.5, .12), DOWN, .4, sm(h, 0, .3), 95 + i) for i, x in enumerate((8.6, 10.2))])) if h > 0 else 0; E.L.append(((6, 2, 5), 300, .2)); E.lin = sm(h, 0, .3)
def e39(E): Q = beams(E); E.L.append(((-3, -4, 11), 7000, .2)); E.rim = .9; [E.hand((3 - 4 * i, 2 - 2 * i, -.05), (-2 - 3 * i, 1 - 2 * i, 4.5), Q[3 * i] + (.8, .6, .4), (-.6, -.6, -.3), 1.6, 1., 101 + i, .6, 1 - 2 * (i % 2)) for i in range(3)]
def bld(E, n=30, W=6e4):      # 投げるビルを包む電流
    M = A_(up_(E.t)); r = np.random.default_rng(4); x0, x1, y0, y1 = ab.DB; V = np.stack([r.uniform(x0, x1, 2600), r.uniform(y0, y1, 2600), r.uniform(15, 34.4, 2600)], 1); N = np.zeros_like(V); k = r.integers(0, 4, 2600); V[k == 0, 0] = x0; N[k == 0, 0] = -1; V[k == 1, 0] = x1; N[k == 1, 0] = 1; V[k == 2, 1] = y0; N[k == 2, 1] = -1; V[k == 3, 1] = y1; N[k == 3, 1] = 1
    V = V @ M[:3, :3].T + M[:3, 3]; E.B.append(X.aura(V, N @ M[:3, :3].T, E.t, 36, n=n, e=26, r=.045, size=(2., 6.))); E.L.append((V.mean(0) + (6, 9, -10), W, 2.)); return V
def e42(E): PWR(E, 30, 30, 400); V = bld(E); [E.zap(E.a.palm(d), V[i], 37 + i, W=6000, r=.05) for i, d in enumerate("RL")]
def e43(E): PWR(E, 30, 30, 400); bld(E)
def e44(E):
    V = bld(E, 30, 4e4); c = V.mean(0); E.rim = 1.
    for i in range(6): s = 1 if i % 2 else -1; x = (i // 2) * 5 - 3; w = V[np.argmin(np.linalg.norm(V - (x - 4, s * 6, 3), axis=1))]; E.hand((6 + x, s * 12, -.1), (5 + x, s * 15, 9), w, (-.6, -.5 * s, .5), 4.5, 1., 111 + i, .35, s)
def e46(E): g = 1 - sm(E.u, .3, 2.2); pool(E, b0, 1.2); [E.hand((3 + i, 2 - 3 * i, -.05), (2.4, 2 - 3 * i, 2.5), (.8 - i, 1.3 - 2.2 * i, 3. - 1.2 * (1 - g)), (-1, 0, .4), 1.2, max(.08, g), 121 + i) for i in (0, 1)]; E.L += [((-3, -3, 3), 450, .3), ((4, -6, 7), 2500, 1.5), ((1.6, 2.4, 3.2), 900, .6)]
def e49(E): E.D.append(X.dust((0, 0, 1), (0, 0, .3), 1.6, 8, n=60, size=(3, 8), speed=(1, 8), life=9, a=.3)); E.lamp = 400; E.red = 45; E.aura(5, 12, 20); E.L.append(((-33.5, -18, 34), 420, .5))
def e52(E): g = sm(E.u, .8, 2.) * (.65 + .35 * math.sin(E.u * 31) * math.sin(E.u * 13.7)); E.lamp = 1.6 + 120 * g; E.red = .5 + 5 * g; E.lin = .8 * sm(E.u, .8, 2.); E.L.append(((-2, -1.4, 2.2), 26, .4))      # 頭が無いので、笑いはマイクの赤い灯の明滅(古いラジオの雑音)と裏地の光で見せる
def e55(E): PWR(E, 20, 26, 150); [E.zap(E.a.palm(d), E.a.palm(d) + A_((-1, .6 * s, 2.)), 41 + s, W=400, r=.02) for d, s in (("R", -1), ("L", 1))]
def e57(E): E.aura(44, 40, 2500, size=(.2, .8))
def e58(E): E.L.append(((-30, 0, 9), 4e4, .2)); horned(E, b0, 1.02, 0, (-5, 0, 4.4)); E.lin = 1.; E.b.horn.hide_render = False
def e59(E): PWR(E, 24, 30, 600); z = ab.CUT; w = ab.hwz(z); [E.zap(E.a.palm(), (-330 + w, -w + 2 * w * i / 2, z), 43 + i, W=9000, r=.05) for i in range(3)]
def e60(E): M = Matrix(ab.lance(E.t)); [E.L.append((A_(M @ Vector((0, -12, h))), 9e4, 2.)) for h in (60, 110, 160)]
def e61(E): PWR(E, 30, 32, 300)
def e62(E): g = sm(E.u, .0, 2.4); E.S.append(X.giant((17, 0, 0), 20., g, 0, E.t)); fx.grain.default_value = 1 / 9; E.M.append(X.mist((16, 0, 0), 13., 10., g, E.t, 97)); E.lin = g; E.L += [((-16, -3, 14), 1.4e4, 1.), ((-2.5, -1.5, 1.8), 120, .1)]; E.rim = .25
def tip(E): return A_(Matrix(ab.lance(E.t)) @ Vector((0, 0, 199.)))
def e64(E, k=1.):
    q = tip(E); E.rim = 1.; PWR(E, 30, 34, 900); E.L += [(q + (3, -3, 1), 9e3, .6), (q + (1, 4, 3), 6e3, .6)]; fx.grain.default_value = 1 / 9; E.zap(q + (-9, 0, 0), q + (.5, 0, 0), 47, W=6000, r=.09, e=40)
    for i, s in enumerate((-1, 1)): E.hand((16, s * 17, -1), (13, s * 17, 20 * k), q + (.6, s * 2.3, .8), (-.3, -s, 0), 9. * k, 1., 131 + i, .5, s)
def e66(E): e64(E, 1.1); E.hit(tip(E) + (-20, 0, 0), (0, 0, 1), E.u - 2, k=2.)
def e67(E): h = E.u - 1.9; E.aura(4, 10, 25); E.hit((-9, 0, .1), (0, 0, 1), h, k=1.3)
blink = lambda t: .25 + .75 * max(0., math.sin(t * 3.6)) ** 2
def e68(E): k = blink(E.t); E.aura(3 + 7 * k, 8 + 14 * k, 20 + 70 * k)
def e69(E): e68(E); E.lamp = 60; E.red = 14
def e70(E): p = E.a.palm(); g = min(1., (min(np.linalg.norm(p - E.a.at(b, .5)) for b in ("head", "hips", "thigh.R")) / .6) ** 2); E.aura(8, 18, 6 + 19 * g); E.B.append(X.aura(*near(E.a, "hand.R", .32), E.t, 52, n=int(7 + 15 * g), e=3 + 29 * g * g, size=(.06, .25))); E.L.append((p + (0, -.1, .1), (160 + 120 * sm(E.u, 0, 2)) * g ** 3, .04)); E.rim = .6      # こぶしが顔の前にあるときは、顔が白く飛ばない強さへ下げる
def e72(E): e70(E); E.hit((-7.5, 0, .05), (0, 0, 1), E.u - .8, k=.4)
def pin(E): horned(E, aD, 1.02, math.pi, (-10.5, .2, 3.6)); E.lin = 1.; E.rim = .6
def e73(E): pin(E); E.aura(8, 20, 90)
def e74(E): pin(E); E.aura(14, 26, 130); w = E.a.at("hand.R"); E.hand((-10.6, .8, -.05), (-11, .7, 2.3), w + (-.05, .05, .08), (.4, -.3, -.6), .42, 1., 141, .9)
def legs(E, g, n=3): [E.S.append(X.grab(E.a.at("foot." + d) + (0, 0, .05), g, 91 + 4 * i, hands=n)) for i, d in enumerate("LR")]
def e75(E): e74(E); legs(E, sm(E.u, 0, 2), 5)
def e76(E): g = 1 - sm(E.u, .3, 1.8); E.aura(2 + 6 * g, 8, 12 + 40 * g); legs(E, g)
def e79(E): E.aura(20 + 26 * sm(E.u, .5, 3), 34, 60 + 90 * sm(E.u, .5, 3))
def e80(E): p = E.a.at("chest"); [E.B.append(X.bolt(p + (0, 0, .2), (p[0] + 2 * math.cos(i * 2.1), 2 * math.sin(i * 2.1), 150), E.t, 151 + i, e=46, r=.09, forks=3, rough=.03)) for i in range(4)]; E.L += [(p + (0, -1.5, 1.5), 2500, .2), (p + (0, 2, 14), 3e4, .6)]; E.rim = 1.; E.lin = 1.; [E.S.append(X.arm((-9 + 3.4 * math.cos(w), 3.4 * math.sin(w), -.05), (-9 + 3 * math.cos(w), 3 * math.sin(w), 2.9), (-9 + .32 * math.cos(w), .32 * math.sin(w), .7 + 1.1 * ((i * .37) % 1)), (-math.cos(w), -math.sin(w), -.3), .55, 1., 161 + i, .7, t=E.t)) for i, w in enumerate(np.arange(14) * 2 * np.pi / 14)]; E.M.append(X.mist((-9, 0, 0), 2., 1., 1., E.t, 98))
def e81(E): E.B.append(X.sparks((-9, 0, .1), (0, 0, 1), E.u, 53, n=14)); E.lamp = 60; E.red = 10; E.L += [((-4.2, -3.4, 3), 500, .4), ((2, -8, 9), 3500, 2.)]
def dot(E, p): E.B.append(X.bolt(p, A_(p) + (.03, 0, .01), 0, 1, e=60, r=.012, forks=0, rough=0)); E.L.append((A_(p) + (0, 0, .12), 1.2, .02))


D = {  # k=決めコマ(カット内の秒)
 "c01": dict(k=2., B=P("c01", 0, b0, -90, mic="both"), cam=((0, 0, 18), (0, 0, 0), 34), fx=lambda E: E.L.extend(((11 * math.cos(a), 11 * math.sin(a), 5.5), 4000, .06) for a in (.35, 1.6, 2.85, 4.15, 5.4))),      # まわりの灯りで、薄い影が放射状に5本
 "c02": dict(k=1.5, B=P("c01", 4 - 3, b0, -90, mic="both"), cam=rel("B", 14, 1.15, 1.27)),
 "c03": dict(k=2.5, A=P("c03", .3, (-19, 0), 90), B=P("c01", 0, b0, -90, mic="both"), cam=((2.6, -1.6, 1.75), (-16, .6, 3.2), 40)),
 "c04": dict(k=1.8, A=P("c11", 0, a0, 90, hold=2.7), cam=rel("A", -60, .55, bone="forearm.R"), fx=e04),
 "c05": dict(k=3.2, B=P("c05", -1., b0, -90, mic="L", hold=2.), cam=rel("B", 38, 2.3, 1.)),
 "c06": dict(k=.9, A=P("c06", 0, a0, 90), cam=rel("A", -48, 1.5, 1.35), fx=e06),
 "c07": dict(k=1.5, B=P("c07", 2., b0, -90, mic=("L", .5, .9, (.5, .87)), hold=3.1), cam=rel("B", 78, 2.6, 1.05), fx=e07),
 "c08": dict(k=1.2, B=P("c05", 2., b0, -90, hold=2.05, mic="L"), cam=((-7, -7.3, 2.2), (17, 15, 10), 59), fx=e08),
 "c09": dict(k=1.5, A=P("c09", lambda u: min(u, 1.5) - 1.5 * sm(u, 2.2, 3.3), a0, 90), cam=rel("A", -25, .42)),
 "c10": dict(k=2.9, B=P("c10", 1.5, b0, -90, mic="L", face=dict(grin=1)), cam=rel("B", 22, .95, 1.25)),
 "c11": dict(k=3.15, A=P("c11", 1.5, (-11, 0), 90), cam=rel("A", -50, 2.1, .75, el=1), fx=e11),
 "c12": dict(k=1.5, A=P("c11", 4.5, (-11, 0), 90), B=P("c12", 0, b0, -90, mic="L"), cam=((-7, -5.5, 1.1), (.8, 0, 1.45), 32), fx=e12),
 "c13": dict(k=1.5, B=P("c13", 0, (0, 0, .82), -90, mic="L"), cam=((-4.5, -6.5, 1.), (.2, 0, 1.25), 30), fx=e13),
 "c14": dict(k=2.4, A=P("c16", 0, (-2, 28.4, 5.62), 0), cam=((-1, 2, 2), (-1.8, 29, 5.6), 27), fx=e14),
 "c15": dict(k=2., B=P("c15", 0, b0, -135, mic="L"), cam=((3.6, -6.4, 1.7), (-1.4, 3, 1.9), 44), fx=e15),
 "c16": dict(k=1., A=P("c16", 0, (-2, 28.4, 5.62), 0), B=P("c12", 0, b0, 180, mic="R"), cam=((2.6, -5.6, 1.9), (-2.6, 14, 3.4), 44), fx=e16),
 "c17": dict(k=2.4, A=P("c17", 0, (-37, 2.5), 90), cam=rel("A", -40, 2.7, 1.1, el=2), fx=e17),
 "c18": dict(k=2.2, A=P("c17", 3, (-37, 1), 90), cam=((-13, -5.5, 1.7), (-28.5, 3.4, 2.5), 34), fx=e18),
 "c19": dict(k=.95, B=P("c19", 0, b0, -90, mic="L"), cam=((-4.4, -7.5, 1.4), (1., 1., 1.25), 34), fx=e19),
 "c20": dict(k=1.5, B=P("c12", 0, (-.3, -.5), -90, mic="L"), cam=((-6, -8.5, 1.8), (2.2, 1.2, 1.9), 40), fx=e20),
 "c21": dict(k=1., B=P("c21", 0, (-.3, -.5), -90, mic="L"), cam=rel("B", 30, 1.2, 1.25)),
 "c22": dict(k=1.9, B=P("c22", 0, (-.3, -1.), -90, mic="L"), cam=((-6, -8.5, 1.8), (2.2, .6, 1.9), 40), fx=lambda E: e20(E, "AB_car3")),
 "c23": dict(k=1., A=P("c23", 0, (-35.5, -.6), 90), cam=((-27.5, -8.5, 1.3), (-32.5, -.4, 1.3), 40), fx=e23),
 "c24": dict(k=1.3, cam=((.6, .2, 1.3), (5.4, 5.2, 1.), 40), fx=e24),
 "c25": dict(k=1.35, A=P("c25", 1.1, yaw=152, tilt=lambda u: (-30 * sm(u, .85, 1.1) * (1 - sm(u, 1.25, 1.7)), 0), path=lambda u: (-33 - 6.9 * sm(u, .9, 1.7) ** .6, -5.5 - 9.2 * sm(u, .9, 1.7), .15 + .22 * sm(u, .9, 1.7) + .75 * math.sin(math.pi * sm(u, .9, 1.7)))), cam=((-38.5, -3.2, 1.7), (-33.2, -11.7, 1.2), 56), fx=e25),
 "c26": dict(k=2.3, B=P("c26", 0, (-.3, -1.), -75, mic="L"), cam=rel("B", 28, 2.3, 1.)),
 "c27": dict(k=2.6, A=P("c27", 0, (-39.9, -14.7, .37), 20, hd=-98), cam=((-39.9, -12.6, 1.57), (-40.1, -14.7, 1.2), 52), fx=e27),
 "c28": dict(k=1.5, A=P("c28", 0, (-40.1, -14.9, .37), 0), cam=fixed(lambda c, u: ((-39., -15.2, 1.8), CH["A"].at("chest"), 50)), fx=e28),
 "c29": dict(k=1.8, cam=((10, -2.6, 1.7), (-30, 1, 4.5), 54)),
 "c30": dict(k=2., A=P("c30", 0, yaw=90, tilt=(0, -55), path=lambda u: (-25 + 3.2 * u, -11.9, 2 + 8.1 * u)), cam=lambda c, u: ((-9, -2.5, 1.6), (-24.6 + 3.2 * u, -11.9, 3.2 + 8.1 * u), 17), fx=e30),
 "c31": dict(k=2.2, A=P("c31", 0, RF, 137), cam=((-8.3, -16.4, 36.6), (-14, -13.9, 35.7), 40), fx=lambda E: shots(E, (0, 2, .1), (3, -2, .1), W=1200, p=(12, 12, 40))),
 "c32": dict(k=1.3, B=P("c12", 0, yaw=-49, path=lambda u: (3, 8, -1.5 * sm(u, .6, 3.2)), mic="L"), cam=((-2.4, 1.2, 1.5), (3.1, 8.2, 1.), 36), fx=e32),
 "c33": dict(k=1.4, cam=((6, 4, 26), (6, 6.8, 0), 42), fx=e33),
 "c34": dict(k=1.3, B=P("c34", 0, yaw=-49, path=lambda u: (9.5, 5.5, -1.7 * (1 - sm(u, .1, 1.)))), cam=rel("B", 12, 2.3, 1.), fx=e34),
 "c35": dict(k=2.5, A=P("c35", 0, RF, 180), cam=((-7, -23, 38.6), (-18, 4, 38.5), 44), fx=e35),
 "c36": dict(k=3.6, B=P("c36", 0, (9.5, 4.6), -49, mic="L"), cam=((2.5, 0, 2.2), (9, 5.5, 2.9), 50), fx=e36),
 "c37": dict(k=1.2, B=P("c37", 0, (9.5, 4.6), -49, mic="L"), cam=((10.75, 5.15, 1.72), (-10, -11.5, 1.9), 44)),
 "c38": dict(k=1.1, B=P("c38", 0, (9.5, 4.6), -49, mic="L"), cam=((7.3, 1.6, .55), (9.4, 4.4, .45), 28), fx=e38),
 "c39": dict(k=1.9, A=P("c39", 0, RF, 137), cam=((8, 1, 1.9), (-9, -8.5, 4.5), 46), fx=e39),
 "c40": dict(k=2.8, A=P("c40", 0, RF, 137, ride=up_), cam=((-42, 8, 2.2), (-17, -17, 16), 62)),
 "c41": dict(k=2.2, A=P("c41", 0, yaw=-90, path=lambda u: lerp((-24.5, -17, 38), (-33, -17, 30.9), sm(u, .5, 2.9))), cam=((-22, -40, 35), (-29.8, -17.2, 34.1), 9), fx=lambda E: PWR(E, 16, W=200)),
 "c42": dict(k=3., A=P("c42", 0, EF, 125), cam=((-49, -40, 41), (-14, -14, 27), 46), fx=e42),
 "c43": dict(k=1.9, A=P("c43", 2.3, EF, 115), cam=((-35.4, -15.8, 33.1), (-12, -7, 29), 50), fx=e43),
 "c44": dict(k=2., B=P("c44", 0, b0, -90, mic="both"), cam=((13, -1.2, 1.2), (-6, .3, 8.), 62), fx=e44),
 "c45": dict(k=1.1, A=P("c45", 0, EF, 115), cam=((-22.5, -10, 32.8), (-32, -16, 32.1), 17), fx=lambda E: E.aura(5, 14, 20)),
 "c46": dict(k=1.5, B=P("c46", 0, yaw=-90, path=lambda u: (0, 0, -.5 * sm(u, .5, 2.6)), mic="L"), cam=rel("B", 50, 2., .9), fx=e46),
 "c47": dict(k=2.2, cam=DW),
 "c48": dict(k=1., A=P("c48", 0, EF, 115, face=dict(grin=.4)), cam=rel("A", -95, 1.5, 1.1), fx=lambda E: E.aura(4, 14, 12)),
 "c49": dict(k=2., A=P("c49", 0, EF, 115), cam=((-33.5, -16.6, 38.2), (-20, -9.7, 24), 52), fx=e49),
 "c50": dict(k=1.6, B=P("c50", 0, b0, -90, mic="L"), cam=rel("B", 10, 1.05, 1.38), fx=lambda E: E.L.append(((-2, -2, 2.4), 45, .4))),
 "c51": dict(k=1., A=P("c51", 0, EF, 115, face=dict(grin=1)), cam=rel("A", -22, .46), fx=lambda E: E.aura(2, 10, 9)),
 "c52": dict(k=2.6, B=P("c52", 0, b0, -90, mic="L", face=dict(laugh=1)), cam=fixed(lambda c, u: (A_(MICTOP.matrix_world.translation) + (-1.25, -.55, .02), A_(MICTOP.matrix_world.translation) + (.12, .06, .0), 24)), fx=e52),
 "c53": dict(k=2.2, A=P("c53", 0, (-29, -16, 30.9), 90), cam=((-26.5, -19, 33.3), (-60, -10, 37), 46), fx=lambda E: E.aura(6, 16, 20)),
 "c54": dict(k=2.2, A=P("c23", .4, (-20, .6), -90), B=P("c54", 0, b0, -90, mic="L"), cam=((4.2, -3.2, 1.7), (-14, 3.2, 3.6), 40), fx=lambda E: E.aura(8, 20, 60)),
 "c55": dict(k=1., A=P("c55", 0, yaw=-90, path=lambda u: (-330 + ab.hwz(6) + .45, 0, 5.)), cam=((-330 + ab.hwz(6) + 7, -8, 3.5), (-330 + ab.hwz(6), 0, 6.8), 42), fx=e55),
 "c56": dict(k=2.4, cam=((-62, -34, 52), (-330, 0, 92), 44)),
 "c57": dict(k=2., A=P("c57", 0, (-330, 0, 199.3), 90), cam=rel("A", -35, 6.5, 1.6, el=-6), fx=e57),
 "c58": dict(k=2.5, B=P("c58", 0, b0, -90, mic="both"), cam=TOP, fx=e58),
 "c59": dict(k=1.3, A=P("c59", 0, yaw=-75, path=lambda u: (-330 + ab.hwz(ab.CUT) + 9, -9, ab.CUT + 1 + 3 * math.sin(math.pi * min(1, u / 2.4)))), cam=rel("A", 75, 8., el=-6., dist=30.), fx=e59),
 "c60": dict(k=2.6, cam=((-225, -165, 98), (-290, 0, 92), 62), fx=e60),
 "c61": dict(k=2.6, A=LA("c61"), cam=lambda c, u: (lambda p: (p + A_((13, -6.5, 1.)), p + A_((-3, .6, .2)), 42))(A_(on()(START["c61"] + u).translation)), fx=e61),
 "c62": dict(k=2.9, B=P("c12", 0, b0, -90, mic="L", face=dict(grin=1)), cam=((-17, -5, 1.4), (7, 1.5, 14.5), 62), fx=e62),
 "c63": dict(k=1., A=LA("c61", 2, face=dict(surprise=1)), cam=rel("A", -18, .42), fx=lambda E: E.aura(5, 20, 12)),
 "c64": dict(k=2.2, A=LA("c61", 2), B=P("c64", 0, b0, -90, mic="both"), cam=AXIS, fx=e64),
 "c65": dict(k=3., A=LA("c65"), B=P("c64", 2, b0, -90, mic="both"), cam=fixed(lambda c, u: (CH["A"].at("chest") + (-7, -6, .6), CH["A"].at("chest") + (7, 1.5, 2.), 58)), fx=lambda E: e64(E, 1.1)),
 "c66": dict(k=2.5, B=P("c64", 3, b0, -90, mic="both"), cam=AXIS, fx=e66),
 "c67": dict(k=1.2, A=P("c67", 0, yaw=90, path=lambda u: (*lerp((-17, 0), aD, sm(u, 0, 1.9)), ab.ground(*aD) + 13 * max(0., 1 - (u / 1.9) ** 2))), cam=((-1.5, -4.5, 1.6), (-11.6, 0, 6.6), 42), fx=e67),
 "c68": dict(k=2., A=P("c68", 0, aD, 90), cam=rel("A", -48, 2.3, .95), fx=e68),
 "c69": dict(k=3.2, A=P("c12", 0, aD, 90), B=P("c69", 0, yaw=-90, mic="L", path=lambda u: (3.4 - 2.4 * math.floor(u / 1.2), 0)), cam=((-11.3, -1.5, 1.72), (-3, .2, 1.25), 36), fx=e69),
 "c70": dict(k=2.3, A=P("c70", 0, aD, 90), B=P("c12", 0, bD, -90, mic="L"), cam=SIDE, fx=e70),
 "c71": dict(k=1.5, A=P("c70", 2.3, aD, 90, hold=3.), B=P("c12", 0, bD, -90, mic="L"), cam=((-11.6, -2.6, .55), (-6.9, 0, .95), 40), fx=e70),
 "c72": dict(k=.95, A=P("c72_0", 0, aD, 90), B=P("c72_1", 0, (-6.9, 0), -90, mic="handR"), cam=SIDE, fx=e72),
 "c73": dict(k=1.8, A=P("c72_0", .9, aD, 90, hold=1.), B=P("c73", 0, bD, -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-5.4, -3.6, 1.5), (-7.5, 0, .62), 32), fx=e73),
 "c74": dict(k=1.6, A=P("c74", 0, aD, 90), B=P("c12", 0, bD, -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-7.2, -7, 1.4), (-8.3, 0, 1.3), 27), fx=e74),
 "c75": dict(k=2.4, A=P("c75", 0, aD, 90), B=P("c12", 1, bD, -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-6.6, -5, .7), (-8.9, 0, .95), 30), fx=e75),
 "c76": dict(k=2.3, A=P("c76", 0, aD, 90), B=P("c12", 2, bD, -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=rel("A", -42, 2.1, .95), fx=e76),
 "c77": dict(k=1.9, A=P("c76", 3.9, aD, 90), B=P("c77", 0, (-6.2, .4), -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-10.4, -5.8, 1.5), (-7., .3, 1.05), 32), fx=lambda E: E.aura(3, 8, 25)),
 "c78": dict(k=1.3, A=P("c78", 0, aD, 90), cam=rel("A", -14, .36), fx=lambda E: E.aura(2, 8, 8)),
 "c79": dict(k=2.8, A=P("c79", 0, aD, 90, face=dict(clench=1)), cam=rel("A", -28, .62), fx=e79),
 "c80": dict(k=2.2, A=P("c80", 0, yaw=90, path=lambda u: (*aD, ab.ground(*aD) - 1.3 * sm(u, 1.2, 3.9))), B=P("c12", 0, (-5.4, 1.2), -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-12.6, -3.2, .9), (-8.7, .2, 4.6), 72), fx=e80),
 "c81": dict(k=.6, B=P("c12", 0, (-5.4, 1.2), -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((-3.4, -7.5, 1.6), (-7.6, 0, 1.9), 46), fx=e81),
 "c82": dict(k=2.4, B=P("c12", 0, bD, -90, mic=("stuck", -7.3, 0, (.08, 0, 1))), cam=((17, -7.5, 5.5), (-40, 4, 8.5), 50), fx=lambda E: E.L.append(((8, -9, 13), 9000, 2.))),
 "c83": dict(k=1.5, B=P("c83", 0, bD, -90, mic="handR"), cam=rel("B", 40, 1.95, .95), fx=lambda E: dot(E, lerp((-7.6, -.1, .05), (-6.1, -.6, .05), sm(E.u, 1.2, 2.6)))),
 "c84": dict(k=2.5, B=P("c05", 0, bD, -90, mic="L"), cam=rel("B", 38, 2.3, 1.)),
 "c85": dict(k=2., B=P("c85", 0, bD, 90, mic="L"), cam=((-9.3, -2.2, .5), (-2.2, .4, 1.25), 36), fx=lambda E: dot(E, E.b.at("toe.L") * (1, 1, 0) + (-.5, -.35, .04))),
}
assert list(D) == IDS and all(0 <= d["k"] <= s for d, s in zip(D.values(), SEC)) and all(s["clip"] in PICK for d in D.values() for w in "AB" if (s := d.get(w)))
def ways():
    """全カットの体と両手の作り方を1行ずつ出し、決まり(体=Kimodo、指=Handcraft、スタンドを握る手だけ例外)から外れたら止める"""
    T_ = {a["name"] for a in AM.read_glb(GLB)[0]["animations"]}; made = {f"motion/{'gpx' if f.stem == 'gp' else f.stem}/{q['id']}.npz" for f in [*(H.parent / "motion").glob("*_[0-9].json"), H.parent / "motion/gp.json"] for q in json.loads(f.read_text(encoding="utf-8")) if "prompt" in q}; ng = []      # made=Kimodoに文章を渡して作った動き
    for c, d in D.items():
        for w in "AB":
            if w not in d: continue
            s = d[w]; f = PICK[s["clip"]]; g = held(s.get("mic")); r = {q: "スタンドの握り(例外: 柄の太さに合わせる)" if q in g else "Handcraft " + s["hands"][q]["clip"] if q in s["hands"] and f"{s['hands'][q]['clip']}_{q.lower()}" in T_ else "NG" for q in "LR"}; ok = f in made and (H.parent / f).exists()
            print("方法", c + w, "体 Kimodo" if ok else "体 NG", f, "| 左手", r["L"], "| 右手", r["R"], flush=True); ok and "NG" not in r.values() and not set(g) & set(s["hands"]) or ng.append(c + w)
    ng += sorted(set(HANDS) - set(PICK))
    if ng: raise SystemExit(f"体がKimodoでない、または手の作り方が決まっていないカット: {ng}")
ways()


def look(p, q, f): cam.location = p; d = Vector(q) - Vector(p); cam.rotation_euler = (0, 0, 0) if abs(d.x) + abs(d.y) < 1e-3 else d.to_track_quat("-Z", "Y").to_euler(); cam.data.angle = math.radians(f); bpy.context.scene["px_k"] = 2 * math.tan(math.radians(f) / 2) / RW; bpy.context.view_layer.update()      # px_k=距離1mで1画素が何m(布目を消す距離に使う)
def clear(c, d, p, q, f):
    """人からカメラまでの間に街の物(がれきなど)があれば、その手前までカメラを寄せる。人の大きさは変えない"""
    if c in ('c14', 'c16', 'c25', 'c40', 'c47', 'c64', 'c65', 'c80'): return p, q, f      # 遠景(塔やビルが手前に来る構図)と、飛んでくる車を邪魔物と数えてしまう c25
    p = Vector(p); w = next((w for w in "AB" if w in d), None)
    if not w: return p, q, f
    a = Vector(CH[w].at("chest")); D = p - a; L = D.length; n = D / L; o = a; dg = bpy.context.evaluated_depsgraph_get()
    for _ in range(60):
        ok, h, _n, _i, ob, _m = sc.ray_cast(dg, o, n, distance=max(.01, L - (o - a).length))
        if not ok: return p, q, f
        if ob.name in CITY: break
        o = h + n * .01
    else: return p, q, f
    l = (h - a).length; print("! 遮る物", c, ob.name, "人から", round(l, 2), "m / カメラまで", round(L, 2), flush=True)
    if l < 1.2: return p, q, f
    k = (l - .3) / L; return a + D * k, a + (Vector(q) - a) * k, min(95., math.degrees(2 * math.atan(math.tan(math.radians(f) / 2) / k)))
def fill(d, t):
    """人物だけを照らす2灯(カメラ側の弱い光と、後ろからの縁の光)。街には当たらない"""
    c = cam.matrix_world.translation; g = 1. if t < 94 else .8 if t < 285 else 2.4
    for w, K in KEYS.items():
        for o in K: o.hide_render = w not in d
        if w not in d: continue
        a = Vector(CH[w].at("chest")); v = c - a; v.z = 0; v = v.normalized() if v.length > .5 else Vector((0, -1, 0)); s = UP.cross(v)
        for o, q, W in zip(K, (v * .8 + s * .7 + UP * .7, -v * .8 - s * .6 + UP * .8), (24, 110) if w == "A" else (220 if t < 94 else 120, 420)): o.location = a + q.normalized() * 3; o.rotation_euler = (o.location - a).to_track_quat("Z", "Y").to_euler(); o.data.energy = W * g; o.data.size = 1.5
def haze(t, who):
    """ビル(153.5秒)と塔(230.5秒)が落ちた後、ずっと舞う粉じん。落ちた直後が濃く、だんだん薄くなるが消えない。足元から巻く煙・高くかかる煙・カメラの近くの細かい粒"""
    G = max(sm(t, a, a + 1.5) * (.7 + .3 * math.exp(-max(0., t - a - 1.5) / 8)) for a in (153.5, 230.5)); c = A_(cam.matrix_world.translation); w = lambda x, lo, hi: lo + (x - lo) % (hi - lo)
    if G < .01: return []
    O = X.settled(ab.ground, c, t, 301, G, who)
    g = np.random.default_rng(303); f = A_(cam.matrix_world.to_3x3() @ Vector((0, 0, -1))); m = c + f * 5; P = m + w(g.uniform(-4, 4, (400, 3)) + A_((.25, .05, .06)) * t - m, -4, 4); d = (P - c) @ f
    O.append((P, g.uniform(.005, .022, 400), np.where(d > 1.2, min(1., G * 1.6) * .8, 0.), g.uniform(0, 50, 400))); return O


CAMS = {}; BOW = ("c05", "c07", "c08", "c10")      # 頭を下げたカット。立った姿から布を計算する
def frame(c, u):
    """カットcのu秒目を組み立てる。カメラは決めコマで決め、カットの間は動かさない(cam が関数2引数の物だけ動く)"""
    d = D[c]; cm = d["cam"]; move = callable(cm) and not hasattr(cm, "fix")
    if c not in CAMS and not move and u != d["k"]: CAMS[c] = None; frame(c, d["k"])
    t = START[c] + u; ab.pose(t); props(t); fx.grain.default_value = 1.
    HORN.data.energy = 0; HORN.location.z = FIG.location.z = -500; sc.view_settings.exposure = 1.1 + next((e for a, b, e in ((31, 34, .4), (47, 54, .55), (67, 79, .6), (81, 84, .5)) if a <= int(c[1:]) <= b), 0.)      # 停電した幕は暗部が沈むので露出を上げる
    for w, s in CH.items():
        s.show(w in d)
        if w in d:
            if w == "B": s.coat(c, *((0., SEC[IDS.index(c)]) if mov else (0. if c in BOW else u, u)), t, d[w])      # おじぎは立った姿から布を計算しないと、布が体に沈む
            s.pose(u, t, **d[w])
    b = d.get("B"); [setattr(o, "hide_render", not (b and b.get("mic"))) for o in MICS]
    if not move and not CAMS.get(c): CAMS[c] = clear(c, d, *(cm(d, u) if callable(cm) else cm))
    look(*(cm(d, u) if move else CAMS[c])); fill(d, t); E = Fx(u, t, CH["A"], CH["B"]); d.get("fx", lambda E: 0)(E)
    if c in ("c83", "c84", "c85"): E.L.append(((-2, -7, 9), 4000, 2.))      # がれきが黒くつぶれないだけの弱い光
    E.D += haze(t, [CH[w].at("chest") for w in "AB" if w in d]); E.put(cam)


t0 = time.time(); n0 = set(bpy.data.objects); ab.build(near=True); CITY = {o.name for o in set(bpy.data.objects) - n0}; print("街", round(time.time() - t0), flush=True); sc = bpy.context.scene
for m in bpy.data.materials:      # 店の内装は自分で光るだけの材質なので、停電すると灯りを当てても真っ黒。光を受ける面を足す
    if m.name.startswith("in_"):
        t = m.node_tree; o = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); q = o.inputs[0].links[0].from_socket; a, d, c = (t.nodes.new("ShaderNode" + k) for k in ("AddShader", "BsdfDiffuse", "Attribute")); c.attribute_name = "Col"; t.links.new(c.outputs["Color"], d.inputs[0]); t.links.new(q, a.inputs[0]); t.links.new(d.outputs[0], a.inputs[1]); t.links.new(a.outputs[0], o.inputs[0])
sc.render.engine = "CYCLES"; c = sc.cycles; c.device = "CPU"; c.samples = SP; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 5; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 2; c.transparent_max_bounces = 96; c.sample_clamp_indirect = 5.; c.debug_use_compact_bvh = True; c.use_light_tree = True; sc.cycles_curves.shape = "RIBBONS"
sc.render.resolution_x, sc.render.resolution_y = RW, RW * 9 // 16; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = 1.1; sc.render.use_persistent_data = True
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.sensor_fit = "VERTICAL"; cam.data.clip_start = .1; cam.data.clip_end = 12000; sc.collection.objects.link(cam); sc.camera = cam
n1 = set(bpy.data.objects); mic_stand.build(1.40); MIC, MICTOP, MICFLOOR = (bpy.data.objects[n] for n in ("MIC", "MIC_top", "MIC_floor")); MICS = [o for o in set(bpy.data.objects) - n1 if o.type == "MESH"]; LAMP = (lambda n: n.inputs["Strength"] if "Strength" in n.inputs else n.outputs[0])(bpy.data.materials["ab_mic_lamp"].node_tree.nodes["glow"])
RED = bpy.data.objects.new("RED", bpy.data.lights.new("RED", "POINT")); sc.collection.objects.link(RED); RED.data.color = (1, .05, .04); RED.data.shadow_soft_size = .1
CH = {w: Char(w) for w in "AB"}; fx = X.Stage(); LIT = bpy.data.collections.new("LIT"); [LIT.objects.link(o) for o in {*CH["A"].all, *CH["B"].all, *MICS}]; KEYS = {"A": [], "B": []}
for w in "AB":
    L_ = bpy.data.collections.new("LIT_" + w); [L_.objects.link(o) for o in [*CH[w].all, *(MICS if w == "B" else ())] if not o.name.startswith(("B_pump", "B_heel", "B_stocking"))]      # 足の甲に縁の光が当たると、白い靴に見える
    for n, col in (("KEY_" + w, (1, .93, .85)), ("RIM_" + w, (.72, .84, 1))): o = bpy.data.objects.new(n, bpy.data.lights.new(n, "AREA")); o.data.color = col; o.light_linking.receiver_collection = L_; o.visible_camera = False; sc.collection.objects.link(o); KEYS[w].append(o)
_c = lambda P: [(-x, y) for x, y in reversed(P)]; _h = [(.15, 2.62), (.34, 2.74), (.47, 2.94), (.50, 3.16), (.42, 3.46), (.78, 3.14), (.72, 2.74), (.48, 2.50), (.20, 2.42)]; _t = [(.50, 2.90), (.78, 3.04), (.98, 3.28), (.94, 2.90), (.62, 2.66)]      # 影の型紙(角・枝角・頭・肩)。壁(y=13)に7倍・ゆがみなしで映る位置へ、光からの距離を1/5に縮めて置く
V_, F_ = [], []
for P_ in (_h, _c(_h), _t, _c(_t), [(.25 * math.cos(a * math.pi / 12), 2.4 + .31 * math.sin(a * math.pi / 12)) for a in range(24)], [(-.09, 1.9), (.09, 1.9), (.09, 2.3), (-.09, 2.3)], [(-.6, .05), (.6, .05), (.54, 1.84), (.3, 2.02), (-.3, 2.02), (-.54, 1.84)]): F_.append(tuple(range(len(V_), len(V_) + len(P_)))); V_ += [(-1.82 + (18.8 + 7 * x + 1.82) * .2, .2, .25 + (7 * y - .25) * .2) for x, y in P_]
FIG = bpy.data.objects.new("FIG", bpy.data.meshes.new("FIG")); FIG.data.from_pydata(V_, [], F_); sc.collection.objects.link(FIG); FIG.visible_camera = FIG.visible_glossy = FIG.visible_diffuse = False      # c08: 壁にだけ影を落とす、角のある人影。使わない時は地下へ(hide_render の出し入れは、連続描画だと影が出なかった)
HORN = bpy.data.objects.new("HORN", bpy.data.lights.new("HORN", "POINT")); HORN.location = (-1.82, -3, .25); HORN.data.shadow_soft_size = .01; HORN.data.color = (.42, .64, 1); sc.collection.objects.link(HORN)      # c08: 角の影だけを壁に落とす光。人物は照らさない
WALL = bpy.data.collections.new("WALL"); [WALL.objects.link(o) for o in bpy.data.objects if o.name in CITY and o.name.startswith(("NE_", "B_"))]; HORN.light_linking.receiver_collection = WALL; ONLY = bpy.data.collections.new("ONLY"); ONLY.objects.link(FIG); HORN.light_linking.blocker_collection = ONLY      # 建物だけを照らす(地面と人物は白く飛ばさない)
print("組み立て", round(time.time() - t0), "秒", flush=True); out = pathlib.Path("out").resolve(); out.mkdir(exist_ok=True)
def probe(c):
    """写っている物の名前・位置・材質を、画面の升目ごとに出す(暗い原因を探す用)"""
    dg = bpy.context.evaluated_depsgraph_get(); M = cam.matrix_world; ty = math.tan(cam.data.angle_y / 2)
    for j in range(7):
        for i in range(9):
            a = Vector(((i / 4 - 1) * ty * 16 / 9, (1 - j / 3) * ty, -1)); h, q, n, f, o, _ = sc.ray_cast(dg, M.translation, (M.to_3x3() @ a).normalized()); print("?", c, j, i, o.name if h else "-", tuple(round(v, 2) for v in q), o.evaluated_get(dg).data.materials[o.evaluated_get(dg).data.polygons[f].material_index].name if h and o.type == "MESH" and len(o.data.materials) else "", flush=True)
    if c != "c08": return      # 壁の影が出ない原因: 写っている所から影用の光までの間にある物
    for j in range(13):
        for i in range(17):
            a = Vector(((i / 8 - 1) * ty * 16 / 9, (1 - j / 6) * ty, -1)); h, q, n, f, o, _ = sc.ray_cast(dg, M.translation, (M.to_3x3() @ a).normalized())
            if not h: continue
            L = HORN.matrix_world.translation; v = L - q; g, r, _n, _f, b, _m = sc.ray_cast(dg, q + v.normalized() * .05, v.normalized(), distance=v.length - .1); print("!", j, i, o.name, tuple(round(x, 1) for x in q), "<-", (b.name, tuple(round(x, 2) for x in r)) if g else "光が届く", flush=True)
def render(f): sc.render.filepath = str(f); bpy.ops.render.render(write_still=True)
def clip(c):
    """1カット=1本の動画(字幕・音なし)"""
    import subprocess, shutil
    fr = pathlib.Path("fr").resolve(); shutil.rmtree(fr, True); n = round(SEC[IDS.index(c)] * FPS); sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 93
    for i in range(n): frame(c, i / FPS); render(fr / f"{i:04d}.jpg")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(fr / "%04d.jpg"), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out / f"{c}.mp4")], check=True); return n
FPS = int(opt[2]) if len(opt) > 2 else 8; mov = PART.startswith("m"); q0 = PART[mov:]; m = re.fullmatch(r"all(\d+)of(\d+)", q0); bad = []
for q in IDS[int(m[1])::int(m[2])] if m else q0.split("+"):
    c, u, *v = (q + "@").split("@")[:3]; t1 = time.time()
    if v and v[0]: D[c]["cam"] = (lambda p: lambda d, u: (p, CH["A"].at("chest"), 50))(tuple(map(float, v[0].split(",")))); CAMS.pop(c, None)      # 試し用: カット@秒@カメラのx,y,z
    if c.startswith("p_"): c = c[2:]; frame(c, D[c]["k"]); probe(c); continue
    try: n = clip(c) if mov else (frame(c, float(u) if u else D[c]["k"]), render(out / f"{q.replace('@', '_')}.png")) and 1; print("@", q, n, "コマ", round(time.time() - t1, 1), "秒", flush=True)
    except Exception: import traceback; traceback.print_exc(); bad.append(q)      # 1カットの失敗で残りを止めない
assert not bad, bad
