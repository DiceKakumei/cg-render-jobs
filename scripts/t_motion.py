"""Kimodoの動きを素体に流す試験。引数: <分割名> <npzのフォルダ> <名前,名前>。12コマ/秒で描き、足の滑りと床との高さも測る。
分割名が film0of4 の形なら、film.py の全カットの人物(実物の面。コートは除く)を数で検査し、手元・足元を6方向から写す。引数: [コマ/秒=12] [画像だけ作るカット,...]"""
import bpy, json, math, re, sys, pathlib, subprocess
import numpy as np
from mathutils import Vector, Quaternion
H = pathlib.Path(__file__).parent; sys.path.insert(0, str(H))


def film(i, n, hz=12, only=""):
    """カットごとの数(床より下が-): 靴・脚・手・胴のいちばん低い所cm、足の滑りcm(左の止まった足・左の床近く全部・右・右)、腰の1/24秒あたりの移動m、手が体に入る深さcm、指の面と柄のすき間mm、台座の高さ・移動・靴までの距離cm、乗っている面との差cm"""
    from mathutils.bvhtree import BVHTree
    sys.argv[sys.argv.index("--") + 1:] = ["all99of1", "480", "16"]; import film as F      # 組み立てだけして、描かない
    sc = bpy.context.scene; vl = bpy.context.view_layer; CHAR = {o for s in F.CH.values() for o in s.all} | {s.horn for s in F.CH.values()}
    for o in CHAR - {o for s in F.CH.values() for o in s.obs}: o.hide_viewport = True
    for s in F.CH.values():
        s.part = []
        for o in s.obs:
            if o.type != "MESH" or "coat" in o: o.hide_viewport = o.hide_render = True; continue
            nm = [g.name for g in o.vertex_groups]; top = [max(((g.weight, nm[g.group]) for g in v.groups if nm[g.group][0] != "_"), default=(0, ""))[1] for v in o.data.vertices]
            k = np.array([("foot" if b in ("foot", "toe") else "leg" if b.startswith(("thigh", "shin")) else "hand" if b.startswith(("hand", "index", "middle", "ring", "pinky", "thumb")) else "trunk" if b.startswith(("hips", "spine", "chest", "hem")) else "") + (("." + d) if d and not b.startswith("hem") else "") for b, _, d in (q.partition(".") for q in top)])
            s.part.append((o, k, np.array([q.partition(".")[0].rstrip("123") + "." + q[-1:] for q in top])))

    def skin(s):
        """今の面: 部位→点(世界)、指→点、胴と脚の面"""
        dg = bpy.context.evaluated_depsgraph_get(); Q, G, T3 = {}, {}, {}
        for o, k, f in s.part:
            e = o.evaluated_get(dg); m = e.to_mesh(); M = np.array(e.matrix_world); v = np.empty(len(m.vertices) * 3, "f"); m.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; assert len(v) == len(k), (o.name, len(v), len(k)); m.calc_loop_triangles(); t = np.empty(len(m.loop_triangles) * 3, "i"); m.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3); e.to_mesh_clear()
            for p in set(k) - {""}:
                Q.setdefault(p, []).append(v[k == p])
                if p == "trunk": T3.setdefault(p, []).append((v, t[(k[t] == p).all(1)]))
                if p[:3] == "leg": [T3.setdefault(b + p[3:], []).append((v, t[((k[t] == p) & np.char.startswith(f[t], b)).all(1)])) for b in ("thigh", "shin")]      # 折った脚では、すねの面を太ももの内側と数えないよう分ける
                if p[:4] == "hand": [G.setdefault(q, []).append(v[(k == p) & (f == q)]) for q in set(f[k == p])]
        return {p: np.concatenate(x) for p, x in Q.items()}, {p: np.concatenate(x) for p, x in G.items()}, T3

    def deep(s, Q, T3):
        """手の点が、骨の軸から見て体のいちばん外の面より内側にある深さ(左, 右)cm"""
        w = lambda b, k=0.: np.array(s.at(b, k)); out = [0., 0.]
        for p, a, b in (("trunk", w("hips"), w("chest", 1.)), *((f"{x}.{d}", w(f"{x}.{d}"), w(f"{y}.{d}")) for x, y in (("thigh", "shin"), ("shin", "foot")) for d in "LR")):
            if p not in T3: continue
            n = 0; V, t = [], []
            for v, f in T3[p]: V.append(v); t.append(f + n); n += len(v)
            bv = BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(t).tolist()); L = np.linalg.norm(b - a); ax = (b - a) / L
            for j, d in enumerate("LR"):
                q = Q["hand." + d][::4]; h = (q - a) @ ax; r = q - a - h[:, None] * ax; l = np.linalg.norm(r, axis=1); on = (h > (0 if p == "trunk" else .06)) & (h < L) & (l < .32) & (l > .01)
                for c, u, x in zip(a + h[on, None] * ax, r[on] / l[on, None], l[on]):
                    y = bv.ray_cast(Vector(c + u * .6), Vector(-u), .6)[3]
                    if y is not None: out[j] = max(out[j], (.6 - y - x) * 100)
        return out

    res = {}; r1 = lambda *v: [round(float(x), 1) for x in v]
    def row(c, w):
        d, s = F.D[c], F.CH[w]; sp = d[w]; mic = sp.get("mic"); mode = mic[0] if isinstance(mic, tuple) else mic; ride = bool(sp.get("ride")); Z, H_, DP, FG, BS, SH, ft = [], [], [], {}, [], [], []
        for o in CHAR: o.hide_viewport = o not in {x[0] for x in s.part}
        for i in range(F.SEC[F.IDS.index(c)] * hz):
            s.pose(i / hz, F.START[c] + i / hz, raw=True, **sp); vl.update(); Q, G, T3 = skin(s); M = np.array(s.arm.matrix_world); J = np.linalg.inv(M); loc = lambda v: v @ J[:3, :3].T + J[:3, 3]; hp = np.array(s.at("hips")); H_.append(loc(hp) if ride else hp)
            Z.append([min(loc(Q[f"{p}.{k}"])[:, 2].min() for k in "LR") * 100 for p in ("foot", "leg", "hand")] + [loc(Q["trunk"])[:, 2].min() * 100]); ft.append({k: (loc(Q["foot." + k])[:, 2], (loc(Q["foot." + k]) if ride else Q["foot." + k])[:, :2]) for k in "LR"}); DP.append(deep(s, Q, T3))
            if mode and mode != "stuck":
                m = np.array(F.MIC.matrix_world); ax, b = m[:3, 2], m[:3, 3] - m[:3, 2] * 1.016
                for k in "LR" if mode == "both" else mode[-1]:
                    for g, v in G.items():
                        if g[-1] == k: h = (v - b) @ ax; on = (h > .78) & (h < 1.18); x = np.linalg.norm(v - b - h[:, None] * ax, axis=1)[on]; FG.setdefault(g, []).append((x.min() - .0079) * 1000 if on.any() else 999.)
                BS.append((*b[:2], b[2] - .1215 * max(0., 1 - ax[2] ** 2) ** .5 - M[2, 3])); q = np.concatenate([Q["foot." + k] for k in "LR"]); q = q[abs(q[:, 2] - M[2, 3] - BS[-1][2] - .015) < .035]; SH.append((np.linalg.norm(q[:, :2] - b[:2], axis=1).min() - .13) * 100 if len(q) else 99.)
        sl = []
        for k in "LR":
            v = []
            for (z0, a), (z1, b) in zip([f[k] for f in ft], [f[k] for f in ft][1:]): on = (z0 < .02) & (z1 < .02); v.append(np.linalg.norm(b - a, axis=1)[on].min() if on.any() else 9.)
            v = np.array(v); sl += [v[v * hz < .45].sum() * 100, v[v < 9].sum() * 100]
        Z, BS = np.array(Z), np.array(BS); x = dict(low=dict(zip(("靴", "脚", "手", "胴"), r1(*Z.min(0)))), up=r1(Z.min(1).max())[0], slide=r1(*sl), jump=round(float(np.linalg.norm(np.diff(H_, axis=0), axis=1).max() * hz / 24), 3), deep=r1(*np.max(DP, 0)), deep_n=f"{int((np.max(DP, 1) > .5).sum())}/{len(DP)}")
        if len(BS): x.update(grip={g: r1(min(v), max(v)) for g, v in sorted(FG.items())}, base_z=r1(BS[:, 2].min() * 100, BS[:, 2].max() * 100), base_move=r1(*(np.ptp(BS[:, :2], 0) * 100)), base_shoe=r1(min(SH))[0])
        return x

    def under(c, w):
        """決めコマで、靴の真下の面(街・車など)と靴の底の差cm(+は浮き)"""
        d, s = F.D[c], F.CH[w]; u = d["k"]; F.ab.pose(F.START[c] + u); F.props(F.START[c] + u); s.pose(u, F.START[c] + u, raw=True, **d[w]); vl.update(); Q = skin(s)[0]
        for o in CHAR: o.hide_viewport = True
        mv = [(o, o.hide_viewport) for o in (*F.MICS, F.FIG)]; [setattr(o, "hide_viewport", True) for o, _ in mv]; vl.update(); dg = bpy.context.evaluated_depsgraph_get(); out = []
        for k in "LR":
            q = Q["foot." + k]; p = q[q[:, 2].argmin()]; h = sc.ray_cast(dg, Vector(p) + Vector((0, 0, .4)), Vector((0, 0, -1)), distance=4.); out.append((p[2] - h[1].z) * 100 if h[0] else None)
        [o.__setattr__("hide_viewport", v) for o, v in mv]; return [None if x is None else r1(x)[0] for x in out]

    SEE = dict(c01="B:both", c05="B:L", c07="B:L", c16="B:R", c22="B:L", c38="B:L", c54="B:L", c69="B:L", c72="B:R", c83="B:R", c25="A:hips", c48="A:hips", c68="A:hips feet", c11="A:feet", c17="A:feet", c27="A:feet")
    sun = bpy.data.objects.new("chk", bpy.data.lights.new("chk", "SUN")); sun.data.energy = 3.; sun.rotation_euler = (.75, .25, .5); wd = bpy.data.worlds.new("chk"); wd.use_nodes = True; wd.node_tree.nodes["Background"].inputs[0].default_value = (.5, .55, .6, 1); wd.node_tree.nodes["Background"].inputs[1].default_value = .6
    me = bpy.data.meshes.new("chk"); me.from_pydata([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], [], [(0, 1, 2, 3)]); fl = bpy.data.objects.new("chk_floor", me)
    def see(c, what):
        """人物・マイク・床だけを、見る所のまわり6方向から"""
        w, *pt = re.split("[: ]", what); s = F.CH[w]; d = F.D[c]; n = F.SEC[F.IDS.index(c)]; keep = {x[0] for x in s.part} | (set(F.MICS) if w == "B" else set()) | {fl}
        for o in CHAR: o.hide_viewport = o not in keep
        for o in sc.objects: o.hide_render = o.type != "LIGHT" and o not in keep or o.type == "LIGHT" and o is not sun
        for p in pt:
            for u in sorted({.1, n * .5, n - .1}) if p != "both" else (n * .5,):
                s.pose(u, F.START[c] + u, raw=True, **d[w]); fl.location = s.arm.location; vl.update(); q = np.array(s.at("middle1." + ("L" if p == "both" else p))) if p in ("L", "R", "both") else (np.array(s.at("hips")) if p == "hips" else np.array(s.arm.matrix_world.translation) * (0, 0, 1) + np.array(s.at("hips")) * (1, 1, 0) + (0, 0, .25)); r = .55 if p in ("L", "R", "both") else 1.7 if p == "hips" else 2.6; f = []
                for j in range(6):
                    a = j * math.pi / 3 + s.arm.rotation_euler.z; F.look(tuple(q + np.array((math.sin(a), -math.cos(a), (.35, -.1)[j % 2] if r < 1 else .2)) * r), tuple(q), 34); f.append(str(out / f"_{j}.png")); F.render(f[-1])
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "_%d.png"), "-vf", "tile=3x2", "-frames:v", "1", "-q:v", "3", str(out / f"see_{c}_{w}_{p}_{u:.1f}.jpg")], check=True); [pathlib.Path(x).unlink() for x in f]

    out = pathlib.Path("out").resolve(); ids = [c for c in F.IDS[i::n] if not only or c in only.split(",")]
    for c in ids:
        for w in "AB":
            if w in F.D[c] and not only: x = res[c + w] = row(c, w); x["under"] = under(c, w); print("@", c + w, json.dumps(x, ensure_ascii=False), flush=True)
    (out / f"film_{i}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8"); sc.collection.objects.link(sun); sc.collection.objects.link(fl); sc.world = wd
    for c in ids:
        if c in SEE: see(c, SEE[c])


if m := re.fullmatch(r"film(\d+)of(\d+)", sys.argv[sys.argv.index("--") + 1]): q = sys.argv[sys.argv.index("--") + 2:]; film(int(m[1]), int(m[2]), int(q[0]) if q else 12, *q[1:2]); sys.exit()
import body, rig, ai_motion as A, cg_retarget as T, cg_hands as HA
part, src, names, *opt = sys.argv[sys.argv.index("--") + 1:]   # opt に fist: 右手を拳にし、床に沈む分を持ち上げる
names = names.split(",") if part == "all" else [part]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; m = body.build()
def mat(n, c, r=.55):
    t = bpy.data.materials.new(n); t.use_nodes = True; b = next(x for x in t.node_tree.nodes if x.type == "BSDF_PRINCIPLED"); b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = r; return t
me = bpy.data.meshes.new("body"); me.from_pydata(m["V"].tolist(), [], m["F"]); ob = bpy.data.objects.new("body", me); sc.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob
s = ob.modifiers.new("s", "SUBSURF"); s.levels = 2; bpy.ops.object.modifier_apply(modifier="s"); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.materials.append(mat("clay", (.42, .36, .33)))
arm = rig.armature(m); rig.skin(ob, arm, m)
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, location=(0, -.02, 1.69)); hd = bpy.context.object; hd.scale = (.077, .098, .118); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); bpy.ops.object.shade_smooth()
hd.data.materials.append(mat("head", (.42, .36, .33))); hd.data.materials.append(mat("face", (.1, .1, .12)))
for p in hd.data.polygons: p.material_index = int(p.center.y < -.085 and 1.66 < p.center.z < 1.72)   # 顔の向きの目印
g = hd.vertex_groups.new(name="head"); g.add(range(len(hd.data.vertices)), 1, "REPLACE"); hd.modifiers.new("rig", "ARMATURE").object = arm
bpy.ops.mesh.primitive_plane_add(size=40); fl = bpy.context.object; fm = mat("floor", (.16, .17, .19), .8); fl.data.materials.append(fm); nt = fm.node_tree
ck = nt.nodes.new("ShaderNodeTexChecker"); ck.inputs["Scale"].default_value = 80; ck.inputs["Color1"].default_value = (.15, .16, .18, 1); ck.inputs["Color2"].default_value = (.2, .21, .23, 1); gc = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(gc.outputs["Generated"], ck.inputs["Vector"]); nt.links.new(ck.outputs["Color"], next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED").inputs["Base Color"])
sc.render.engine = "CYCLES"; sc.cycles.samples = 8; sc.cycles.use_denoising = True; sc.render.resolution_x, sc.render.resolution_y = 640, 480; sc.render.use_persistent_data = True
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .6, .68, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .5
L = bpy.data.lights.new("k", "SUN"); L.energy = 2.5; L.angle = .1; lo = bpy.data.objects.new("k", L); lo.rotation_euler = (.75, .25, .5); sc.collection.objects.link(lo)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 40
out = pathlib.Path("out").resolve(); res = {}
for nm in names:
    R = T.Rig(arm); c = A.load_kimodo(f"{src}/{nm}.npz"); ps = []; d = out / "f" / nm; d.mkdir(parents=True, exist_ok=True)
    poses = []
    fist, start = "fist" in opt, 0; step = 1 if fist else 3
    if fist:
        HC = A.Hands("motion/hands.glb", R); wz = [R.pose(c, f)[2]["hand.R"].z for f in c.frames]; hit = next(i for i, z in enumerate(wz) if z < min(wz) + .03); start = max(0, hit - 75)
    for i, f in enumerate(c.frames):
        W, hips, P = R.pose(c, f)
        if fist and i > hit - 45:   # Handcraftの「握る」2.5秒ぶんを、当たる25コマ前までの20コマに縮めて、そのまま握り続ける
            u = min(1., (i - hit + 45) / 20); D, _ = HC.deltas("Resolve", "R", 2.5 * u); w_ = min(1., u * 4)
            for n, q in D.items(): HA.turn(R, W, P, n, W[n].slerp(W["hand.R"] @ q, w_) @ W[n].inverted())
        poses.append((W, hips.copy())); ps.append({k: tuple(P[k]) for k in ("hips", "foot.L", "foot.R", "toe.L", "toe.R")})
    if fist:
        part_of = {g.index: ("fist" if g.name.endswith(".R") and g.name.startswith(("hand", "index", "middle", "ring", "pinky", "thumb")) else "foot" + g.name[-2:] if g.name.startswith(("foot", "toe")) else "body") for g in ob.vertex_groups}
        tag = np.array([part_of[max(v.groups, key=lambda x: x.weight).group] for v in me.vertices]); M = {k: tag == k for k in ("fist", "foot.L", "foot.R", "body")}
        def zs():
            bpy.context.view_layer.update(); e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); a = np.empty(len(q.vertices) * 3, "f"); q.vertices.foreach_get("co", a); e.to_mesh_clear(); return {k: float(a[2::3][v].min()) for k, v in M.items()}
        def smooth(x): x = np.array([x[max(0, i - 3):i + 4].max() for i in range(len(x))]); return np.convolve(np.pad(x, 3, "edge"), np.ones(7) / 7, "valid")
        def fk(W, hips):
            P = {"hips": R.head["hips"] + hips}
            for n in R.order:
                if n != "hips": P[n] = P[R.parent[n]] + W[R.parent[n]] @ (R.head[n] - R.head[R.parent[n]])
            return P
        def limb(W, P, a, b, c, to):   # 2関節のIK(cg_hands.arm と同じ計算)。曲がる向きと先の骨の向きは元のまま
            la, lb = (R.head[b] - R.head[a]).length, (R.head[c] - R.head[b]).length; S, keep = P[a].copy(), W[c].copy(); v = to - S
            d = max(abs(la - lb) + 1e-3, min(v.length, la + lb - 1e-3)); u = v.normalized(); cs = (la * la + d * d - lb * lb) / (2 * la * d)
            o = P[b] - S; o = (o - u * o.dot(u)).normalized(); k = S + u * (la * cs) + o * (la * max(0., 1 - cs * cs) ** .5)
            HA.turn(R, W, P, a, (P[b] - S).rotation_difference(k - S)); HA.turn(R, W, P, b, (P[c] - P[b]).rotation_difference(S + u * d - P[b])); HA.turn(R, W, P, c, keep @ W[c].inverted())
        def raised(q, u):   # 腰だけuメートル上げ、足首は元の位置に残す
            W, P0 = dict(q[0]), fk(*q); h = q[1].copy(); h.z += u; P = fk(W, h)
            for s_ in "LR": limb(W, P, "thigh." + s_, "shin." + s_, "foot." + s_, P0["foot." + s_])
            return W, h
        Z, up = [], []
        for q in poses:
            R.apply(*q); z = zs(); Z.append(z); u = 0.
            for _ in range(8):
                if z["body"] > -.003: break
                u += -z["body"]; R.apply(*raised(q, u)); z = zs()
            lo, hi = 0., u   # 上げすぎると膝が浮くので、床に届く最小の量を挟み込みで探す
            for _ in range(6 if u else 0):
                mid_ = (lo + hi) / 2; R.apply(*raised(q, mid_)); lo, hi = (lo, mid_) if zs()["body"] > -.003 else (mid_, hi)
            up.append(hi)
        up = smooth(np.array(up)); poses = [raised(q, float(u)) for q, u in zip(poses, up)]   # 膝の沈みの分だけ腰を上げる
        ang = {}
        for s_ in "LR":   # 足の沈みは、足首を曲げてつま先を上げる
            n, t = "foot." + s_, "toe." + s_; x = []
            for W, hips, P in [(q[0], q[1], None) for q in poses]:
                d_ = W[n] @ (R.head[t] - R.head[n]); ax = d_.cross(Vector((0, 0, 1))); th = 0.
                for _ in range(4):
                    W2 = dict(W); Q = T.Quaternion(ax, th); W2[n] = Q @ W[n]; W2[t] = Q @ W[t]; R.apply(W2, hips); k_ = zs()["foot." + s_]
                    if k_ > -.004: break
                    th += min(.5, -k_ / d_.length)
                x.append(th)
            x = smooth(np.array(x)); ang[s_] = round(float(np.degrees(x.max())))
            for (W, _), th in zip(poses, x):
                d_ = W[n] @ (R.head[t] - R.head[n]); Q = T.Quaternion(d_.cross(Vector((0, 0, 1))), float(th)); W[n] = Q @ W[n]; W[t] = Q @ W[t]
        for i, (W, hips) in enumerate(poses):   # 拳は、当たる8コマ前から床の高さへ寄せて、当たったら床に置く
            w_ = min(1., max(0., (i - hit + 8) / 8)); w_ = w_ * w_ * (3 - 2 * w_)
            for _ in range(3 if w_ else 0):
                R.apply(W, hips); z = zs()["fist"]
                if w_ < 1 and z > 0 and _: break
                P = fk(W, hips); limb(W, P, "upper_arm.R", "forearm.R", "hand.R", P["hand.R"] - Vector((0, 0, z * w_)))
            for _ in range(4 if w_ == 1 else 0):   # 腕を伸ばしても届かない分は、背骨の付け根から前へ倒す
                R.apply(W, hips); z = zs()["fist"]
                if z < .003: break
                P = fk(W, hips); b_ = next(n for n in R.order if R.parent[n] == "hips" and not n.startswith("thigh")); v_ = P["hand.R"] - P[b_]
                HA.turn(R, W, P, b_, Quaternion(v_.cross(Vector((0, 0, -1))).normalized(), z / max(.2, (v_.x ** 2 + v_.y ** 2) ** .5)))
        Z2 = []
        for q in poses: R.apply(*q); Z2.append(zs())
        cm = lambda z: {k: round(v * 100, 1) for k, v in z.items()}
        fz = dict(hit=hit, lift_cm=round(float(up.max()) * 100, 1), ankle_deg=ang, before_hit=cm(Z[hit]), after_hit=cm(Z2[hit]), after_end=cm(Z2[-1]), after_max=cm({k: max(z[k] for z in Z2[hit:]) for k in M}), worst=cm({k: min(z[k] for z in Z2) for k in M}))
        poses, ps = poses[start:], ps[start:]
    hp = np.array([p["hips"] for p in ps]); mid = (hp.min(0) + hp.max(0)) / 2; span = float(np.ptp(hp[:, :2], 0).max())
    at = Vector((mid[0], mid[1], .8 if fist else .9)); go = hp[-1] - hp[0]
    dr = (Vector((-go[1], go[0], .22 * np.linalg.norm(go))) if np.linalg.norm(go[:2]) > 1 else Vector((.8, -1, .22))).normalized()
    cam.location = at + dr * ((3.7 if fist else 3.0) + span * 1.0); cam.rotation_euler = dr.to_track_quat("Z", "Y").to_euler()
    slide = {}
    for s_ in "LR":
        p = np.array([q["foot." + s_] for q in ps]); low = p[:, 2] < m["J"]["ANK"][2] + .012; v = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * 30; k = low[1:] & low[:-1]
        slide[s_] = round(float(np.mean(v[k])), 3) if k.any() else None
    res[nm] = dict(frames=len(ps), slide_mps=slide, hips_z=[round(float(x), 3) for x in (hp[:, 2].min(), hp[:, 2].max())], move=round(float(np.linalg.norm(hp[-1, :2] - hp[0, :2])), 2))
    if fist: res[nm].update(fz)
    for i in range(0, len(poses), step):   # 30→10コマ/秒
        R.apply(*poses[i]); bpy.context.view_layer.update(); sc.render.filepath = str(d / f"{i // step:04d}.png"); bpy.ops.render.render(write_still=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(30 // step), "-i", str(d / "%04d.png"), "-r", "30", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out / f"{nm}.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "%04d.png"), "-vf", "select=not(mod(n\\,%d)),scale=320:-1,tile=5x2" % (15 // step), "-frames:v", "1", str(out / f"{nm}_sheet.jpg")], check=True)
    # 手の拡大: まん中のコマを、左右の手それぞれ2方向から
    R.apply(*poses[hit - start if fist else len(poses) // 2]); bpy.context.view_layer.update()
    for s_ in "LR":
        h = arm.matrix_world @ ((arm.pose.bones["hand." + s_].tail + arm.pose.bones["middle1." + s_].tail) / 2)
        for v, dv in enumerate(((.8, -1, .3), (-.8, -1, .3))):
            dv = Vector(dv).normalized(); cam.location = h + dv * .45; cam.rotation_euler = dv.to_track_quat("Z", "Y").to_euler()
            sc.render.filepath = str(out / f"{nm}_hand{s_}{v}.png"); bpy.ops.render.render(write_still=True)
import shutil; shutil.rmtree(out / "f"); (out / f"motion_{part}.json").write_text(json.dumps(res, indent=1)); print(res)
