"""服の確認。part=A か B(女性)。M=凍結した男性のB。 見本と同じ向きの前・左・後ろ(透明背景)、6方向、曲げ試験。args: 出す絵の名前(省略=全部)"""
import bpy, math, sys, pathlib, time
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import body, rig, sew, importlib
sew.SNAP = True; ar = sys.argv[sys.argv.index("--") + 1:]; who, only = ar[0], [a for a in ar[1:] if a != "sewT"]; sew.SEW = 0 if "sewT" in ar else sew.SEW; t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; K = importlib.import_module(dict(B="cloth_bf", M="cloth_b").get(who, "cloth_a")); m = getattr(K, "base", body.build)(); arm = rig.armature(m, who); obs = K.build(arm, m); arm.hide_render = True
print("@部品", len(obs), "面", sum(len(o.data.polygons) for o in obs), "秒", round(time.time() - t0)); PB = arm.pose.bones
for o in obs: assert o.vertex_groups and o.parent == arm, o.name
pathlib.Path("out").mkdir(exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=str(pathlib.Path("out").resolve() / f"{who}.blend"), compress=True)
S = arm.scale[0]; st = {}


def rot(n, ax, deg): pb = PB[n]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ L).to_quaternion()
def sides(n, ax, deg, mirror=True): [rot(f"{n}.{s}", ax, deg * (k if mirror else 1)) for s, k in (("L", 1), ("R", -1))]
def fist():
    for f in rig.NF[:4]: [sides(f"{f}{i}", (0, 1, 0), d) for i, d in ((1, 70), (2, 85), (3, 50))]
    [sides(f"thumb{i}", (.3, .5, 1), d) for i, d in ((1, 20), (2, 35), (3, 45))]
def p_ref():
    A = who == "A"; sides("shoulder", (0, 1, 0), 3); sides("upper_arm", (0, 1, 0), 72 if A else 83); sides("forearm", (0, 1, 0), 1 if A else 2); sides("thigh", (0, 1, 0), -3.4 if A else .8)
    if A:
        sides("foot", (0, 1, 0), 3.4)
        for s, k in (("L", 1), ("R", -1)): q = PB[f"foot.{s}"].rotation_quaternion.copy(); rot(f"foot.{s}", (0, 0, 1), 20 * k); PB[f"foot.{s}"].rotation_quaternion = PB[f"foot.{s}"].rotation_quaternion @ q
    sides("forearm", (0, 0, 1), -8); [sides(f"{f}{i}", (0, 1, 0), d) for f in rig.NF[:4] for i, d in ((1, 12), (2, 18), (3, 10))]
def p_rest(): pass
def p_turn(): rot("spine", (0, 0, 1), 30); rot("chest", (0, 0, 1), 25); rot("neck", (0, 0, 1), 30); sides("upper_arm", (0, 1, 0), 80)
def p_up(): sides("shoulder", (0, 1, 0), -20); sides("upper_arm", (0, 1, 0), -50)
def p_bow(): rot("spine", (1, 0, 0), 30); rot("chest", (1, 0, 0), 22); sides("upper_arm", (0, 1, 0), 78)
def p_onehand(): sides("upper_arm", (0, 1, 0), 80); rot("shoulder.L", (0, 1, 0), -15); rot("upper_arm.L", (0, 1, 0), -45)
def p_mic(): sides("upper_arm", (0, 1, 0), 80); rot("upper_arm.R", (0, 1, 0), -72); rot("forearm.R", (0, 0, 1), 62); rot("hand.R", (1, 0, 0), 60); [rot(f"{f}{i}.R", (0, 1, 0), -d) for f in rig.NF[:4] for i, d in ((1, 55), (2, 60), (3, 30))]
def p_punch():
    rot("spine", (0, 0, 1), -22); rot("chest", (0, 0, 1), -20); rot("upper_arm.L", (0, 0, 1), -50); rot("upper_arm.R", (0, 1, 0), -60); rot("forearm.R", (0, 0, 1), 120)
    rot("thigh.L", (1, 0, 0), -45); rot("shin.L", (1, 0, 0), 45); rot("thigh.R", (1, 0, 0), 25); rot("shin.R", (1, 0, 0), 15); rot("hand.L", (1, 0, 0), 80); fist()
def p_squat(): sides("thigh", (1, 0, 0), -95, False); sides("shin", (1, 0, 0), 120, False); sides("foot", (1, 0, 0), -25, False); rot("spine", (1, 0, 0), 25); sides("upper_arm", (0, 0, 1), -75); sides("forearm", (0, 0, 1), -60)
def p_kick(): rot("thigh.L", (1, 0, 0), -85); rot("shin.L", (1, 0, 0), 25); rot("spine", (1, 0, 0), -10); sides("upper_arm", (0, 1, 0), 55); sides("forearm", (0, 0, 1), -80)
def p_kneel():                                                 # 片膝をついて拳を床に付ける動きの終わり
    import ai_motion, cg_retarget; R = cg_retarget.Rig(arm); c = ai_motion.load_kimodo("motion/gpx/gp_1a.npz"); W, h, _ = R.pose(c, c.frames[-1]); h.x = h.y = 0; R.apply(W, h)
def pose(f):
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    f(); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    print("@しわの強さ", f.__name__, {o.name: {k.name: round(k.value, 2) for k in o.evaluated_get(dg).data.shape_keys.key_blocks[1:]} for o in obs if o.name in ("A_jacket", "A_pants", "A_cuff1", "A_bag1", "B_jacket", "B_slacks")})   # ドライバーが効いているか
    if who != "A": st.clear(); [K.swing(arm, st) for _ in range(40)]; bpy.context.view_layer.update()


sc.render.engine = "CYCLES"; sc.cycles.samples = 40; sc.cycles.use_denoising = True; sc.view_settings.view_transform = "Standard"; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.93, .96, 1, 1)
lo = []
for nm, e, sz in (("key", 165, 2.0), ("fill", 30, 2.5), ("rim", 70, 1.2)): L = bpy.data.lights.new(nm, "AREA"); L.energy = e; L.size = sz; o = bpy.data.objects.new(nm, L); sc.collection.objects.link(o); lo.append(o)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.sensor_fit = "VERTICAL"; cam.data.clip_start = .05


def shoot(name, at, d, H, res, clear=True, dist=6.):
    """at=画面の中心、d=カメラの向き、H=画面の高さm"""
    if only and not any(name.startswith(o) for o in only): return
    at, d = Vector(at), Vector(d).normalized(); cam.location = at + d * dist; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); cam.data.angle = 2 * math.atan(H / 2 / dist); side = Vector((0, 0, 1)).cross(d).normalized()
    for o, p in zip(lo, (at + d * 3 - side * 1.6 + Vector((0, 0, 1.9)), at + d * 2.6 + side * 2.4 + Vector((0, 0, .3)), at - d * 2.4 + side * 1.4 + Vector((0, 0, 1.6)))): o.location = p; o.rotation_euler = (o.location - at).to_track_quat("Z", "Y").to_euler()
    sc["px_k"] = 2 * math.tan(cam.data.angle / 2) / res[1]; bg.inputs[1].default_value = .42; sc.render.film_transparent = clear; sc.render.resolution_x, sc.render.resolution_y = res; sc.render.filepath = str(pathlib.Path("out").resolve() / f"{who}_{name}.png"); bpy.ops.render.render(write_still=True)


H, cz = dict(A=(1376 / 717, .915), B=(1376 / 689, .898)).get(who, (1376 / 654, .966))
for o in obs: o["_h"] = o.hide_render
for z in [o for o in bpy.data.objects if o.name.startswith("stage_")]:  # 縫う途中の形(服だけ)
    for o in obs: o.hide_render = True
    z.hide_render = False; P = np.array([v.co[:] for v in z.data.vertices]); c = (P.min(0) + P.max(0)) / 2; h = max(np.ptp(P[:, 2]), np.ptp(P[:, 0]) / 1.5) * 1.12; [shoot(z.name + n, c, d, h, (1050, 700), False) for n, d in (("", (-.35, -1, .25)), *([("_b", (.35, 1, .25))] if z.name.endswith("done") else []))]; z.hide_render = True
if sew.FAILED: print("@不合格 着せた絵は描かない", sew.FAILED); sys.exit(0)
for o in obs: o.hide_render = bool(o["_h"])
pose(p_ref); lr = 1 if who == "A" else -1; full = (768, 1376)
for n, d in (("front", (0, -1, 0)), ("left", (lr, 0, 0)), ("back", (0, 1, 0))): shoot("ref_" + n, (0, 0, cz), d, H, full)
if who == "B":                                                  # コートなし(スーツの確認)と、裏地を光らせた状態
    ck = [o for o in obs if "coat" in o]; [setattr(o, "hide_render", True) for o in ck]
    for n, d in (("front", (0, -1, 0)), ("left", (1, 0, 0)), ("back", (0, 1, 0))): shoot("suit_" + n, (0, 0, cz), d, H, full)
    shoot("suit_chest", (0, 0, 1.24), (-.25, -1, .1), .72, (900, 900)); [setattr(o, "hide_render", False) for o in ck]; K.glow(3.); shoot("glow_front", (0, 0, cz), (-.25, -1, 0), H, full); K.glow(0.)
for n, d in (("fr", (-.7, -1, .15)), ("bl", (.7, 1, .15)), ("top", (.3, -.8, 1.2))): shoot("six_" + n, (0, 0, cz), d, H, full)
shoot("zoom_chest", (0, 0, 1.30 * S), (-.25, -1, .1), .72, (900, 900)); shoot("zoom_waist", (0, 0, .92 * S), (-.45, -1, .1), .62, (900, 900)); h = Vector(PB["hand.L"].tail) * S; shoot("hand_back", h, (1, -.5, .1), .30, (900, 900), dist=3.); shoot("hand_front", h, (.1, -1, .1), .30, (900, 900), dist=3.); shoot("zoom_feet", (0, -.05, .13 * S), (-.6, -1, .5), .55, (900, 620)); shoot("zoom_back", (0, 0, 1.1 * S), (.4, 1, .15), .9, (900, 900))
for n, f in (("up", p_up), ("punch", p_punch), *([("turn", p_turn), ("bow", p_bow), ("onehand", p_onehand), ("mic", p_mic)] if who == "B" else []), ("squat", p_squat), ("kick", p_kick), ("kneel", p_kneel)):
    if only and not any(("bend_" + n).startswith(o) for o in only): continue
    pose(f); base = .0
    if n == "kneel":                                            # 床を実際のいちばん低い点に合わせ、右の前腕・手が右ももにどれだけ入るかを測る
        from mathutils.bvhtree import BVHTree
        dg = bpy.context.evaluated_depsgraph_get()
        def ev(o): e = o.evaluated_get(dg); q = e.to_mesh(); V = np.array([v.co[:] for v in q.vertices]); F = [p.vertices[:] for p in q.polygons]; e.to_mesh_clear(); return V * S, F
        low = min(ev(o)[0][:, 2].min() for o in obs if len(o.data.vertices) > 2000); base = low + .55 * S; bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, low)); fl = bpy.context.object; fl.data.materials.append(bpy.data.materials.new("floor"))
        pn = next((o for o in obs if o.name.endswith(("pants", "slacks"))), None); sk = next(o for o in obs if o.name.endswith(("_body", "gloves")) ); V, F = ev(pn); bv = BVHTree.FromPolygons(V.tolist(), F); A, _ = ev(sk); r = np.array([v.co.x for v in sk.data.vertices]) < -.40; dep = []
        for p in A[r]:
            q, nn, _, di = bv.find_nearest(Vector(p))
            if di < .10 and (Vector(p) - q).dot(nn) < 0: dep.append(di)
        print("@片膝 手と腕の点", int(r.sum()), "ズボンの内側", len(dep), "最大の深さmm", round(1000 * max(dep, default=0), 1), "手のいちばん低い点と床mm", round(1000 * (A[r][:, 2].min() - low), 1)); h = Vector(PB["hand.R"].head) * S
        for k, d in (("a", (-1, -.6, .25)), ("b", (-.2, -1, .2)), ("c", (.6, -1, .5)), ("d", (-1, .7, .3))): shoot(f"kneelhand_{k}", h, d, .62, (700, 700), dist=3.)
        shoot("bend_kneel_f", (0, 0, base), (-.45, -1, .12), 1.5 * S, (620, 760)); shoot("bend_kneel_b", (0, 0, base), (.9, .75, .15), 1.5 * S, (620, 760)); bpy.data.objects.remove(fl); continue
    if who == "B":                                              # コートが上着・パンツへ入った量
        from mathutils.bvhtree import BVHTree
        dg = bpy.context.evaluated_depsgraph_get(); g = lambda nm: (lambda e: (lambda q: (np.array([v.co[:] for v in q.vertices]), [p.vertices[:] for p in q.polygons]))(e.to_mesh()))(bpy.data.objects[nm].evaluated_get(dg)); CO = g("B_coat")[0]; r = []
        for nm in ("B_jacket", "B_slacks"):
            V, F = g(nm); bv = BVHTree.FromPolygons(V.tolist(), F); dep = [di for p in CO[::3] for q, nn, _, di in [bv.find_nearest(Vector(p))] if di < .08 and (Vector(p) - q).dot(nn) < 0]; r.append(f"{nm} {100 * len(dep) / len(CO[::3]):.1f}% 最大{1000 * max(dep, default=0):.0f}mm")
        print("@コートの入り込み", n, *r, "右手の高さm", round(PB["hand.R"].tail.z * S, 3))
    shoot(f"bend_{n}_f", (0, 0, 1.0 * S), (-.45, -1, .12), 2.35 * S, (620, 760)); shoot(f"bend_{n}_b", (0, 0, 1.0 * S), (.9, .75, .15), 2.35 * S, (620, 760))
