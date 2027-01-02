"""Bのコートの確認(着衣)。part=形の名前[+old]。stand / mic / onehand / onehand60(腕は下から60度まで) / turn / walk / cut(film での使い方の例) / c05・c10・c37(左手でマイクを持つ)・c83(右手)=film の静止画と同じ25コマ(決めコマの24コマ前から)。後ろに m=カットの頭からの動画の並び。old=骨の鎖だけの前の作り方"""
import bpy, math, sys, pathlib
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import rig, sew, body_f, cloth_bf as K
part = sys.argv[sys.argv.index("--") + 1]; what, old = part.replace("_old", ""), part.endswith("_old"); K.SIM = not old
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; m = body_f.build(); arm = rig.armature(m, "B"); obs = K.build(arm, m); arm.hide_render = True; PB = arm.pose.bones; out = pathlib.Path("out").resolve(); out.mkdir(exist_ok=True)
def rot(n, ax, deg): pb = PB[n]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ L).to_quaternion()
def sides(n, ax, deg): [rot(f"{n}.{s}", ax, deg * k) for s, k in (("L", 1), ("R", -1))]
def p_stand(): sides("upper_arm", (0, 1, 0), 83); sides("forearm", (0, 0, 1), -8)
def p_onehand(): p_stand(); rot("shoulder.L", (0, 1, 0), -8); rot("upper_arm.L", (0, 1, 0), 0)
def p_onehand60(): p_onehand(); rot("upper_arm.L", (0, 1, 0), 30)
def p_turn(): p_stand(); rot("spine", (0, 0, 1), 25); rot("chest", (0, 0, 1), 25); rot("neck", (0, 0, 1), 20)
def p_mic():                                                    # 右手で前のマイクスタンド(床から約1.02m)を握る
    p_stand(); sew.reach(arm, "R", (-.13, -.33, 1.04))
    for f in rig.NF[:4]: [rot(f"{f}{i}.R", (0, 1, 0), -d_) for i, d_ in ((1, 55), (2, 60), (3, 30))]
def setpose(f):
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    f(); bpy.context.view_layer.update()


sc.render.engine = "CYCLES"; sc.cycles.samples = 32; sc.cycles.use_denoising = True; sc.view_settings.view_transform = "Standard"; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]; bg.inputs[0].default_value = (.60, .62, .65, 1); bg.inputs[1].default_value = .85
lo = []
for nm, e, sz in (("key", 420, 2.0), ("fill", 160, 2.5), ("rim", 260, 1.2)): L = bpy.data.lights.new(nm, "AREA"); L.energy = e; L.size = sz; o = bpy.data.objects.new(nm, L); sc.collection.objects.link(o); lo.append(o)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.sensor_fit = "VERTICAL"
def shoot(name, d, at=(0, 0, .80), H=1.72, res=(620, 860), dist=6.):
    at, d = Vector(at), Vector(d).normalized(); cam.location = at + d * dist; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); cam.data.angle = 2 * math.atan(H / 2 / dist); side = Vector((0, 0, 1)).cross(d).normalized()
    for o, p in zip(lo, (at + d * 3 - side * 1.6 + Vector((0, 0, 1.9)), at + d * 2.6 + side * 2.4 + Vector((0, 0, .3)), at - d * 2.4 + side * 1.4 + Vector((0, 0, 1.6)))): o.location = p; o.rotation_euler = (o.location - at).to_track_quat("Z", "Y").to_euler()
    sc["px_k"] = 2 * math.tan(cam.data.angle / 2) / res[1]; sc.render.resolution_x, sc.render.resolution_y = res; sc.render.filepath = str(out / f"C_{part}_{name}.png"); bpy.ops.render.render(write_still=True)


V = dict(front=(0, -1, 0), diag=(-.7, -1, .12), left=(-1, 0, 0), back=(0, 1, 0))
if what == "walk":
    import ai_motion, cg_retarget; sc.render.fps = 30
    R = cg_retarget.Rig(arm); c = ai_motion.load_kimodo("motion/km/km_walk.npz"); P = []
    for f in c.frames[10:82]: W, h, _ = R.pose(c, f); R.apply(W, h); bpy.context.view_layer.update(); P.append(sew.grab(arm))
    P = P if old else K.calm(arm, P)
elif what == "cut":                                             # film での使い方: 姿勢の列(頭の24コマは助走)を渡し、返った姿勢を当てて swing() を呼ぶだけ
    import ai_motion, cg_retarget; sc.render.fps = 30; F0 = 101
    R = cg_retarget.Rig(arm); c = ai_motion.load_kimodo("motion/km/km_walk.npz"); P = []
    for f in c.frames[8:56]: W, h, _ = R.pose(c, f); R.apply(W, h); bpy.context.view_layer.update(); P.append(sew.grab(arm))
    P = K.shot(arm, obs, P, str(out / "bake_cut.npz"), f0=F0, pre=24, walk=True)
    for i, p in enumerate(P):
        sc.frame_set(F0 + i); sew.blend(arm, {}, p, 1.); bpy.context.view_layer.update(); K.swing(arm, {})
        if i in (0, 23): x = PB["hips"].matrix.translation; shoot(f"f{i:02d}", (-.8, -1, .12), (x.x, x.y, .80))
    sys.exit()
elif what[1:3].isdigit():
    import ai_motion, cg_retarget; sc.render.fps = 30; R = cg_retarget.Rig(arm); c = ai_motion.load_kimodo(f"motion/rigcheck/{what[:3]}.npz"); P = []; V["diagL"] = (.7, -1, .12); h = PB["hips"]; G = (R.head["middle1.L"] - R.head["hand.L"]).length - .012
    k = round(30 * dict(c05=2.5, c10=2.4, c37=1.2, c83=1.5)[what[:3]])   # film.py の D の k
    for f in [c.frames[0]] * 24 + c.frames[:k + 1] if what.endswith("m") else [c.frames[max(0, i)] for i in range(k - 24, k + 1)]:
        W, q, _ = R.pose(c, f); R.apply(W, q); bpy.context.view_layer.update()
        if what[:3] != "c83": F = W["hips"] @ Vector((0, -1, 0)); F.z = 0; F.normalize(); L = Vector((0, 0, 1)).cross(F); T = h.head + F * .24 + L * .326 - (F - Vector((0, 0, .12))).normalized() * G; T.z = 1.016 / arm.scale[0] + .12 * G; sew.reach(arm, "L", T)   # film.py の grip("L") と同じ手首の位置
        for g in rig.NF[:4]: [rot(f"{g}{i}.{'R' if what[:3] == 'c83' else 'L'}", (0, 1, 0), d_ if what[:3] != "c83" else -d_) for i, d_ in ((1, 55), (2, 60), (3, 30))]
        P.append(sew.grab(arm))
    P = K.shot(arm, obs, P, str(out / f"bake_{what}.npz"), 1, 24)
else: setpose(globals()["p_" + what]); P = [sew.grab(arm)] * 40
if old: st = {}
elif not what[1:3].isdigit(): K.bake(arm, P, str(out / f"bake_{what}.npz"), run=36 if what[:4] in ("oneh", "walk") else 24, hands=what != "walk", up="L" if what[:4] == "oneh" else ""); K.use(obs, str(out / f"bake_{what}.npz"))
if what == "walk":
    if not old:
        q = np.array([v.co.z for v in bpy.data.objects["core_B_coat"].data.shape_keys.key_blocks["rest"].data]) < .402; Z = np.load(out / "bake_walk.npz")["core"][:, q, 2]; print("@すそ walk 設計0.390 平均の高さ", Z.mean().round(3), "いちばん低いコマ", Z.mean(1).min().round(3), "いちばん高いコマ", Z.mean(1).max().round(3), "点の最大", Z.max().round(3))
    for i, p in enumerate(P):
        sew.blend(arm, {}, p, 1.); sc.frame_set(i + 1); bpy.context.view_layer.update(); K.swing(arm, st if old else {})
        if i % 9 == 4: x = PB["hips"].matrix.translation; shoot(f"f{i:02d}", (-.8, -1, .12), (x.x, x.y, .80))
else:
    if old: [K.swing(arm, st) for _ in range(60)]
    else: sew.blend(arm, {}, P[-1], 1.); sc.frame_set(len(P)); K.swing(arm, {})
    bpy.context.view_layer.update(); co = bpy.data.objects["B_coat"]; D = np.empty(len(co.data.vertices) * 3)
    (co.data.attributes["design"].data.foreach_get("vector", D) if "design" in co.data.attributes else co.data.vertices.foreach_get("co", D)); D = D.reshape(-1, 3); Z = sew.ev(co)[:, 2]; h = D[:, 2] < .402; print("@すそ", part, *(f"{n} {Z[h & q].mean():.3f}" for n, q in (("前", D[:, 1] < -.08), ("横", (abs(D[:, 1]) < .06) & (abs(D[:, 0]) > .2)), ("後ろ", D[:, 1] > .15), ("左", D[:, 0] > .15), ("中央", (abs(D[:, 0]) < .06) & (D[:, 1] > 0)), ("右", D[:, 0] < -.15))))
    print("@右手の高さm", round(PB["hand.R"].tail.z, 3)); [shoot(n, d) for n, d in V.items()]
if what == "stand" and not old: import shutil; shutil.copy(K.HANG, out)
