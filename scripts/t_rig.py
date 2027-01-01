"""リグの確認(着衣だけ。Bはコートを外してスーツを見る)。part=A_new / A_old / B_new / B_old。old=直す前の重みと移し替え"""
import bpy, math, sys, pathlib
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import rig, body, body_f, cloth_a, cloth_bf, ai_motion, cg_retarget
part, *only = sys.argv[sys.argv.index("--") + 1:]; who, ver = part.split("_")
if ver == "old": rig.SPREAD, rig.TWIST, cg_retarget.Rig.human = False, .5, False
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; K = cloth_a if who == "A" else cloth_bf; cloth_bf.SIM = False; m = getattr(K, "base", body.build)() if who == "A" else body_f.build(); arm = rig.armature(m, who); obs = K.build(arm, m); arm.hide_render = True; PB = arm.pose.bones; out = pathlib.Path("out").resolve(); out.mkdir(exist_ok=True); R = cg_retarget.Rig(arm)
for o in obs:
    if "coat" in o: o.hide_render = True
def rot(n, ax, deg): pb = PB[n]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ L).to_quaternion()
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1); dn = [(f"upper_arm.{s}", Y, 80 * k) for s, k in (("L", 1), ("R", -1))]
T = dict(knee90=dn + [("shin.L", X, 90)], knee120=dn + [("thigh.L", X, -70), ("shin.L", X, 120)], hip90=dn + [("thigh.L", X, -90)], hiptwist=dn + [("thigh.L", Z, 45)], elbow130=dn + [("forearm.L", Z, -130)], armup160=[dn[1], ("shoulder.L", Y, -25), ("upper_arm.L", Y, -50)], armtwist=[dn[1], ("upper_arm.L", X, 70)], wrist=[dn[1], ("hand.L", X, 80)], squat=[("upper_arm.L", Z, -85), ("upper_arm.R", Z, 85), ("spine", X, 20)] + [(f"{b}.{s}", X, a) for s in "LR" for b, a in (("thigh", -105), ("shin", 120), ("foot", -15))])
C = dict(c23=20, c25=73, c68=40, c72_0=19, c48=40, c76=40) if who == "A" else dict(c07=30, c83=30)
sc.render.engine = "CYCLES"; sc.cycles.samples = 24; sc.cycles.use_denoising = True; sc.view_settings.view_transform = "Standard"; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.60, .62, .65, 1); bg.inputs[1].default_value = 1.1
lo = bpy.data.objects.new("key", bpy.data.lights.new("key", "AREA")); lo.data.energy = 520; lo.data.size = 2.; sc.collection.objects.link(lo); cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.angle = 2 * math.atan(1.85 / 2 / 6); sc.render.resolution_x, sc.render.resolution_y = 520, 520
for nm in [*T, *C]:
    if only and nm not in only: continue
    for pb in PB:
        pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    if nm in T: [rot(*a) for a in T[nm]]
    else: c = ai_motion.load_kimodo(f"motion/rigcheck/{nm}.npz"); W, h, _ = R.pose(c, c.frames[C[nm]]); R.align = None; R.apply(W, h)
    bpy.context.view_layer.update(); J = np.array([b.head for b in PB if not b.name.startswith("coat_")]); at = Vector((J.min(0) + J.max(0)) / 2); F = PB["hips"].matrix.to_3x3() @ PB["hips"].bone.matrix_local.to_3x3().inverted() @ Vector((0, -1, 0)); a0 = math.atan2(F.x, -F.y)   # 腰の前を正面にする
    for v, a in (("front", 0), ("diag", 45), ("side", 90)):
        a += math.degrees(a0); d = Vector((math.sin(math.radians(a)), -math.cos(math.radians(a)), .12)).normalized(); cam.location = at + d * 6; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); lo.location = at + d * 3 + Vector((0, 0, 1.8)) - Vector((0, 0, 1)).cross(d) * 1.5; lo.rotation_euler = (lo.location - at).to_track_quat("Z", "Y").to_euler()
        sc.render.filepath = str(out / f"R_{part}_{nm}_{v}.png"); bpy.ops.render.render(write_still=True)
    print("@姿勢", part, nm)
