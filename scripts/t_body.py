"""素体の曲げ試験。灰色1色で、6ポーズを2方向ずつ"""
import bpy, math, sys, pathlib
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import body, rig, body_f
FEM = "f" in sys.argv[sys.argv.index("--") + 1:]           # 引数 f: 女性の素体
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
m = body_f.build() if FEM else body.build(); print(body_f.check(m) if FEM else body.check(m))
me = bpy.data.meshes.new("body"); me.from_pydata(m["V"].tolist(), [], m["F"]); ob = bpy.data.objects.new("body", me); sc.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob
s = ob.modifiers.new("s", "SUBSURF"); s.levels = 2; bpy.ops.object.modifier_apply(modifier="s"); V = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", V); N = np.empty_like(V); me.vertices.foreach_get("normal", N); me.vertices.foreach_set("co", body.sculpt(V.reshape(-1, 3), N.reshape(-1, 3), m=m).ravel()); me.update()
me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
mt = bpy.data.materials.new("clay"); mt.use_nodes = True; b = next(n for n in mt.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); b.inputs["Base Color"].default_value = (.42, .36, .33, 1); b.inputs["Roughness"].default_value = .55; me.materials.append(mt)
arm = rig.armature(m); rig.skin(ob, arm, m); PB = arm.pose.bones


def rot(n, ax, deg):
    pb = PB[n]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ L).to_quaternion()
def sides(n, ax, deg, mirror=True):
    for s_, k in (("L", 1), ("R", -1)): rot(f"{n}.{s_}", ax, deg * (k if mirror else 1))
def fist():
    for f in rig.NF[:4]:
        for i, d in ((1, 70), (2, 85), (3, 50)): sides(f"{f}{i}", (0, 1, 0), d)
    for i, d in ((1, 20), (2, 35), (3, 45)): sides(f"thumb{i}", (.3, .5, 1), d)
def p_rest(): pass
def p_down(): sides("shoulder", (0, 1, 0), 4); sides("upper_arm", (0, 1, 0), 72)
def p_up(): sides("shoulder", (0, 1, 0), -22); sides("upper_arm", (0, 1, 0), -55)
def p_mid(): sides("shoulder", (0, 1, 0), -10); sides("upper_arm", (0, 1, 0), -25); rot("upper_arm.L", (0, 0, 1), -80)
def p_punch():
    rot("spine", (0, 0, 1), -22); rot("chest", (0, 0, 1), -20); rot("upper_arm.L", (0, 0, 1), -50); rot("upper_arm.R", (0, 1, 0), -60); rot("forearm.R", (0, 0, 1), 120)
    rot("thigh.L", (1, 0, 0), -45); rot("shin.L", (1, 0, 0), 45); rot("thigh.R", (1, 0, 0), 25); rot("shin.R", (1, 0, 0), 15); rot("hand.L", (1, 0, 0), 80); fist()
def p_squat(): sides("thigh", (1, 0, 0), -95, False); sides("shin", (1, 0, 0), 120, False); sides("foot", (1, 0, 0), -25, False); rot("spine", (1, 0, 0), 25); sides("upper_arm", (0, 0, 1), -75); sides("forearm", (0, 0, 1), -60)
def p_twist(): rot("spine", (0, 0, 1), 30); rot("chest", (0, 0, 1), 30); rot("neck", (0, 0, 1), 20); sides("upper_arm", (0, 1, 0), 30); sides("forearm", (0, 0, 1), -110); sides("hand", (1, 0, 0), 85)


sc.render.engine = "CYCLES"; sc.cycles.samples = 16; sc.cycles.use_denoising = True; sc.render.resolution_x, sc.render.resolution_y = 620, 760
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .6, .68, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .35
L = bpy.data.lights.new("k", "AREA"); L.energy = 260; L.size = 1.5; lo = bpy.data.objects.new("k", L); sc.collection.objects.link(lo)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 85


def shoot(name, at, d, dist):
    at, d = Vector(at), Vector(d).normalized(); cam.location = at + d * dist; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    side = Vector((0, 0, 1)).cross(d); lo.location = at + d * 2.2 - side * 1.8 + Vector((0, 0, 1.6)); lo.rotation_euler = (lo.location - at).to_track_quat("Z", "Y").to_euler()
    sc.render.filepath = str(pathlib.Path("out").resolve() / f"{name}.png"); bpy.ops.render.render(write_still=True)


for nm, f in list(globals().items()):
    if not nm.startswith("p_"): continue
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0)
    f(); bpy.context.view_layer.update()
    shoot(nm + "_f", (0, 0, .95), (-.35, -1, .12), 6.2); shoot(nm + "_b", (0, 0, .95), (.9, .75, .15), 6.2)
    if nm in ("p_rest", "p_punch"): shoot(nm + "_hand", PB["middle1.L"].matrix.translation, (-.5, -.7, .8) if nm == "p_rest" else (.9, -.5, .5), .85)
