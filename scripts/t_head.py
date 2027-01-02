"""頭の確認。 -- 部分 a|b [clay]  部分: front・q・side(1024角) / ex(表情5種) / neck(体につないで首を曲げる)"""
import bpy, math, sys, pathlib, importlib
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import head_bl as B, face_bl as FB
part, who, *opt = sys.argv[sys.argv.index("--") + 1:]; A = importlib.import_module("head_" + who); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
WHO = who.upper(); REST = getattr(A, "REST", {}); O = FB.build(WHO, A.LOOK, rest=REST); B.express(O); KEYS = [k.name for k in O["head"].data.shape_keys.key_blocks[1:]]; S, g = A.strands(O["_h"]); O["hair"] = B.curves("hair", S, g, B.hair_mat("hair", *getattr(A, "HAIR", ((.011, .010, .011), (.95, .52, .15)))))
if hasattr(A, "extra"): A.extra(O)
if "clay" in opt: sc.view_layers[0].material_override = B.plain("clay", (.42, .36, .33), .55, 0.)
if "bald" in opt: O["hair"].hide_render = True
sc.render.engine = "CYCLES"; sc.cycles.samples = 160; sc.cycles.adaptive_threshold = .012; sc.cycles.use_denoising = True; sc.cycles.transparent_max_bounces = 16; sc.view_settings.view_transform = "Standard"; sc.cycles_curves.shape = "RIBBONS"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; t = w.node_tree; bg = t.nodes["Background"]; bg.inputs[0].default_value = (.60, .66, .70, 1); bg.inputs[1].default_value = .24 if who == "a" else .40; b2 = t.nodes.new("ShaderNodeBackground"); b2.inputs[0].default_value = (.60, .65, .69, 1); lp = t.nodes.new("ShaderNodeLightPath"); mx = t.nodes.new("ShaderNodeMixShader"); out = t.nodes["World Output"]
for a, b in ((lp.outputs["Is Camera Ray"], mx.inputs[0]), (bg.outputs[0], mx.inputs[1]), (b2.outputs[0], mx.inputs[2]), (mx.outputs[0], out.inputs[0])): t.links.new(a, b)
LT = []
for e, size, rel in ((88, .45, (-1.45, 1.15, 1.15)), (5, 1.2, (1.3, 1.2, .2)), (15, .5, (.9, -1.1, 1.0))) if who == "a" else ((45, .7, (-1., 1.5, 1.1)), (20, 1.2, (1.3, 1.2, .2)), (13, .5, (.9, -1.1, 1.0))):   # 右・手前・上(カメラ基準)
    L = bpy.data.lights.new("k", "AREA"); L.energy = e; L.size = size; o = bpy.data.objects.new("k", L); sc.collection.objects.link(o); LT.append((o, rel))
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam


def shoot(name, yaw, mm=.000354, res=1024, at=(0, -.02, 1.681), cx=512, cy=455, pitch=0.):
    """yaw=正で顔の左側から。mm=1画素のm、(cx,cy)=atが写る画素"""
    a, p = math.radians(yaw), math.radians(pitch); d = Vector((math.sin(a) * math.cos(p), -math.cos(a) * math.cos(p), math.sin(p))); at = Vector(at); D = 2.5; cam.location = at + d * D; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); wid = res * mm
    cam.data.lens = 36 * D / wid; cam.data.shift_x = .5 - cx / res; cam.data.shift_y = cy / res - .5; r = Vector((math.cos(a), math.sin(a), 0)); u = d.cross(r)
    for o, q in LT: o.location = at + r * q[0] + d * q[1] + u * q[2]; o.rotation_euler = (o.location - at).to_track_quat("Z", "Y").to_euler()
    sc.render.resolution_x = sc.render.resolution_y = res; sc.render.filepath = str(pathlib.Path("out").resolve() / f"{who}_{name}.png"); bpy.ops.render.render(write_still=True)


B_ = who == "b"
if part == "front": shoot("front", 0, *((.000286, 1024, (0, -.02, 1.681), 525, 437) if B_ else ()))
if part == "q": shoot("q", 40)
if part == "back": shoot("back", 180, .00040, at=(0, -.01, 1.69), cx=512, cy=512)
if part.startswith("a_"): n, y = {"a_f": ("around_front", 0), "a_b": ("around_back", 180), "a_l": ("around_left", 90), "a_r": ("around_right", -90)}[part]; shoot(n, y, .00040, at=(0, -.02, 1.69), cx=512, cy=500)      # 前後左右。同じ枠(left=本人の左)
if part == "top": shoot("top", 0, .00034, at=(0, -.01, 1.72), cx=512, cy=512, pitch=78)
if part == "line": shoot("line", -18, .00016, 1000, at=(0, -.09, 1.735), cx=500, cy=520)
if part == "side": shoot("side", 90, .000399, at=(0, -.126, 1.681), cx=270, cy=383) if B_ else shoot("side", 90, .000403, at=(0, -.129, 1.681), cx=256, cy=430)
if part == "eye": shoot("eye", -12, .00012, 900, at=(0, -.10, 1.681), cx=450, cy=450); shoot("mouth", -20, .00012, 900, at=(0, -.10, 1.625), cx=450, cy=450)
if part == "ex":
    sc.cycles.samples = 24
    for k in ("close_eyes", "grin", "laugh", "clench", "surprise", "mouth_open", "cold", "shout"):
        B.express(O, **{k: 1}); shoot("ex_" + k, -14, .00045, 640, cx=320, cy=320)
if part == "neck":
    import body, rig; m = body.build(A.GIRTH); m = dict(m, F=[f for f in m["F"] if m["V"][list(f), 2].max() < 1.5405]); bo = B.mesh("body", m["V"], m["F"], O["head"].data.materials[0]); bpy.context.view_layer.objects.active = bo; s = bo.modifiers.new("s", "SUBSURF"); s.levels = 2; bpy.ops.object.modifier_apply(modifier="s")
    import numpy as np; n = len(bo.data.vertices)
    for k, c in (("col", O["_h"]["skin"]), ("zone", (0, 0, 0))): q = bo.data.attributes.new(k, "FLOAT_COLOR", "POINT"); q.data.foreach_set("color", np.tile((*c, 1), n).astype("f4"))
    arm = rig.armature(m); rig.skin(bo, arm, m); B.attach(O, arm, m, bo); sc.cycles.samples = 20
    for nm, r in (("rest", {}), ("bend", dict(neck=(25, 0), head=(20, 0))), ("turn", dict(neck=(-10, 30), head=(-10, 30)))):
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0)
            if pb.name in r: L = pb.bone.matrix_local.to_3x3(); pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(r[pb.name][1]), 3, "Z") @ Matrix.Rotation(math.radians(r[pb.name][0]), 3, "X") @ L).to_quaternion()
        bpy.context.view_layer.update(); shoot("neck_" + nm, -55, .0006, 760, at=(0, -.02, 1.62), cx=380, cy=340)
