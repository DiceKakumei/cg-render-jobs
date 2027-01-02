"""効果の試し。引数: <part> [幅] [サンプル]。part = "0-11"(24コマ/秒のコマ範囲) / "0,24,48" / "stills"(単体の確認画像)
左=電気(A) 右=影(B)。0.3秒〜地面の筋→影の壁が止める / 1.75秒〜稲妻→影の手3本が受ける / 3.1秒 光が切れて影が沈む"""
import bpy, sys, math, json, time, pathlib, tempfile
import numpy as np
from mathutils import Matrix, Vector
H = pathlib.Path(__file__).parent; sys.path.insert(0, str(H)); import body, rig, fx_lib as X
part, *o_ = sys.argv[sys.argv.index("--") + 1:]; W = int(o_[0]) if o_ else 640; SPP = int(o_[1]) if len(o_) > 1 else 16
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; out = pathlib.Path("out").resolve(); m = body.build(); A_ = np.array
sc.render.engine = "CYCLES"; sc.cycles.samples = SPP; sc.cycles.use_denoising = True; sc.cycles.transparent_max_bounces = 96; sc.cycles.max_bounces = 4; sc.cycles.use_light_tree = True; sc.render.resolution_x, sc.render.resolution_y = W, W * 9 // 16
sc.render.image_settings.file_format = "OPEN_EXR"; sc.view_settings.view_transform = "Raw"; sc.render.use_persistent_data = True
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.25, .35, .6, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .16


def mat(n, c, r, noise=0):
    t = bpy.data.materials.new(n); t.use_nodes = True; nt = t.node_tree; b = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"); b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = r
    if noise:      # 濡れた路面: 水たまりの所だけ滑らか
        q = nt.nodes.new("ShaderNodeTexNoise"); q.inputs["Scale"].default_value = .9; q.inputs["Detail"].default_value = 6; g = nt.nodes.new("ShaderNodeNewGeometry"); nt.links.new(g.outputs["Position"], q.inputs["Vector"]); k = nt.nodes.new("ShaderNodeMapRange")
        for a, v in (("From Min", .42), ("From Max", .6), ("To Min", .08), ("To Max", .55)): k.inputs[a].default_value = v
        nt.links.new(q.outputs[0], k.inputs["Value"]); nt.links.new(k.outputs[0], b.inputs["Roughness"])
    return t


def plane(c, size, rot, mt): bpy.ops.mesh.primitive_plane_add(size=size, location=c, rotation=rot); bpy.context.object.data.materials.append(mt); return bpy.context.object
plane((0, 0, 0), 60, (0, 0, 0), mat("road", (.035, .037, .042), .4, 1)); wl = mat("wall", (.16, .15, .145), .8)
plane((0, 7, 0), 60, (math.pi / 2, 0, 0), wl); plane((8.2, 0, 0), 60, (math.pi / 2, 0, math.radians(-62)), wl)      # 奥の壁と、影が映る右奥の壁
L = bpy.data.lights.new("moon", "SUN"); L.energy = .12; L.color = (.6, .75, 1); lo = bpy.data.objects.new("moon", L); lo.rotation_euler = (.9, .2, .4); sc.collection.objects.link(lo)
def city(p, at, size, W_, col):      # 弱い街明かり(面光源)
    l = bpy.data.lights.new("city", "AREA"); l.energy = W_; l.size = size; l.color = col; o = bpy.data.objects.new("city", l); o.location = p; o.rotation_euler = (Vector(p) - Vector(at)).to_track_quat("Z", "Y").to_euler(); o.visible_glossy = False; sc.collection.objects.link(o)
city((1.5, 4.6, 4.2), (2.2, 7, 1.8), 2.5, 90, (1, .62, .38)); city((5.4, 1.5, 3.6), (4.5, 5, 1.6), 1.5, 50, (1, .45, .5)); city((4.6, 2.6, 3.4), (2.4, 0, 1.4), 1., 85, (1, .6, .4)); city((-4.5, -4, 4), (-2, 0, 1), 1.5, 75, (.55, .72, 1)); city((2.6, -4.2, 3.6), (2.2, 0, 1), 1.5, 45, (.8, .8, 1))      # 奥の壁、右奥の壁、Bの背中、手前から弱く
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam


class Man:
    def __init__(s, name, at, face, col):
        me = bpy.data.meshes.new(name); me.from_pydata(m["V"].tolist(), [], m["F"]); s.ob = ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob
        q = ob.modifiers.new("s", "SUBSURF"); q.levels = 1; bpy.ops.object.modifier_apply(modifier="s"); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.materials.append(mat(name, col, .6)); s.arm = rig.armature(m, name + "_rig"); rig.skin(ob, s.arm, m)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, location=(0, -.02, 1.69)); h = s.head = bpy.context.object; h.scale = (.077, .098, .118); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); bpy.ops.object.shade_smooth(); h.data.materials.append(me.materials[0])
        h.vertex_groups.new(name="head").add(range(len(h.data.vertices)), 1, "REPLACE"); h.modifiers.new("rig", "ARMATURE").object = s.arm; h.parent = s.arm; s.arm.location = at; s.arm.rotation_euler.z = face
    def rot(s, n, *r):
        r = r[0] if len(r) == 1 else [r]; pb = s.arm.pose.bones[n]; l = pb.bone.matrix_local.to_3x3(); M = Matrix.Identity(3)
        for ax, deg in r: M = Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ M
        pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (l.inverted() @ M @ l).to_quaternion()
    def key(s): return {b.name: b.rotation_quaternion.copy() for b in s.arm.pose.bones}, s.arm.location.copy()
    def mix(s, p, q, k):
        """2つの姿勢の間。k=0でp、1でq"""
        for b in s.arm.pose.bones: b.rotation_quaternion = p[0][b.name].slerp(q[0][b.name], k)
        s.arm.location = p[1].lerp(q[1], k); bpy.context.view_layer.update()
    def pose(s, **k):
        """値は (軸, 度) か、そのリスト(先に書いた回転から順に掛ける)"""
        for b in s.arm.pose.bones: b.rotation_mode = "QUATERNION"; b.rotation_quaternion = (1, 0, 0, 0)
        for n, v in k.items(): s.rot(n.replace("_L", ".L").replace("_R", ".R"), *(v if isinstance(v, tuple) else (v,)))
        bpy.context.view_layer.update()
    def at(s, b, tail=False): p = s.arm.pose.bones[b]; return A_(s.arm.matrix_world @ (p.tail if tail else p.head))
    def surf(s, tris=False):
        """今の姿勢の表面の点と向き(世界座標)"""
        e = s.ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); M = A_(e.matrix_world)[:3]; V = np.empty(len(q.vertices) * 3, "f"); q.vertices.foreach_get("co", V); N = np.empty_like(V); q.vertex_normals.foreach_get("vector", N); F = [tuple(p.vertices) for p in q.polygons] if tris else None; e.to_mesh_clear()
        return V.reshape(-1, 3) @ M[:, :3].T + M[:, 3], N.reshape(-1, 3) @ M[:, :3].T, F


def static(name, geo, **vis):
    """動かない形をひとつの物体に"""
    me = bpy.data.meshes.new(name); me.from_pydata(geo[0].tolist(), [], geo[1]); me.materials.append(mat(name, (.05, .05, .055), .35)); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    for k, v in vis.items(): setattr(o, k, v)
    return o


DOWN = dict(shoulder_L=((0, 1, 0), 4), shoulder_R=((0, 1, 0), -4), upper_arm_L=((0, 1, 0), 72), upper_arm_R=((0, 1, 0), -72))
AIM = {**DOWN, "upper_arm_R": ((0, 0, 1), 84), "chest": ((0, 0, 1), -14), "thigh_L": ((1, 0, 0), -24), "shin_L": ((1, 0, 0), 24), "thigh_R": ((1, 0, 0), 20), "shin_R": ((1, 0, 0), 8), "foot_R": ((1, 0, 0), -14), "foot_L": ((1, 0, 0), 2), "upper_arm_L": ((0, 1, 0), 56)}
a, b = Man("A", (-2.7, 0, -.05), math.pi / 2, (.20, .22, .30)), Man("B", (2.3, 0, 0), -math.pi / 2, (.035, .04, .07))
a.pose(**AIM); a.arm.location.z -= a.surf()[0][:, 2].min(); STAND = a.key()
def kneel(p):      # 片ひざを突いて右の拳を路面へ。p=前かがみの度
    fist = {f"{f}{i}_R": ((0, 1, 0), -d) for f in ("index", "middle", "ring", "pinky") for i, d in ((1, 70), (2, 85), (3, 50))}
    a.pose(spine=((1, 0, 0), p / 2), chest=((1, 0, 0), p / 2), neck=((1, 0, 0), -p * .45), thigh_L=((1, 0, 0), -92), shin_L=((1, 0, 0), 92), thigh_R=((1, 0, 0), 4), shin_R=((1, 0, 0), 92), foot_R=((1, 0, 0), 40), upper_arm_R=[((0, 1, 0), -84), ((1, 0, 0), -p - 8)], upper_arm_L=[((0, 1, 0), 60), ((1, 0, 0), 25 - p)], forearm_L=((0, 0, 1), -40), **fist)
    V = a.surf()[0]; a.arm.location.z -= V[:, 2].min(); bpy.context.view_layer.update(); return a.at("middle1.R")[2] - .05
lo_, hi_ = 10., 100.
for _ in range(9): c_ = (lo_ + hi_) / 2; lo_, hi_ = (c_, hi_) if kneel(c_) > 0 else (lo_, c_)
kneel(hi_); FIST = a.at("middle1.R"); a.arm.location.x += -2.05 - FIST[0]; bpy.context.view_layer.update(); FIST = a.at("middle1.R"); PUNCH = a.key(); print("拳の高さ", round(float(FIST[2]), 3), "前かがみ", round(hi_)); a.mix(STAND, STAND, 0); b.pose(**{**DOWN, "forearm_R": ((0, 0, 1), 40)})
static("stand", X.join([X.tube([(1.95, -.2, 0), (1.95, -.2, 1.35)], .012, 8), X.tube([(1.95, -.2, 0), (1.95, -.2, .02)], .15, 16), X.tube([(1.95, -.2, 1.33), (1.95, -.2, 1.47)], .032, 10)]))
hd = b.at("head"); HORN = lambda s=1., c=hd: X.join([X.horn(c + A_((0, y * .05, .17)) * s, (0, 0, 1), (0, y, .1), .30 * s) for y in (-1, 1)])
static("horn_caster", HORN(), visible_camera=False, visible_glossy=False, visible_diffuse=False)      # 見えない角。影にだけ角が生える
CV = [(2.33 + (.17 + .22 * k / 11) * math.cos(h), (.25 + .24 * k / 11) * math.sin(h), 1.46 - 1.02 * k / 11) for k in range(12) for h in np.linspace(-2.25, 2.0, 25)]; CF = [(k * 25 + i, k * 25 + i + 25, k * 25 + i + 26, k * 25 + i + 1) for k in range(11) for i in range(24)]
coat = static("coat", (A_(CV), CF)); coat.data.shade_smooth(); ct = coat.data.materials[0].node_tree; RED = ct.nodes.new("ShaderNodeEmission"); RED.inputs[0].default_value = (.85, .012, .02, 1); cb = next(n for n in ct.nodes if n.type == "BSDF_PRINCIPLED"); cb.inputs["Base Color"].default_value = (.012, .011, .013, 1); cb.inputs["Roughness"].default_value = .8
cm, cg = ct.nodes.new("ShaderNodeMixShader"), ct.nodes.new("ShaderNodeNewGeometry"); ct.links.new(cg.outputs["Backfacing"], cm.inputs[0]); ct.links.new(cb.outputs[0], cm.inputs[1]); ct.links.new(RED.outputs[0], cm.inputs[2]); ct.links.new(cm.outputs[0], next(n for n in ct.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
rl = bpy.data.objects.new("red", bpy.data.lights.new("red", "POINT")); rl.data.color = (1, .04, .05); rl.data.shadow_soft_size = .15; rl.location = (2.0, -.32, 1.05); sc.collection.objects.link(rl)
fx = X.Stage(); PALM = a.at("middle1.R", True) + A_((.05, 0, 0)); SA = a.surf(); ARMSEL = np.linalg.norm(SA[0] - a.at("forearm.R"), axis=1) < .42; FIST[2] = 0


def look(p, at, lens): cam.location = p; cam.rotation_euler = (Vector(p) - Vector(at)).to_track_quat("Z", "Y").to_euler(); cam.data.lens = lens; bpy.context.view_layer.update()
def shoot(name):
    """EXRで描き、にじみとトーンを足してPNGにする"""
    t0 = time.time(); p = pathlib.Path(tempfile.gettempdir()) / "r.exr"; sc.render.filepath = str(p); bpy.ops.render.render(write_still=True); im = bpy.data.images.load(str(p)); w_, h_ = im.size; x = np.empty(w_ * h_ * 4, "f"); im.pixels.foreach_get(x); bpy.data.images.remove(im); x = x.reshape(h_, w_, 4)
    x[..., :3] = X.tone(X.bloom(x[..., :3])); x[..., 3] = 1; y = bpy.data.images.new("o", w_, h_); y.pixels.foreach_set(x.ravel()); y.filepath_raw = str(out / f"{name}.png"); y.file_format = "PNG"; y.save(); bpy.data.images.remove(y)
    res[name] = dict(sec=round(time.time() - t0, 1), white=round(float((x[..., :3].min(-1) > .97).mean()), 3)); print(name, res[name], flush=True)
res = {}

# ---- 時間割(秒) ----
T1, T2, T3 = .3, 1.75, 3.1; WX = 1.15      # 筋の始まり、稲妻の始まりと終わり、影の壁のx
ramp = lambda t, a_, b_: float(X.sm((t - a_) / (b_ - a_)))
shade = lambda t: ramp(t, T1 + .26, T1 + .34) * (1 - ramp(t, T1 + .75, T1 + 1.05))      # 壁の所まで光が来ている間
ground = lambda t: ramp(t, T1, T1 + .08) * (1 - ramp(t, T1 + .75, T1 + 1.05))
beam = lambda t: float(t >= T2 - 1e-6) * (1 - ramp(t, T3, T3 + .1)); flash = lambda t: math.exp(-(t - T2) / .07) if t >= T2 - 1e-6 else 0.
charge = lambda t: ramp(t, 1.3, T2) * (1 - ramp(t, T3, T3 + .1))
HIT = A_((.95, 0, 1.38))      # 稲妻を受ける所


def frame(t):
    a.mix(PUNCH, STAND, 1 - min(1, t / T1) ** 3 if t < T1 else ramp(t, 1.1, 1.6)); SA = a.surf(); palm = a.at("middle1.R", True)      # 拳を打ち下ろす→立って右手を向ける
    g1, g2 = X.lag(shade, t), X.lag(beam, t); B, S, D, R, Lg = [], [], [], [], []
    block = lambda p: next((i for i, q in enumerate(p) if q[0] > WX - .12 and abs(q[1]) < 1.5), len(p))
    st, heads = X.streaks(FIST, t - T1, 21, n=17, block=block, life=.55); B += [st, X.aura(SA[0], SA[1], t, 31, n=int(5 + 9 * max(ground(t), charge(t))), e=14)]
    if charge(t) > .02: B.append(X.aura(SA[0][ARMSEL], SA[1][ARMSEL], t, 32, n=12, e=26 * charge(t), size=(.05, .2)))
    Lg.append((FIST + A_((.12, -.1, .2)), 110 * ground(t), .05)); Lg.append((palm + A_((.08, 0, 0)), 26 * charge(t) + 260 * beam(t) + 420 * flash(t), .04))
    for h in heads[np.argsort(-heads[:, 0])][:3]: Lg.append((h + A_((-.05, 0, .12)), 26 * ground(t)))
    S.append(X.wall((WX, 0, 0), (0, 1, 0), 3.1, 1.5, g1, 41)); t1 = t - T1 - .5      # 筋が壁に届く時刻
    if t1 > 0:
        o = (WX - .2, -.1, .05); B.append(X.sparks(o, (-1, -.1, .9), t1, 51, n=90, spread=.55)); R.append(X.rocks(o, (-.8, -.2, 1.1), t1, 52, n=45)); D.append(X.dust(o, (-.9, -.1, .5), t1, 53, n=34, size=(.2, .9), a=.42))
    if beam(t) > 0:
        e = 45 * beam(t); tip = PALM + (HIT - PALM) * min(1, (t - T2 + 1 / 48) / .05); B += [X.bolt(PALM, tip, t, 61, e=e, r=.014), X.bolt(PALM, tip, t, 62, e=e * .5, r=.006, forks=3, rough=.16)]
        Lg += [(HIT + A_((-.16, -.05, 0)), 110 * beam(t)), ((PALM + HIT) / 2 + A_((0, -.1, 0)), 80 * beam(t))]
        for i, q in enumerate((HIT + A_((.3, -.3, -.12)), HIT + A_((.3, .32, -.02)))):
            if t > T2 + .04: B.append(X.bolt(HIT, q, t, 63 + i, e=e * .45, r=.005, forks=2, rough=.2))
    for k in range(5):      # 受けている間、0.27秒ごとに火花
        tk = t - T2 - .06 - .27 * k; B.append(X.sparks(HIT - (.08, 0, 0), (-.7, -.2, .5), tk, 70 + k, n=34, spread=.9, speed=(1.5, 5.)))
    D.append(X.dust((1.2, 0, .05), (-.5, 0, .4), t - T2 - .1, 77, n=22, size=(.2, 1.), a=.3))
    # 影の手: Bの後ろの影から出て、両脇と頭の上を回って前で受ける
    gs = [X.sm(g2 * 1.25 - .12 * i) for i in range(3)]; S += [X.arm((3.1, -.5, -.05), (2.3, -1.75, 2.0), HIT + A_((.33, -.34, -.1)), (-.9, .5, .1), .55, gs[0], 81, .42, 1, t=t), X.arm((3.2, .5, -.05), (2.2, 1.9, 2.3), HIT + A_((.33, .36, .0)), (-.9, -.5, 0), .55, gs[1], 82, .42, -1, t=t), X.arm((3.5, 0, -.05), (2.7, .1, 4.1), HIT + A_((.45, .03, .62)), (-.6, 0, -.8), .6, gs[2], 83, .5, 1, t=t)]
    RED.inputs[1].default_value, rl.data.energy = X.lining(max(g1, g2)); fx.rim(max(beam(t), .7 * shade(t))); fx.bolts(*B); fx.shadow(*S); fx.rocks(*R); fx.sprites(cam, *D); fx.lights(*[l for l in Lg if l[1] > .05])


if part == "stills":
    look((-1.2, -3.6, 1.25), (-1.75, 0, .35), 24); frame(.52); shoot("s0_punch0"); frame(.7); shoot("s0_punch1")      # c11: 拳から放射状に
    look((-4.2, -2.1, 1.35), (-2.45, 0, 1.15), 40); frame(1.72); fx.shadow(); shoot("s1_aura")      # 体の放電
    look((-.9, -4.4, 1.25), (.6, 0, 1.15), 32)
    for i, t in enumerate((1.85, 1.95, 2.6, 3.3, 3.45, 3.55)): frame(t); shoot(f"s2_hands{i}")      # 立ち上がり→受け→沈み
    a.mix(STAND, STAND, 0); fx.rim(.5); look((-3.4, -1.9, .75), (-2.55, 0, .25), 42)      # 足をつかむ。Aの影は後ろからの光で前へ
    bpy.data.objects["horn_caster"].hide_render = True; lp = A_((-4.1, .5, 1.9)); V, N, F = a.surf(True); HV, HN, HF = V, N, F; pin = X.pinned(V, F, lp)
    for i, g in enumerate((.35, .7, 1.)): fx.bolts(X.aura(V, N, 1 + i * .1, 33, n=10, e=18)); fx.rocks(); fx.sprites(cam); fx.shadow(pin, X.grab(a.at("foot.L") + A_((0, 0, .05)), g, 91), X.grab(a.at("foot.R") + A_((0, 0, .05)), g, 95)); fx.lights((lp, 130, .05), (A_((-1.8, -1.4, 1.2)), 25)); shoot(f"s3_grab{i}")
elif part == "giant":      # c62 大ロング: 通りの奥で、ビルより高く起き上がる
    for o in [o for o in sc.objects if o.type == "MESH" and o.active_material == wl] + [o for o in sc.objects if o.name.startswith("city")]: o.hide_render = True
    bm = mat("bld", (.10, .10, .115), .7)
    for x, y, h, d in ((-17, 12, 11, 11), (-15, 32, 17, 12), (29, 12, 12, 12), (30, 32, 18, 13)): bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h / 2)); o = bpy.context.object; o.scale = (d, 14, h); o.data.materials.append(bm)
    sky = mat("sky", (0, 0, 0), 1); nt = sky.node_tree; e, g_, r_ = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeValToRGB"); sp, mr = nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeMapRange"); mr.inputs["From Max"].default_value = 62      # 濃紺の夜空。赤は街の低い所の照り返しだけ
    for a_, b_ in ((g_.outputs["Position"], sp.inputs[0]), (sp.outputs["Z"], mr.inputs["Value"]), (mr.outputs[0], r_.inputs[0]), (r_.outputs[0], e.inputs[0]), (e.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])): nt.links.new(a_, b_)
    r_.color_ramp.elements[0].color = (.22, .06, .07, 1); r_.color_ramp.elements[1].color = (.014, .022, .065, 1); q = r_.color_ramp.elements.new(.28); q.color = (.035, .032, .085, 1); plane((20, 95, 50), 900, (math.pi / 2, 0, 0), sky)
    a.mix(STAND, STAND, 0); w.node_tree.nodes["Background"].inputs[1].default_value = .07; look((-6, -19, 1.7), (5, 20, 13.), 20); fx.grain.default_value = 1 / 9; fx.rim(.12, .9); fx.bolts(); fx.rocks(); fx.sprites(cam); RED.inputs[1].default_value, rl.data.energy = X.lining(1)
    for i, g in enumerate((.35, .65, 1.)): fx.shadow(X.giant((8, 30, 0), 20., g, math.radians(48), i * .8)); fx.smoke(cam, X.mist((8, 29, 0), 14., 11., g, i * .8, 97)); fx.lights((A_((-3., 4., 12.)), 16000, .6), (A_((-1.2, -.6, 1.6)), 500, .08)); shoot(f"s4_giant{i}")
else:
    look((-.25, -7.6, 2.5), (.3, 0, 1.05), 35)
    fr = [int(x) for x in part.split(",")] if "," in part else range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)
    for i in fr: frame(i / 24); shoot(f"f{i:04d}")
(out / f"time_{part.replace(',', '_')[:20]}.json").write_text(json.dumps(res)); print("平均秒", np.mean([v["sec"] for v in res.values()]))
