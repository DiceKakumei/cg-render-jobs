"""人物だけを無地の背景で撮る(街は組まない)。 -- <A|B>_<f|l|b|r|q|qb|neck|up|down|foot|footb|chest|waist|weave|sf|sl|sb|sr> [幅] [サンプル]   f=前 l=本人の左 b=後ろ r=本人の右 q=斜め前 qb=斜め後ろ s*=腕を下ろした姿(元画像と比べる用。Aだけ) weave=布目"""
import sys, pathlib
H0 = pathlib.Path(__file__).parent; sys.path.insert(0, str(H0)); SRC = (H0 / "film.py").read_text(encoding="utf-8"); i = SRC.index("\nt0 = time.time()"); exec(compile(SRC[:i], "film.py", "exec"))      # 人物の組み立てとカットの表をそのまま使う
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; out = pathlib.Path("out").resolve(); out.mkdir(exist_ok=True); w, v = PART.split("_"); SP = max(SP, 48)
mic_stand.build(1.40); MIC, MICTOP, MICFLOOR = (bpy.data.objects[n] for n in ("MIC", "MIC_top", "MIC_floor")); MICS = [o for o in bpy.data.objects if o.type == "MESH"]
CH = {w: Char(w)}; s = CH[w]; s.show(True); [setattr(o, "hide_render", w == "A") for o in MICS]
clip, t0, kw = {"up": ("c51", 1., {}), "down": ("c61", 2., {})}.get(v, ("c01", 2., dict(level=0)) if w == "A" else ("c01", 2., dict(mic="L")))
if w == "B": s.coat("who", 0., 0., 0., P(clip, t0, (0, 0), 0., **kw))
s.pose(0., 0., **P(clip, t0, (0, 0), 0., **kw)); 
if v in ("sf", "sl", "sb", "sr"):                              # 設定画と同じ立ち姿
    PB = s.arm.pose.bones
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    def rot(n, ax, deg): L = PB[n].bone.matrix_local.to_3x3(); PB[n].rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg), 3, Vector(ax)) @ L).to_quaternion() @ PB[n].rotation_quaternion
    for S, k in (("L", 1), ("R", -1)): [rot(f"{n}.{S}", ax, g * k) for n, ax, g in (("shoulder", (0, 1, 0), 3), ("upper_arm", (0, 1, 0), 72), ("forearm", (0, 0, 1), -8), ("thigh", (0, 1, 0), -6), ("foot", (0, 0, 1), 20), ("foot", (0, 1, 0), 6))]; yaw = lambda q: (lambda d: math.degrees(math.atan2(d.y, d.x * k)))(PB[f"{q}1.{S}"].bone.tail_local - PB[f"{q}1.{S}"].bone.head_local); mid = sum(yaw(q) for q in rig.NF[:4]) / 4; [rot(f"{q}1.{S}", (0, 0, 1), (mid - yaw(q)) * .75 * k) for q in rig.NF[:4]]; [rot(f"{q}{i}.{S}", (0, 1, 0), g * k) for q in rig.NF[:4] for i, g in ((1, 12), (2, 18), (3, 10))]
    s.arm.rotation_euler = (0, 0, 0); bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
c = sc.cycles if setattr(sc.render, "engine", "CYCLES") is None else 0; c.device = "CPU"; c.samples = SP; c.adaptive_threshold = .02; c.use_denoising = True; c.transparent_max_bounces = 64; sc.cycles_curves.shape = "RIBBONS"; sc.view_settings.view_transform = "Standard"
wd = bpy.data.worlds.new("w"); sc.world = wd; wd.use_nodes = True; bg = wd.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.60, .66, .70, 1); bg.inputs[1].default_value = .22
fl = bpy.data.meshes.new("fl"); fl.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)]); fl.materials.append(head_bl.plain("fl", (.42, .46, .49), .8, 0.)); sc.collection.objects.link(bpy.data.objects.new("fl", fl))
near = v in ("neck", "up", "down", "side", "foot", "footb", "chest", "waist", "weave"); az = dict(chest=20, waist=20, weave=20, sf=0, sl=90, sb=180, sr=-90, foot=40, footb=150, f=0, l=90, b=180, r=-90, q=38, qb=142, neck=25, up=25, down=25, side=90)[v]; nk = s.at("neck", .5); hp = s.at("hips"); at = Vector((nk[0], nk[1], nk[2] + .03)) if near else Vector((hp[0], hp[1], .93)); hh = .46 if near else 2.05
if v[:4] == "foot": f_ = s.at("foot.L", .5); at = Vector((f_[0], f_[1], .17)); hh = .5      # 左足に寄る
if v in ("chest", "waist"): f_ = s.at("chest" if v == "chest" else "hips", .5); at = Vector((f_[0] + .08, f_[1], f_[2])); hh = .26      # 布目を見る寄り
if v == "weave": f_ = s.at("chest", .5); at = Vector((f_[0] + .10, f_[1], f_[2] - .02)); hh = .07
a = math.radians(az); d = Vector((math.sin(a), -math.cos(a), .03)).normalized(); R_ = Vector((math.cos(a), math.sin(a), 0)); D_ = 5.
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.location = at + d * D_; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); cam.data.sensor_fit = "VERTICAL"; cam.data.angle = 2 * math.atan(hh / 2 / D_)
for e, sz, q in ((150, .9, (-1.9, 1.9, 1.7)), (22, 2., (2., 2., .3)), (55, 1., (1.4, -2., 1.6))): L = bpy.data.lights.new("k", "AREA"); L.energy = e; L.size = sz; o = bpy.data.objects.new("k", L); sc.collection.objects.link(o); o.location = at + R_ * q[0] + d * q[1] + UP * q[2]; o.rotation_euler = (o.location - at).to_track_quat("Z", "Y").to_euler()
sc.render.resolution_x, sc.render.resolution_y = (RW, RW) if near else (RW * 3 // 5, RW); sc["px_k"] = hh / D_ / RW; sc.render.filepath = str(out / f"{PART}.png"); bpy.ops.render.render(write_still=True); print("描いた", PART, flush=True)
