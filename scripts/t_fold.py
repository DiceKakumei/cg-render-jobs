"""折り目の画像が材質まで届いているかの診断。part=A。上着とズボンを、立ち姿の正面・背中、しゃがみの正面から描き、左から
 (a)高さh (b)基本の折り目 (c)keep (d)強さ (e)画像の上の位置 (f)折り目だけの白い粘土 を並べる → out/A_fold_*.png。数値は log の @ の行。
 a・b は -2～+6mm を黒～白、c・d は 0～1 を黒～白、e は赤=横 緑=縦。args: jacket / pants (省略=両方)"""
import bpy, math, sys, pathlib, tempfile, importlib
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import body, rig, sew
sew.SNAP = True; ar = sys.argv[sys.argv.index("--") + 1:]; who, only = ar[0], ar[1:]; assert who == "A", "part は A だけ"
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; K = importlib.import_module("cloth_a"); m = getattr(K, "base", body.build)(); arm = rig.armature(m, who); obs = K.build(arm, m); arm.hide_render = True; PB = arm.pose.bones; S = arm.scale[0]
pathlib.Path("out").mkdir(exist_ok=True); tmp = pathlib.Path(tempfile.mkdtemp())


def sides(n, ax, deg, mirror=True):
    for s, k in (("L", 1), ("R", -1)): pb = PB[f"{n}.{s}"]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(deg * (k if mirror else 1)), 3, Vector(ax)) @ L).to_quaternion()
def p_ref(): sides("shoulder", (0, 1, 0), 3); sides("upper_arm", (0, 1, 0), 72); sides("forearm", (0, 0, 1), -8)
def p_squat(): sides("thigh", (1, 0, 0), -95, False); sides("shin", (1, 0, 0), 120, False); sides("upper_arm", (0, 0, 1), -75); sides("forearm", (0, 0, 1), -60)
def pose(f):
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    f(); bpy.context.view_layer.update()


sc.render.engine = "CYCLES"; sc.cycles.use_denoising = False; sc.render.film_transparent = True; sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_mode = "RGBA"; sc.render.image_settings.color_depth = "32"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = .25
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sun.data.energy = 3.; sun.data.angle = .05; cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); [sc.collection.objects.link(o) for o in (sun, cam)]; sc.camera = cam; cam.data.type = "ORTHO"; cam.data.sensor_fit = "VERTICAL"; cam.data.clip_start = .05


def picture(ob, d, samples, px=620):
    """物の大きさに合わせて1枚描く → [縦, 横, 4](行0が下、数値はそのまま)"""
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); P = np.zeros(len(q.vertices) * 3, "f4"); q.vertices.foreach_get("co", P); e.to_mesh_clear(); P = P.reshape(-1, 3) @ np.array(ob.matrix_world.to_3x3()).T + np.array(ob.matrix_world.translation); a, b = P.min(0), P.max(0); at = Vector((a + b) / 2); d = Vector(d).normalized()
    cam.data.ortho_scale = max(b[2] - a[2], b[0] - a[0]) * 1.06; cam.location = at + d * 4; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); side = Vector((0, 0, 1)).cross(d); sun.rotation_euler = (d * .55 - side * .8 + Vector((0, 0, .6))).to_track_quat("Z", "Y").to_euler()   # 斜めの光で凹凸を見る
    sc["px_k"] = cam.data.ortho_scale / px / 4; sc.cycles.samples = samples; sc.render.resolution_x = sc.render.resolution_y = px; p = str(tmp / "r.exr"); sc.render.filepath = p; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(p); im.colorspace_settings.name = "Non-Color"; A = np.array(im.pixels[:], "f4").reshape(px, px, 4); bpy.data.images.remove(im); return A


def read(ob, nm, w_, f): a = ob.data.attributes[nm]; X = np.zeros(len(a.data) * w_, "f4"); a.data.foreach_get(f, X); return X.reshape(-1, w_)
fmt = lambda X: f"{np.round(X.min(0), 3).tolist()} ～ {np.round(X.max(0), 3).tolist()}"


def check(name):
    main = next(o for o in obs if o.name == "A_" + name); mt = next(s.material for s in main.material_slots if s.material and any(n.label == "fold_h" for n in s.material.node_tree.nodes)); nt = mt.node_tree; N, L = nt.nodes, nt.links; by = lambda t: next(n for n in N if n.label == t); mine = [o for o in obs if mt in [s.material for s in o.material_slots]]
    uvn = next(n for n in N if n.type == "UVMAP" and n.uv_map.startswith("fold")); wa = next(n for n in N if n.type == "ATTRIBUTE" and n.attribute_name == "foldw"); im = next(n.image for n in N if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("A_fold")); bump = next(l.to_node for l in L if l.from_node == by("fold_h") and l.to_node.type == "BUMP"); nx = [l.to_node for l in L if l.from_node == bump]
    print("@材質", mt.name, "使う数", mt.users, "UVの名前", uvn.uv_map, "画像", tuple(im.size), "色空間", im.colorspace_settings.name, "半精度", im.use_half_precision, "| 折り目のBump 強さ", bump.inputs["Strength"].default_value, "距離", bump.inputs["Distance"].default_value, "幅", bump.inputs["Filter Width"].default_value, "次の節", [(n.type, next(l.to_socket.name for l in L if l.from_node == bump and l.to_node == n)) for n in nx])
    for o in mine:                                               # 材質が読む名前が、物の側に正しい種類であるか
        a = {x.name: (x.data_type, x.domain) for x in o.data.attributes if x.name.startswith("fold")}
        if "foldw" not in a: continue                            # 折り目を付けない部品(えり・腰の帯など)
        ok = a.get(uvn.uv_map) == ("FLOAT2", "CORNER") and a["foldw"][0] == "FLOAT_COLOR" and "foldk" in a; print("@属性", o.name, "OK" if ok else "★名前か種類が違う", a if not ok or o == main else "")
        if ok and o == main: print("@範囲", "UV", fmt(read(o, uvn.uv_map, 2, "vector")), "foldw", fmt(read(o, "foldw", 4, "color")), "foldk", fmt(read(o, "foldk", 3, "vector")))
    hh, ww = im.size[1], im.size[0]; X = np.array(im.pixels[:], "f4").reshape(hh, ww, 4); F = importlib.import_module("cloth"); uv = read(main, uvn.uv_map, 2, "vector") if uvn.uv_map in main.data.uv_layers else np.zeros((1, 2)); vi = np.zeros(len(main.data.loops), "i4"); main.data.loops.foreach_get("vertex_index", vi)
    want = (X[np.clip((uv[:, 1] * hh).astype(int), 0, hh - 1), np.clip((uv[:, 0] * ww).astype(int), 0, ww - 1), 0] * F.FALL - F.FLO) * (read(main, "foldw", 4, "color")[vi, 3] if len(uv) == len(vi) else 1); print("@計算した高さmm(立ち姿)", round(want.min() * 1000, 2), "～", round(want.max() * 1000, 2), "ばらつき", round(want.std() * 1000, 3))
    out = next(n for n in N if n.type == "OUTPUT_MATERIAL" and n.is_active_output); keep0 = out.inputs["Surface"].links[0].from_socket; em = N.new("ShaderNodeEmission"); clay = N.new("ShaderNodeBsdfDiffuse"); clay.inputs["Color"].default_value = (.8, .8, .8, 1); L.new(bump.outputs[0], clay.inputs["Normal"])
    src = dict(h=by("fold_h").outputs[0], base=by("fold_base").outputs[0], keep=by("fold_keep").outputs[0], alpha=wa.outputs["Alpha"], uv=uvn.outputs[0]); rows = []
    for o in obs: o.hide_render = o not in mine
    for pn, f, d in (("立ち・正面", p_ref, (0, -1, 0)), ("立ち・背中", p_ref, (0, 1, 0)), ("しゃがみ・正面", p_squat, (-.45, -1, .12))):
        pose(f); dg = bpy.context.evaluated_depsgraph_get(); en = mt.evaluated_get(dg).node_tree; dr = {c.data_path: (c.driver.is_valid) for c in (nt.animation_data.drivers if nt.animation_data else [])}
        print("@信号", pn, {n.label: round(en.nodes[n.name].outputs[0].default_value, 2) for n in N if n.type == "VALUE" and n.label}, "ドライバー", len(dr), "無効", sum(not v for v in dr.values()), "| 形のほう", {k.name: round(k.value, 2) for k in main.evaluated_get(dg).data.shape_keys.key_blocks[1:]}); row = []
        for k, s in src.items():
            L.new(s, em.inputs["Color"]); L.new(em.outputs[0], out.inputs["Surface"]); A = picture(main, d, 4); q = A[..., 3] > .999; v = A[q][:, 0 if k != "uv" else slice(0, 2)]; z = 1000 if k in ("h", "base") else 1; print("@描いた値", pn, k, "mm" if z > 1 else "", "最小", np.round(v.min(0) * z, 3), "最大", np.round(v.max(0) * z, 3), "ばらつき", np.round(v.std(0) * z, 3))
            if k == "h" and v.std() < .2 * want.std(): print("★折り目が材質に届いていない", name, pn)
            row.append(np.where(q[..., None], np.clip((A[..., :3] + .002) / .008 if z > 1 else A[..., :3], 0, 1), .25))
        L.new(clay.outputs[0], out.inputs["Surface"]); A = picture(main, d, 48); row.append(np.clip(A[..., :3], 0, 1) ** (1 / 2.2) + .1 * (1 - A[..., 3:])); rows.append(np.concatenate(row, 1))
    L.new(keep0, out.inputs["Surface"]); Z = np.concatenate(rows[::-1], 0); o = bpy.data.images.new("sheet", Z.shape[1], Z.shape[0]); o.pixels.foreach_set(np.dstack([Z, np.ones(Z.shape[:2])]).astype("f4").ravel()); o.filepath_raw = str(pathlib.Path("out").resolve() / f"A_fold_{name}.png"); o.file_format = "PNG"; o.save()


for n in ("jacket", "pants"):
    if not only or n in only: check(n)
