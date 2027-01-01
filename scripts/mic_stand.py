"""Bのマイクスタンド。単位m、正面=-Y。原点=片手で握る位置。高さは build(全高m) か、実行時の引数で変える(既定1.40)。実行: run.yml script=mic_stand args=1.40 → mic_stand.blend と確認画像。
部品(別オブジェクト、原点=支点): mic_base / mic_tube_lo / mic_collar / mic_tube_hi / mic_clamp / mic_lever / mic_joint / mic_head / mic_lamp。
印(空): MIC=片手で握る位置(手の骨に付ける) / MIC_floor=床に付く点 / MIC_hands=両手で柄を包む所(両手の中心) / MIC_top=頭のてっぺん。床からの高さは MIC の属性 grip_z・hands_z・top_z・total。灯の明るさは 材質 ab_mic_lamp の ノード glow(0=消灯)。"""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mdl_lib as ml

TILT = math.radians(13)
Z = {}
TAU = math.tau
OUT = "out"


def mats():
    M = {}
    for k, col, ro, me, bump in (("steel", (.56, .56, .57), .13, 1., .008), ("satin", (.50, .50, .51), .27, 1., .015), ("knurl", (.34, .34, .35), .36, 1., .1),
                                 ("black", (.012, .012, .013), .42, 0., .1), ("mesh", (.008, .008, .009), .55, .3, .5), ("rubber", (.014, .014, .014), .8, 0., .3)):
        m, b = ml.principled("ab_mic_" + k, col, ro, me); ml.add_noise(m, b, "Roughness", 45, ro * .75, ro * 1.35); M[k] = m
        ml.add_bump(m, b, 900 if k != "mesh" else 1500, bump)
    m, b = ml.principled("ab_mic_lamp", (.30, .004, .006), .08, 0., coat=1.); b.inputs["Emission Color"].default_value = (1, .018, .012, 1)
    v = m.node_tree.nodes.new("ShaderNodeValue"); v.name = v.label = "glow"; v.outputs[0].default_value = 1.6; m.node_tree.links.new(v.outputs[0], b.inputs["Emission Strength"]); M["lamp"] = m
    return M


def fillet(P, r, n=5):
    """(半径,高さ)の折れ線の角を r で丸める。r は点ごとの列でもよい"""
    R = [r] * len(P) if not hasattr(r, "__len__") else r; out = [P[0]]
    for a, p, b, q in zip(P, P[1:], P[2:], R[1:]):
        a, p, b = Vector(a), Vector(p), Vector(b); u, v = (a - p), (b - p); k = min(q, u.length * .48, v.length * .48); A, B = p + u.normalized() * k, p + v.normalized() * k
        out += [tuple((1 - t) ** 2 * A + 2 * t * (1 - t) * p + t * t * B) for t in np.linspace(0, 1, n)]
    return out + [P[-1]]


def solid(name, bm, ms, angle=32):
    o = ml.obj_from_bm(name, bm, ms, 0); o.data.set_sharp_from_angle(angle=math.radians(angle)); return o


def lathe(name, P, mat, segs=64, caps=True):
    """下の点から上の点へ。両端は平らに塞ぐ"""
    bm = bmesh.new(); R = ml.lathe(bm, P, segs)
    if caps: bm.faces.new(R[0][::-1]); bm.faces.new(R[-1])
    return solid(name, bm, [mat])


def tube(name, r, z0, z1, mat, e=.0012): return lathe(name, fillet([(r * .7, z0), (r, z0), (r, z1), (r * .7, z1)], e), mat, 48)


def sq(t, a, b, n=3.1):
    """角の丸い四角の断面"""
    c, s = math.cos(t), math.sin(t); k = (abs(c) ** n + abs(s) ** n) ** (-1 / n); return a * k * c, b * k * s


def rblock(name, c, d, e, mat):
    """角を丸めた箱"""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation(c) @ Matrix.Diagonal((*d, 1))); bmesh.ops.bevel(bm, geom=bm.edges[:], offset=e, segments=4, affect="EDGES", profile=.5); return solid(name, bm, [mat])


def join(name, P):
    """部品を1つに。材質は名前でまとめる"""
    ms = []; bm = bmesh.new()
    for o in P:
        me = o.data.copy(); me.transform(o.matrix_world); ix = []
        for m in o.data.materials:
            if m not in ms: ms.append(m)
            ix.append(ms.index(m))
        n = len(bm.faces); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        for f in bm.faces[n:]: f.material_index = ix[f.material_index]
        bpy.data.meshes.remove(me); bpy.data.objects.remove(o)
    return solid(name, bm, ms, 36)


def head(M):
    """角丸の胴(横の溝7段×4面、四隅に背骨)。原点=首の回転軸"""
    N, W, D, z0 = 96, .0365, .0335, .031; rows = 7; s0, s1 = .030, .083                                 # 溝の範囲(胴の底から)
    lv = [(.0275 * (1 - math.cos(v)), math.sin(v) ** .7, None) for v in [.18 + (math.pi / 2 - .18) * i / 14 for i in range(15)]]; p = (s1 - s0) / rows
    for i in range(rows): lv += [(s0 + p * i, 1., i), (s0 + p * i + p * .56, 1., None)]
    lv += [(s1 + .024 * math.sin(v), math.cos(v) ** .6, None) for v in [1.53 * (i + 1) / 16 for i in range(16)]]
    bm = bmesh.new(); R = []
    for z, k, _ in lv:
        sh = 1. + .035 * math.sin(math.pi * min(1, max(0, (z - .01) / .09)))                           # 胴のふくらみ
        R.append([bm.verts.new((*[c * k * sh for c in sq(j / N * TAU + TAU / N / 2, W, D)], z0 + z)) for j in range(N)])
    for A, B in zip(R, R[1:]):
        for j in range(N): bm.faces.new((A[j], A[(j + 1) % N], B[(j + 1) % N], B[j]))
    bm.faces.new(R[0][::-1]); bm.faces.new(R[-1]); bm.faces.ensure_lookup_table(); groups = []
    for i, (_, _, row) in enumerate(lv[:-1]):
        if row is not None: groups += [[bm.faces[i * N + (q * N // 4 + d) % N] for d in range(-9, 9)] for q in range(4)]     # 面の中央から左右。四隅は残す
    for g in groups:
        bmesh.ops.inset_region(bm, faces=g, thickness=.00045, depth=-.00035, use_even_offset=True); bmesh.ops.inset_region(bm, faces=g, thickness=.0002, depth=-.0042, use_even_offset=True)
        for f in g: f.material_index = 1
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=3e-5)
    return join("mic_head", [solid("body", bm, [M["satin"], M["mesh"]], 40), lathe("neck", fillet([(.006, .010), (.0165, .010), (.0135, .020), (.0190, .0335), (.010, .0338)], [0, .003, .006, .002, 0]), M["satin"], 48),
                             rblock("tongue", (0, 0, .004), (.0095, .020, .030), .0032, M["satin"])])


def clamp(M):
    """挟み金具: 角丸の断面を重ねた胴+二股の耳"""
    bm = bmesh.new(); N = 48; z = Z["hi"] - .012
    L = [(0, .0150, .0140, 0), (.0012, .0166, .0155, 0), (.004, .0172, .0160, 0), (.020, .0176, .0170, 0), (.038, .0168, .0172, .0005), (.052, .0150, .0165, .001), (.060, .0140, .0158, .001), (.0625, .0130, .0148, .001), (.0635, .0112, .0130, .001)]
    R = [[bm.verts.new((sq(j / N * TAU, a, b, 3.4)[0], sq(j / N * TAU, a, b, 3.4)[1] + y, z + h)) for j in range(N)] for h, a, b, y in L]
    for A, B in zip(R, R[1:]):
        for j in range(N): bm.faces.new((A[j], A[(j + 1) % N], B[(j + 1) % N], B[j]))
    bm.faces.new(R[0][::-1]); bm.faces.new(R[-1]); P = [solid("body", bm, [M["satin"]])]
    for s in (-1, 1):                                                                                    # 耳
        bm = bmesh.new(); top = Z["joint"]; prof = [(-.0115, z + .052), (.0115, z + .052)] + [(.0115 * math.cos(a), top + .0115 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]; n = len(prof)
        V = [[bm.verts.new((s * x, y, h)) for y, h in prof] for x in (.0057, .0108)]
        for j in range(n): bm.faces.new((V[0][j], V[0][(j + 1) % n], V[1][(j + 1) % n], V[1][j]))
        bm.faces.new(V[0]); bm.faces.new(V[1]); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bmesh.ops.bevel(bm, geom=[e for e in bm.edges if e.calc_face_angle(0) > .9], offset=.0011, segments=3, affect="EDGES", profile=.5); P.append(solid("ear", bm, [M["satin"]]))
    return join("mic_clamp", P + [rblock("pad", (-.0172, 0, z + .031), (.0065, .0215, .050), .0022, M["black"]), tube("nut", .0128, z - .008, z + .004, M["steel"])])


def turn_x(o, h):
    """軸を X に倒して高さ h へ"""
    o.data.transform(Matrix.Translation((0, 0, h)) @ Matrix.Rotation(math.pi / 2, 4, "Y")); return o


def build(total=1.40):
    """total=床から頭のてっぺんまで(m)。1.1〜1.8"""
    assert 1.1 <= total <= 1.8, total; hi = total - .2173; Z.update(hi=hi, joint=hi + .075, collar=hi * .622, grip=hi - .167); GRIP = Z["grip"]; M = mats(); z, q = Z["collar"], Z["joint"]
    prof = [(.05, .0035), (.1235, .0035), (.1300, .010), (.1300, .0170), (.1190, .0300), (.0860, .0385), (.0660, .0410), (.0650, .0480), (.0600, .0500), (.0440, .0520), (.0425, .0590), (.0390, .0610), (.0200, .0630), (.0188, .0760), (.0150, .0765)]
    base = join("mic_base", [lathe("b", fillet(prof, [0, .002, .006, .010, .016, .020, .0015, .002, .004, .0015, .002, .003, .002, .0012, 0], 6), M["satin"], 128), lathe("foot", fillet([(.05, 0), (.1215, 0), (.1215, .0045), (.05, .0045)], .001), M["rubber"], 96)])
    lo, hi = tube("mic_tube_lo", .0108, .070, z + .006, M["steel"]), tube("mic_tube_hi", .0079, z - .02, Z["hi"], M["steel"])
    bm = bmesh.new(); n, rows, r = 72, 22, .0158; R = ml.lathe(bm, [(r, z - .002 + .0345 * i / rows) for i in range(rows + 1)], n)      # 締め輪の綾目: 点を互い違いに出し入れ
    for i in range(1, rows):
        for j in range(n): v = R[i][j]; v.co += Vector((v.co.x, v.co.y, 0)).normalized() * .00032 * (1 if (i + j) % 2 else -1)
    bm.faces.new(R[0][::-1]); bm.faces.new(R[-1])
    col = join("mic_collar", [solid("knurl", bm, [M["knurl"]], 80)] + [lathe("ring", fillet([(.010, a), (.0150, a), (.0168, a + .002), (.0168, b - .002), (.0150, b), (.010, b)], .0009), M["steel"]) for a, b in ((z - .009, z - .0015), (z + .032, z + .0395))])
    cl, hd = clamp(M), head(M)
    bolt = join("mic_joint", [turn_x(lathe("h1", fillet([(.003, .0100), (.0066, .0100), (.0066, .0140), (.0045, .0150), (.002, .0150)], .0009), M["steel"], 32), q), turn_x(lathe("h2", fillet([(.003, -.0160), (.0066, -.0160), (.0066, -.0100), (.003, -.0100)], .0009), M["steel"], 6), q), turn_x(tube("rod", .0035, -.0110, .0110, M["steel"]), q)])
    lev = join("mic_lever", [turn_x(lathe("k", fillet([(.002, -.0275), (.0042, -.0275), (.0048, -.0235), (.0034, -.0205), (.0034, -.0190), (.002, -.0190)], .0008), M["black"], 24), Z["hi"] + .024)])
    hd.matrix_world = Matrix.Translation((0, 0, q)) @ Matrix.Rotation(-TILT, 4, "X")
    lamp = join("mic_lamp", [lathe("bz", fillet([(.0035, -.002), (.0054, -.002), (.0054, .0016), (.0040, .0022), (.0036, .0010)], .0005), M["steel"], 32, False), lathe("j", [(.0039, -.0005), (.0039, .0010), (.0036, .0022), (.0028, .0032), (.0016, .0038), (.0005, .0040)], M["lamp"], 32)])
    piv = {base: 0, lo: .07, hi: z, col: z, cl: Z["hi"], lev: Z["hi"] + .024, bolt: q}; link = bpy.context.scene.collection.objects.link
    for o, h in piv.items(): o.data.transform(Matrix.Translation((0, 0, -h))); o.location.z = h
    lamp.matrix_world = hd.matrix_world @ Matrix.Translation((0, -.0332, .031 + .0205)) @ Matrix.Rotation(math.pi / 2 + .12, 4, "X")
    root = bpy.data.objects.new("MIC", None); root.empty_display_size = .05; root.location.z = GRIP; link(root)
    for n_, h in (("MIC_floor", 0), ("MIC_hands", total - .35), ("MIC_top", 0)): e = bpy.data.objects.new(n_, None); e.empty_display_size = .04; e.location.z = h; link(e); piv[e] = h
    v = max((hd.matrix_world @ v.co for v in hd.data.vertices), key=lambda q: q.z); e.location = v; piv.pop(e); piv[e] = v.z; root["grip_z"], root["hands_z"], root["top_z"], root["total"] = GRIP, total - .35, v.z, total; assert Z["collar"] + .06 < total - .35 < Z["hi"] - .05; print("MIC 位置(床から)", "片手", round(GRIP, 4), "両手", round(total - .35, 4), "頭", [round(c, 4) for c in v], "締め輪", round(Z["collar"], 4), "柄の上端", round(Z["hi"], 4))
    bpy.context.view_layer.update()
    for o, p in [(o, root) for o in [*piv, hd]] + [(lamp, hd)]: w = o.matrix_world.copy(); o.parent = p; o.matrix_parent_inverse = p.matrix_world.inverted(); o.matrix_world = w; bpy.context.view_layer.update()
    for o in [*piv, hd, lamp]:                                                                           # 検査
        if o.type == "MESH": r = ml.topo_report(o, allow_boundary=o is lamp, hard=True); r["FAIL"] = [f for f in r["FAIL"] if "多角形" not in f]; print("TOPO", o.name, r["faces"], r["FAIL"]); assert not r["FAIL"], r
    root.location.z = 0; return root


def main():
    os.makedirs(OUT, exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True); A = sys.argv[sys.argv.index("--") + 2:] if "--" in sys.argv else []; H = float(A[0]) if A else 1.40; build(H); bpy.context.scene["credit"] = "自作(Blender Python)。外部素材なし"; f = os.path.abspath(f"{OUT}/mic_stand.blend")
    bpy.ops.wm.save_as_mainfile(filepath=f, compress=True); bpy.ops.wm.open_mainfile(filepath=f); s = bpy.context.scene                                             # 書いた物を読み直して描く
    O = [o for o in s.objects if o.type == "MESH"]; s.objects["MIC"].location.z = Z["grip"]; bpy.context.view_layer.update()
    lo, hi = ml.bounds(O); print("MIC 寸法", [round(x, 4) for x in lo], [round(x, 4) for x in hi]); assert abs(lo.z) < 1e-3 and abs(hi.z - H) < .006
    ml.studio(O, face=(-.4, -1, .2)); s.render.engine = "CYCLES"; s.cycles.samples = 64; s.cycles.use_denoising = True; s.view_settings.view_transform = "AgX"
    c = (lo + hi) / 2; h = Vector((0, 0, H - .09)); k = s.objects["key"].data.energy; tall, wide = (420, 1080), (600, 540)
    for n, d, t, dist, lens, res in (("v_front", (0, -1, .03), c, 7, 120, tall), ("v_right", (-1, 0, .03), c, 7, 120, tall), ("v_back", (0, 1, .03), c, 7, 120, tall), ("v_left", (1, 0, .03), c, 7, 120, tall),
                                  ("v_top", (0, -.02, 1), c, 7, 500, wide), ("v_bottom", (0, -.02, -1), c, 7, 500, wide), ("z_head", (-.55, -1, .15), h, 1.2, 150, (900, 1080)), ("z_headb", (.8, .8, .2), h, 1.2, 150, (900, 1080)),
                                  ("z_collar", (-.4, -1, .1), Vector((0, 0, Z["collar"] + .015)), 1.2, 260, (900, 540)), ("z_base", (-.4, -1, .45), Vector((0, 0, .03)), 1.6, 130, (900, 540))):
        s.objects["backdrop"].hide_render = d[2] < -.5; ml.aim_lights(c, Vector(d))
        if n[0] == "z":                                                                                  # 寄りは灯りも近づける
            for q in ("key", "fill", "rim"): L = s.objects[q]; L.location = t + (L.location - c) * .42; L.rotation_euler = (t - L.location).to_track_quat("-Z", "Y").to_euler()
        for q, e in (("key", 1.), ("fill", 22 / 85), ("rim", 60 / 85)): s.objects[q].data.energy = k * e * (.18 if n[0] == "z" else 1)
        ml.shoot(ml.camera(n, t + Vector(d).normalized() * dist, t, lens=lens), f"{OUT}/{n}.png", res)


if __name__ == "__main__": main()
