"""人物の影が地面に落ちない原因を探す。c01 を、設定を1つずつ変えて描く。引数: <分割名(使わない)>"""
import bpy, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.argv[sys.argv.index("--") + 1:] = ["all99of1", "640", "16"]; import film as F
from mathutils import Vector
sc = bpy.context.scene; F.frame("c01", 2.); dg = bpy.context.evaluated_depsgraph_get()
for o in F.CH["B"].all + F.MICS: print("&", o.name, "影", o.visible_shadow, "描く", not o.hide_render, "影の組", o.light_linking.blocker_collection, "材質", [m and m.name for m in o.data.materials][:3], flush=True)
for l in F.fx.L:      # 灯り→胸を通って地面までの線で、最初に当たる物と地面に当たる所
    if l.hide_render: continue
    a = l.location; b = Vector((0, 0, 1.2)); d = (b - a).normalized(); print("&", l.name, tuple(round(v, 1) for v in a), l.data.energy, end=" ")
    p = a
    for _ in range(4):
        h, q, _n, _f, o, _m = sc.ray_cast(dg, p, d)
        if not h: break
        print("→", o.name, tuple(round(v, 2) for v in q), end=" "); p = q + d * .02
    print(flush=True)
bpy.ops.mesh.primitive_cube_add(size=1, location=(3, 2, .5)); cube = bpy.context.object
def shot(n): F.render(F.out / f"{n}.png"); print("& 描いた", n, flush=True)
c = sc.cycles; L = [l for l in F.fx.L if not l.hide_render]
c.use_denoising = False; shot("1_16kai_noise_nokosu"); c.use_denoising = True
c.samples = 128; c.adaptive_threshold = .01; shot("2_128kai")
c.samples = 16; c.adaptive_threshold = .03
for l in L: l.data.energy *= 6
sc.view_settings.exposure -= 2.2; shot("3_akari_6bai_16kai"); sc.view_settings.exposure += 2.2
for l in L: l.data.energy /= 6
for o in bpy.data.objects:      # 灯り1つだけ、ほかの発光する面も全部消す
    if o.type == "LIGHT" and o is not L[0]: o.hide_render = True
for m in bpy.data.materials:
    for n in (m.node_tree.nodes if m.node_tree else ()):
        if n.type == "EMISSION": n.inputs["Strength"].default_value = 0.
m = [o for o in bpy.data.objects if o.name.startswith("ROAD") and o.type == "MESH"]; print("& 道", [(o.name, [x and x.name for x in o.data.materials]) for o in m[:3]], flush=True)
L[0].data.energy *= 6; shot("4_hitotsu_dake")
for o in m: o.data.materials.clear(); o.data.materials.append(None)
shot("5_michi_no_zaishitsu_nashi")
