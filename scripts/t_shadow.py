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
shot("1_kihon")
F.HORN.light_linking.blocker_collection = None; shot("2_horn_blocker_nashi")
bpy.data.objects.remove(F.HORN); shot("3_horn_nashi")
sc.cycles.use_light_tree = False; shot("4_light_tree_nashi"); sc.cycles.use_light_tree = True
sc.render.use_persistent_data = False; shot("5_persistent_nashi")
for o in list(bpy.data.objects):
    if o.type == "LIGHT" and o not in F.fx.L: o.hide_render = True
shot("6_kouka_no_akari_dake")
