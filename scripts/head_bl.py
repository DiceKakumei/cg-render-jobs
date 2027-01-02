"""頭のnumpyの形を、Blenderの物体(皮膚・目・歯・舌・眉・まつ毛・髪)と材質にする。 build(P, look) -> {名前: 物体}、attach()で骨と体につなぐ"""
import bpy, math
import numpy as np
import head as M, hair, rig


def mesh(name, V, F, mat, coll=None):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V).tolist(), [], F); me.polygons.foreach_set("use_smooth", [True] * len(F)); me.materials.append(mat); o = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(o); return o


def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); out = t.nodes.new("ShaderNodeOutputMaterial")
    def N(k, inp=None, **a):
        n = t.nodes.new("ShaderNode" + k)
        for q, v in a.items(): setattr(n, q, v)
        for q, v in (inp or {}).items():
            if isinstance(v, bpy.types.NodeSocket): t.links.new(v, n.inputs[q])
            else: n.inputs[q].default_value = v
        return n
    def mth(op, a, b=0., c=0., clamp=False): return N("Math", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]
    def mix(f, a, b, blend="MIX"): n = N("Mix", {0: f, 6: a, 7: b}, data_type="RGBA", blend_type=blend); return n.outputs[2]
    return m, t, out, N, mth, mix


def skin_mat(lk):
    m, t, out, N, mth, mix = nodes("skin"); co = N("TexCoord").outputs["Object"]; at = lambda n: N("Attribute", attribute_name=n)
    col = at("col").outputs["Color"]; sep = N("SeparateColor", {0: at("zone").outputs["Color"]}).outputs; lip, inner, beard = sep[0], sep[1], sep[2]
    n1 = N("TexNoise", {"Vector": co, "Scale": 55., "Detail": 5.}).outputs[0]; n2 = N("TexNoise", {"Vector": co, "Scale": 420., "Detail": 4.}).outputs[0]; por = N("TexVoronoi", {"Vector": co, "Scale": 1150., "Randomness": 1.}).outputs[0]; dots = N("TexVoronoi", {"Vector": co, "Scale": 1500.}).outputs[0]
    c = mix(mth("MULTIPLY", mth("SUBTRACT", n1, .5), 1.1, clamp=True), col, (*lk["blush"], 1)); c = mix(mth("MULTIPLY", mth("SUBTRACT", n2, .45), .9, clamp=True), c, mix(.35, c, (.10, .05, .035, 1)))
    st = mth("MULTIPLY", beard, mth("LESS_THAN", dots, .30)); c = mix(mth("MULTIPLY", st, .55), c, (.05, .045, .045, 1)); c = mix(mth("MULTIPLY", inner, 1., clamp=True), c, (.30, .05, .045, 1))
    hgt = mth("ADD", mth("MULTIPLY", mth("SMOOTH_MIN", por, .55, .2), mth("SUBTRACT", 1., mth("MULTIPLY", lip, .9))), mth("MULTIPLY", n2, .55)); wr = N("TexNoise", {"Vector": N("Mapping", {"Vector": co, "Scale": (1., .25, .12)}).outputs[0], "Scale": 900., "Detail": 3.}).outputs[0]; hgt = mth("ADD", hgt, mth("MULTIPLY", mth("MULTIPLY", wr, lip), 2.2))
    bm = lambda s: N("Bump", {"Height": hgt, "Strength": s, "Distance": .00016}).outputs[0]; ro = lambda k: mth("MULTIPLY", mth("SUBTRACT", mth("ADD", .47, mth("MULTIPLY", mth("SUBTRACT", n1, .5), .12)), mth("ADD", mth("MULTIPLY", lip, .12), mth("MULTIPLY", inner, .25))), k)
    b = N("BsdfPrincipled", {"Base Color": c, "Roughness": ro(1.35), "Normal": bm(.35), "Subsurface Weight": 1., "Subsurface Radius": (1., .56, .355), "Subsurface Scale": .0019, "IOR": 1.4, "Specular IOR Level": .32}, subsurface_method="RANDOM_WALK_SKIN")
    b.inputs["Coat Weight"].default_value = .28; b.inputs["Coat IOR"].default_value = 1.4; t.links.new(ro(.80), b.inputs["Coat Roughness"]); t.links.new(bm(1.), b.inputs["Coat Normal"]); t.links.new(b.outputs[0], out.inputs[0]); return m


def eye_mats(lk):
    m, t, out, N, mth, mix = nodes("eyeball"); co = N("TexCoord").outputs["Object"]; s = N("SeparateXYZ", {0: co}).outputs; r = mth("DIVIDE", mth("SQRT", mth("ADD", mth("MULTIPLY", s[0], s[0]), mth("MULTIPLY", s[2], s[2]))), M.IR); an = mth("ARCTAN2", s[0], s[2])
    fib = N("TexNoise", {"Vector": N("CombineXYZ", {0: mth("MULTIPLY", mth("COSINE", an), 9.), 1: mth("MULTIPLY", mth("SINE", an), 9.), 2: mth("MULTIPLY", r, 1.3)}).outputs[0], "Scale": 2.6, "Detail": 6.}).outputs[0]
    rp = N("ValToRGB", {0: r}); e = rp.color_ramp.elements; c1, c2 = lk["iris"]; e[0].position, e[0].color = .36, (.004, .004, .004, 1); e[1].position, e[1].color = .42, (*c2, 1)
    for p, c in ((.62, c1), (.88, tuple(v * .55 for v in c1)), (.97, tuple(v * .22 for v in c1)), (1.06, (.33, .27, .25)), (1.2, (.70, .66, .64))):
        if p <= 1: q = e.new(p); q.color = (*c, 1)
    ir = mix(mth("MULTIPLY", fib, .9), rp.outputs[0], mix(1., rp.outputs[0], (2.1, 2., 1.9, 1), "MULTIPLY")); ver = N("TexNoise", {"Vector": co, "Scale": 260., "Detail": 7., "Distortion": 1.5}).outputs[0]; far = mth("DIVIDE", mth("SUBTRACT", r, 1.), 1.1, clamp=True)
    wh = mix(mth("MULTIPLY", mth("SUBTRACT", ver, .56), mth("MULTIPLY", far, 5.), clamp=True), mix(far, (.47, .435, .42, 1), (.40, .29, .27, 1)), (.42, .10, .08, 1)); c = mix(mth("DIVIDE", mth("SUBTRACT", r, .95), .12, clamp=True), ir, wh)
    sm = mth("DIVIDE", mth("SUBTRACT", r, .95), .12, clamp=True)                # 白目だけ1。虹彩に光沢とにじみを入れると灰色にくもる
    b = N("BsdfPrincipled", {"Base Color": c, "Roughness": .28, "Specular IOR Level": mth("MULTIPLY", sm, .5), "Subsurface Weight": mth("MULTIPLY", sm, .25), "Subsurface Scale": .0012, "Subsurface Radius": (1., .5, .4)})
    dx, dz = mth("ADD", s[0], .0020), mth("SUBTRACT", s[2], .0024); dot = mth("LESS_THAN", mth("SQRT", mth("ADD", mth("MULTIPLY", dx, dx), mth("MULTIPLY", dz, dz))), .00085)   # 暗い場面でも瞳が穴に見えないよう、小さな光の点を置く
    b.inputs["Emission Color"].default_value = (1., .97, .92, 1); t.links.new(mth("MULTIPLY", dot, .7), b.inputs["Emission Strength"]); t.links.new(b.outputs[0], out.inputs[0])
    m2, t, out, N, mth, mix = nodes("cornea"); g = N("BsdfGlass", {"IOR": 1.376, "Roughness": 0.}); tr = N("BsdfTransparent"); lp = N("LightPath").outputs; f = mth("MAXIMUM", lp["Is Shadow Ray"], lp["Is Diffuse Ray"]); t.links.new(N("MixShader", {0: f, 1: g.outputs[0], 2: tr.outputs[0]}).outputs[0], out.inputs[0]); return m, m2


def plain(name, col, rough, sss=.5, bump=0.):
    m, t, out, N, mth, mix = nodes(name); b = N("BsdfPrincipled", {"Base Color": (*col, 1), "Roughness": rough, "Subsurface Weight": sss, "Subsurface Scale": .0015, "Subsurface Radius": (1., .5, .35)}); t.links.new(b.outputs[0], out.inputs[0])
    if bump: t.links.new(N("Bump", {"Height": N("TexNoise", {"Vector": N("TexCoord").outputs["Object"], "Scale": 700.}).outputs[0], "Strength": bump, "Distance": .0004}).outputs[0], b.inputs["Normal"])
    return m


def hair_mat(name, dark, light, rough=.28):
    m, t, out, N, mth, mix = nodes(name); g = N("Attribute", attribute_name="gold").outputs["Fac"]; i = N("HairInfo").outputs; c = mix(mth("MULTIPLY", g, mth("MULTIPLY", mth("SUBTRACT", i["Intercept"], .10), 4., clamp=True)), (*dark, 1), (*light, 1)); c = mix(mth("MULTIPLY", i["Random"], .5), c, mix(1., c, (.45, .45, .45, 1), "MULTIPLY"))
    h = N("BsdfHairPrincipled", model="HUANG", parametrization="COLOR")
    for k, v in (("Color", c), ("Roughness", rough), ("Random Roughness", .4), ("IOR", 1.55), ("Reflection", .38)):
        if k in h.inputs:
            if isinstance(v, bpy.types.NodeSocket): t.links.new(v, h.inputs[k])
            else: h.inputs[k].default_value = v
    df = N("BsdfDiffuse", {"Color": c})                                      # 金は、うしろの黒に透けて緑がかるので、毛そのものの色を足す
    t.links.new(N("MixShader", {0: mth("MULTIPLY", g, .72), 1: h.outputs[0], 2: df.outputs[0]}).outputs[0], out.inputs[0]); return m


def curves(name, S, gold, mat, rad=.00006):
    """毛(本, 段, 3)を Hair Curves に。根元と先は細く、短い毛ほど細い"""
    n, s = S.shape[:2]; c = bpy.data.hair_curves.new(name); c.add_curves([s] * n); c.attributes["position"].data.foreach_set("vector", S.astype(np.float32).ravel()) if "position" in c.attributes else c.points.foreach_set("position", S.astype(np.float32).ravel())
    r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT"); r.data.foreach_set("value", (rad * np.clip(np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1) / .065, .4, 1)[:, None] * (1 - .85 * np.linspace(0, 1, s) ** 3) * np.clip(.35 + 4 * np.linspace(0, 1, s), 0, 1)).ravel().astype(np.float32)); g = c.attributes.new("gold", "FLOAT", "CURVE"); g.data.foreach_set("value", np.asarray(gold, np.float32))
    c.materials.append(mat); o = bpy.data.objects.new(name, c); bpy.context.scene.collection.objects.link(o); return o


def fuzz(root, d, L, curl, w=.00008, seg=5):
    """まつ毛・眉(shape keyで動かすため細い三角柱)。root,d(向き),curl(曲げる向き)は(n,3)"""
    t = np.linspace(0, 1, seg)[None, :, None]; c = root[:, None] + (d[:, None] * t + curl[:, None] * t ** 2) * L[:, None, None]; T = hair.U(np.gradient(c, axis=1)); a = hair.U(np.cross(T, (.3, .2, .9))); b = np.cross(T, a); r = w * (1 - .85 * t)
    V = np.stack([c + r * (a * math.cos(k) + b * math.sin(k)) for k in (0, 2.094, 4.189)], 2); n = len(root); F = [(i * seg * 3 + j * 3 + k, i * seg * 3 + j * 3 + (k + 1) % 3, i * seg * 3 + j * 3 + 3 + (k + 1) % 3, i * seg * 3 + j * 3 + 3 + k) for i in range(n) for j in range(seg - 1) for k in range(3)]; return V.reshape(-1, 3), F


def lashes(h, lk, rng):
    """まつ毛の根元の点番号・向き・長さ(右半分=+X側)"""
    rm, re = h["grid"]; P = h["P"]; cs = np.arange(P["cin"] + 2, P["cout"]); o = []
    for row, n, L, up in ((re + 1, lk.get("lash", 110), lk.get("lash_len", .0060), 1), (re, 60, .0036, -1)):
        u = np.sort(rng.random(n)); i = (u * (len(cs) - 1)); k = cs[i.astype(int)]; f = i % 1; a, b = h["id"][row, k], h["id"][row, k + 1]; root = (a, b, f); fan = (u - .42) * 1.3 + rng.normal(0, .12, n)
        d = np.c_[fan, -np.ones(n), np.full(n, -.45 * up)]; cu = np.c_[fan * .2, np.full(n, .25), np.full(n, .80 * up)]; o.append((root, hair.U(d), L * (.55 + .45 * np.sin(np.pi * (u * .75 + .2))) * (.75 + .25 * rng.random(n)), cu))
    return o


def brows(h, lk, rng):
    """眉。中心線 lk['brow_line']=[(x,z,太さ)..](m)。根元は一番近い皮膚の点"""
    b = np.array(lk["brow_line"]); n = lk.get("brow_n", 420); u = rng.random(n) ** .9 * (len(b) - 1); k = np.arange(len(b)); x, z, w = (np.interp(u, k, b[:, j]) for j in range(3)); v = rng.uniform(-1, 1, n); z = z + v * w / 2
    V = h["V"]; fr = np.nonzero((V[:, 1] < -.06) & (V[:, 0] > 0) & (np.abs(V[:, 2] - 1.70) < .03) & (h["reg"]["inner"] == 0))[0]; i = fr[((V[fr][None, :, 0] - x[:, None]) ** 2 + (V[fr][None, :, 2] - z[:, None]) ** 2).argmin(1)]; t = u / (len(b) - 1)
    d = np.c_[.55 + .5 * t, -.25 - 0 * t, np.where(t < .2, .9, .45 - .75 * t) - v * .45]; return (i, i, np.zeros(n)), hair.U(d + rng.normal(0, .10, (n, 3))), lk.get("brow_len", .0085) * (.6 + .4 * rng.random(n)) * (1 - .35 * t), np.c_[.25 * t, np.full(n, .28), -.35 * t], np.c_[x, np.zeros(n), z]


def build(P, lk, seed=3, keys=None):
    keys = keys or M.KEYS
    rng = np.random.default_rng(seed); h = M.build(P); M.check(h); H = {k: M.build(P, e) for k, e in keys.items()}; g = h["reg"]; nv = len(h["V"]); O = {}
    # 皮膚+耳
    EV, EF = M.ears(h); V, F = M.join([(h["V"], h["F"]), (EV, EF)]); sk = O["head"] = mesh("head", V, F, skin_mat(lk)); me = sk.data; x, y, z = V.T; gz = lambda c, s: np.exp(-((z - c) / s) ** 2); pad = lambda a, v=0.: np.r_[a, np.full(len(EV), v)]
    fr = M.ss((-y - .05) / .03); wz = np.array(P["wz"]) if len(P["wz"]) else np.zeros((2, 2)); dz = lambda q: q + np.interp(q, *np.array(sorted(map(tuple, wz))).T) if len(P["wz"]) else q
    warm = np.clip(pad(g["red"], .25) * .8 + .55 * np.exp(-(x / .016) ** 2) * gz(dz(1.643), .009) * fr + .30 * np.exp(-((np.abs(x) - .038) / .016) ** 2) * gz(1.652, .016) * fr, 0, 1); dark = lk.get("under", .25) * np.exp(-((np.abs(x) - .029) / .012) ** 2) * gz(1.6715, .0050) * fr
    c = np.outer(np.ones(len(V)), lk["skin"]); mixc = lambda c, k, f: c + (np.array(k) - c) * np.clip(f, 0, 1)[:, None]; c = mixc(c, lk["blush"], warm * .7); c = mixc(c, lk["shade"], dark); c = mixc(c, lk["lip"], pad(g["lip"]) * .85)
    bd = lk.get("beard", 0.) * fr * np.clip(M.ss((dz(1.606) - z) / .006) + gz(dz(1.625), .006) * (np.abs(x) < .028), 0, 1) * (1 - pad(g["lip"])); c = mixc(c, lk["shade"], bd * .35)
    if lk.get("edge") is not None: c = mixc(c, lk["brow_col"], .8 * np.r_[M.ss((z - np.interp(y, *lk["edge"].T)) / .006)[:nv], np.zeros(len(EV))])   # 生え際の中は地肌を暗く
    for n, a in (("col", c), ("zone", np.c_[pad(g["lip"]), np.clip(pad(g["inner"]) + .95 * M.ss((pad(g["nos"]) - .55) / .3), 0, 1), bd])): at = me.attributes.new(n, "FLOAT_COLOR", "POINT"); at.data.foreach_set("color", np.c_[a, np.ones(len(V))].astype(np.float32).ravel())
    sk.shape_key_add(name="Basis")
    def key(o, name, co): k = o.shape_key_add(name=name, from_mix=False); k.value = 0.; k.data.foreach_set("co", np.asarray(co, np.float32).ravel())
    for k, q in H.items(): key(sk, k, np.concatenate([q["V"], EV]))
    sd = sk.modifiers.new("s", "SUBSURF"); sd.levels, sd.render_levels = 0, 1
    # 目(原点=眼球の中心。回すと視線)
    me1, me2 = eye_mats(lk); ball, cor = M.eye()
    for s, n in ((1, "L"), (-1, "R")):
        for (v, f), mt, k in ((ball, me1, "eye"), (cor, me2, "cornea")): o = O[f"{k}.{n}"] = mesh(f"{k}.{n}", v, f, mt); o.location = h["eye"] * (s, 1, 1)
    O["caruncle"] = mesh("caruncle", *M.caruncle(h), plain("caruncle", (.50, .17, .14), .25))
    # 口の中
    mt = {"teeth": plain("teeth", (.70, .64, .52), .22, .4), "gum": plain("gum", (.42, .09, .08), .25), "tongue": plain("tongue", (.45, .12, .11), .35, .5, .5)}; parts = []
    for up in (True, False): a, b = M.teeth(up); parts += [("teeth_" + "du"[up], a, "teeth", up), ("gum_" + "du"[up], b, "gum", up)]
    for n, (v, f), k, up in parts + [("tongue", M.tongue(), "tongue", False)]:
        v = M.warp(h["P"], v) if n != "tongue" or len(P["wz"]) else v; o = O[n] = mesh(n, v, f, mt[k])
        if not up:
            o.shape_key_add(name="Basis")
            for kn, e in keys.items():
                if e.get("jaw"): key(o, kn, M.jaw_move(v, e["jaw"]))
    # 眉・まつ毛(根元の動きについていく)
    dark_m = plain("brow_hair", lk["brow_col"], .45, 0.); fz = lashes(h, lk, rng); br = brows(h, lk, rng); fz.append(br[:4])
    def place(V_):
        vs, fs = [], []
        for (a, b, f), d, L, cu in fz: r = V_[a] * (1 - f[:, None]) + V_[b] * f[:, None]; r = r + (0, .0003, 0); v, q = fuzz(r, d, L, cu); vs.append((v, q))
        return M.mirror(*M.join(vs))
    v, f = place(h["V"]); o = O["fuzz"] = mesh("fuzz", v, f, dark_m); o.shape_key_add(name="Basis")
    for k, q in H.items(): key(o, k, place(q["V"])[0])
    O["_h"] = h; return O


EXPR = dict(close_eyes=dict(blink_L=1, blink_R=1), mouth_open=dict(jaw_open=.55), grin=dict(smile=.7, laugh=.35), laugh=dict(laugh=.82), cold={})   # 今までの呼び名 → 形のキー(ほかはキーの名前のまま)


def express(O, **kw):
    """表情の強さ。 express(O, grin=1)。書かないものは基本の顔(O["_rest"]。Bは微笑み)。まばたき・まゆ以外は、強さの分だけ基本の顔から移る"""
    if "_rest" in O:
        full = min(1., sum(v for k, v in kw.items() if not k.startswith(("blink", "brow", "close_eyes", "smile")))); w = {k: v * (1 - full) for k, v in O["_rest"].items() if "smile" not in kw}
        for k, v in kw.items():
            for q, a in EXPR.get(k, {k: 1}).items(): w[q] = w.get(q, 0) + a * v
        kw = w
    for o in O.values():
        if hasattr(o, "data") and getattr(o.data, "shape_keys", None):
            for k in o.data.shape_keys.key_blocks[1:]: k.value = kw.get(k.name, 0.)


def attach(O, arm, m, body=None, low=0.):
    """骨 neck・head につなぐ。あごは高さが低くても head。bodyを渡すと、首の輪の近くは体の重みに合わせる。low=頭を下げた量(重みは下げる前の高さで決める。今の高さだと、あごの下が首について、見上げたとき二重あごになる)"""
    sk = O["head"]; V = np.array([v.co for v in sk.data.vertices]) + (0, 0, low); k = M.ss((-V[:, 1] - .046) / .034) + M.ss((V[:, 2] - 1.625) / .02); Q = V.copy(); Q[:, 2] += .05 * np.clip(k, 0, 1); Q[:, 0] *= .3; W = rig.weights(Q, m, False); w = np.broadcast_to(W["head"], len(V)) / np.maximum(W["head"] + W["neck"] + W["chest"], 1e-6); w = np.array(w)
    if body:
        B = np.array([v.co for v in body.data.vertices]); top = np.nonzero(B[:, 2] > B[abs(B[:, 0]) < .07, 2].max() - .008)[0]; ih, d = body.vertex_groups["head"].index, ((V[:, None, :] - B[top][None]) ** 2).sum(2) if len(top) < 400 else None; near = top[d.argmin(1)]; f = 1 - M.ss(np.sqrt(d.min(1)) / .012)
        bw = np.array([sum(g.weight for g in body.data.vertices[i].groups if g.group == ih) for i in near]); w = w * (1 - f) + bw * f
    for n, a in (("head", w), ("neck", 1 - w)):
        g = sk.vertex_groups.new(name=n)
        for i in np.nonzero(a > 1e-3)[0]: g.add([int(i)], float(a[i]), "REPLACE")
    md = sk.modifiers.new("rig", "ARMATURE"); md.object = arm; md.use_deform_preserve_volume = True; sk.modifiers.move(len(sk.modifiers) - 1, 0); sk.parent = arm
    for n, o in O.items():
        if n.startswith("_") or o is sk: continue
        o.parent, o.parent_type, o.parent_bone = arm, "BONE", "head"; b = arm.data.bones["head"]; o.matrix_parent_inverse = (arm.matrix_world @ b.matrix_local @ __import__("mathutils").Matrix.Translation((0, b.length, 0))).inverted()
