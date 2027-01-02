"""B(影)の顔立ち・髪・片眼鏡。25歳くらいの女性、基本の表情は余裕の微笑み(P['base'])"""
import json, math, pathlib
import numpy as np
import hair
P = json.loads((pathlib.Path(__file__).parent / "head_b_shape.json").read_text())
KEYS = dict(close_eyes=dict(blink=1.), grin=dict(grin=.75, smile=.3), laugh=dict(grin=1., smile=.3, jaw=.22), mouth_open=dict(jaw=.8, smile=.4), cold=dict(smile=0.))   # どれも微笑みから移る
LOOK = dict(skin=(.66, .435, .335), blush=(.66, .30, .24), shade=(.40, .24, .20), lip=(.56, .22, .20), beard=0., iris=((.055, .024, .012), (.020, .009, .006)), brow_col=(.085, .060, .048), under=.05, lash=150, lash_len=.0078,
            brow_line=[(.0125, 1.6945, .0048), (.020, 1.6970, .0060), (.030, 1.6998, .0056), (.040, 1.7006, .0042), (.047, 1.6980, .0026), (.0525, 1.6940, .0012)], brow_n=1150, brow_len=.0072)
HAIR = ((.0040, .0038, .0046), (.0040, .0038, .0046))
GIRTH = .94
REST = dict(smile=1.)                                       # 基本の顔は微笑み
EDGE = np.array([(-.13, 1.754), (-.098, 1.752), (-.080, 1.742), (-.062, 1.720), (-.054, 1.703), (-.038, 1.704), (.004, 1.702), (.015, 1.690), (.024, 1.660), (.042, 1.638), (.10, 1.628)])
E = hair.Edge(EDGE, ((-.055, 0), (-.040, .001), (-.024, .002), (-.010, -.002), (.004, -.001), (.020, .003), (.036, 0), (.055, 0)), band=.011, seed=4)
LOOK["edge"] = EDGE
CAP = np.array([(1.60, .005), (1.66, .009), (1.70, .016), (1.74, .021), (1.78, .024), (1.82, .021)])
PART, BUN, BR = -.019, np.array((0, .066, 1.664)), np.array((.041, .033, .041))   # 分け目のx, まとめ髪の中心と半径


def flow(p):
    """前は分け目から左右へ流れて耳の上を通り、うしろ下のまとめ髪へ集まる"""
    x, y, z = p.T; o = np.ones(len(p)); f = np.clip((-y - .015) / .05, 0, 1); s = np.tanh((x - PART) / .004); out = np.clip((np.abs(x) - .040) / .025, 0, 1); to = hair.U(BUN - p)
    fr = np.stack([.95 * s * (1 - out), .45 + .25 * out, .05 - .80 * out], 1); return hair.U(hair.U(fr) * f[:, None] + to * (1 - f)[:, None])


def cap(q): return np.interp(q[:, 2], *CAP.T) * (1 - .45 * np.clip((q[:, 1] - .02) / .04, 0, 1))   # うしろはまとめ髪に引かれて薄い


def over_ear(S):
    """耳にかかる毛を、耳の上を通るように持ち上げる"""
    S = S.copy(); lo = np.interp(S[..., 1], (-.036, -.024, .006, .015, .030, .060), (1.60, 1.691, 1.693, 1.664, 1.636, 1.60)) + np.random.default_rng(0).normal(0, .0024, (len(S), 1)); z = S[..., 2]; S[..., 2] = np.where(z < lo, lo + .08 * (lo - z), z); return S


def strands(h, seed=11, n=2700, per=38):
    g = np.random.default_rng(seed); sk = hair.Skull(h["V"], h["F"]); p, nn = sk.roots(n, E.grow, g); u = g.random(n) ** .7; R = lambda a, b, k=n: g.uniform(a, b, k)
    fr = np.clip((-p[:, 1] - .03) / .05, 0, 1); d = np.linalg.norm(p - BUN, axis=1); jit = g.normal(0, .10, (n, 3)); G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + jit), d * (1.10 + .35 * fr), (.12 + .16 * fr) * (1 - .8 * np.exp(-((p[:, 0] - PART) / .012) ** 2)), .03 * np.ones(n), lambda q: (.10 + .90 * u) * cap(q), steps=22)
    # まとめ髪に届いたら、その表面で止める
    for i in range(1, G.shape[1]):
        q = (G[:, i] - BUN) / BR; r = np.linalg.norm(q, axis=1); hit = r < .9; G[hit, i] = (BUN + q / np.maximum(r, .3)[:, None] * BR * .9)[hit]
    S1, _ = hair.strands(G, nn, per, R(.0013, .0036) * E.near(p, .018, .3), g, taper=.5, frizz=.0014, stray=.06, lenj=.2, flat=.5)
    # まとめ髪: ねじった束を玉に巻く
    m = 130; t = np.linspace(0, 1, 22)[None]; th = R(0, 6.28, (m, 1)) + t * R(2.2, 4.2, (m, 1)); ph = np.clip(R(-.95, .95, (m, 1)) + t * R(-.5, .5, (m, 1)), -1.25, 1.25); k = R(.72, 1.06, (m, 1)) * (1 + .05 * np.sin(5 * th)); q = np.stack([np.cos(ph) * np.cos(th), np.sin(ph) * .9 + .1, np.cos(ph) * np.sin(th)], -1); B = BUN + q * k[..., None] * BR
    S2, _ = hair.strands(B, hair.U(q[:, 0]), 90, R(.0035, .0060, m), g, taper=.6, frizz=.0012, stray=.05, lenj=.15)
    # 顔の両脇の後れ毛と、左前へ流した房
    T = []
    for sx in (1, -1):
        for j in range(9):
            a = np.array((sx * (.067 + .004 * g.random()), -.050 + .012 * g.random(), 1.722 - .010 * g.random())); L = R(.105, .165, 1)[0]; w = np.linspace(0, 1, 22); A = R(.009, .020, 1)[0]; f0 = R(0, .6, 1)[0]
            T.append(np.stack([a[0] + sx * (-.011 * np.clip(1 - w / .16, 0, 1) + .010 * np.sin(np.pi * w ** .7) + .008 * w + A * w * np.sin(5.2 * w + f0)), a[1] - .004 * np.sin(np.pi * w) + .010 * np.sin(6 * w + f0) * w, a[2] - L * w], 1))
        # こめかみと耳の前の、細く曲がった短い後れ毛
    for sx in (1, -1):
        for j in range(13):
            w = np.linspace(0, 1, 22); L, A, f0, y0 = R(.030, .085, 1)[0], R(.004, .012, 1)[0], R(0, 6.28, 1)[0], R(-.062, -.040, 1)[0]; z0 = 1.722 - .35 * (y0 + .060) - .012 * g.random(); T.append(np.stack([sx * (.070 + .10 * (y0 + .060) + .006 * np.sin(np.pi * w) + .35 * A * (np.sin(5 * w + f0) - np.sin(f0)) * w), y0 - .010 * w + A * (np.sin(6.5 * w + f0) - np.sin(f0)) * np.sqrt(w), z0 - L * w], 1))
    T = np.array(T); thin = np.r_[np.ones(18), np.full(26, .35)]; S3, _ = hair.strands(T, np.tile((1., 0, 0), (len(T), 1)), 46, R(.0016, .0032, len(T)) * thin, g, taper=.35, frizz=.0016, stray=.12, lenj=.45)
    Cs = []
    for sx, m in ((1, 110), (-1, 84)):
        w = np.linspace(0, 1, 22)[None, :, None]; V = h["V"]; f = np.nonzero((V[:, 1] < .02) & (V[:, 2] > 1.70))[0]; x0 = PART + sx * R(-.004, .022, m); r0 = np.stack([x0, np.zeros(m), 1.7495 + R(0, 1, m) ** 1.3 * .032], 1); r0[:, 1] = [V[f[((V[f][:, [0, 2]] - q[[0, 2]]) ** 2).sum(1).argmin()], 1] for q in r0]; up = (r0[:, 2:3] - 1.753)[:, None]
        # 前の房: 額の横へゆるく落ちて生え際を隠すもの(k=0)から、耳の上をうしろへ流れるもの(k=1)まで
        k = R(0, 1, m)[:, None, None] ** (1.5 if sx > 0 else 1.2); lo = ((.020, -.1225, 1.752), (.051, -.112, 1.708), (.0745, -.060, 1.664)) if sx > 0 else ((-.041, -.1195, 1.751), (-.066, -.096, 1.712), (-.0755, -.052, 1.670)); hi = ((.046 * sx, -.115, 1.772), (.0745 * sx, -.074, 1.722), (.0785 * sx, -.018, 1.680))
        p1, p2, p3 = [np.array(a) * (1 - k) + np.array(b) * k + up * u for a, b, u in zip(lo, hi, ((0, .5, .6), (0, .9, .5), (0, .5, .5)))]; off = g.normal(0, 1, (m, 1, 3)) * (.0026, .0025, .0034)
        Cs.append(r0[:, None] * (1 - w) ** 3 + 3 * (p1 + off) * w * (1 - w) ** 2 + 3 * (p2 + off) * w ** 2 * (1 - w) + (p3 + off) * w ** 3)
    C = np.concatenate(Cs); m = len(C); S4, _ = hair.strands(C, np.tile(hair.U(np.array((.2, -1, .4))), (m, 1)), 70, R(.0026, .0042, m), g, taper=.6, frizz=.0010, stray=.04, lenj=.15)
    S5 = hair.fill(sk, E, flow, cap, g, mask=lambda q: np.where((q[:, 2] < 1.72) & (q[:, 1] > -.030), E.d(q) > .008, 1.) * (1 + 9 * np.exp(-((q[:, 0] - PART) / .007) ** 2) * (q[:, 1] < .03) * (q[:, 2] > 1.74)), n=(4800, 1800, 900), out=22, L=(.045, .070)); S = np.concatenate([over_ear(S1), S2, S3, over_ear(S4), over_ear(S5)]); return S, np.zeros(len(S))


# 片眼鏡(本人の左目=+X)。レンズは別部品。ひび入りは monocle_lens_crack を表示して差し替える。鎖は骨 chain1..N で揺らす
MC, MR, MT = np.array((.0305, -.1130, 1.6800)), .0215, math.radians(4)


def torus(R, r, n=96, m=12):
    a = np.arange(n) / n * 2 * np.pi; b = np.arange(m) / m * 2 * np.pi; A, B = np.meshgrid(a, b, indexing="ij"); V = np.stack([(R + r * np.cos(B)) * np.cos(A), r * np.sin(B), (R + r * np.cos(B)) * np.sin(A)], -1).reshape(-1, 3); return V, [(i * m + j, i * m + (j + 1) % m, ((i + 1) % n) * m + (j + 1) % m, ((i + 1) % n) * m + j) for i in range(n) for j in range(m)]


def monocle(O, arm_parent=None, links=92, bones=8):
    """物体を足して返す。O は head_bl.build の戻り値"""
    import bpy, head_bl as B
    from mathutils import Matrix
    fr = B.plain("mono_frame", (.012, .012, .013), .25, 0.); fr.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = .6 if "Principled BSDF" in fr.node_tree.nodes else 0
    c, s = math.cos(MT), math.sin(MT); turn = lambda V: np.stack([V[:, 0], V[:, 1] * c - V[:, 2] * s, V[:, 1] * s + V[:, 2] * c], 1) + MC
    ring = torus(MR, .00095); lug = (torus(.0022, .0006, 32, 8)[0] + (MR + .0052, 0, -.0035), torus(.0022, .0006, 32, 8)[1]); bar = B.M.patch(np.stack([np.stack([np.full(10, x), .0009 * np.cos(np.arange(10) * .6283), .0013 * np.sin(np.arange(10) * .6283) - .0015], 1) for x in (MR, MR + .0038)]))
    import head; V, F = head.join([ring, lug, bar]); O["monocle"] = B.mesh("monocle", turn(V), F, fr)
    def glass(name, crack):
        m, t, out, N, mth, mix = B.nodes(name); lp = N("LightPath").outputs; g = N("BsdfGlossy", {"Roughness": .02}); tr = N("BsdfTransparent"); f = mth("MULTIPLY", N("Fresnel", {"IOR": 1.5}).outputs[0], mth("MULTIPLY", .3, mth("SUBTRACT", 1., lp["Is Shadow Ray"]))); sh = N("MixShader", {0: f, 1: tr.outputs[0], 2: g.outputs[0]})
        if crack:
            co = N("TexCoord").outputs["Object"]; v = N("TexVoronoi", {"Vector": N("Mapping", {"Vector": co, "Scale": (1., 0., 1.)}).outputs[0], "Scale": 95.}, feature="DISTANCE_TO_EDGE").outputs[0]; d = N("BsdfPrincipled", {"Base Color": (.85, .9, .92, 1), "Roughness": .2}); sh = N("MixShader", {0: mth("LESS_THAN", v, .012), 1: sh.outputs[0], 2: d.outputs[0]})
        t.links.new(sh.outputs[0], out.inputs[0]); rr = np.linspace(.0002, MR, 14)[:, None]; a = np.arange(64)[None] / 64 * 2 * np.pi; v, f_ = B.M.patch(np.stack([rr * np.cos(a), -.0012 * (1 - (rr / MR) ** 2) * np.ones_like(a), rr * np.sin(a)], -1)); return B.mesh(name, turn(v), f_, m)
    O["monocle_lens"] = glass("monocle_lens", False); O["monocle_lens_crack"] = glass("monocle_lens_crack", True); O["monocle_lens_crack"].hide_render = O["monocle_lens_crack"].hide_viewport = True
    # 鎖: 輪をひとつおきに90度回して、ゆるい弧に沿わせる
    a = MC + (MR + .0052, 0, -.0062); w = np.linspace(0, 1, links); L = .0024 * links; pa = np.stack([a[0] + .004 * w, a[1] + .012 * np.sin(np.pi * w * .9) * w, a[2] - L * w], 1); vs = []
    for i, q in enumerate(pa): v, f = torus(.0013, .00032, 14, 6); v = v * (.78, 1, 1.18); v = v if i % 2 else v[:, [1, 0, 2]] * (-1, 1, 1); vs.append((v + q, f))
    V, F = head.join(vs); ch = O["chain"] = B.mesh("chain", V, F, fr); k = np.repeat(w, 14 * 6) * bones - .5
    ad = bpy.data.armatures.new("chain_rig"); ao = bpy.data.objects.new("chain_rig", ad); bpy.context.scene.collection.objects.link(ao); bpy.context.view_layer.objects.active = ao; bpy.ops.object.mode_set(mode="EDIT"); pr = None
    for i in range(bones): b = ad.edit_bones.new(f"chain{i + 1}"); b.head, b.tail = [tuple(np.array([np.interp(z_, w, pa[:, j]) for j in range(3)])) for z_ in (i / bones, (i + 1) / bones)]; b.parent = pr; b.use_connect = pr is not None; pr = b
    bpy.ops.object.mode_set(mode="OBJECT")
    for i in range(bones):
        g = ch.vertex_groups.new(name=f"chain{i + 1}"); wt = np.clip(1 - np.abs(np.clip(k, 0, bones - 1) - i), 0, 1)
        for v_ in np.nonzero(wt > 1e-3)[0]: g.add([int(v_)], float(wt[v_]), "REPLACE")
    ch.modifiers.new("rig", "ARMATURE").object = ao; O["chain_rig"] = ao; return O


extra = monocle
if __name__ == "__main__":
    import head; h = head.build(P); S, c = strands(h, n=200, per=18); assert np.isfinite(S).all(); print(S.shape)
