"""B(影)の顔立ち・髪・片眼鏡。25歳くらいの女性、基本の表情は余裕の微笑み(P['base'])"""
import json, math, pathlib
import numpy as np
import hair
P = json.loads((pathlib.Path(__file__).parent / "head_b_shape.json").read_text())
KEYS = dict(close_eyes=dict(blink=1.), grin=dict(grin=.75, smile=.3), laugh=dict(grin=1., smile=.3, jaw=.22), mouth_open=dict(jaw=.8, smile=.4), cold=dict(smile=0.))   # どれも微笑みから移る
LOOK = dict(skin=(.66, .435, .335), blush=(.66, .30, .24), shade=(.40, .24, .20), lip=(.56, .22, .20), beard=0., iris=((.055, .024, .012), (.020, .009, .006)), brow_col=(.022, .015, .012), under=.05, lash=150,
            brow_line=[(.0125, 1.6945, .0048), (.020, 1.6970, .0060), (.030, 1.6998, .0056), (.040, 1.7006, .0042), (.047, 1.6980, .0026), (.0525, 1.6940, .0012)], brow_n=420, brow_len=.0068)
HAIR = ((.008, .0075, .009), (.008, .0075, .009))
EDGE = np.array([(-.13, 1.754), (-.098, 1.752), (-.080, 1.742), (-.062, 1.720), (-.046, 1.695), (-.038, 1.672), (-.020, 1.668), (-.010, 1.692), (0, 1.700), (.018, 1.698), (.028, 1.678), (.034, 1.645), (.050, 1.628), (.10, 1.624)])
LOOK["edge"] = EDGE
CAP = np.array([(1.60, .005), (1.66, .007), (1.70, .011), (1.74, .016), (1.78, .017), (1.82, .018)])
PART, BUN, BR = -.014, np.array((0, .074, 1.660)), np.array((.037, .026, .038))   # 分け目のx, まとめ髪の中心と半径


def flow(p):
    """前は分け目から左右へ流れて耳の上を通り、うしろ下のまとめ髪へ集まる"""
    x, y, z = p.T; o = np.ones(len(p)); f = np.clip((-y - .015) / .05, 0, 1); s = np.tanh((x - PART) / .008); out = np.clip((np.abs(x) - .040) / .025, 0, 1); to = hair.U(BUN - p)
    fr = np.stack([.95 * s * (1 - out), .45 + .25 * out, .05 - .80 * out], 1); return hair.U(hair.U(fr) * f[:, None] + to * (1 - f)[:, None])


def strands(h, seed=11, n=1300, per=72):
    g = np.random.default_rng(seed); sk = hair.Skull(h["V"], h["F"]); p, nn = sk.roots(n, lambda q: q[:, 2] > np.interp(q[:, 1], *EDGE.T), g); u = g.random(n) ** .7; R = lambda a, b, k=n: g.uniform(a, b, k)
    fr = np.clip((-p[:, 1] - .03) / .05, 0, 1); d = np.linalg.norm(p - BUN, axis=1); jit = g.normal(0, .05, (n, 3)); G = hair.guides(sk, p, nn, lambda q: hair.U(flow(q) + jit), d * (1.10 + .35 * fr), .25 + .5 * fr, .03 * np.ones(n), lambda q: (.10 + .90 * u) * np.interp(q[:, 2], *CAP.T), steps=22)
    # まとめ髪に届いたら、その表面で止める
    for i in range(1, G.shape[1]):
        q = (G[:, i] - BUN) / BR; r = np.linalg.norm(q, axis=1); hit = r < .9; G[hit, i] = (BUN + q / np.maximum(r, .3)[:, None] * BR * .9)[hit]
    S1, _ = hair.strands(G, nn, per, R(.0030, .0052), g, taper=.55, frizz=.0008, stray=.03, lenj=.12)
    # まとめ髪: ねじった束を玉に巻く
    m = 130; t = np.linspace(0, 1, 22)[None]; th = R(0, 6.28, (m, 1)) + t * R(2.2, 4.2, (m, 1)); ph = np.clip(R(-.95, .95, (m, 1)) + t * R(-.5, .5, (m, 1)), -1.25, 1.25); k = R(.72, 1.06, (m, 1)) * (1 + .05 * np.sin(5 * th)); q = np.stack([np.cos(ph) * np.cos(th), np.sin(ph) * .9 + .1, np.cos(ph) * np.sin(th)], -1); B = BUN + q * k[..., None] * BR
    S2, _ = hair.strands(B, hair.U(q[:, 0]), 90, R(.0035, .0060, m), g, taper=.6, frizz=.0012, stray=.05, lenj=.15)
    # 顔の両脇の後れ毛と、左前へ流した房
    T = []
    for sx in (1, -1):
        for j in range(7):
            a = np.array((sx * (.062 + .004 * g.random()), -.050 + .012 * g.random(), 1.712 - .010 * g.random())); L = R(.105, .165, 1)[0]; w = np.linspace(0, 1, 22); A = R(.004, .009, 1)[0]; f0 = R(0, .6, 1)[0]
            T.append(np.stack([a[0] + sx * (.010 * np.sin(np.pi * w ** .7) + .008 * w + A * w * np.sin(5.2 * w + f0)), a[1] - .004 * np.sin(np.pi * w) + .004 * np.sin(4 * w + f0) * w, a[2] - L * w], 1))
    T = np.array(T); S3, _ = hair.strands(T, np.tile((1., 0, 0), (len(T), 1)), 46, R(.0016, .0032, len(T)), g, taper=.35, frizz=.0016, stray=.12, lenj=.45)
    m = 46; w = np.linspace(0, 1, 22)[None, :, None]; x0 = R(PART, .020, m); V = h["V"]; r0 = np.stack([x0, np.zeros(m), 1.757 + R(0, .010, m)], 1); i = np.nonzero(V[:, 1] < -.03)[0]; r0[:, 1] = [V[i[((V[i][:, [0, 2]] - q[[0, 2]]) ** 2).sum(1).argmin()], 1] for q in r0]
    p1, p2, p3 = np.array((.046, -.104, 1.765)), np.array((.0745, -.068, 1.715)), np.array((.0770, -.020, 1.672)); off = g.normal(0, 1, (m, 1, 3)) * (.0035, .004, .0045); C = r0[:, None] * (1 - w) ** 3 + 3 * (p1 + off) * w * (1 - w) ** 2 + 3 * (p2 + off) * w ** 2 * (1 - w) + (p3 + off) * w ** 3
    S4, _ = hair.strands(C, np.tile(hair.U(np.array((.2, -1, .4))), (m, 1)), 80, R(.0028, .0046, m), g, taper=.6, frizz=.0010, stray=.04, lenj=.15)
    S = np.concatenate([S1, S2, S3, S4]); return S, np.zeros(len(S))


# 片眼鏡(本人の左目=+X)。レンズは別部品。ひび入りは monocle_lens_crack を表示して差し替える。鎖は骨 chain1..N で揺らす
MC, MR, MT = np.array((.0320, -.1215, 1.6745)), .0215, math.radians(4)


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
        m, t, out, N, mth, mix = B.nodes(name); lp = N("LightPath").outputs; g = N("BsdfGlossy", {"Roughness": .02}); tr = N("BsdfTransparent"); f = mth("MULTIPLY", N("Fresnel", {"IOR": 1.5}).outputs[0], mth("SUBTRACT", 1., lp["Is Shadow Ray"])); sh = N("MixShader", {0: f, 1: tr.outputs[0], 2: g.outputs[0]})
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
