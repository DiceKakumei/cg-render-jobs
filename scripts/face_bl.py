"""張り直した頭(retopo.py の張り板)をBlenderの物体にする。形・表情・色は base/pk_<A|B>.npz と画像から読む(非公開のReleaseに置いた物。gitには入れない)"""
import bpy, math, pathlib
import numpy as np
import head as M, head_bl as B, hair
from head_bl import mesh, nodes, plain
S_ = lambda a: np.concatenate([a, a * (-1, 1, 1)])
DEG = 21.                                                    # M.jaw_move の1が何度か


def skin_mat(col, hgt, oil=1.):
    """oil=皮脂のつや(1=A、Bは化粧をしているので弱く)"""
    m, t, out, N, mth, mix = nodes("skin"); at = lambda n: N("Attribute", attribute_name=n); co = at("rp").outputs["Vector"]      # 動かす前の位置。今の位置で模様を作ると、頭が動くたび毛穴が流れる
    def img(p, raw):
        i = bpy.data.images.load(str(p)); i.colorspace_settings.name = "Non-Color" if raw else "sRGB"; i.pack(); return N("TexImage", {"Vector": N("UVMap", uv_map="uv").outputs[0]}, image=i, interpolation="Cubic" if raw else "Linear").outputs[0]
    z = N("SeparateColor", {0: at("zone").outputs["Color"]}).outputs; lip, inn, tex = z[0], z[1], z[2]; c = mix(tex, at("col").outputs["Color"], img(col, False)); c = mix(inn, c, (.30, .055, .045, 1))
    n1 = N("TexNoise", {"Vector": co, "Scale": 55., "Detail": 5.}).outputs[0]; n2 = N("TexNoise", {"Vector": co, "Scale": 420., "Detail": 4.}).outputs[0]; por = N("TexVoronoi", {"Vector": co, "Scale": 1150., "Randomness": 1.}).outputs[0]; c = mix(mth("MULTIPLY", mth("SUBTRACT", n2, .45), .5, clamp=True), c, mix(.30, c, (.16, .06, .04, 1)))
    wr = N("TexNoise", {"Vector": N("Mapping", {"Vector": co, "Scale": (1., .25, .12)}).outputs[0], "Scale": 900., "Detail": 3.}).outputs[0]; fine = mth("ADD", mth("MULTIPLY", mth("SMOOTH_MIN", por, .55, .2), mth("SUBTRACT", 1., mth("MULTIPLY", lip, .9))), mth("ADD", mth("MULTIPLY", n2, .55), mth("MULTIPLY", mth("MULTIPLY", wr, lip), 1.6)))
    c = mix(1., c, mix(n1, (.86, .80, .78, 1), (1.16, 1.20, 1.20, 1)), "MULTIPLY"); big = N("Bump", {"Height": mix(tex, (.5, .5, .5, 1), img(hgt, True)), "Strength": 1., "Distance": .002}).outputs[0]; bm = lambda s: N("Bump", {"Height": fine, "Strength": s, "Distance": .00013 + .00009 * oil, "Normal": big}).outputs[0]
    ro = lambda k: mth("MULTIPLY", mth("SUBTRACT", mth("ADD", .47, mth("MULTIPLY", mth("SUBTRACT", n1, .5), .12)), mth("ADD", mth("MULTIPLY", lip, .12), mth("MULTIPLY", inn, .25))), k)
    xyz = N("SeparateXYZ", {0: co}).outputs; rng = lambda v, a, b_: N("MapRange", {0: v, 1: a, 2: b_, 3: 0., 4: 1.}).outputs[0]; ax = mth("ABSOLUTE", xyz[0])        # 眉尻の上と、えりの中の首は、横の光で白く光るので、つやを抑える
    dry = mth("MAXIMUM", mth("MULTIPLY", rng(ax, .029, .037), mth("MULTIPLY", rng(xyz[2], 1.688, 1.698), rng(xyz[2], 1.728, 1.714))), mth("MULTIPLY", rng(ax, .024, .040), rng(xyz[2], 1.600, 1.575))); wet = lambda k, q: mth("MULTIPLY", mth("SUBTRACT", 1., mth("MULTIPLY", dry, k)), q)
    b = N("BsdfPrincipled", {"Base Color": c, "Roughness": ro(1.35 - .20 * oil), "Normal": bm(.35 + .45 * oil), "Subsurface Weight": 1., "Subsurface Radius": (1., .56, .355), "Subsurface Scale": .0016 - .0004 * oil, "IOR": 1.4, "Specular IOR Level": wet(.85, .32 + .08 * oil)}, subsurface_method="RANDOM_WALK_SKIN")
    t.links.new(wet(.9, .25 + .05 * oil), b.inputs["Coat Weight"]); b.inputs["Coat IOR"].default_value = 1.4; t.links.new(ro(.80 - .03 * oil), b.inputs["Coat Roughness"]); t.links.new(bm(1. + .2 * oil), b.inputs["Coat Normal"]); t.links.new(b.outputs[0], out.inputs[0]); return m


def tear_mat():
    m, t, out, N, mth, mix = nodes("tear"); lp = N("LightPath").outputs; g = N("BsdfGlass", {"IOR": 1.33, "Roughness": .02}); tr = N("BsdfTransparent"); t.links.new(N("MixShader", {0: mth("MAXIMUM", lp["Is Shadow Ray"], lp["Is Diffuse Ray"]), 1: g.outputs[0], 2: tr.outputs[0]}).outputs[0], out.inputs[0]); return m


def hairs(D, lk, rng):
    """まゆ・まつ毛。[(点番号(n,3), 割合(n,3), 向き, 長さ, 曲がり)]。根元の点と一緒に動く"""
    E = D["eye_ring"]; o = []; bl = D["bl"]
    for a, n, L, up in ((np.arange(2, 32), lk.get("lash", 110), lk.get("lash_len", .006), 1), (np.arange(60, 35, -1), 55, .0034, -1)):
        u = np.sort(rng.random(n)); i = u * (len(a) - 1); k = i.astype(int).clip(0, len(a) - 2); f = i - k; r = (np.stack([E[a[k]], E[a[k + 1]], E[a[k]]], 1), np.stack([1 - f, f, 0 * f], 1)); fan = (u - .42) * 1.3 + rng.normal(0, .12, n)
        o.append((*r, hair.U(np.c_[fan, -np.ones(n), np.full(n, -.45 * up)]), L * (.55 + .45 * np.sin(np.pi * (u * .75 + .2))) * (.75 + .25 * rng.random(n)), np.c_[fan * .2, np.full(n, .25), np.full(n, .80 * up)], .0003))
    k = np.nonzero(rng.random(len(D["bt"])) < lk.get("brow_n", 500) / len(D["bt"]))[0]; t, v = D["bt"][k], D["bv"][k]; n = len(k)
    d = np.c_[.55 + .5 * t, -.30 + .25 * t, 1.0 * (1 - t) ** 3 + .35 - .65 * t - v * .40]; o.append((D["bi"][k], D["bw"][k], hair.U(d + rng.normal(0, .05, (n, 3))), lk.get("brow_len", .0085) * (.6 + .4 * rng.random(n)) * (1 - .35 * t) * (.55 + .45 * np.clip(t / .15, 0, 1)), np.c_[.25 * t, .10 + .20 * t, -.35 * t], -.0005)); return o


def skirt(V, F, EV, EF, EC, col):
    """首の下の縁の内側に、体の中へ差し込む帯を足す(曲げたとき継ぎ目のすき間を見せない)。皮膚の裏に重ねると中で散る光をさえぎって灰色の帯になるので、継ぎ目から下だけ"""
    from collections import Counter
    c = Counter(tuple(sorted((f[i], f[(i + 1) % 4]))) for f in F for i in range(4)); b = sorted({i for e, n in c.items() if n == 1 for i in e if V[i, 2] < 1.56}, key=lambda i: math.atan2(V[i, 1] + .01, V[i, 0])); R = V[b]; m = R * (0, 1, 1); m = np.array((0, m[:, 1].mean(), 0)); assert len(b) > 60, len(b)
    u = hair.U((R - m) * (1, 1, 0)); v, f = M.patch(np.stack([R - u * a + (0, 0, z) for a, z in ((.0004, .0002), (.0005, -.0030), (.0012, -.0100))])); k = len(EV); f = [q[::-1] for q in f] if np.cross(v[f[0][1]] - v[f[0][0]], v[f[0][3]] - v[f[0][0]]) @ u[0] < 0 else f
    return np.concatenate([EV, v]), EF + [tuple(i + k for i in q) for q in f], np.concatenate([EC, np.tile(col[b], (3, 1))])


def build(who, lk, base="base", seed=3, rest=None):
    """who='A'|'B'。返り値 {名前: 物体}。形のキーは頭・毛・涙・下の歯・歯ぐき・舌に同じ名前で入る"""
    base = pathlib.Path(base); D = dict(np.load(base / f"pk_{who}.npz")); V = D["V"]; n = int(D["n"]); quad = lambda A: [tuple(int(i) for i in f if i >= 0) for f in A]; F, EF, EV = quad(D["F"]), quad(D["EF"]), D["EV"]; src = D["src"]; nb = len(D["UV"]); EV, EF, D["EC"] = skirt(V, F[:nb], EV, EF, D["EC"], D["base"][src]); D["bl"] = nb; rng = np.random.default_rng(seed); O = {}
    keys = {str(k): d.astype(float) for k, d in zip(D["names"], D["D"])}; jaw = {str(k): float(j) / DEG for k, j in zip(D["names"], D["jaw"])}; c = D["eye"]
    W, WF = M.join([(V, F), (EV, EF)]); sk = O["head"] = mesh("head", W, WF, skin_mat(base / f"pk_{who}_col.png", base / f"pk_{who}_h.png", 1. if who == "A" else .35)); me = sk.data; ne = len(EV)
    uv = np.zeros((len(me.loops), 2), np.float32); uv[:nb * 4] = D["UV"].reshape(-1, 2); me.uv_layers.new(name="uv").data.foreach_set("uv", uv.ravel())
    inn = np.r_[np.zeros(n), np.where(np.arange(n, len(V)) < n + 8 * 64, .35, 1.), np.zeros(ne)]; lip = np.r_[D["lip"], np.zeros(len(V) - n + ne)]; tex = np.r_[np.ones(n), np.zeros(len(V) - n + ne)]; col = np.concatenate([D["base"][src], D["EC"]])
    for nm, a in (("col", col), ("zone", np.c_[lip, inn, tex])): q = me.attributes.new(nm, "FLOAT_COLOR", "POINT"); q.data.foreach_set("color", np.c_[a, np.ones(len(W))].astype(np.float32).ravel())
    me.attributes.new("rp", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(W, np.float32).ravel())
    def key(o, name, co): k = o.shape_key_add(name=name, from_mix=False); k.slider_max = 1.5; k.value = 0.; k.data.foreach_set("co", np.asarray(co, np.float32).ravel())
    def keyed(o, f): o.shape_key_add(name="Basis"); [key(o, k, f(k)) for k in keys]
    keyed(sk, lambda k: np.concatenate([V + keys[k][src], EV])); sd = sk.modifiers.new("s", "SUBSURF"); sd.levels, sd.render_levels = 0, 2; sd.uv_smooth = "NONE"
    m1, m2 = B.eye_mats(lk); ball, cor = [(v, [q[::-1] for q in f]) for v, f in M.eye()]   # 面の表を外へ(裏だと屈折が逆になり瞳が灰色になる)
    for s, k in ((1, "L"), (-1, "R")):
        for (v, f), mt, nm in ((ball, m1, "eye"), (cor, m2, "cornea")): o = O[f"{nm}.{k}"] = mesh(f"{nm}.{k}", v, f, mt); o.location = c * (s, 1, 1)
    E = D["eye_ring"]; lows = E[np.r_[0, 63:31:-1]]                     # 下まぶたの縁
    def tube(P, r=.00042, back=.0011, up=.0002):
        p = P[lows] + (0, back, up); T = hair.U(np.gradient(p, axis=0)); a = hair.U(np.cross(T, (0, 0, 1.))); b = np.cross(T, a); R_ = r * np.sin(np.linspace(.15, np.pi - .15, len(p)))[:, None] ** .5; v = np.stack([p + R_ * (a * math.cos(q) + b * math.sin(q)) for q in np.arange(8) * math.pi / 4], 1); f = [(i * 8 + j, i * 8 + (j + 1) % 8, i * 8 + 8 + (j + 1) % 8, i * 8 + 8 + j) for i in range(len(p) - 1) for j in range(8)]; return v.reshape(-1, 3), f
    L = D["left"]; both = lambda P: M.join([tube(P), (tube(P * (-1, 1, 1) if False else P[L] * (-1, 1, 1))[0] * (-1, 1, 1), [q[::-1] for q in tube(P)[1]])]); v, f = both(V[:n]); O["tear"] = mesh("tear", v, f, tear_mat()); keyed(O["tear"], lambda k: both(V[:n] + keys[k])[0])
    u, w = np.meshgrid(np.linspace(.05, np.pi - .05, 10), np.arange(14) / 14 * 2 * np.pi, indexing="ij"); ps = []
    for i, r_, sx in ((0, (.0032, .0028, .0024), 1),): a, q = M.patch(np.stack([np.sin(u) * np.cos(w), -np.cos(u), np.sin(u) * np.sin(w)], -1) * r_ + V[E[i]] + (sx * .0018, .0040, 0)); ps.append((a, [j[::-1] for j in q]))
    O["caruncle"] = mesh("caruncle", *M.mirror(*M.join(ps)), plain("caruncle", (.52, .19, .16), .22))
    def conj(P):                                                            # 結膜: 上下のまぶたの縁の間に張る1枚の膜。白目の端(中心から10.6mm)で眼球の下へもぐり、瞳の前には出ない
        out = []; R, hc = .0122, .0106; ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)); s = np.linspace(0, 32, 129); i = s.astype(int).clip(0, 31); t = np.linspace(0, 1, 13)[None, :, None]
        for X in (P, P[L] * (-1, 1, 1)):
            r0 = X[E]; e = [(r0[a] * (1 - s + i)[:, None] + r0[b] * (s - i)[:, None])[:, None] for a, b in ((i, i + 1), (-i % 64, -(i + 1) % 64))]; v = (e[0] * (1 - t) + e[1] * t).reshape(-1, 3); h = np.hypot(v[:, 0] - c[0], v[:, 2] - c[2])
            b = c[1] + .0005 - np.sqrt(R ** 2 - np.minimum(h, hc) ** 2) + .006 * ss((.0080 - h) / .0012) - 1.3 * np.maximum(h - hc, 0); d = b - v[:, 1] - .0004; v[:, 1] += .0004 + (d + np.sqrt(d * d + .0010 ** 2)) / 2
            f = [(k * 13 + j, k * 13 + j + 1, k * 13 + j + 14, k * 13 + j + 13) for k in range(128) for j in range(12)]; out.append((v, f) if X is P else (v * (-1, 1, 1), [q[::-1] for q in f]))
        return M.join(out)
    O["conj"] = mesh("conj", *conj(V[:n]), plain("conj", (.50, .33, .29), .42)); keyed(O["conj"], lambda k: conj(V[:n] + keys[k])[0])
    mt = {"teeth": plain("teeth", (.76, .68, .57), .45, .5), "gum": plain("gum", (.42, .09, .08), .25), "tongue": plain("tongue", (.60, .21, .19), .35, .5, .5)}; seam = V[int(D["mouth_ring"][0])]; T0 = M.teeth(True)[0][0]; off = np.array((0, seam[1] + .0035 - T0[:, 1].min(), seam[2] - .0004 - T0[:, 2].min()))
    parts = [(f"{a}_{'du'[up]}", p, a, up) for up in (True, False) for a, p in zip(("teeth", "gum"), M.teeth(up))] + [("tongue", M.tongue(), "tongue", False)]
    for nm, (v, f), k, up in parts:
        v = v + off + (0, 0 if up else .0032, -.0018 if up else -.0006); o = O[nm] = mesh(nm, v, f, mt[k])   # 下の歯と歯ぐきは少し奥(あごの皮ふから出ないように)
        if not up: keyed(o, lambda q, v=v: M.jaw_move(v, jaw[q]))
    fz = hairs(D, lk, rng)
    def place(P):
        out = []
        for side in (False, True):
            X = P[L] * (-1, 1, 1) if side else P; vs = []
            for i, w_, d, ln, cu, y_ in fz: a, q = B.fuzz((X[i] * w_[..., None]).sum(1) + (0, y_, 0), d, ln, cu, w=.000055); vs.append((a, q))
            a, q = M.join(vs); out.append((a * (-1, 1, 1), [j[::-1] for j in q]) if side else (a, q))
        return M.join(out)
    half = lambda P: np.concatenate([P[:n]]); v, f = place(half(V)); O["fuzz"] = mesh("fuzz", v, f, plain("brow_hair", lk["brow_col"], .45, 0.)); keyed(O["fuzz"], lambda k: place(half(V) + keys[k])[0])
    O["_rest"] = dict(rest or {}); O["_h"] = dict(V=V[:n], F=F[:nb], edge=D["edge"], eye=c, skin=D["base"][:n][V[:n, 2] < 1.553].mean(0)); return O
