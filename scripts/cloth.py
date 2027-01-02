"""服と小物の共通部品(bpy)。服は body.build に服の寸法表を渡して同じ組み方で作り、細部は服の表面へ貼る。
位置はすべてTポーズ・素体の単位(身長1.80)。th=正面から外側への角度、h=高さ(腕は x)。"""
import bpy, bmesh, math, os, struct, tempfile, zlib
import numpy as np
from mathutils import Matrix, Vector, noise
from mathutils.bvhtree import BVHTree
import body, rig

lin = lambda c: tuple((v / 255 / 12.92 if v <= 10 else ((v / 255 + .055) / 1.055) ** 2.4) for v in c) + (1.,)
OBS = []                                                        # 作った部品: (物体, 付け方, 付ける相手)


class NumOps:
    """weave() を画像で確かめるための計算。ノードと同じ式を numpy で解く(Blender の 2D Perlin と同じ作り)"""
    @staticmethod
    def noise(x, y, detail=0.):
        h = lambda i, j: np.abs(np.sin(i * 127.1 + j * 311.7) * 43758.5453) % 1 * 8 // 1
        def one(x, y):
            i, j = np.floor(x), np.floor(y); f, g = x - i, y - j; w = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
            def gr(a, b): k = h(i + a, j + b); p, q = f - a, g - b; u, v = np.where(k < 4, p, q), 2 * np.where(k < 4, q, p); return np.where(k % 2 == 1, -u, u) + np.where(k // 2 % 2 == 1, -v, v)
            a, b = w(f), w(g); return .6616 * ((gr(0, 0) * (1 - a) + gr(1, 0) * a) * (1 - b) + (gr(0, 1) * (1 - a) + gr(1, 1) * a) * b)
        n = int(detail); return .5 + .5 * sum(one(x * 2 ** k, y * 2 ** k) * .5 ** k for k in range(n + 1)) / sum(.5 ** k for k in range(n + 1))
    floor, mod, abs, less, pick = np.floor, np.mod, np.abs, staticmethod(lambda a, b: (a < b) * 1.), staticmethod(lambda f, a, b: a * f + b * (1 - f))


class NodeOps:
    """同じ式を Blender の計算ノードで組む"""
    def __init__(s, nt): s.N, s.L = nt.nodes, nt.links
    def m(s, op, *a):
        n = s.N.new("ShaderNodeMath"); n.operation = op
        for k, v in enumerate(a):
            if isinstance(v, Sock): s.L.new(v.o, n.inputs[k])
            else: n.inputs[k].default_value = v
        return Sock(s, n.outputs[0])
    def noise(s, x, y, detail=0.):
        c = s.N.new("ShaderNodeCombineXYZ"); s.L.new((x * 1.).o, c.inputs[0]); s.L.new((y * 1.).o, c.inputs[1]); n = s.N.new("ShaderNodeTexNoise"); n.noise_dimensions = "2D"; n.inputs["Scale"].default_value = 1.; n.inputs["Detail"].default_value = detail; s.L.new(c.outputs[0], n.inputs["Vector"]); return Sock(s, n.outputs[0])
    def floor(s, a): return s.m("FLOOR", a)
    def mod(s, a, b): return s.m("FLOORED_MODULO", a, b)
    def abs(s, a): return s.m("ABSOLUTE", a)
    def less(s, a, b): return s.m("LESS_THAN", a, b)
    def pick(s, f, a, b): return a * f + b * (1 - f)


class Sock:
    def __init__(s, k, o): s.k, s.o = k, o
    def __add__(s, b): return s.k.m("ADD", s, b)
    def __sub__(s, b): return s.k.m("SUBTRACT", s, b)
    def __mul__(s, b): return s.k.m("MULTIPLY", s, b)
    def __rsub__(s, b): return s.k.m("SUBTRACT", b, s)
    __radd__, __rmul__ = __add__, __mul__


# 織り: (組織, たて糸の間隔m, よこ糸の間隔m, 組織の数, 糸むらの強さ, 引きで見える筋の強さ, 織り目の濃淡の強さ)。綾は (表に浮く本数, 沈む本数)
# 糸の間隔 = 25.4mm ÷ 1インチの本数。本数は作業着の太綾 64x42・帆布寄りの太綾 72x46・梳毛スーツ 68x60・ブロード 110x70・天竺 30ウェール/40コース 前後を目安にした(一般的な規格の値。出典は未確認)。画面で読めるよう、綾と平はその約1.3倍に広げた
WEAVE = dict(drill=("twill", .00052, .00078, (3, 1), .40, .15, 1.), canvas=("twill", .00046, .00072, (2, 1), .42, .08, 1.), suiting=("twill", .00048, .00055, (2, 2), .30, .11, .9), poplin=("twill", .00030, .00047, (1, 1), .22, .05, .6),
             jersey=("knit", .00085, .00064, None, .45, .20, .8), wool=("fuzz", .0012, .0012, None, .9, .26, .5), satin=("satin", .00012, .00030, None, .35, .07, .4))


NEAR = (.40, .85)                                                # 織り目を弱め始める・消し終わる画素の大きさ(糸の間隔に対する割合。.85=1本あたり約1.2画素)


def weave(k, u, v, kind):
    """布の目。u=よこ, v=たて(m)。(糸の明るさ, 高さ0～1, 引きでも見える筋)を返す。明るさの平均は mat() で1にそろえる"""
    form, pu, pv, rep, slub, _, tone = WEAVE[kind]; n = lambda a, b, d=0.: k.noise(a, b, d) - .5
    if form == "twill":                                          # たて糸と横糸が交互に上下する。1段ごとに1本ずれて斜めのうねになる
        U, V = u * (1 / pu) + .9 * n(u * (.12 / pu), v * 45), v * (1 / pv) + .9 * n(u * 45, v * (.12 / pv)); i, j = k.floor(U), k.floor(V); a, b = U - i, V - j; P = sum(rep); c = k.mod(i + j, P); up = k.less(c, rep[0] - .5); ta, tb = (c + b) * (1 / rep[0]), (c - rep[0] + a) * (1 / rep[1]); ab, bb = 2 * a - 1, 2 * b - 1
        h = k.pick(up, (1 - ab * ab) * (.45 + 2.2 * ta * (1 - ta)), (1 - bb * bb) * (.25 + 2.0 * tb * (1 - tb))); s = k.pick(up, n(i * 1.37 + .5, v * 38), n(j * 1.37 + .5, u * 38)); t = (1 - tone * .55 + tone * .95 * h) * (1 + slub * 2.2 * s)
    elif form == "knit":                                         # 天竺の表: 縦に並ぶV字
        U, V = u * (1 / pu) + .7 * n(u * 160, v * 60), v * (1 / pv) + .7 * n(u * 60, v * 160); i = k.floor(U); x = k.abs(2 * (U - i) - 1); w = V + .8 * x + .5 * k.mod(i, 2); j = k.floor(w); b = 2 * (w - j) - 1; q = 2 * x - 1
        h = (1 - b * b) * (1 - .8 * q * q); t = (1 - tone * .5 + tone * .9 * h) * (1 + slub * 2.2 * n(i * 1.37 + .5, j * .31 + .5))
    elif form == "satin": h = .5 + n(u * (1 / pu), v * 60); t = 1 + slub * (h - .5)
    else: x = (u + v) * (.7 / pu); r = k.abs(2 * (x - k.floor(x)) - 1); h = .5 + 1.0 * n(u * (2. / pu) + v * 330, v * 130 - u * 40) + .42 * (r - .5); t = 1 + slub * 1.4 * (h - .5)   # 紡毛: 細かい綾の上に、たてへ寝た短い毛(長さ約4mm)
    if form == "knit": far = 1.1 * n(u * 520, v * 130) + .9 * n(u * 90, v * 420) + .5 * n(u * 60, v * 60)           # 杢(もく)のまだら
    elif form == "fuzz": far = .9 * n(u * 420 + v * 90, v * 75) + .6 * n(u * 70, v * 22)
    elif form == "satin": far = .8 * n(u * 420, v * 14) + .3 * n(u * 90, v * 9)
    else: far = .8 * n(u * 420, v * 26) + .65 * n(u * 30, v * 380) + .55 * n(u * 900, v * 60) + (.9 * n((u * (1 / pu) + v * (1 / pv)) * .30, (u - v) * 75) if rep != (1, 1) else 0.)   # 糸の向きに伸びた筋(長さ10～60mm、幅1～4mm)と、綾のうねの濃淡
    return t, h, far


AO = True                                                        # 重なりの奥を暗くする(False=比べるとき用)


def mat(name, rgb, rough=.85, grain=.0010, bump=.00025, mottle=.12, metal=0., stripe=None, sheen=0., coat=0., wear=None, spec=.5, mud=None, weave_=None, crease=0., ao=None):
    """布・革・金属。grain=革などの粒の大きさm、bump=凹凸の深さm、stripe=(色, 間隔m, 太さm)、wear=(色, 量) 汚れ・すれ、weave_=WEAVE の名前(布だけ)、crease=小じわの凹凸の深さm、ao=重なりの奥の暗さ"""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; N, L = nt.nodes, nt.links; b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    uv = N.new("ShaderNodeTexCoord").outputs["UV"]
    def tex(scale, detail=3, sx=1., sy=1.):
        mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale * sx, scale * sy, scale); L.new(uv, mp.inputs[0]); t = N.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 1.; t.inputs["Detail"].default_value = detail; L.new(mp.outputs[0], t.inputs["Vector"]); return t.outputs[0]
    def rng(v, a, b_, c, d):
        r = N.new("ShaderNodeMapRange"); L.new(v, r.inputs[0])
        for i, x in enumerate((a, b_, c, d)): r.inputs[i + 1].default_value = x
        return r.outputs[0]
    def mix(f, a, b_, mode="MIX"):
        x = N.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = mode
        for s, v in ((x.inputs[0], f), (x.inputs[6], a), (x.inputs[7], b_)):
            if hasattr(v, "node"): L.new(v, s)
            else: s.default_value = v
        return x.outputs[2]
    def bumps(h, depth, under=None):
        q = N.new("ShaderNodeBump"); q.inputs["Strength"].default_value = 1.; q.inputs["Distance"].default_value = depth; L.new(h, q.inputs["Height"]); under and L.new(under, q.inputs["Normal"]); return q.outputs[0]
    col = lin(rgb); k = NodeOps(nt); sp = N.new("ShaderNodeSeparateXYZ"); L.new(uv, sp.inputs[0]); U, V = Sock(k, sp.outputs[0]), Sock(k, sp.outputs[1])
    if stripe:
        w = k.m("PINGPONG", U, stripe[1] / 2); col = mix(rng(w.o, stripe[2] * .35, stripe[2] * .65, 1., 0.), col, lin(stripe[0]))
    big = tex(14, 4); nor = None
    if weave_:
        _, pu, pv, _, _, streak, _ = WEAVE[weave_]; g_ = np.meshgrid(np.linspace(5, 5.06, 300), np.linspace(5, 5.06, 300)); mean = float(weave(NumOps, *g_, weave_)[0].mean()); t, h, far = weave(k, U, V, weave_)
        pk = N.new("ShaderNodeAttribute"); pk.attribute_type = "VIEW_LAYER"; pk.attribute_name = "px_k"; pk = Sock(k, pk.outputs[2])           # 場面の値 px_k = 2*tan(画角/2)/画素数。1画素の大きさ=距離×px_k。無いときは .00047(約40mm・横1920)
        near = Sock(k, rng((Sock(k, N.new("ShaderNodeCameraData").outputs[2]) * k.pick(k.less(pk, 1e-9), .00047, pk)).o, max(pu, pv) * NEAR[0], max(pu, pv) * NEAR[1], 1., 0.))   # 糸が画素より細かくなる所で織り目を消す
        if weave_ == "satin": far = far * 0.                        # 裏地は色の濃淡を付けない(筆で塗ったように見える)。波は法線とつやだけで出す
        fold = Sock(k, (lambda a: (setattr(a, "attribute_name", "fold"), a.outputs[2])[1])(N.new("ShaderNodeAttribute")))                          # しわの山を少し明るく、谷を暗く
        tone = (1 + near * (t * (1 / mean) - 1)) * (1 + far * (streak * 3.)) * (1 + k.m("MINIMUM", k.m("MAXIMUM", fold * (0. if weave_ == "satin" else 60.), -.22), .14)); g = mix(1., col, tone.o, "MULTIPLY"); rg = g if weave_ == "satin" else mix(1., g, mix(rng(big, .3, .7, 0., 1.), (.95,) * 3 + (1,), (1.05,) * 3 + (1,)), "MULTIPLY"); g = rg
        if crease:                                               # 小じわ: しわの大きい所だけに掛ける細い折れ目。平らな所は0
            c1, c2 = k.abs(k.noise(U * 38. + V * 22., V * 85. - U * 20., 1.) - .5), k.abs(k.noise(U * 52. - V * 30., V * 70. + U * 34., 1.) - .5); nor = bumps(((k.m("MINIMUM", c1 * 5., 1.) + .7 * k.m("MINIMUM", c2 * 5., 1.)) * k.m("MINIMUM", k.m("MAXIMUM", (k.abs(fold) - .0015) * 400., 0.), 1.)).o, crease)
        if weave_ == "wool": nor = bumps(k.noise(U * 9. + V * 2.5, V * 5. - U * 3., 1.).o, .010)                                  # 厚いウールのゆるい起伏。法線だけで、布の形は変えない
        if weave_ == "satin": nor = bumps((k.noise(U * 26. + V * 5., V * 8. - U * 4., 1.) + .30 * k.noise(U * 62. - V * 6., V * 7.)).o, .011)      # 裏地のたるみ: 間隔2～5cmの波と、細かい縦じわ。法線だけで、布の形は変えない
        nor = bumps((h * near).o, bump, nor)
    else:
        fine = tex(1 / grain, 2); g = mix(1., mix(1., col, mix(rng(fine, .25, .75, 0., 1.), (1 - mottle,) * 3 + (1,), (1 + mottle,) * 3 + (1,)), "MULTIPLY"), mix(rng(big, .3, .7, 0., 1.), (.90,) * 3 + (1,), (1.10,) * 3 + (1,)), "MULTIPLY"); nor = bumps(fine, bump)
    if wear: g = mix(rng(tex(38, 6), .62 - wear[1] * .25, .80, 0., min(1., wear[1] * 1.6)), g, lin(wear[0]))
    if mud:                                                      # 泥: 下ほど多い(uvのv=高さ+5)。mud=(色, 高さ)
        ad = k.m("ADD", Sock(k, tex(55, 7)), Sock(k, rng(V.o, 5., 5. + mud[1], .22, -.20))); g = mix(rng(ad.o, .56, .70, 0., .8), g, lin(mud[0]))
    ao = (.0 if metal else .7 if weave_ else .5) if ao is None else ao
    if AO and ao: q = N.new("ShaderNodeAmbientOcclusion"); q.samples = 4; q.inputs["Distance"].default_value = .03; g = mix(1., g, mix(q.outputs["AO"], (1 - ao,) * 3 + (1,), (1.,) * 4), "MULTIPLY")
    L.new(g, b.inputs["Base Color"]); L.new(rng(big, .25, .75, rough * .9, min(1, rough * 1.1)), b.inputs["Roughness"]); b.inputs["Metallic"].default_value = metal
    b.inputs["Specular IOR Level"].default_value = spec; b.inputs["Sheen Weight"].default_value = sheen; b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .25
    if weave_ == "satin": q = N.new("ShaderNodeTangent"); q.direction_type = "UV_MAP"; q.uv_map = "uv"; L.new(q.outputs[0], b.inputs["Tangent"]); b.inputs["Anisotropic"].default_value = .6; b.inputs["Specular Tint"].default_value = (1., .42, .48, 1.)   # 繻子: つやが糸の向きに伸びる
    L.new(nor, b.inputs["Normal"]); return m


def mesh(name, V, F, mt, uv=None, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V, float).tolist(), [], [tuple(map(int, f)) for f in F]); ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    l = me.uv_layers.new(name="uv")
    if uv is not None: l.data.foreach_set("uv", np.asarray([uv[i] for p in me.polygons for i in p.vertices] if len(uv) == len(V) else uv, float).ravel())
    me.materials.append(mt); me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons)); me.update(); return ob


def co(ob): a = np.empty(len(ob.data.vertices) * 3); ob.data.vertices.foreach_get("co", a); return a.reshape(-1, 3)
def nrm(ob): a = np.empty(len(ob.data.vertices) * 3); ob.data.vertices.foreach_get("normal", a); return a.reshape(-1, 3)
def setco(ob, P): ob.data.vertices.foreach_set("co", np.asarray(P, float).ravel()); ob.data.update()


def apply(ob, kind, **kw):
    md = ob.modifiers.new("m", kind)
    for k, v in kw.items(): setattr(md, k, v)
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier="m"); return ob


def sub(ob, level): return apply(ob, "SUBSURF", levels=level, boundary_smooth="PRESERVE_CORNERS") if level else ob


def thick(ob, t, inner=None):
    """厚みを付け、ふちの角を丸める。inner=裏地の材質"""
    if inner: ob.data.materials.append(inner)
    apply(ob, "SOLIDIFY", thickness=t, offset=-1. if inner else 1., material_offset=1 if inner else 0, use_even_offset=False)
    ob.data.set_sharp_from_angle(angle=math.radians(62)); return ob


def flat(V, F, uv, isl):
    """布目を布どおりの寸法にする。面の角ごとのuvを初めの形にして、面を曲げずに平らに広げる(ARAP)。isl=面ごとの型紙の番号(ちがう番号の間は縫い目=切れる)。→ 角ごとのuv"""
    V, uv = np.asarray(V, float), np.asarray(uv, float); ids, W, T, TI, c = {}, [], [], [], 0
    for f, s in zip(F, isl):
        q = [ids.setdefault((s, int(i), round(uv[c + k][0] / .05 + .0123)), len(ids)) for k, i in enumerate(f)]; W += q; c += len(f)
        for k in range(1, len(f) - 1): T.append((q[0], q[k], q[k + 1])); TI.append((f[0], f[k], f[k + 1]))
    n, W, T = len(ids), np.array(W), np.array(T); X = np.zeros((n, 2)); X[W] = uv; X0 = X.copy(); P = V[np.array(TI)]; a, b = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]; la = np.maximum(np.linalg.norm(a, axis=1), 1e-7); ex = (a * b).sum(1) / la; ey = np.sqrt(np.maximum((b * b).sum(1) - ex ** 2, 1e-14))
    d1, d2 = X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]; sg = np.sign((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()); Q = np.zeros((len(T), 3, 2)); Q[:, 1, 0] = la; Q[:, 2, 0] = ex; Q[:, 2, 1] = ey * sg; L = np.eye(n) * 1e-4; E = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = Q[:, i] - Q[:, k], Q[:, j] - Q[:, k]; w = np.clip(.5 * (u * v).sum(1) / np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), .05, 50.); E.append((T[:, i], T[:, j], w, Q[:, i] - Q[:, j])); [np.add.at(L, (p, q), r) for p, q, r in ((T[:, i], T[:, i], w), (T[:, j], T[:, j], w), (T[:, i], T[:, j], -w), (T[:, j], T[:, i], -w))]
    L = np.linalg.inv(L)      # 重みは50まで。重なった点(つぶれた面)があると重みが際限なく大きくなり、解けなくなる
    for _ in range(60):
        d = [X[i] - X[j] for i, j, _, _ in E]; t = np.arctan2(sum(w * (q[:, 0] * e[:, 1] - q[:, 1] * e[:, 0]) for e, (_, _, w, q) in zip(d, E)), sum(w * (q * e).sum(1) for e, (_, _, w, q) in zip(d, E))); r = X0 * 1e-4; co_, si = np.cos(t), np.sin(t)
        for i, j, w, q in E: g = w[:, None] * np.stack([co_ * q[:, 0] - si * q[:, 1], si * q[:, 0] + co_ * q[:, 1]], 1); np.add.at(r, i, g); np.add.at(r, j, -g)
        X = L @ r
    return X[W]


def stretch(V, F, uv):
    """面ごとの布目の伸びの偏り(最大÷最小。1=布どおり) と面積"""
    V, uv = np.asarray(V, float), np.asarray(uv, float); o, A, c = [], [], 0
    for f in F:
        p, q = V[list(f)], uv[c:c + len(f)]; c += len(f); a, b = p[1] - p[0], p[2] - p[0]; la = np.linalg.norm(a); x = a @ b / la; y = math.sqrt(max(b @ b - x * x, 1e-16)); s = np.linalg.svd(np.stack([q[1] - q[0], q[2] - q[0]], 1) @ np.linalg.inv([[la, x], [0, y]]), compute_uv=False); o.append(s[0] / max(s[1], 1e-9)); A.append(la * y)
    return np.array(o), np.array(A)


def garment(name, cage, mt, keep, level=2, ease=None, panel=None):
    """素体と同じ組み方のかごから、keep={"T":(最初の段,最後の段),...} の段だけを残して服の面にする"""
    V, lab = cage["V"], cage["lab"]; ok = [k in keep and keep[k][0] <= i <= keep[k][1] for k, i in lab]
    F = [f for f in cage["F"] if all(ok[i] for i in f)]; use = sorted({i for f in F for i in f}); re = {o: n for n, o in enumerate(use)}; uv, isl = [], []; up = lambda z: rig.sm((z - 1.33) / .08)
    for f in F:
        P = V[list(f)]; c = P.mean(0); arm = all(lab[i][0] == "A" or abs(V[i][0]) > .168 for i in f) and any(lab[i][0] == "A" for i in f); leg = any(lab[i][0] in "LF" for i in f)
        # 布目の初めの形。胴は前と後ろの2枚(肩とわきが縫い目)、袖は下、ズボンは内またで切る
        s, h = math.copysign(1, c[0]), 1 if c[1] < .005 else -1; k = up(P[:, 2]); isl.append(("A" if arm else "L" if leg else "T", s if arm or leg else h))
        q = (P[:, 1] - .008, P[:, 2] - 1.44, P[:, 0], -.055) if arm else (P[:, 1], s * P[:, 0] - .092, P[:, 2], s * .085) if leg else (h * P[:, 0], h * (.005 - P[:, 1]) * (1 - k) + .11 * k, P[:, 2] + .8 * k * (h * P[:, 1] + .10), .165)
        t = np.arctan2(q[0], q[1]); t = t[0] + (t - t[0] + math.pi) % (2 * math.pi) - math.pi; uv += [(a * q[3] + 5, b + 5) for a, b in zip(t, q[2])]
    if "F" not in keep: uv = flat(V, F, uv, isl)               # 靴は、泥の高さに v を使うのでそのまま
    ob = mesh(name, V[use], [[re[i] for i in f] for f in F], mt, uv)
    if panel:                                                   # 型紙の番号。panel(部位, 段, 輪の中の列, 左右)
        def pn(f): L = [lab[i] for i in f]; k = next((k for k in "AL" if any(l[0] == k for l in L)), "T"); c = sorted(cage["col"][i] for i in f if k != "A" or lab[i][0] == "A"); return panel(k, min(l[1] for l in L if l[0] in k + "T"), c[-1] if c[0] == 0 and c[-1] == dict(A=7, L=11, T=99)[k] else c[0], V[list(f)][:, 0].mean())
        ob.data.attributes.new("panel", "INT", "FACE").data.foreach_set("value", [pn(f) for f in F])
    sub(ob, level)
    if ease: setco(ob, ease(co(ob), nrm(ob)))
    return ob


def folds(P, N, lst, seed=0., rough=.0012):
    """しわ。lst=[(始点, 終点, 幅m, 高さm(負=谷))]。左右どちらも自分で書く。最後に弱い不規則なうねりを足す"""
    d = np.zeros(len(P))
    for a, b, w, h in lst:
        a, b = np.array(a, float), np.array(b, float); ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1); r = np.linalg.norm(P - a - t[:, None] * ab, axis=1)
        d += h * (np.exp(-(r / w) ** 2) - .45 * np.exp(-((r - 1.7 * w) / w) ** 2)) * np.sin(np.pi * np.clip(t * .8 + .1, 0, 1)) ** .7
    if rough: d += rough * np.array([noise.noise(Vector((p[0] * 17 + seed, p[1] * 17, p[2] * 9))) + .5 * noise.noise(Vector((p[0] * 40 + seed, p[1] * 40, p[2] * 22))) for p in P])
    return P + N * d[:, None]


def around(P, kind, s=1):
    """服の上の位置を、平らに広げた布の上の距離m (横, 縦, 1周の長さ) にする。T=胴(横=正面から左回り, 縦=高さ) L=脚(縦=高さ) A=腕(横=上から前回り, 縦=肩からの距離)"""
    r = dict(T=.165, L=.085, A=.057)[kind]; x, y, z = P.T
    t = np.arctan2(.008 - y, z - 1.44) if kind == "A" else np.arctan2(x * s - (.093 if kind == "L" else 0), .005 - y)
    return t * r, (x * s if kind == "A" else z), 2 * math.pi * r


def crease_list(g, fam, r, exact=False):
    """しわの並びを1本ずつに分ける → [(横, 縦, 傾きrad, 長さ, 幅, 高さ)]。
    (本数, 角度, 縦, 角度の散り, 縦の散り, 傾き度, 傾きの散り, 長さ, 幅, 高さ) … ばらまき。一部は流れに逆らわせ、一部は枝分かれさせる。exact=本数1のものは向きを崩さず、表のとおりに置く
    ("fan", 本数, 角度, 縦, 向き度の始め, 終わり, 起点からの空き, 長さ, 幅, 高さ) … 引っ張り。起点から放射する、まっすぐで浅い筋
    ("zig", 段数, 角度, 縦, 角度の散り, 縦の散り, 傾き度, 長さ, 幅, 高さ) … たまり。向きが段ごとに入れ替わるジグザグの段"""
    o = []; j = lambda x, k=.35: x * g.uniform(1 - k, 1 + k)
    if fam[0] == "fan":
        _, n, t, h, a0, a1, r0, ln, w, hh = fam
        for i in range(n): a = math.radians(a0 + (a1 - a0) * (i + .5 + g.uniform(-.35, .35)) / n); l = j(ln); c = j(r0, .5) + l / 2; o.append((t * r + c * math.cos(a), h + c * math.sin(a), a, l, j(w, .25), j(hh), .04))
    elif fam[0] == "zig":
        _, n, t, h, dt, dh, a0, ln, w, hh = fam
        for i in range(n):
            v = h + dh * (2 * (i + .5 + g.uniform(-.3, .3)) / n - 1); q = -1 if i % 2 else 1; u = (t + dt * g.uniform(-.35, .35)) * r; l = min(j(ln), 2.2 * dt * r)
            o += [(u - l * .30, v, math.radians(q * j(a0)), l * .75, w, hh, .12), (u + l * .30, v + .2 * dh / n, math.radians(-q * j(a0)), l * .75, j(w, .2), hh * .85, .12)]
    else:
        n, t0, h0, dt, dh, a0, da, ln, w, h = fam; wild = n > 1 or not exact
        for _ in range(n):
            a = a0 + da * g.uniform(-1, 1); a = a + g.choice((-1, 1)) * 55 if g.random() < .12 and wild else a; u, v, l, b = (t0 + dt * g.uniform(-1, 1)) * r, h0 + dh * g.uniform(-1, 1), j(ln), math.radians(a); w_, hh = j(w), j(h); o.append((u, v, b, l, w_, hh, .18))
            if g.random() < .35 and wild: c = b + math.radians(g.choice((-1, 1)) * g.uniform(22, 42)); o.append((u + .15 * l * math.cos(b) + .27 * l * math.cos(c), v + .15 * l * math.sin(b) + .27 * l * math.sin(c), c, l * .55, w_ * .85, hh * .7, .1))   # Y字の枝
    return o


def creases(P, sets):
    """sets=[(種類 T/L/A, 左右, 効く所 f(P)→0～1, 乱数の種, [しわの並び])] → 点ごとの高さ。断面は、片側が急で片側がなだらかな細い山と、広く浅い谷。両はしは細く消える。
    6つ目(あれば)=断面の形 (山のとがり:小さいほど稜線が鋭い, 急な側の倍率, 両はしの幅の割合)"""
    d = np.zeros(len(P))
    for kind, s, on, seed, fams, *sh in sets:
        pw, st, en = sh[0] if sh else (1.5, 1.6, .5)
        g = np.random.default_rng(seed); u, v, per = around(P, kind, s); e = np.zeros(len(P))
        for fam in fams:
            for uc, vc, a, l, w, h, bend in crease_list(g, fam, per / 2 / math.pi):
                bend, flip = bend * l * g.uniform(-1, 1), g.choice((-1, 1)); x = (u - uc + per / 2) % per - per / 2; y = v - vc; p = (x * math.cos(a) + y * math.sin(a)) / l * 2; q = np.abs(p) < 1; p = p[q]; k = np.sqrt(1 - p * p); c = flip * (y[q] * math.cos(a) - x[q] * math.sin(a) - bend * p * p) / (w * (en + (1 - en) * k)); c = np.where(c > 0, c * st, c)
                e[q] += h * k * (np.exp(-np.abs(c) ** pw) - .42 * np.exp(-((np.abs(c) - 2.3) / 1.1) ** 2))
        d += e * on(P)
    return d


HANG = {}                                                        # 物の名前 → [(姿勢の信号, ずれ)]。しわでなく、物ごとに決めた動き(ももの上に乗る革袋)
RING = {}                                                        # ひもの名前 → (断面の点の数, 太さ)。tubes() が書く
SEAT = {}                                                        # 縫い目・縁取りの名前 → [のせる布の名前]。flex() が、しわを付けたあとの面へ落とし直す
FLEX = {}                                                        # 服の名前 → (元の点, [(形の名前, 姿勢の信号, ずれ)])


def rumple(ob, sets, quiet=None, big=.0012, pose=(), keyed=False, cap=None, wave=1.):
    """布のしわを形で付ける(布の計算はしない)。quiet(P)=0～1 の割合で静める(ポケット・縫い目の下)。
    pose=[(信号の名前, sets, relax(P))]: 関節の曲がりで強さが変わるしわ。relax=張って基本のしわが消える割合。4つ目(あれば)=残す割合(深く曲げると布がつぶれる所で、面が裏返るのを防ぐ)。flex() が形(シェイプキー)にする。
    keyed=True: 基本のしわも形に入れ、元の面は変えない(Bのコートが当たる形を保つ)。cap=外へ出る高さの上限m。wave=高さ全部に掛ける割合(細い折り目は fold_sheet の画像で付けるので、形は大きな波だけにして低くする)"""
    P, N = co(ob), nrm(ob); q = 1 - (quiet(P) if quiet else np.zeros(len(P))); lim = (lambda d: np.where(d > 0, cap * np.tanh(d / cap), d)) if cap else (lambda d: d); f = folder(P, [p.vertices[:] for p in ob.data.polygons])
    d = wave * creases(P, sets) + big * np.array([noise.noise(Vector((p[0] * 17, p[1] * 17, p[2] * 11))) for p in P]); d0 = lim(d * q); B = f(N * d0[:, None]); K = [("base", None, B)] if keyed else []
    for name, st, relax, *fade in pose: K.append((name, name, (f(N * lim(d0 * (1 - (relax(P) if relax else 0)) + wave * creases(P, st) * q)[:, None]) - B) * (fade[0](P)[:, None] if fade else 1)))
    ob.data.attributes.new("fold", "FLOAT", "POINT").data.foreach_set("value", d0.astype("f4"))
    if not keyed: setco(ob, P + B)
    if K: FLEX[ob.name] = (P if keyed else P + B, K)
    return ob


def signal(name):
    """姿勢の信号 0～1 を、骨の向き(親から見た四元数)の式にする。→ (式, [骨])。1つめの骨の四元数=p,q,r,s(w,x,y,z)、2つめ=t,u,v,w。角度に連続で、式は Blender の簡易式だけを使う"""
    k, _, s = name.partition("."); Q = ("pqrs", "tuvw"); up = lambda q: "asin(max(-1,min(1,2*({2}*{3}+{0}*{1}))))".format(*q); ben = lambda q: "atan2(2*({2}*{3}+{0}*{1}),1-2*({1}*{1}+{3}*{3}))".format(*q); sw = lambda q: "acos(max(-1,min(1,1-2*({1}*{1}+{3}*{3}))))".format(*q); tw = lambda q: "atan2(2*{0}*{2},{0}*{0}-{2}*{2})".format(*q)
    e, b, lo, hi = dict(elbow=(sw(Q[0]), ["forearm." + s], .30, 1.55), knee=(sw(Q[0]), ["shin." + s], .30, 1.75), hip=(ben(Q[0]), ["thigh." + s], .25, 1.55), lift=(up(Q[0]) + "+" + up(Q[1]), ["upper_arm." + s, "shoulder." + s], -.50, .80),
                         down=(up(Q[0]) + "+" + up(Q[1]), ["upper_arm." + s, "shoulder." + s], -.30, -1.15), reach=(("" if s == "L" else "-") + "asin(max(-1,min(1,2*(q*r-p*s))))", ["upper_arm." + s], .30, 1.30), bend=(ben(Q[0]) + "+" + ben(Q[1]), ["spine", "chest"], .08, .75), twist=(("" if s == "L" else "-") + "(" + tw(Q[0]) + "+" + tw(Q[1]) + ")", ["spine", "chest"], .12, .60))[k]
    if lo > hi: e, lo, hi = f"-({e})", -lo, -hi
    return f"smoothstep({lo},{hi},{e})", b


def drive(dr, name, arm):
    """値を、姿勢の信号で動かす"""
    e, bs = signal(name); dr.type = "SCRIPTED"; assert len(e) < 256, len(e)
    for b, q in zip(bs, ("pqrs", "tuvw")):
        for v, c in zip(q, "WXYZ"): x = dr.variables.new(); x.name = v; x.type = "TRANSFORMS"; t = x.targets[0]; t.id = arm; t.bone_target = b; t.transform_type = "ROT_" + c; t.rotation_mode = "QUATERNION"; t.transform_space = "LOCAL_SPACE"
    dr.expression = e


# ---- 折り目の高さ画像。面の細かさ(約1cm)より細い折れは、形でなく画像で付ける
FPX, FPAD, FLO, FALL = .00047, .022, .0030, .0150                # 画像の1点の大きさm、ふちの余白m、高さの下の余裕m、画像の0～1にあたる高さm


def fold_plan(parts, pages, wide=1.90):
    """parts=[(種類 T/L/A, 左右, 縦の始め, 終わり)] を1枚に並べる → ([(種類, 左右, 縦の始め, 原点x, 原点y, 1周m)], 幅m, 1枚ぶんの高さm, 枚数)"""
    o, x, y, h, w = [], 0., 0., 0., 0.
    for k, s, a, b in parts:
        per = around(np.zeros((1, 3)), k)[2]; u, v = per + 2 * FPAD, b - a + 2 * FPAD
        if x + u > wide: x, y, h = 0., y + h, 0.
        o.append((k, s, a, x, y, per)); x += u; h = max(h, v); w = max(w, x)
    assert max(w, (y + h) * pages) / FPX <= 4096, "折り目の画像が4096角を超える"; return o, w, y + h, pages


def ridge(A, D, x, y, a, l, w, h, g):
    """折り目を1本引く。稜線は幅2～4mmで鋭く、片側は急に(約4mm)、もう片側は w かけてゆるく落ちる。両端は細く消える。A=高さ(重なりは高い方)、D=急な側の足元のくぼみ"""
    r = .7 * l + 3 * w; i0, i1, j0, j1 = (int(np.clip(c / FPX, 0, n)) for c, n in ((y - r, A.shape[0]), (y + r, A.shape[0]), (x - r, A.shape[1]), (x + r, A.shape[1])))
    if i1 <= i0 or j1 <= j0: return
    Y, X = np.mgrid[i0:i1, j0:j1].astype("f4") * FPX; X -= x; Y -= y; p = (X * math.cos(a) + Y * math.sin(a)) / l * 2; c = Y * math.cos(a) - X * math.sin(a)
    c = (c - l * (g.uniform(-.13, .13) * (p * p - .33) + g.uniform(.01, .035) * np.sin(g.uniform(2.2, 4.) * p + g.uniform(0, 6.3)))) * g.choice((-1, 1)); k = np.clip(1 - p * p, 0, 1) ** 1.5 * (1 + .22 * np.sin(5.1 * p + g.uniform(0, 6.3))); st = g.uniform(.0030, .0048) * max(1., w / .020) * (1 + 1.8 * (1 - k))   # 真ん中ほど鋭く、端でほどける。幅の広い折り目は急な側もゆるくする(まっすぐな段差に見せない)
    c0 = np.sqrt(c * c + 1.44e-6) - .0012; f = np.exp(-np.where(c > 0, (c0 / st) ** 1.25, c0 / (w * .8 * (.35 + .65 * k)))); q = np.s_[i0:i1, j0:j1]
    A[q] = np.maximum(A[q], h * k * np.clip((f - .03) / .97, 0, 1)); D[q] = np.minimum(D[q], -.24 * h * k * np.exp(-((c - 2.7 * st) / (1.1 * st)) ** 2))


def fold_image(plan, table, seed):
    """table=[(種類, 何番の色, [しわの並び])] → 高さm [枚数*高さ, 幅, 3]。色の番号は 0～2=1枚目の赤緑青、3～5=2枚目。1周の継ぎ目は、両側へ同じ線を引く"""
    rc, W, H, n = plan; hh, ww = round(H / FPX), round(W / FPX); Z = np.zeros((hh * n, ww, 3), "f4")
    for i, (kind, s, v0, ox, oy, per) in enumerate(rc):
        x0, y0 = round(ox / FPX), round(oy / FPX); x1 = x0 + round((per + 2 * FPAD) / FPX); y1 = min([round(r[4] / FPX) for r in rc if r[4] > oy + 1e-6] + [hh])
        for j, (k, ch, fams) in enumerate(table):
            if k != kind: continue
            g = np.random.default_rng(seed * 1000 + i * 100 + j); A = np.zeros((y1 - y0, x1 - x0), "f4"); D = np.zeros_like(A)
            for fam in fams:
                for u, v, a, l, w, h, _ in crease_list(g, fam, per / 2 / math.pi, True):
                    L = [(u, v, a, l, w, h)]
                    if isinstance(fam[0], str) and g.random() < .3: c = a + math.radians(g.choice((-1, 1)) * g.uniform(22, 42)); L.append((u + .1 * l * math.cos(a) + .25 * l * math.cos(c), v + .1 * l * math.sin(a) + .25 * l * math.sin(c), c, l * .5, w * .8, h * .7))   # Y字の枝
                    if h > .0022:                                # 大きな折り目のまわりの、弱く短い折れ
                        for e in (-1, 1): d, t, b = e * g.uniform(.6, 1.3) * w, g.uniform(-.3, .3) * l, a + math.radians(g.uniform(-10, 10)); L.append((u + t * math.cos(a) - d * math.sin(a), v + t * math.sin(a) + d * math.cos(a), b, l * g.uniform(.3, .5), w * .55, h * g.uniform(.18, .32)))
                    for u, v, a, l, w, h in L:
                        u = (u + per / 2) % per; sd = int(g.integers(1 << 30))
                        for q in (-per, 0, per): ridge(A, D, u + q + FPAD, v - v0 + FPAD, a, l, w, h, np.random.default_rng(sd))
            p = ch // 3 * hh; Z[p + y0:p + y1, x0:x1, ch % 3] = A + D
    return Z


def fold_uv(P, F, plan, which):
    """面の角ごとの、画像の上の位置 0～1。which(面の中心)→部分の番号。角度は面の中でつなげる"""
    rc, W, H, n = plan; I = np.concatenate([np.asarray(f) for f in F]); m = np.array([len(f) for f in F]); at = np.cumsum(m) - m; fc = np.add.reduceat(P[I], at) / m[:, None]; k = np.repeat(which(fc), m); o = np.zeros((len(I), 2)); first = np.repeat(at, m)
    for i, (kind, s, v0, ox, oy, per) in enumerate(rc):
        u, v, _ = around(P[I], kind, s); u = u[first] + (u - u[first] + per / 2) % per - per / 2; q = k == i; o[q] = np.column_stack([(ox + FPAD + u + per / 2) / W, (oy + FPAD + v - v0) / (H * n)])[q]
    return o


def ladder(n, t0, t1, h0, h1, a0, a1, l, w, h):
    """ほぼ平行に流れる n 本の折り目。1本ずつ置くので、向きの乱れや枝で星形に固まらない。角度・縦・傾き度を始めから終わりへ変えていく"""
    return [(1, t0 + (t1 - t0) * q, h0 + (h1 - h0) * q, 0, 0, a0 + (a1 - a0) * q, 4, l, w, h) for q in (i / max(n - 1, 1) for i in range(n))]


def png16(path, A):
    """16bitのPNG(赤緑青)を書く。A=0～1、行0が下"""
    h, w = A.shape[:2]; raw = np.zeros((h, 1 + w * 6), "u1"); raw[:, 1:] = (np.clip(A[::-1], 0, 1) * 65535 + .5).astype(">u2").reshape(h, -1).view("u1"); ck = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f: f.write(b"\x89PNG\r\n\x1a\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)) + ck(b"IDAT", zlib.compress(raw.tobytes(), 3)) + ck(b"IEND", b""))


def fold_sheet(name, mt, arm, obs, plan, table, seed, which, calm, relax, sig, limb_=.192, tone_=(.20, .07, .32, .12)):
    """折り目の画像を作り、材質 mt と物 obs につなぐ。obs=[(物, 強さ)]、calm(P)→0～1(1=折り目なし)、relax(P)→[n,3] 緑・青・2枚目の赤 の信号で張って、基本の折り目が消える割合。
    sig=(緑の信号(胴), 緑の信号(腕・脚), 青の信号, 2枚目の赤の信号)。2枚目の緑・青は twist.L と twist.R。L/R は体の左右で切り替える。limb_=これより外を袖とみなす横の位置。tone_=色の濃淡の上限(いつもの折り目の谷の陰, 稜線の明るさ, 曲げて出る折り目に足す谷の陰, 稜線)"""
    Z = fold_image(plan, table, seed); assert Z.min() > -FLO and Z.max() < FALL - FLO, f"{name}: 高さが画像の範囲を超える {Z.min()} {Z.max()}"; A = (Z + FLO) / FALL; path = os.path.join(tempfile.mkdtemp(), name + ".png"); png16(path, A); im = bpy.data.images.load(path); im.name = name; im.colorspace_settings.name = "Non-Color"; im.use_half_precision = False
    i = int(A[..., 0].argmax()); r, c = divmod(i, A.shape[1]); assert abs(im.pixels[i * 4] - A[r, c, 0]) < 1e-3, f"{name}: 高さの画像が正しく読めていない"; im.pack()
    for ob, k in obs:
        P = co(ob); me = ob.data; l = me.uv_layers.new(name="foldmap"); assert l.name == "foldmap", f"{ob.name}: UVの名前が {l.name} になった"; l.data.foreach_set("uv", fold_uv(P, [p.vertices[:] for p in me.polygons], plan, which).astype("f4").ravel()); me.uv_layers["uv"].active_render = True; me.uv_layers.active = me.uv_layers["uv"]
        me.attributes.new("foldw", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.column_stack([relax(P), k * (1 - calm(P))]).astype("f4").ravel()); me.attributes.new("foldk", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.column_stack([rig.sm(P[:, 0] / .03 + .5), (np.abs(P[:, 0]) > limb_) & (P[:, 2] > 1.2), 0 * P[:, 0]]).astype("f4").ravel())
    nt = mt.node_tree; N, L = nt.nodes, nt.links; k = NodeOps(nt); b = next(n for n in N if n.type == "BSDF_PRINCIPLED"); uv = N.new("ShaderNodeUVMap"); uv.uv_map = "foldmap"   # UVと点の属性は名前を共有する。rumple の属性 "fold" と同じ名前にすると "fold.001" に変わり、材質が画像の1点だけを読む
    def page(i):
        v = N.new("ShaderNodeVectorMath"); v.operation = "ADD"; v.inputs[1].default_value = (0, i / plan[3], 0); L.new(uv.outputs[0], v.inputs[0]); t = N.new("ShaderNodeTexImage"); t.image = im; t.interpolation = "Cubic"; t.extension = "EXTEND"; L.new(v.outputs[0], t.inputs[0]); return [x * FALL - FLO for x in part(t.outputs[0])]
    def part(s): q = N.new("ShaderNodeSeparateXYZ"); L.new(s, q.inputs[0]); return [Sock(k, x) for x in q.outputs]
    def attr(nm): q = N.new("ShaderNodeAttribute"); q.attribute_name = nm; return q
    def val(g): q = N.new("ShaderNodeValue"); q.label = g; drive(q.outputs[0].driver_add("default_value").driver, g, arm); return Sock(k, q.outputs[0])
    w = attr("foldw"); rx = part(w.outputs["Color"]); side, limb, _ = part(attr("foldk").outputs["Vector"]); lr = lambda g: k.pick(side, val(g + ".L"), val(g + ".R"))
    s = [lr(sig[1]) if not sig[0] else k.pick(limb, lr(sig[1]), val(sig[0])), lr(sig[2])] + ([lr(sig[3])] if sig[3] else []); base, g1, b1 = page(0); h = g1 * s[0] + b1 * s[1]
    if sig[3]: r2, g2, b2 = page(1); h = h + r2 * s[2] + g2 * val("twist.L") + b2 * val("twist.R")
    keep = 1 - k.m("MINIMUM", sum((a * b_ for a, b_ in zip(rx[1:], s[1:])), rx[0] * s[0]), 1.); al = Sock(k, w.outputs["Alpha"]); hp = h * al; h = (h + base * keep) * al
    for x, t in ((h, "fold_h"), (base, "fold_base"), (keep, "fold_keep")): x.o.node.label = t   # t_fold.py が探す目印
    first = [n for n in N if n.type == "BUMP" and not n.inputs["Normal"].is_linked]; assert len(first) == 1, "布目の前に折り目を入れる所が1つに決まらない"
    q = N.new("ShaderNodeBump"); q.inputs["Strength"].default_value = 1.; q.inputs["Distance"].default_value = 1.; L.new(h.o, q.inputs["Height"]); L.new(q.outputs[0], first[0].inputs["Normal"])
    tone = 1 + sum(k.m("MAXIMUM", k.m("MINIMUM", x * 400., 0.), -a) + k.m("MINIMUM", k.m("MAXIMUM", x * (b_ * 430.), 0.), b_) for x, a, b_ in ((h, *tone_[:2]), (hp, *tone_[2:]))); c = b.inputs["Base Color"]; src = c.links[0].from_socket; v = N.new("ShaderNodeVectorMath"); v.operation = "SCALE"; L.new(src, v.inputs[0]); L.new(tone.o, v.inputs["Scale"]); L.new(v.outputs[0], c)   # 谷に弱い陰、稜線はすれてわずかに明るい
    return Z


def cling(ob, Q):
    """点 Q のいちばん近い面 → (三角の頂点の番号 [n,3], 重み [n,3])"""
    bv = tree(ob); P = co(ob); F = [p.vertices[:] for p in ob.data.polygons]; J, W = np.zeros((len(Q), 3), int), np.zeros((len(Q), 3))
    for i, q in enumerate(Q):
        p, _, k, _ = bv.find_nearest(Vector(q)); f = F[k]; J[i], W[i] = max(((t, bary(np.array(p), *P[list(t)])) for t in ((f[0], f[j], f[j + 1]) for j in range(1, len(f) - 1))), key=lambda x: x[1].min())
    W = np.clip(W, 0, None); return J, W / W.sum(1, keepdims=True)


def bary(p, a, b, c):
    """三角 a,b,c の中の p の重み"""
    u, v, w = b - a, c - a, p - a; uu, uv, vv, wu, wv = u @ u, u @ v, v @ v, w @ u, w @ v; d = uu * vv - uv * uv + 1e-30; s, t = (vv * wu - uv * wv) / d, (uu * wv - uv * wu) / d; return np.array((1 - s - t, s, t))


def seat(name, P, hosts, lift=.45):
    """縫い目(ひもの点 P)を布の面にのせる。hosts=[(物, 点, {形の名前: (信号, ずれ)})]。重なった布では、いちばん外の面にのせる。lift=面からの高さ(太さに対する割合)
    → (新しい点, [(形の名前, 信号, ずれ)], 三角の番号(hostsをつないだ番号), 重み)。布の三角に貼り付けるので、形も重みも布とまったく同じに動く"""
    g, r = RING[name]; c = P.reshape(-1, g, 3).mean(1); X = np.concatenate([x for _, x, _ in hosts]); at = np.cumsum([0] + [len(x) for _, x, _ in hosts]); best = None
    def pos(X, J, W): T = X[J]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15; return (T * W[..., None]).sum(1), n
    for k, (ob, x, _) in enumerate(hosts):
        J, W = cling(ob, c); J = J + at[k]; f, n = pos(X, J, W); h = ((c - f) * n).sum(1); ok = np.linalg.norm(c - f - n * h[:, None], axis=1) < .002
        if best is None: best = [J, W, np.where(ok, h, 9.)]
        else: u = ok & (np.abs(h) < .012) & (h < best[2]); best = [np.where(u[:, None], J, best[0]), np.where(u[:, None], W, best[1]), np.where(u, h, best[2])]
    J, W, _ = best; put_ = lambda X: (lambda f, n: f + n * r * lift)(*pos(X, J, W)); c1 = put_(X); K = []
    for nm in dict.fromkeys(q for _, _, d in hosts for q in d):
        D = np.concatenate([d[nm][1] if nm in d else np.zeros_like(x) for _, x, d in hosts]); K.append((nm, next(d[nm][0] for _, _, d in hosts if nm in d), np.repeat(put_(X + D) - c1, g, 0)))
    return P + np.repeat(c1 - c, g, 0), K, np.repeat(J, g, 0), np.repeat(W, g, 0)


def follow(ob, hosts, J, W):
    """骨の重みも、のせた三角から取り直す"""
    M, b = {}, 0
    for h, x, _ in hosts:
        nm = [g.name for g in h.vertex_groups]
        for v in h.data.vertices:
            for g in v.groups: M.setdefault(nm[g.group], np.zeros(sum(len(x) for _, x, _ in hosts)))[b + v.index] = g.weight
        b += len(x)
    for g in list(ob.vertex_groups): ob.vertex_groups.remove(g)
    for k, w in M.items():
        q = (w[J] * W).sum(1); i = np.nonzero(q > 1e-4)[0]
        if len(i): g = ob.vertex_groups.new(name=k); [g.add([int(a)], float(q[a]), "REPLACE") for a in i]


def flex(obs, arm, warp=None):
    """rumple(pose=…) のしわを、服と、その服に付いた部品(縫い目・えり・ポケット)の形(シェイプキー)にし、骨の向きで動かす。warp(物)=最後に体格を写す関数(B)。革と固い部品には付けない"""
    from mathutils.kdtree import KDTree
    T = {}; maps = warp; done = {}
    for ob in sorted(obs, key=lambda o: o.name in SEAT):        # 縫い目は、のせる布が決まってから
        warp = maps(ob) if maps else None
        h = ob.name if ob.name in FLEX else ob.get("_host"); mt = ob.data.materials[0].name if ob.type == "MESH" and ob.data.materials else ""; P = co(ob)
        if ob.name not in HANG and (h not in FLEX or ob.get("_rigid") or "leather" in mt or mt in ("A_tan", "A_lthread")): warp and setco(ob, warp(P)); continue
        if ob.name not in HANG and h not in T: kd = KDTree(len(FLEX[h][0])); [kd.insert(p, i) for i, p in enumerate(FLEX[h][0])]; kd.balance(); T[h] = kd
        J = np.zeros((len(P), 3), int); W = np.ones((len(P), 3))
        for i, p in enumerate(() if ob.name in HANG else P):
            for c, (_, k, r) in enumerate(T[h].find_n(p, 3)): J[i, c], W[i, c] = k, 1 / (r + 1e-5)
        W /= W.sum(1, keepdims=True); B = warp(P) if warp else P; K = [(g, g, d) for g, d in HANG[ob.name]] if ob.name in HANG else [(n, g, (d[J] * W[..., None]).sum(1)) for n, g, d in FLEX[h][1]]
        if ob.name in SEAT: hs = [done[n] for n in SEAT[ob.name]]; P, K, J, W = seat(ob.name, P, hs); follow(ob, hs, J, W); B = P
        K = [k for k in K if np.abs(k[2]).max() > 2e-4]; setco(ob, B); done[ob.name] = (ob, B, {n: (g, d) for n, g, d in K})
        if not K: continue
        ob.shape_key_add(name="Basis")
        for n, g, d in K:
            k = ob.shape_key_add(name=n, from_mix=False); k.data.foreach_set("co", np.asarray(warp(P + d) if warp else P + d, "f4").ravel()); k.slider_min, k.slider_max = 0., 1.; k.value = 1. if g is None else 0.
            if g is None: continue
            drive(k.driver_add("value").driver, g, arm)
    FLEX.clear(); HANG.clear(); SEAT.clear()


def boxes(P, lst, kind="T", s=0):
    """服の上の四角い範囲 [(角度1,角度2,高さ1,高さ2)] の中=1。calm に使う"""
    a = np.abs(P[:, 0]); th = np.arctan2(a if kind == "T" else a - .093, .005 - P[:, 1]); w = np.zeros(len(P)); sm = rig.sm
    for t0, t1, h0, h1 in lst: w = np.maximum(w, sm((th - t0) / .10 + 1) * sm((t1 - th) / .10 + 1) * sm((P[:, 2] - h0) / .015 + 1) * sm((h1 - P[:, 2]) / .015 + 1))
    return w


def tree(ob): me = ob.data; return BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])


def wrap(bvh, th, h, off=0., kind="T", s=1, full=False):
    """角度と高さから服の表面の点へ。T=胴 L=脚 A=腕(th=上から前へ回る角度、h=x)"""
    c, d = ((Vector((0, .005, h)), Vector((s * math.sin(th), -math.cos(th), 0))) if kind == "T" else (Vector((s * .093, .005, h)), Vector((s * math.sin(th), -math.cos(th), 0))) if kind == "L"
            else (Vector((s * h, .008, 1.44)), Vector((0, -math.sin(th), math.cos(th)))))
    # 脚と胸は内側から外へ当てる(となりの脚や袖に当たらないように)
    p, n, _, _ = bvh.ray_cast(c, d, .4) if kind == "L" or kind == "T" and h > 1.05 else bvh.ray_cast(c + d * .6, -d, .6)
    if p is None: p, n, _, _ = bvh.find_nearest(c + d * .2)
    if n.dot(d) < 0: n = -n
    p = p + n * off; return (np.array(p), np.array(n)) if full else np.array(p)


def quad(a, b, c, d, nu=8, nv=8):
    """4すみ(角度,高さ) 左上a 右上b 右下c 左下d → 格子 [nv+1][nu+1]"""
    a, b, c, d = (np.array(p, float) for p in (a, b, c, d)); return [[(a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v for u in np.linspace(0, 1, nu + 1)] for v in np.linspace(0, 1, nv + 1)]


def grid(name, G, mt, t=.0012, level=1, inner=None):
    """点の格子 [行][列][3] を面にする"""
    G = np.asarray(G, float); n, m = G.shape[:2]; F = [(i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j) for i in range(n - 1) for j in range(m - 1)]
    u = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1); v = np.concatenate([np.zeros((1, m)), np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=2), 0)], 0)
    uv = np.stack([u[:, -1:] / 2 - u, -v], -1).reshape(-1, 2) + 3   # 表から見て鏡写しにしない(綾の向きが身頃と逆になり、重なりで杉綾に見える)
    if n * m < 1500: uv[np.array(F).ravel()] = flat(G.reshape(-1, 3), F, uv[np.array(F).ravel()], [0] * len(F))   # えりのように行ごとに長さがちがう布で、布目が斜めにずれていくのを防ぐ
    ob = sub(mesh(name, G.reshape(-1, 3), F, mt, uv), level)
    return thick(ob, t, inner) if t else ob


def patch(name, bvh, Q, mt, off=.0008, t=.0012, puff=0., open_top=False, kind="T", s=1, level=1, pw=6):
    """服の表面に布や革を貼る。puff=中央のふくらみ。表が必ず外を向く"""
    G = []
    for i, row in enumerate(Q):
        v = i / (len(Q) - 1); r = []
        for j, (th, h) in enumerate(row):
            u = j / (len(row) - 1); k = (1 - abs(2 * u - 1) ** pw) * ((1 - v ** pw) if open_top else (1 - abs(2 * v - 1) ** pw)); r.append(wrap(bvh, th, h, off + puff * k, kind, s))
        G.append(r)
    G = np.array(G); i, j = len(G) // 2, len(G[0]) // 2; n = np.cross(G[i, j] - G[i, j - 1], G[i - 1, j] - G[i, j]); _, o = wrap(bvh, *Q[i][j], 0, kind, s, True)
    if n @ o > 0: G = G[:, ::-1]                               # grid()の面は 列×行 の逆向き
    return grid(name, G, mt, t, level)


def smooth(pts, n):
    """点の列をなめらかにつなぎ、n 点に分ける"""
    p = np.array(pts, float); e = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); x = np.linspace(0, 1, n) * (len(p) - 1); i = np.minimum(x.astype(int), len(p) - 2); f = (x - i)[:, None]; a, b, c, d = e[i], e[i + 1], e[i + 2], e[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


def path(bvh, pts, n=24, off=.001, kind="T", s=1, sharp=False):
    """(角度,高さ)の折れ線をなめらかに n 点へ分け、表面に落とす"""
    p = np.array(pts, float); k = np.linspace(0, 1, len(p)); u = np.linspace(0, 1, n); q = smooth(p, n) if len(p) > 2 and not sharp else np.stack([np.interp(u, k, p[:, i]) for i in (0, 1)], 1)
    return np.array([wrap(bvh, a, b, off, kind, s) for a, b in q])


def tubes(name, paths, r, mt, seg=6, cap=True, closed=False):
    """折れ線の列を、丸い断面のひもにする。r は数か、点ごとの太さの列"""
    V, F = [], []
    for P in paths:
        P = np.asarray(P, float); n = len(P); T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12; R = np.broadcast_to(np.asarray(r, float), (n,))
        a = np.cross(T[0], (0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)); b0 = len(V)
        for i in range(n):
            a = a - T[i] * (a @ T[i]); a /= np.linalg.norm(a) + 1e-12; c = np.cross(T[i], a); V += [P[i] + R[i] * (a * math.cos(k * 2 * math.pi / seg) + c * math.sin(k * 2 * math.pi / seg)) for k in range(seg)]
        for i in range(n if closed else n - 1): F += [(b0 + i * seg + k, b0 + i * seg + (k + 1) % seg, b0 + (i + 1) % n * seg + (k + 1) % seg, b0 + (i + 1) % n * seg + k) for k in range(seg)]
        if cap and not closed: F += [tuple(b0 + k for k in range(seg))[::-1], tuple(b0 + (n - 1) * seg + k for k in range(seg))]
    RING[name] = (seg, float(np.max(r)))
    return mesh(name, V, F, mt, np.asarray(V)[:, [0, 2]])


def dashes(name, paths, r, mt, step=.0045, ln=.0030):
    """縫い目・ファスナーの歯。道に沿って短い粒を並べる"""
    out = []
    for P in paths:
        P = np.asarray(P, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); at = lambda x: np.array([np.interp(x, s, P[:, i]) for i in range(3)])
        out += [np.array([at(x), at(x + ln)]) for x in np.arange(0, s[-1] - ln, step)]
    return tubes(name, out, r, mt, seg=5)


def lathe(name, prof, p, n, mt, seg=28, ring=False):
    """回転体。prof=[(半径, 高さ)]、p=中心、n=軸"""
    q = Vector(n).to_track_quat("Z", "Y").to_matrix(); V, F = [], []
    for r, h in prof: V += [np.array(Vector(p) + q @ Vector((r * math.cos(a), r * math.sin(a), h))) for a in np.arange(seg) * 2 * math.pi / seg]
    for i in range(len(prof) - 1): F += [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k) for k in range(seg)]
    F += [((len(prof) - 1) * seg + k, (len(prof) - 1) * seg + (k + 1) % seg, (k + 1) % seg, k) for k in range(seg)] if ring else [tuple(range(seg))[::-1], tuple((len(prof) - 1) * seg + k for k in range(seg))]; ob = mesh(name, V, F, mt, np.asarray(V)[:, [0, 2]]); ob.data.set_sharp_from_angle(angle=math.radians(50)); return ob


def knob(name, p, n, r, h, mt): return lathe(name, [(r * .80, -.001), (r, h * .25), (r, h * .7), (r * .88, h), (r * .70, h * .92), (r * .15, h * .80)], p, n, mt)


def button(name, p, n, r, h, mt, hole):
    """ふちが高く、中に4つ穴があるボタン。→ [本体, 穴]"""
    a = np.asarray(n, float); a = a / np.linalg.norm(a); u = np.cross(a, (0, 0, 1.)); u /= np.linalg.norm(u); v = np.cross(a, u); q = np.asarray(p, float) + a * h * .62
    return [lathe(name, [(r * .90, -.001), (r, h * .30), (r, h * .75), (r * .94, h), (r * .82, h), (r * .72, h * .62), (r * .05, h * .58)], p, n, mt), tubes(name + "_h", [[q + (u * i + v * j) * r * .21 - a * .0004, q + (u * i + v * j) * r * .21 + a * .0003] for i in (1, -1) for j in (1, -1)], r * .11, hole, 8)]


def box(name, size, p, rot, mt, bevel=.0012):
    """角を丸めた直方体。rot=3x3 か Euler の組"""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.); bmesh.ops.scale(bm, vec=size, verts=bm.verts); bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=3, profile=.5, affect="EDGES")
    R = rot if isinstance(rot, Matrix) else Matrix.Rotation(rot[2], 3, "Z") @ Matrix.Rotation(rot[1], 3, "Y") @ Matrix.Rotation(rot[0], 3, "X"); bm.verts.index_update()
    V = [np.array(R @ v.co + Vector(p)) for v in bm.verts]; F = [[v.index for v in f.verts] for f in bm.faces]; bm.free(); ob = mesh(name, V, F, mt, np.asarray(V)[:, [0, 2]]); ob.data.set_sharp_from_angle(angle=math.radians(40)); return ob


def band(name, prof, sec, mt, axis="x", c=(0, .006, 1.436), s=1, seg=36, wob=0., level=1):
    """腕や脚に巻く帯(袖の折り返し・裾の折り返し)。prof=[(軸の位置, 外への厚み)]の閉じた断面、sec=(上/前, 下/後ろ, 横)の半径"""
    V, F, n = [], [], len(prof)
    for i, (x, dr) in enumerate(prof):
        for k in range(seg):
            a = k * 2 * math.pi / seg; ca, sa = math.cos(a), math.sin(a); w = dr + wob * noise.noise(Vector((ca * 2, sa * 2 + s * 5, x * 30)))
            if axis == "x": V.append((s * x, c[1] - (sec[2] + w) * math.copysign(abs(sa) ** .95, sa), c[2] + ((sec[0] if ca > 0 else sec[1]) + w) * math.copysign(abs(ca) ** .95, ca)))
            else: V.append((s * c[0] + (sec[2] + w) * math.copysign(abs(sa) ** .92, sa), c[1] - ((sec[0] if ca > 0 else sec[1]) + w) * math.copysign(abs(ca) ** .92, ca), x))
    F = [(i * seg + k, i * seg + (k + 1) % seg, (i + 1) % n * seg + (k + 1) % seg, (i + 1) % n * seg + k) for i in range(n) for k in range(seg)]
    uv = [(j / seg * .36, V[i][0] if axis == "x" else V[i][2]) for f in F for i, j in zip(f, (f[0] % seg, f[0] % seg + 1, f[0] % seg + 1, f[0] % seg))]      # 輪のつなぎ目の面だけ布目が1周ぶん縮まないように、角ごとに持つ
    return fix(sub(mesh(name, V, F, mt, uv), level))


def fix(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free(); ob.data.update(); return ob


def collar(name, ring, prof, mt, lay=None, t=.0016, n=40, level=1, lift=.003, hug=None):
    """えり。ring(u)=首回りの点と外向き(u:0=左前 → 1=右前)、prof(u)=[(外へ, 上へ)]。lay=この面より下に沈ませない。hug(u)=0～1: 折り返しを面に寝かせる割合(面に直角に測る)"""
    G = []
    for u in np.linspace(0, 1, n + 1):
        p, o = (np.array(q, float) for q in ring(u)); col = []
        for k, (a, b) in enumerate(prof(u)):
            q = p + o * a + np.array((0, 0, b))
            if hug and k > 2:
                h, nn, _, _ = lay.find_nearest(Vector(q)); h, nn = np.array(h), np.array(nn); d = (q - h) @ nn; q = q + nn * ((lift - d) * (1 if d < lift else hug(u) * min(1, (k - 2) / 2)))
            elif lay and k > 2:
                h, nn, _, _ = lay.ray_cast(Vector((q[0], q[1], q[2] + .25)), Vector((0, 0, -1)), .5)
                if h is not None and q[2] < h.z + lift: q[2] = h.z + lift
            col.append(q)
        G.append(col)
    return grid(name, np.array(G), mt, t, level)


def sole(name, s, out, zs, mt, lug=0., n=96, rim=.0015, heel=0., spring=0.):
    """靴底。out=[(y, 内側x, 外側x)](足の中心からの幅)、zs=(下, 上)。heel=かかと側を厚くする量、spring=つま先の反り"""
    o = np.array(out, float); y = np.linspace(0, 1, n // 2 + 1); k = np.linspace(0, 1, len(o)); g = (1 - np.cos(np.pi * y)) / 2; yy, a, b = (np.interp(g, k, o[:, i]) for i in range(3))
    R = np.concatenate([np.stack([b, yy], 1), np.stack([a, yy], 1)[::-1][1:-1]]); c = np.array((0, R[:, 1].mean())); V, F = [], []; m = len(R)
    for z, d, l in ((zs[0], -.0040, 1), (zs[0] + .0008, -.0015, 1), (zs[0] + .0032, 0, 1), (zs[0] + (zs[1] - zs[0]) * .55, 0, 1), (zs[0] + (zs[1] - zs[0]) * .62, rim, 0), (zs[1] - .0025, rim, 0), (zs[1] - .0007, rim - .0008, 0), (zs[1], rim - .0025, 0)):
        for i, q in enumerate(R):
            e = q - c; e /= np.linalg.norm(e); w = d - lug * l * (i % 6 < 3); f = (z - zs[0]) / (zs[1] - zs[0]); V.append((s * (.0975 + q[0] + e[0] * w), q[1] + e[1] * w, z + f * heel * rig.sm((q[1] + .03) / .05) + (1 - f) * spring * rig.sm((R[:, 1].min() + .055 - q[1]) / .055)))
    F = [(r * m + i, r * m + (i + 1) % m, (r + 1) * m + (i + 1) % m, (r + 1) * m + i) for r in range(7) for i in range(m)] + [tuple(range(m)), tuple(7 * m + i for i in range(m))]
    ob = fix(mesh(name, V, F, mt, np.asarray(V)[:, :2])); ob.data.set_sharp_from_angle(angle=math.radians(35)); return ob


def unfold(P, F, d, **k): return folder(P, F)(d, **k)


def folder(P, F):
    """折り重なりを取る関数を作る(面のつながりは1度だけ調べる)"""
    T = np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)]); e = np.array([(f[i - 1], f[i]) for f in F for i in range(len(f))]); e = np.concatenate([e, e[:, ::-1]]); deg = np.bincount(e[:, 0], minlength=len(P))[:, None]
    def nm(X): q = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-15)
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1) @ (len(P), 1); k = np.tile(np.arange(len(T)), 3)[np.argsort(E, kind="stable")]; E = np.sort(E); q = np.nonzero(E[1:] == E[:-1])[0]; a, b = k[q], k[q + 1]; n0 = nm(P); flat = (n0[a] * n0[b]).sum(1) > .9; avg = lambda x: np.stack([np.bincount(e[:, 0], x[e[:, 1], k], len(P)) for k in range(x.shape[1])], 1) / deg
    def run(d, lim=.60, crease=.80, n=80):
        """布のずれ d で折り重なった面のまわりだけ、ずれをならして弱める。なだらかなしわは変えない。面が元の向きから倒れた(cos<lim)か、平らだった隣どうしが鋭く折れた(cos<crease)所が対象"""
        d = d.copy(); c0 = None
        for i in range(n):
            N = nm(P + d); bad = (n0 * N).sum(1) < lim; q = flat & ((N[a] * N[b]).sum(1) < crease); bad[a[q]] = bad[b[q]] = True; c0 = bad.sum() if c0 is None else c0
            if not bad.any(): break
            w = np.zeros((len(P), 1)); w[T[bad].ravel()] = 1
            for _ in range(3): w = np.maximum(w, avg(w))
            d += (.94 * avg(d) - d) * w
        print("@折り重なり 面", len(T), "初め", int(c0), "→", int(bad.sum()), "回数", i); return d
    return run


def drape(ob, arm, m, pose, pin, grow=.03, frames=46, limit=.030, stiff=8., calm=None, low=.3, flat=False):
    """布の計算でしわを作る。腕を下ろした姿勢で垂らし、出たずれだけをTポーズへ戻して形に焼き込む。pin(P)=留める強さ0〜1、calm(P)=しわを残す割合(ポケットの下などは平らに)。大きなずれは low 倍に弱めて元の輪郭を守る"""
    sc = bpy.context.scene; me = bpy.data.meshes.new("col"); me.from_pydata(m["V"].tolist(), [], m["F"]); bd = bpy.data.objects.new("col", me); sc.collection.objects.link(bd); sub(bd, 1); rig.skin(bd, arm, m); bd.modifiers.new("c", "COLLISION"); bd.collision.thickness_outer = .004; bd.collision.cloth_friction = 12
    rig.skin(ob, arm, m, hand=False); P0 = co(ob); n = len(P0); nm = [g.name for g in ob.vertex_groups if g.name in arm.data.bones]; M = np.zeros((n, len(nm)))
    for v in ob.data.vertices:
        for g in v.groups:
                if g.group < len(nm): M[v.index, g.group] = g.weight
    pn = np.clip(pin(P0), 0, 1); vg = ob.vertex_groups.new(name="pin"); [vg.add([int(i)], float(pn[i]), "REPLACE") for i in np.nonzero(pn > .002)[0]]
    PB = arm.pose.bones
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix(); pb.keyframe_insert("rotation_quaternion", frame=1)
    pose(); [pb.keyframe_insert("rotation_quaternion", frame=16) for pb in PB]
    c = ob.modifiers.new("cloth", "CLOTH"); s = c.settings; s.quality = 8; s.mass = .25; s.tension_stiffness = s.compression_stiffness = stiff; s.shear_stiffness = stiff * .4; s.bending_stiffness = .25; s.air_damping = 2.; s.vertex_group_mass = "pin"; s.pin_stiffness = 6.; s.shrink_min = -grow; c.collision_settings.distance_min = .003; c.collision_settings.collision_quality = 3; c.point_cache.frame_start, c.point_cache.frame_end = 1, frames
    for f in range(1, frames + 1): sc.frame_set(f)
    def ev(): e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); a = np.empty(len(q.vertices) * 3); q.vertices.foreach_get("co", a); e.to_mesh_clear(); return a.reshape(-1, 3)
    A = ev(); c.show_viewport = False; bpy.context.view_layer.update(); D = A - ev(); R = np.zeros((n, 3, 3))
    for j, k in enumerate(nm): R += M[:, j, None, None] * np.array((PB[k].matrix @ PB[k].bone.matrix_local.inverted()).to_3x3())
    u, _, vt = np.linalg.svd(R); R = u @ vt; d = np.einsum("nji,nj->ni", R, D); e = np.array([x.vertices[:] for x in ob.data.edges]); deg = np.bincount(e.ravel(), minlength=n)[:, None]; b = d.copy()
    for _ in range(60): a = np.zeros_like(b); np.add.at(a, e[:, 0], b[e[:, 1]]); np.add.at(a, e[:, 1], b[e[:, 0]]); b = .4 * b + .6 * a / deg
    d = (d - b * (1 - low)) * (calm(P0)[:, None] if calm else 1); L = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, limit / (L + 1e-9)); print("@布", ob.name, n, "ずれ mm 平均", round(1000 * float(L.mean()), 1), "最大", round(1000 * float(L.max()), 1))
    if flat: d = unfold(P0, [p.vertices[:] for p in ob.data.polygons], d)                  # 布どうしの当たりは計算していないので、重なった所を開く
    ob.modifiers.clear(); ob.vertex_groups.clear(); ob.parent = None; setco(ob, P0 + d); arm.animation_data_clear(); sc.frame_set(1); bpy.data.objects.remove(bd)
    for pb in PB: pb.matrix_basis = Matrix()
    bpy.context.view_layer.update(); return ob


# ---- 骨につなぐ
def W(ob): return ob["_w"]
HOST = {}


def bind(ob, arm, m, host=None, rigid=None, hand=False, at=None):
    """host=この服と同じ動き(いちばん近い点の重み)、rigid=この点の重みで固い物として動く、at=点の列→点の列(重みを取る場所をずらす)"""
    ob["_host"] = host.name if host else ob.name; ob["_rigid"] = int(rigid is not None)
    if host is None and rigid is None:
        rig.skin(ob, arm, m, hand=hand); nm = [g.name for g in ob.vertex_groups if g.name in arm.data.bones]; M = np.zeros((len(ob.data.vertices), len(nm)))
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group < len(nm): M[v.index, g.group] = g.weight
        from mathutils.kdtree import KDTree
        P = co(ob); kd = KDTree(len(P)); [kd.insert(p, i) for i, p in enumerate(P)]; kd.balance(); HOST[ob.name] = (kd, M, nm); return ob
    kd, M, nm = HOST[host.name]; P = np.array(rigid, float)[None] if rigid is not None else co(ob); P = at(P) if at else P; A = np.zeros((len(P), len(nm)))
    for i, p in enumerate(P):
        q = kd.find_n(p, 4)
        if p[2] < .78 and p[2] > .15 and abs(p[0]) < .30: q = [x for x in q if x[0][0] * p[0] > 0] or q   # 反対の脚の重みを拾わない
        w = np.array([1 / (d + 1e-4) for _, _, d in q]); A[i] = (w[:, None] * M[[j for _, j, _ in q]]).sum(0) / w.sum()
    A[A < 2e-3] = 0; A /= A.sum(1, keepdims=True); n = len(ob.data.vertices)
    for j, k in enumerate(nm):
        if not A[:, j].any(): continue
        g = ob.vertex_groups.new(name=k)
        if rigid is not None: g.add(range(n), float(A[0, j]), "REPLACE")
        else: [g.add([int(i)], float(A[i, j]), "REPLACE") for i in np.nonzero(A[:, j])[0]]
    rig.hook(ob, arm, m, P if rigid is None else np.repeat(P, n, 0)); return ob


def skin_mat(rgb=(164, 120, 98)):
    """仮の肌。顔の担当の肌ができたら差し替える"""
    m = mat("skin_tmp", rgb, .58, .0011, .00008, .07, spec=.35); b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); N, L = m.node_tree.nodes, m.node_tree.links; k = b.inputs["Base Color"].links[0].from_socket; at = N.new("ShaderNodeVertexColor"); at.layer_name = "tint"; sp = N.new("ShaderNodeSeparateColor"); L.new(at.outputs[0], sp.inputs[0])
    for i, (c, w) in enumerate((((188, 96, 80), .42), ((96, 58, 44), .55), ((118, 112, 104), .30))):   # 関節の赤み・しわの暗さ・血管
        mu = N.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; L.new(sp.outputs[i], mu.inputs[0]); mu.inputs[1].default_value = w; x = N.new("ShaderNodeMix"); x.data_type = "RGBA"; L.new(mu.outputs[0], x.inputs[0]); L.new(k, x.inputs[6]); x.inputs[7].default_value = lin(c); k = x.outputs[2]
    L.new(k, b.inputs["Base Color"]); b.inputs["Subsurface Weight"].default_value = .12; b.inputs["Subsurface Radius"].default_value = (.01, .004, .002); b.inputs["Subsurface Scale"].default_value = 1.; return m


def _lines(Q, lst, w):
    """xy平面の折れ線の列からの近さ 0〜1"""
    o = np.zeros(len(Q))
    for L in lst:
        for a, b in zip(L, L[1:]): a, b = np.array(a), np.array(b); ab = b - a; t = np.clip((Q - a) @ ab / (ab @ ab), 0, 1); o = np.maximum(o, np.exp(-(((Q - a - t[:, None] * ab) ** 2).sum(1)) / w ** 2))
    return o


VEIN = [[(.742, .004), (.758, -.002), (.775, -.006), (.790, -.004), (.803, -.010)], [(.775, -.006), (.788, .004), (.802, .009)], [(.736, .014), (.755, .017), (.772, .018), (.790, .024), (.803, .026)], [(.772, .018), (.784, .012), (.788, .004)],
        [(.742, .004), (.715, .010), (.690, .020), (.655, .018), (.620, .010), (.580, .014), (.535, .022)], [(.690, .020), (.660, .030), (.620, .034), (.570, .040), (.520, .038)], [(.736, -.014), (.700, -.016), (.665, -.022), (.620, -.026), (.570, -.034), (.510, -.034)]]
VEIN_IN = [[(.725, -.004), (.690, .002), (.650, -.002), (.600, .006), (.545, -.008), (.500, -.004)], [(.650, -.002), (.610, -.016), (.560, -.022)]]


def arm_detail(ob, m):
    """前腕と手の細部: 血管・手の甲の筋・関節のしわ・手のひらの線。色むらは点の色 tint(赤み, 暗さ, 青み)へ"""
    P, N = co(ob), nrm(ob); a = np.abs(P[:, 0]); Q = np.stack([a, P[:, 1]], 1); up, dn = rig.sm((N[:, 2] - .1) / .4), rig.sm((-N[:, 2] - .1) / .4); d = np.zeros(len(P)); red, dark = np.zeros(len(P)), np.zeros(len(P)); FI = m["FINGERS"]
    v = _lines(Q, VEIN, .0022) * up + .7 * _lines(Q, VEIN_IN, .0020) * dn; v = v * (a > .49); d += .00085 * v; ten = np.zeros(len(P))
    for f in rig.NF:
        b, t = np.array(FI[f][0]), np.array(FI[f][1]); ab = t - b; L = np.linalg.norm(ab); e = ab / L; q = np.stack([a, P[:, 1], P[:, 2]], 1) - b; u = q @ e / L; r = np.linalg.norm(q - (q @ e)[:, None] * e, axis=1); on = (r < (.022 if f == "thumb" else .0125)) & (u > -.12) & (u < 1.05)
        if f != "thumb": ten = np.maximum(ten, _lines(Q, [[(.748, .004 + (b[1] - .004) * .30), (.790, .004 + (b[1] - .004) * .75), (b[0] - .004, b[1])]], .0030)); k = np.exp(-(np.linalg.norm(q + (.004, 0, 0), axis=1) / .012) ** 2) * up; d += .0016 * k; red = np.maximum(red, .8 * k)
        for c, h, n in ((rig.CUT[f][1], 1., 3), (rig.CUT[f][2], .75, 2)):   # 指の関節: 甲側は横じわ、手のひら側は1本の折り目
            x = (u - c) * L; g = sum(np.exp(-((x - o) / .00075) ** 2) for o in np.linspace(-.0022, .0022, n) * (1 if n > 1 else 0)) * on * up; d -= .00030 * h * g; d += .0007 * h * np.exp(-(x / .005) ** 2) * on * up; g2 = np.exp(-(x / .0009) ** 2) * on * dn; d -= .0006 * g2; red = np.maximum(red, .32 * np.exp(-(x / .007) ** 2) * on * up); dark = np.maximum(dark, .5 * np.minimum(1, g) + .6 * g2)
        red = np.maximum(red, .55 * rig.sm((u - .72) / .2) * on)
    d += .0011 * ten * up * rig.sm((.806 - a) / .02); pl = _lines(Q, [[(.806, -.030), (.790, -.012), (.768, -.006), (.748, -.006)], [(.806, -.032), (.794, -.006), (.786, .022)], [(.812, .030), (.803, .010), (.810, -.012)]], .0013) * dn * (a > .74); d -= .0008 * pl; dark = np.maximum(dark, .5 * pl)
    wr = sum(np.exp(-((a - c - .0015 * np.sin(P[:, 1] * 90)) / .0009) ** 2) for c in (.733, .739)) * dn; d -= .0005 * wr; dark = np.maximum(dark, .4 * wr)
    d += np.array([.00035 * noise.noise(Vector(p * 70)) + .0009 * noise.noise(Vector(p * 22)) for p in P]) * rig.sm((a - .46) / .03); setco(ob, P + N * d[:, None])
    at = ob.data.color_attributes.new("tint", "FLOAT_COLOR", "POINT"); mot = np.array([noise.noise(Vector(p * 30)) for p in P]); at.data.foreach_set("color", np.stack([np.clip(red + .35 * np.maximum(mot, 0), 0, 1), np.clip(dark + .25 * np.maximum(-mot, 0), 0, 1), .8 * v, np.ones(len(P))], 1).ravel().astype("f4")); return ob


def nails(ob, m, mt):
    """爪: 指先の甲側の面をなぞる薄い板"""
    bv = tree(ob); V, F = [], []
    for s in (1, -1):
        for f in rig.NF:
            b, t = np.array(m["FINGERS"][f][0]), np.array(m["FINGERS"][f][1]); L = np.linalg.norm(t - b); e = (t - b) / L; up = np.array((0, 0, 1.)) if f != "thumb" else np.array((.35, -.35, .87)); sd = np.cross(up, e); sd /= np.linalg.norm(sd); up = np.cross(e, sd); hw, ln = (.0068, .0125) if f == "thumb" else (.0047 if f == "pinky" else .0056, .0100); n0 = len(V); nu, nv = 9, 8
            for j in range(nv):
                for i in range(nu):
                    x, y = 2 * i / (nu - 1) - 1, j / (nv - 1); w = hw * (1 - .28 * (1 - y) ** 3) * (1 - .10 * y ** 6); c = t - e * (.0015 + ln * (1 - y) * (1 - .18 * x * x) + .0012 * x * x * y) + sd * x * w; h, n, _, _ = bv.ray_cast(Vector((c + up * .02) * (s, 1, 1)), Vector(-up * (s, 1, 1)), .04); p = np.array(h) if h else c * (s, 1, 1)
                    V.append(p + up * (s, 1, 1) * (.00045 + .0004 * (1 - x ** 4) + .0004 * y ** 3))
            F += [(n0 + j * nu + i, n0 + j * nu + i + 1, n0 + (j + 1) * nu + i + 1, n0 + (j + 1) * nu + i) for j in range(nv - 1) for i in range(nu - 1)]
    o = fix(mesh("nails", V, F, mt, np.asarray(V)[:, :2])); return thick(o, .0005)


def hull(P):
    """外まわりの凸な輪郭(反時計回り)"""
    P = sorted(map(tuple, np.round(P, 6).tolist())); H = []
    for Q in (P, P[::-1]):
        h = []
        for p in dict.fromkeys(Q):
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(p)
        H += h[:-1]
    return np.array(H)


def outline(ob, s, z, grow, n=400):
    """靴の下側の輪郭を測って、底の形にする [(y, 内側x, 外側x)]。角が立たないよう、凸な輪郭を細かく刻む"""
    P = co(ob); H = hull((P[(P[:, 0] * s > 0) & (P[:, 2] < z)] * (s, 1, 1))[:, :2]); c = H.mean(0); e = H - c; H = c + e * (1 + grow / np.linalg.norm(e, axis=1))[:, None]
    A = H; B = np.roll(H, -1, 0); R = []
    for y in np.linspace(H[:, 1].max() - 1e-5, H[:, 1].min() + 1e-5, n): k = (A[:, 1] - y) * (B[:, 1] - y) < 0; x = A[k, 0] + (B[k, 0] - A[k, 0]) * (y - A[k, 1]) / (B[k, 1] - A[k, 1]); R.append((y, x.min() - .0975, x.max() - .0975))
    return R


def body_part(name, m, mt, keep):
    """素体のうち、服から出る所だけ(隠れた所は消して、突き抜けを無くす)"""
    ob = mesh(name, m["V"], m["F"], mt, m["V"][:, [0, 2]] + m["V"][:, [1]] * .7); sub(ob, 3); setco(ob, body.sculpt(co(ob), nrm(ob), m=m)); P = co(ob); bm = bmesh.new(); bm.from_mesh(ob.data); k = keep(P)
    bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not k[v.index]], context="VERTS"); bm.to_mesh(ob.data); bm.free(); ob.data.update(); return ob
