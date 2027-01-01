"""B の服: 燕尾服(裾は多節の骨)・ベスト・シャツ・蝶ネクタイ・手袋・スラックス・革靴。
素体の単位(身長1.80)で作り、骨組みごと SCALE 倍して188cmにする。細めの体は GIRTH。骨の名前・休止姿勢の比率は素体と同じ。"""
import bpy, math
import numpy as np
from mathutils import Matrix, Vector
import body, cloth as C
SCALE, GIRTH = 1.88 / 1.80, .86
S2 = (1, -1)
CT = [(1.000, .150, -.108, .096), (1.030, .150, -.108, .096), (1.056, .152, -.112, .098, 0, .034), (1.096, .150, -.112, .096, 0, .012), (1.140, .149, -.115, .096), (1.190, .153, -.121, .103), (1.240, .159, -.128, .111), (1.290, .165, -.132, .118), (1.325, .170, -.132, .121),
      (1.360, .172, -.127, .122), (1.405, .174, -.113, .120), (1.452, .177, -.088, .110, 0, .038), (1.490, .126, -.062, .096, 0, .024), (1.510, .080, -.052, .086, .018, .006)]
CS = [(.205, .053, .068, .063, .004), (.235, .054, .060, .059, .003), (.275, .051, .054, .055, .001), (.325, .048, .050, .051, -.001), (.375, .045, .047, .048, -.001), (.420, .044, .045, .046, .0), (.446, .0435, .045, .046, .001), (.465, .0430, .045, .046, .001), (.484, .0430, .045, .046, .001),
      (.515, .0425, .044, .046, 0), (.555, .0415, .043, .045, 0), (.605, .0405, .042, .044, 0), (.655, .0400, .041, .043, 0), (.700, .0395, .0405, .043, 0), (.716, .0395, .0405, .043, 0)]
VT = [(.960, .140, -.104, .100), (.980, .140, -.104, .100), (1.000, .138, -.104, .098), (1.040, .135, -.105, .092), (1.090, .133, -.107, .088), (1.150, .135, -.110, .090), (1.210, .142, -.117, .100), (1.290, .152, -.124, .110), (1.325, .156, -.125, .114), (1.360, .158, -.120, .114), (1.405, .158, -.106, .112), (1.447, .156, -.080, .102, 0, .024), (1.484, .114, -.054, .088, 0, .012), (1.504, .074, -.045, .078)]
SH = [(z, w - .006, f + .007, b - .005, *e) for z, w, f, b, *e in VT]
PT = [(.912, .156, -.098, .118), (.945, .158, -.098, .116), (.985, .150, -.099, .104), (1.030, .136, -.100, .088)] + body.TORSO[4:]
PL = [(.868, .089, .0785, -.097, .108), (.845, .089, .0800, -.096, .103), (.815, .089, .0810, -.095, .098), (.750, .089, .0790, -.091, .090), (.680, .089, .0750, -.087, .083), (.610, .089, .0680, -.081, .077), (.560, .089, .0620, -.077, .073), (.532, .089, .0600, -.075, .071), (.500, .089, .0580, -.073, .070),
      (.468, .089, .0565, -.070, .071), (.430, .089, .0560, -.067, .073), (.375, .089, .0560, -.064, .076), (.320, .089, .0560, -.061, .077), (.255, .089, .0560, -.058, .077), (.190, .089, .0560, -.056, .077), (.128, .089, .0560, -.056, .077), (.100, .092, .0345, -.020, .058)]
SL = body.LEG[:15] + [(.128, .092, .0390, -.022, .062), (.098, .092, .0395, -.028, .065)]
SF = [(.020, .070, 25, .0925, .0400, .046, .064), (-.018, .056, 62, .0945, .0415, .037, .046), (-.062, .043, 84, .0970, .0455, .033, .031), (-.110, .035, 90, .1000, .0485, .025, .023), (-.160, .031, 90, .1005, .0430, .020, .019), (-.203, .027, 90, .1005, .0290, .013, .014)]
SO = [(.082, 0, 0), (.074, -.022, .022), (.050, -.032, .032), (.005, -.031, .033), (-.045, -.034, .040), (-.095, -.044, .050), (-.135, -.045, .049), (-.175, -.036, .039), (-.208, -.019, .022), (-.224, 0, 0)]
OPEN = lambda z: float(np.interp(z, [1.05, 1.10, 1.23, 1.36, 1.46, 1.51], [.058, .050, .036, .046, .056, .060]))
VEE = lambda z: float(np.interp(z, [1.326, 1.36, 1.405, 1.447, 1.484, 1.51], [0, .022, .046, .062, .072, .078]))
# 裾: 鎖3本×左右(f=前わき s=横 b=後ろの割れ目)、各4節。u=前の端0 → 後ろの中央1
CH, NSEG, TOP = dict(f=.06, s=.46, b=.80), 4, 1.088
SLIT = .80


def tail(u, v, s=1, ragged=0.):
    """裾の面。u=周り v=下へ(0=腰 1=すそ)"""
    th = .86 + (math.pi - .86) * u; r = v ** .9; fl = .009 * v * math.cos(th * 7.) * (u < .97)
    x = (.1475 + .088 * r + fl) * math.sin(th) ** .85; c = math.cos(th); y = .002 - c * ((.110 + .050 * r if c > 0 else .0965 + .075 * r) + fl); return np.array((s * x, y, TOP + .012 * (1 - v) * math.sin(th) ** 4 - v * (TOP - .590) - ragged))


def bones(arm):
    """今ある骨はそのまま、裾の骨だけ足す"""
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode="EDIT"); E = arm.data.edit_bones
    for s, n in ((1, "L"), (-1, "R")):
        for k, u in CH.items():
            pr = E["hips"]
            for i in range(NSEG): b = E.new(f"tail_{k}{i + 1}.{n}"); b.head, b.tail = tail(u, i / NSEG, s), tail(u, (i + 1) / NSEG, s); b.parent = pr; b.align_roll(Vector((s, 0, 0))); pr = b
    bpy.ops.object.mode_set(mode="OBJECT")


def bind_tail(ob, arm, uv):
    """uv=[(u, v, 左右)] 点ごと。となりの鎖・となりの節へなめらかに配る"""
    ks = sorted(CH, key=CH.get); us = [CH[k] for k in ks]; G = {}
    for i, (u, v, s) in enumerate(uv):
        n, o = ("L", "R") if s > 0 else ("R", "L"); f = float(np.interp(u, us, [0, 1, 2])); a = min(int(f), 1); f -= a; f = f * f * (3 - 2 * f); col = {ks[a] + "." + n: 1 - f, ks[a + 1] + "." + n: f}
        if u > CH["b"]: q = .5 * (u - CH["b"]) / (1 - CH["b"]); col = {"b." + n: 1 - q, "b." + o: q}
        t = np.clip(v, 0, .9999) * NSEG - .5; j = int(math.floor(t)); g = t - j; top = float(np.clip(v / .06, 0, 1))
        for c, w in col.items():
            for jj, ww in ((j, 1 - g), (j + 1, g)): nm = f"tail_{c[0]}{min(max(jj, 0), NSEG - 1) + 1}{c[1:]}"; G.setdefault(nm, {}).setdefault(i, 0); G[nm][i] += w * ww * top
        G.setdefault("hips", {})[i] = 1 - top
    for nm, d in G.items(): g = ob.vertex_groups.new(name=nm); [g.add([i], w, "REPLACE") for i, w in d.items() if w > 1e-3]
    md = ob.modifiers.new("rig", "ARMATURE"); md.object = arm; md.use_deform_preserve_volume = True; ob.parent = arm; return ob


def panel(name, u0, u1, s, mt, inner, arm, rng, off=0., end=None, nu=40, nv=36, both=False):
    """裾の布1枚。すそは不ぞろいな三角に破る。both=左右にまたがる後ろの1枚"""
    U = np.linspace(u0, u1, nu + 1); S = np.full(nu + 1, s)
    if both: U = np.concatenate([np.linspace(u0, 1, nu // 2 + 1), np.linspace(1, u0, nu // 2 + 1)[1:]]); S = np.array([1] * (nu // 2) + [0] + [-1] * (nu // 2)); S[nu // 2] = 1
    k = [0]
    while k[-1] < nu: k.append(min(nu, k[-1] + int(rng.integers(1, 4))))
    z = np.array([(rng.uniform(.004, .022) if i % 2 else rng.uniform(.035, .075)) for i in range(len(k))]); cut = np.interp(np.arange(nu + 1), k, z) + rng.uniform(-.004, .004, nu + 1); cut = .060 - cut if end is None else np.full(nu + 1, end)
    G, Q = [], []
    for i in range(nv + 1):
        v = i / nv
        for u, a, c in zip(U, S, cut):
            vv = v * (1 + c / (TOP - .59) * v ** 3); p = tail(u, vv, a); d = np.array((p[0], p[1] * 1.3, 0)); d /= np.linalg.norm(d); G.append(p + d * off); Q.append((u, v, a))
    G = np.array(G).reshape(nv + 1, nu + 1, 3); flip = (s > 0) ^ both; i, j = nv // 2, nu // 2; n = np.cross(G[i, j] - G[i, j - 1], G[i - 1, j] - G[i, j]); ctr = np.array((0, 0, G[i, j][2]))
    if n @ (G[i, j] - ctr) > 0: G = G[:, ::-1]; Q = [Q[r * (nu + 1) + (nu - c)] for r in range(nv + 1) for c in range(nu + 1)]
    V = G.reshape(-1, 3); m = nu + 1; F = [(a * m + b, a * m + b + 1, (a + 1) * m + b + 1, (a + 1) * m + b) for a in range(nv) for b in range(nu)]; uv = [(math.atan2(p[0], -p[1]) % (2 * math.pi) * .165 + 5, 5 - .5 * q[1]) for p, q in zip(V, Q)]
    ob = C.mesh(name, V, F, mt, uv); N = len(V); C.thick(ob, .0016, inner); assert len(ob.data.vertices) == 2 * N; return bind_tail(ob, arm, Q + Q)


def swing(arm, st, dt=1 / 24, steps=4, wind=(0, 0, 0)):
    """裾の揺れ(毎コマ呼ぶ)。st={} を使い回す。腰に付いた鎖を、重さ・元の形へ戻る力・脚との当たりで動かし、裾の骨の姿勢を書く"""
    hp = arm.pose.bones["hips"]; H = hp.matrix.copy(); Hr = H @ hp.bone.matrix_local.inverted(); cap = []
    for n in "LR":
        for a, r0, r1 in (("thigh", .098, .080), ("shin", .078, .070)): b = arm.pose.bones[f"{a}.{n}"]; cap.append((np.array(b.head), np.array(b.tail), r0, r1))
    inv = arm.matrix_world.to_3x3().inverted(); g = np.array(inv @ Vector((0, 0, -1))); g = g / np.linalg.norm(g) * 9.8 / arm.scale[0]
    for n in "LR":
        for k in CH:
            B = [arm.pose.bones[f"tail_{k}{i + 1}.{n}"] for i in range(NSEG)]; r = [B[0].bone.head_local] + [b.bone.tail_local for b in B]; rest = np.array([Hr @ p for p in r]); ln = np.linalg.norm(np.diff(rest, axis=0), axis=1)
            P, O = st.get((k, n), (rest.copy(), rest.copy())); h = dt / steps
            for _ in range(steps):
                v = (P - O) * .965; O = P.copy(); P = P + v + (g + np.array(wind)) * h * h * .55; w = np.array([1, .22, .07, .035, .02])[:, None] * (.5 if steps > 1 else 1); P = P + (rest - P) * w; P[0] = rest[0]
                for _ in range(6):
                    for a, b, r0, r1 in cap:
                        ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1); d = P - a - t[:, None] * ab; L = np.linalg.norm(d, axis=1) + 1e-9; R = r0 + (r1 - r0) * t + .012; hit = L < R; P[hit] += (d * ((R - L) / L)[:, None])[hit]
                    P[0] = rest[0]
                    for i in range(NSEG): d = P[i + 1] - P[i]; P[i + 1] = P[i] + d * ln[i] / (np.linalg.norm(d) + 1e-9)
            st[(k, n)] = (P, O); par, pr = H, hp.bone.matrix_local
            for i, b in enumerate(B):
                M0 = Hr @ b.bone.matrix_local; q = (M0.to_3x3() @ Vector((0, 1, 0))).rotation_difference(Vector(P[i + 1] - P[i])); M = Matrix.Translation(Vector(P[i])) @ (q.to_matrix() @ M0.to_3x3().normalized()).to_4x4()
                b.matrix_basis = (par @ pr.inverted() @ b.bone.matrix_local).inverted() @ M; par, pr = M, b.bone.matrix_local


def build(arm, m):
    coat = C.mat("B_wool", (70, 19, 30), .9, .0013, .00022, .16, stripe=((150, 30, 46), .0330, .0026), sheen=.15); lin_ = C.mat("B_lining", (150, 16, 28), .42, .002, .00004, .06, sheen=.2); black = C.mat("B_black", (20, 20, 23), .9, .0012, .0002, .15, sheen=.06); vest = C.mat("B_vest", (23, 23, 27), .88, .0012, .00022, .18, sheen=.08)
    shirt = C.mat("B_shirt", (138, 24, 38), .8, .0009, .00012, .08, sheen=.08); cuff = C.mat("B_cuff", (172, 24, 36), .85, .0012, .0002, .10); sat = C.mat("B_bow", (16, 16, 19), .6, .0012, .00015, .1, sheen=.1); btn = C.mat("B_button", (20, 18, 20), .32, .004, .00001, .05, coat=.3); rbt = C.mat("B_rbutton", (150, 30, 44), .3, .004, .00001, .05, coat=.3)
    glove = C.mat("B_glove", (22, 21, 23), .42, .0016, .00012, .12, coat=.15); shoe = C.mat("B_shoe", (17, 16, 17), .26, .003, .00004, .08, coat=.5); sole = C.mat("B_sole", (20, 18, 17), .7); th = C.mat("B_thread", (44, 12, 20), .9); tb_ = C.mat("B_bthread", (38, 38, 42), .8)
    obs = []; add = lambda host, *o, rigid=None: [obs.append(C.bind(x, arm, m, host, rigid)) for x in o]
    F = lambda a, b, w, h: [((a[0] * s, *a[1:]), (b[0] * s, *b[1:]), w, h) for s in S2]
    # ---- 燕尾服の上
    cf = F((.20, -.05, 1.40), (.15, -.11, 1.37), .014, .003) + F((.28, .05, 1.41), (.36, -.05, 1.43), .013, .004) + F((.40, .05, 1.46), (.46, -.05, 1.43), .011, .005) + F((.43, .05, 1.42), (.49, -.04, 1.40), .010, .005) + F((.45, -.04, 1.47), (.52, .04, 1.44), .011, .004) + F((.58, .04, 1.42), (.66, -.04, 1.44), .012, .003) + F((.09, .10, 1.14), (.15, .04, 1.17), .014, .003) + F((.12, .11, 1.36), (.16, .08, 1.26), .016, .004) + F((.08, -.11, 1.13), (.15, -.03, 1.15), .013, .003)
    ct = C.garment("B_coat", body.build(TORSO=CT, ARM=CS, front=OPEN), coat, dict(T=(2, 13), A=(0, 14)), 3, lambda P, N: C.folds(P, N, cf, 2., .0012)); bv = C.tree(ct); C.bind(C.thick(ct, .0018), arm, m); obs.append(ct)
    ths = lambda x, z: math.asin(min(1, x / float(np.interp(z, [r[0] for r in CT], [r[1] for r in CT])))) ; W = lambda s, x, z, o=.0: C.wrap(bv, s * ths(x, z), z, o)
    for s in S2:
        # 下えり: 内側(前の端)→外側。上は尖った先(ピーク)
        vs = np.linspace(0, 1, 15); inn = lambda v: (float(np.interp(v, [0, .5, 1], [.036, .049, .060])), 1.228 + .262 * v); outp = [(.0385, 1.225), (.078, 1.318), (.112, 1.398), (.143, 1.470), (.150, 1.488)]; k = [0, .36, .68, .95, 1]
        rows = []
        for v in vs:
            a, b = np.array(inn(v)), np.array([np.interp(v, k, [p[i] for p in outp]) for i in (0, 1)]); rows.append([W(s, *(a * (1 - u) + b * u), .0038 + .0045 * math.sin(math.pi * min(1, u * 1.1)) * (1 - .6 * v)) for u in np.linspace(0, 1, 9)])
        G = np.array(rows); G = G[:, ::-1] if s < 0 else G; G = G[::-1]; add(ct, C.grid(f"B_lapel{s}", G, coat, .0022, 2))
        for z in (1.225, 1.085): p, n = C.wrap(bv, s * (ths(OPEN(z), z) + .10), z, .0022, full=True); add(ct, C.knob(f"B_cb{s}{z}", p, n, .0092, .0032, btn), rigid=p)
        for i in range(4): p, n = C.wrap(bv, -2.0, .640 + .017 * i, .0016, "A", s, True); add(ct, C.knob(f"B_sb{s}{i}", p, n, .0058, .0026, btn), rigid=p)
        p, n = C.wrap(bv, s * 2.66, 1.088, .0022, full=True); add(ct, C.knob(f"B_bb{s}", p, n, .0092, .0032, btn), rigid=p)
        add(ct, C.band(f"B_scuff{s}", [(.700, -.004), (.7355, -.0035), (.7375, -.0050), (.7355, -.0068), (.700, -.0068)], (.0395, .0405, .043), shirt, s=s), C.tubes(f"B_seam{s}", [C.path(bv, [(s * 2.45, 1.40), (s * 2.58, 1.28), (s * 2.68, 1.10)], 40, .0004), C.path(bv, [(-1.5, .22), (-1.6, .46), (-1.6, .71)], 60, .0004, "A", s)], .0007, th))
    add(ct, C.tubes("B_waistseam", [C.path(bv, [(t, 1.092 + .008 * math.sin(abs(t)) ** 4) for t in np.linspace(s * .9, s * 3.13, 9)], 50, .0004) for s in S2], .0008, th), C.tubes("B_backseam", [C.path(bv, [(math.pi, 1.49), (math.pi, 1.30), (math.pi, 1.09)], 40, .0004)], .0007, th), C.patch("B_welt", bv, C.quad((.62, 1.352), (.86, 1.360), (.86, 1.343), (.62, 1.335), 6, 2), coat, .0012, .0016))
    def ring(u, w=.081, f=.054, b=.086, z=1.512, drop=.030, a0=2.35):
        t = -a0 + 2 * a0 * u; c = math.cos(t); return (w * math.copysign(abs(math.sin(t)) ** .95, t), (b if c > 0 else f) * c + .001, z - drop * max(0, -c)), np.array((math.sin(t), c * .9, 0)) / math.hypot(math.sin(t), c * .9)
    def cprof(u): e = abs(2 * u - 1); h = .030 * (1 - .75 * e ** 3); d = .036 + .014 * e ** 3; return [(0, -.008), (-.004, h * .5), (-.003, h), (.002, h + .003), (.008, h * .85), (d * .6, h * .1), (d, -.026 - .006 * e)]
    add(ct, C.collar("B_collar", ring, cprof, coat, bv, .0020, 44, 2, .006))
    # ---- 燕尾服の裾(骨の鎖)
    rng = np.random.default_rng(5); bones(arm)
    for s in S2: obs.append(panel(f"B_tail{s}", 0, SLIT, s, coat, lin_, arm, rng)); obs.append(panel(f"B_inset{s}", SLIT - .09, SLIT + .09, s, lin_, lin_, arm, rng, -.014, -.040, 12, 30))
    obs.append(panel("B_tailback", SLIT + .006, 1, 1, coat, lin_, arm, rng, .0006, nu=28, both=True))
    # ---- ベスト
    def hem(P, N):
        P = C.folds(P, N, [((-.05, -.11, 1.14), (.06, -.11, 1.11), .012, .002), ((.05, -.11, 1.07), (-.04, -.11, 1.05), .012, .002)], 4., .0010); k = np.clip((1.06 - P[:, 2]) / .06, 0, 1) * (P[:, 1] < 0); P[:, 2] += k * (.014 - .046 * np.exp(-((abs(P[:, 0]) - .046) / .026) ** 2)); return P
    vs = C.garment("B_vest", body.build(TORSO=VT, front=VEE), vest, dict(T=(2, 12)), 3, hem); vb = C.tree(vs); C.bind(C.thick(vs, .0020), arm, m); obs.append(vs)
    add(vs, C.tubes("B_vedge", [C.path(vb, [(.085, 1.325), (.085, 1.2), (.085, 1.1), (.085, 1.03)], 40, .0012)], .0012, tb_)); [add(vs, C.knob(f"B_vb{i}", *C.wrap(vb, 0, z, .0022, full=True), .0068, .0030, btn), rigid=C.wrap(vb, 0, z)) for i, z in enumerate((1.290, 1.233, 1.173, 1.113, 1.055))]
    # ---- シャツ・えり・蝶ネクタイ
    sh = C.garment("B_shirt", body.build(TORSO=SH), shirt, dict(T=(6, 13)), 3, lambda P, N: C.folds(P, N, [], 5., .0010)); sb = C.tree(sh); C.bind(C.thick(sh, .0010), arm, m); obs.append(sh)
    add(sh, C.patch("B_placket", sb, C.quad((-.16, 1.475), (.16, 1.475), (.10, 1.30), (-.10, 1.30), 4, 10), shirt, .0006, .0012)); [add(sh, C.knob(f"B_shb{i}", *C.wrap(sb, 0, z, .0020, full=True), .0052, .0024, rbt), rigid=C.wrap(sb, 0, z)) for i, z in enumerate((1.425, 1.362))]
    def sring(u): t = -3.02 + 6.04 * u; c = math.cos(t); return (.0665 * math.copysign(abs(math.sin(t)) ** .95, t), (.078 if c > 0 else .058) * c + .002, 1.500 - .012 * max(0, -c)), np.array((math.sin(t), c * .9, 0)) / math.hypot(math.sin(t), c * .9)
    def sprof(u): e = abs(2 * u - 1); h = .050 - .006 * e ** 4; return [(.002, -.010), (0, h * .5), (-.003, h), (.0005, h + .0025), (.0045, h * .93), (.008, h * .55), (.013 + .008 * e ** 6, h * .18 - .020 * e ** 6)]
    add(sh, C.collar("B_scollar", sring, sprof, shirt, None, .0014, 44, 2))
    c = C.wrap(sb, 0, 1.480) + (0, -.022, .004); wing = []
    for s in S2:
        V = []
        for x in np.linspace(0, 1, 10):
            hh = .0085 + .0145 * x ** .8 - .002 * x ** 6; dd = .0075 + .004 * math.sin(math.pi * x) - .0045 * x ** 4
            V.append([c + (s * (.005 + .050 * x), .004 + .010 * x * x - dd * math.cos(a) * (1 + .25 * math.cos(3 * a) * (1 - x)), hh * math.copysign(abs(math.sin(a)) ** .7, math.sin(a))) for a in np.linspace(0, 2 * math.pi, 17)[:-1]])
        V = np.array(V); n = V.shape[1]; Q = V.reshape(-1, 3); fs = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(9) for k in range(n)] + [tuple(range(n)), tuple(9 * n + k for k in range(n))]; wing.append(C.sub(C.fix(C.mesh(f"B_bow{s}", Q, fs, sat, Q[:, [0, 2]])), 1))
    add(sh, *wing, C.box("B_bowknot", (.019, .018, .022), c + (0, -.002, 0), (0, 0, 0), sat, .006), rigid=c)
    # ---- スラックス
    pf = []
    for s in S2: pf += [((s * .03, -.09, .85), (s * .12, -.08, .82), .013, .003), ((s * .05, .06, .52), (s * .13, .05, .49), .012, .004), ((s * .04, -.06, .20), (s * .13, -.05, .175), .012, .005), ((s * .13, .05, .24), (s * .05, .06, .21), .012, .004), ((s * .04, .06, .46), (s * .13, .05, .44), .012, .003)]
    pt = C.garment("B_slacks", body.build(TORSO=PT, LEG=PL), black, dict(T=(0, 3), C=(0, 0), L=(0, 15)), 3, lambda P, N: C.folds(P, N, pf, 6., .0016)); pb = C.tree(pt); C.bind(C.thick(pt, .0014), arm, m); obs.append(pt)
    add(pt, C.tubes("B_crease", [C.path(pb, [(0, .80), (0, .5), (0, .18)], 60, .0002, "L", s) for s in S2] + [C.path(pb, [(0, 1.0), (0, .90)], 20, .0005)], .0009, black))
    for s in S2: add(pt, C.band(f"B_hem{s}", [(.118, -.001), (.1165, .0015), (.1185, .0042), (.150, .0052), (.178, .0050), (.181, .0032), (.179, .0015), (.150, .0012)], (.0575, .0775, .0565), cuff, "z", (.089, .002), s, 40, .002, 2))
    # ---- 革靴
    so = C.garment("B_shoes", body.build(LEG=SL, FOOT=SF, floor=.014, toe_tip=(.1005, -.218, .027)), shoe, dict(L=(15, 16), F=(0, 6)), 3, lambda P, N: C.folds(P, N, [((s * .06, -.095, .055), (s * .14, -.10, .05), .006, -.0015) for s in S2], 8., .0004)); bb = C.tree(so); C.bind(C.thick(so, .0016), arm, m); obs.append(so)
    def ray(x, y, s, o): p, n, _, _ = bb.ray_cast(Vector((s * x, y, .30)), Vector((0, 0, -1)), .4); p, n = (p, n) if p else bb.find_nearest(Vector((s * x, y, .06)))[:2]; return np.array(p) + np.array(n if n.z > 0 else -n) * o
    for s in S2:
        Y = np.linspace(-.032, -.078, 5); w = lambda i: .0125 - .0008 * i
        add(so, C.tubes(f"B_lace{s}", [[ray(.0965 + k * w(i), y, s, .0022) for k in np.linspace(-1, 1, 7)] for i, y in enumerate(Y)], .0016, sat, 6), C.sole(f"B_sole{s}", s, SO, (0, .0165), sole, 0), C.sole(f"B_heel{s}", s, [(.082, 0, 0), (.074, -.022, .022), (.050, -.032, .032), (.028, -.031, .032), (.022, -.029, .030), (.020, 0, 0)], (0, .034), sole, 0),
            C.tubes(f"B_cap{s}", [[ray(.0995 + .041 * math.sin(a), -.150 + .006 * math.cos(a), s, .0006) for a in np.linspace(-1.35, 1.35, 30)]], .0009, sole), C.tubes(f"B_facing{s}", [[ray(.0965 + k * (.016 - .002 * t), -.022 - .066 * t, s, .0006) for t in np.linspace(0, 1, 20)] for k in S2], .0008, sole))
    # ---- 手袋と肌
    from rig import skin
    mg = body.build(GIRTH); gl = C.body_part("B_gloves", mg, glove, lambda P: abs(P[:, 0]) > .705); C.setco(gl, C.co(gl) + C.nrm(gl) * .0013); C.thick(gl, .0012); skin(gl, arm, mg); obs.append(gl)
    gt = C.tree(gl); add_g = lambda o: obs.append(skin(o, arm, mg) or o); add_g(C.tubes("B_gloveribs", [[np.array(gt.ray_cast(Vector((s * x, y0 + (x - .77) * sp, 1.60)), Vector((0, 0, -1)), .4)[0] or (s * x, y0, 1.455)) + (0, 0, .0006) for x in np.linspace(.772, .812, 12)] for s in S2 for y0, sp in ((-.016, -.12), (.001, 0), (.018, .12))], .0011, glove))
    sk = C.body_part("B_body", mg, C.skin_mat((206, 190, 184)), lambda P: (P[:, 2] > 1.492) & (abs(P[:, 0]) < .09)); skin(sk, arm, mg); obs.append(sk)
    arm.scale = (SCALE,) * 3; return obs
