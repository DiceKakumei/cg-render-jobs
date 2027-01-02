"""A の服: 作業ジャケット・Tシャツ・工具ベルト・カーゴパンツ・安全靴。build(arm, m) で作って骨につなぐ。寸法は設定画 A(前・左・後ろ)を素体の単位で測ったもの"""
import bpy, math
import numpy as np
from mathutils import Vector
import body, cloth as C

# 高さ, 半幅, 前y, 後ろy, 前の下がり, 横の上がり(body.TORSO と同じ並び。腕は 9〜11段)
JK = [(.940, .180, -.130, .135), (.962, .180, -.130, .135), (.985, .181, -.134, .136, .020), (.992, .184, -.139, .140, .019), (1.028, .184, -.140, .141, .012), (1.046, .190, -.149, .148), (1.120, .189, -.153, .143),
      (1.210, .188, -.157, .140), (1.290, .190, -.157, .142), (1.345, .192, -.150, .145), (1.402, .190, -.133, .143), (1.452, .193, -.104, .130, 0, .046), (1.488, .128, -.074, .110, 0, .018), (1.508, .088, -.060, .094, .045, .008)]
SL = [(.205, .046, .080, .072, .004), (.235, .051, .072, .072, .003), (.275, .057, .066, .069, .002), (.325, .058, .062, .066, 0), (.375, .056, .060, .063, 0), (.420, .055, .059, .061, 0), (.446, .055, .059, .060, 0),
      (.465, .055, .060, .060, 0), (.484, .055, .060, .060, 0), (.506, .054, .058, .058, 0)] + body.ARM[10:]
PT = [(.912, .180, -.113, .139), (.945, .180, -.113, .137), (.985, .172, -.113, .121), (1.020, .163, -.113, .104)] + body.TORSO[4:]
PL = [(.868, .092, .0905, -.110, .125), (.845, .093, .0930, -.109, .120), (.815, .093, .0940, -.108, .114), (.750, .094, .0945, -.106, .106), (.680, .094, .0915, -.102, .099), (.610, .094, .0850, -.096, .092), (.560, .094, .0770, -.091, .086),
      (.532, .094, .0725, -.089, .083), (.500, .094, .0695, -.086, .081), (.468, .094, .0680, -.081, .084), (.430, .094, .0685, -.076, .090), (.375, .095, .0760, -.072, .097), (.318, .096, .0790, -.069, .101), (.270, .096, .0760, -.066, .098),
      (.243, .095, .0640, -.056, .086), (.226, .094, .0560, -.048, .078), (.100, .092, .0345, -.020, .058)]
TE = [(.940, .172, -.112, .128), (.955, .172, -.113, .126), (.970, .168, -.116, .118), (1.000, .163, -.120, .110), (1.060, .160, -.124, .104), (1.130, .162, -.127, .108), (1.190, .165, -.132, .113), (1.245, .170, -.138, .118), (1.300, .174, -.142, .124),
      (1.350, .174, -.137, .126), (1.402, .170, -.118, .124), (1.447, .160, -.091, .112, 0, .020), (1.478, .118, -.066, .095, .004, .012), (1.498, .078, -.054, .084, .016, .006)]
BL = body.LEG[:12] + [(.296, .092, .0575, -.033, .081), (.240, .092, .0560, -.031, .083), (.190, .092, .0525, -.030, .078), (.140, .092, .0500, -.033, .075), (.112, .092, .0505, -.040, .077)]
BF = [(.020, .080, 25, .0935, .0500, .060, .070), (-.018, .068, 62, .0955, .0520, .048, .050), (-.062, .058, 84, .0975, .0545, .043, .042), (-.110, .055, 90, .0995, .0600, .039, .036), (-.152, .054, 90, .1005, .0600, .038, .036), (-.184, .050, 90, .1005, .0500, .031, .030)]
SO = [(.090, 0, 0), (.083, -.024, .024), (.060, -.036, .036), (.010, -.036, .037), (-.040, -.038, .042), (-.090, -.048, .054), (-.135, -.050, .056), (-.170, -.041, .045), (-.194, -.024, .027), (-.208, 0, 0)]
OPEN = lambda z: float(np.interp(z, [.96, 1.05, 1.20, 1.36, 1.46, 1.51], [.094, .080, .056, .045, .054, .064]))
S2 = (1, -1)
sm = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


# ---- 安全靴の形
cap = lambda u: -.124 - .016 * np.sqrt(np.clip(1 - (u / .052) ** 2, 0, 1))         # つま先の切り替えの y(u=中心からの横)
ctr = lambda z: .020 + .40 * (z - .030)                          # かかとの当て革の前のふちの y


def boot_shape(P, N):
    """靴の面: 下側を靴底の輪郭までまっすぐ下ろし(素のままだと内へ丸まり、靴底が段になって見える)、切り替えの段と足首の折れじわを付ける"""
    P = P.copy(); q = np.column_stack([np.abs(P[:, 0]), P[:, 1]]); z = P[:, 2]; H = C.hull(q[z < .085]); A, B = H, np.roll(H, -1, 0); U = B - A
    t = np.clip(((q[:, None] - A) * U).sum(2) / (U * U).sum(1), 0, 1); E = A + U * t[..., None]; k = np.linalg.norm(q[:, None] - E, axis=2).argmin(1); E = E[np.arange(len(P)), k]; O = np.column_stack([U[k, 1] * np.sign(P[:, 0]), -U[k, 0], 0 * z]) / np.linalg.norm(U[k], axis=1)[:, None]
    z = z - np.maximum(z - .0243, 0) * sm((np.linalg.norm(q - E, axis=1) - .003) / .020) * (1 - sm((z - .050) / .030)); P[:, 2] = z   # かかとの裏の丸みは、広げずに靴底の中へ下げる(広げると面が折り重なる)
    g = (.97 * sm((z - .0242) / .0035) * (1 - sm((z - .035) / .044)))[:, None]; q = q + (E - q) * g; P[:, 0], P[:, 1] = np.sign(P[:, 0]) * q[:, 0], q[:, 1]; N = N * (1 - g) + O * g; N /= np.linalg.norm(N, axis=1, keepdims=True)   # 下ろした壁の向き
    y, u = P[:, 1], np.abs(P[:, 0]) - .0965; f = sm((np.maximum(-N[:, 1], N[:, 2]) - .25) / .2) * (y < 0) * sm((y + .142) / .004)
    d = .0018 * sm((cap(u) - y) / .003) + .0014 * sm((y - ctr(z)) / .003) * sm((.114 - z) / .003) + f * (.0014 * sm((.0265 - abs(u)) / .003) - .0026 * sm((.0075 - abs(u)) / .003))
    L = [((s * (.0965 - a), y0, h0), (s * (.0965 + b), y1, h1), w, h) for s in S2 for a, b, y0, h0, y1, h1, w, h in (
        (.050, .052, -.030, .116, -.034, .122, .0055, -.0042), (.048, .054, -.022, .134, -.026, .140, .0060, -.0040), (.050, .050, -.020, .152, -.016, .158, .0070, -.0030), (.046, .050, -.018, .176, -.022, .170, .0080, -.0024),
        (-.030, .052, -.098, .096, -.080, .070, .0060, -.0026), (.052, -.030, -.082, .070, -.098, .096, .0060, -.0026), (.040, .040, .070, .134, .070, .140, .0070, -.0030), (.042, .038, .072, .160, .072, .154, .0080, -.0026))]
    return P + (C.folds(P + N * d[:, None], N, L, 9., .0014) - P) * sm((z - .033) / .010)[:, None]   # 靴底に隠れる所は動かさない


def boot_sole(name, bo, s, mt, lth):
    """作業靴の底: 靴の輪郭から4mm外、つま先の反り、かかとの段、側面の浅い溝、境目の帯と縫い目"""
    o = np.array(C.outline(bo, s, .046, 0., 600)); K = 150; g = (1 - np.cos(np.pi * np.arange(K) / (K - 1))) / 2; yy, a, b = (np.interp(g, np.linspace(0, 1, len(o)), o[:, i]) for i in range(3)); R = np.concatenate([np.stack([b, yy], 1), np.stack([a, yy], 1)[::-1]]); m = len(R)
    for _ in range(6): R = .5 * R + .25 * (np.roll(R, 1, 0) + np.roll(R, -1, 0))
    T = np.roll(R, -2, 0) - np.roll(R, 2, 0); n = np.stack([T[:, 1], -T[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign((n * (R - R.mean(0))).sum()); R = R + .0040 * n; y = R[:, 1]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]); lug = .0015 * (arc % .019 < .0045)
    top = .0285 + .0060 * sm((y + .05) / .06); bot = .007 * sm((y.min() + .055 - y) / .055) + .0085 * sm((y + .062) / .030) * (y < .010); h = top - bot
    rows = [(bot, -.0030 - lug), (bot + .0010, -.0012 - lug), (bot + .0030, -lug), (bot + .46 * h, -lug), (bot + .48 * h, -.0014), (bot + .55 * h, -.0014), (bot + .57 * h, 0), (top - .0064, 0), (top - .0058, -.0014), (top - .0046, -.0014), (top - .0040, .0006), (top - .0007, .0006), (top, -.0002), (top, -.0090)]
    V = np.concatenate([np.column_stack([s * (.0975 + (R + n * np.broadcast_to(d, m)[:, None])[:, 0]), (R + n * np.broadcast_to(d, m)[:, None])[:, 1], z]) for z, d in rows])
    F = [(r * m + i, r * m + (i + 1) % m, (r + 1) * m + (i + 1) % m, (r + 1) * m + i) for r in range(len(rows) - 1) for i in range(m)] + [(i, i + 1, m - 2 - i, m - 1 - i) for i in range(m // 2 - 1)]
    assert abs(V[:, 2].min()) < 1e-6, "足の裏の高さが変わった"
    ob = C.fix(C.mesh(name, V, F, mt, np.column_stack([np.tile(arc, len(rows)), V[:, 2]]) + 5)); ob.data.set_sharp_from_angle(angle=math.radians(40)); w = R - .0019 * n
    return ob, C.dashes(name + "_st", [np.column_stack([s * (.0975 + w[:, 0]), w[:, 1], top + .0002])], .0008, lth, .0062, .0042)


def stand(arm):
    """しわを作るときの立ち姿(設定画と同じ開き)"""
    from mathutils import Matrix
    for n, d in (("shoulder", 3), ("upper_arm", 72), ("thigh", -3.4), ("foot", 3.4)):
        for s, k in (("L", 1), ("R", -1)): pb = arm.pose.bones[f"{n}.{s}"]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(d * k), 3, "Y") @ L).to_quaternion()


def build(arm, m):
    navy = C.mat("A_twill", (19, 23, 33), .88, .0011, .00028, .16, spec=.18); pipe = C.mat("A_copper", (168, 98, 72), .7, .0008, .0001); zipm = C.mat("A_zip", (120, 92, 70), .35, .004, .00002, .05, metal=1.)
    tee = C.mat("A_tee", (98, 101, 106), .92, .0016, .00018, .26, spec=.2); cargo = C.mat("A_cargo", (59, 55, 57), .92, .0012, .0003, .16, spec=.18, wear=((76, 71, 69), .25)); thread = C.mat("A_thread", (52, 50, 52), .9); nthread = C.mat("A_nthread", (60, 50, 52), .9)
    lea = C.mat("A_leather", (68, 37, 27), .62, .0024, .00024, .24, spec=.3, wear=((104, 62, 42), .42)); tan = C.mat("A_tan", (176, 104, 54), .55, .0024, .0002, .15); lth = C.mat("A_lthread", (186, 150, 112), .8); steel = C.mat("A_steel", (150, 150, 152), .32, .003, .00002, .06, metal=1.); dark = C.mat("A_dark", (40, 41, 44), .4, .003, .00002, .1, metal=1.)
    red = C.mat("A_red", (168, 26, 24), .42, .004, .00001, .03); blue = C.mat("A_blue", (32, 84, 160), .42, .004, .00001, .03); orange = C.mat("A_orange", (214, 92, 24), .42, .004, .00001, .03); tape = C.mat("A_tape", (206, 204, 198), .6, .004, .00001, .03)
    boot = C.mat("A_boot", (27, 25, 25), .74, .0030, .0003, .2, spec=.28, wear=((52, 47, 42), .20), mud=((88, 76, 60), .13)); rub = C.mat("A_sole", (31, 30, 29), .85, .003, .0002, .2, spec=.25, wear=((66, 60, 52), .15), mud=((88, 76, 60), .035)); lace = C.mat("A_lace", (24, 23, 24), .9, .001, .0002)
    obs = []; add = lambda host, *o, rigid=None: [obs.append(C.bind(x, arm, m, host, rigid)) for x in o]

    # ---- ジャケット
    F = lambda a, b, w, h: [((a[0] * s, *a[1:]), (b[0] * s, *b[1:]), w, h) for s in S2]
    jf = (F((.10, -.15, 1.10), (.19, -.05, 1.13), .016, .004) + F((.12, -.14, 1.07), (.185, .02, 1.06), .012, .004) + F((.17, -.10, 1.33), (.10, -.15, 1.25), .018, .004) + F((.06, .14, 1.08), (.18, .06, 1.12), .018, .005) + F((.02, .14, 1.17), (.15, .11, 1.13), .020, .004)
          + F((.13, .13, 1.36), (.17, .09, 1.24), .018, .005) + F((.20, -.06, 1.40), (.15, -.11, 1.42), .014, .004) + F((.26, .05, 1.39), (.33, -.06, 1.43), .015, .005) + F((.33, .06, 1.41), (.40, -.06, 1.40), .014, .005) + F((.38, .05, 1.47), (.44, -.06, 1.45), .013, .005) + F((.41, .06, 1.43), (.47, -.05, 1.38), .012, .006) + F((.42, -.05, 1.48), (.47, .06, 1.45), .011, .005))
    jk = C.garment("A_jacket", body.build(TORSO=JK, ARM=SL, front=OPEN), navy, dict(T=(2, 13), A=(0, 9)), 3, lambda P, N: C.folds(P, N, [(a, b, w * .8, h * 1.9) for a, b, w, h in jf], 1., .0022)); C.drape(jk, arm, m, lambda: stand(arm), lambda P: np.maximum.reduce([sm((1.045 - P[:, 2]) / .03) * .8, sm((P[:, 2] - 1.43) / .05) * (abs(P[:, 0]) < .2), sm((abs(P[:, 0]) - .47) / .03), .25 * sm((.10 - abs(P[:, 0])) / .04) * (P[:, 1] < 0)]), .035,
            # しわは ひじ・わき・腰のすぐ上に集め、胸・背の平らな所とポケット・帯は静かに
            calm=lambda P: np.maximum.reduce([.18 + 0 * P[:, 0], sm((abs(P[:, 0]) - .36) / .05), .9 * np.exp(-((abs(P[:, 0]) - .19) / .035) ** 2 - ((P[:, 2] - 1.36) / .05) ** 2), .7 * np.exp(-((P[:, 2] - 1.08) / .035) ** 2)]) * (1 - .92 * np.maximum.reduce([C.boxes(P, [(.42, .98, 1.225, 1.395), (0, 3.2, .95, 1.035), (0, .36, .95, 1.5)]), sm((P[:, 2] - 1.40) / .04) * (abs(P[:, 0]) < .2)]))); bv = C.tree(jk); W = lambda *a, **k: C.wrap(bv, *a, **k)
    edge = lambda s, o=.0015: np.array([np.array(W(s * math.asin(min(1, (OPEN(z) + .001) / .19)), z, o)) for z in np.linspace(.986, 1.455, 60)])
    def front(s, o):                                             # 前端の線(服のふちの点を高さ順に)
        P = C.co(jk); q = P[(abs(P[:, 0] * s - np.array([OPEN(z) for z in P[:, 2]])) < .004) & (P[:, 1] < -.04)]; z = np.linspace(.972, 1.462, 70); i = np.argsort(q[:, 2]); q = q[i]; return np.stack([np.interp(z, q[:, 2], q[:, 0]) + s * o, np.interp(z, q[:, 2], q[:, 1]) - .0022, z], 1)
    fe = {s: front(s, .004) for s in S2}; fo = {s: front(s, .024) for s in S2}
    m["yoke"] = .012; C.bind(C.thick(jk, .0016), arm, m); m.pop("yoke"); obs.append(jk)
    add(jk, C.tubes("A_ziptape", [fe[s] for s in S2], .0030, navy), C.dashes("A_zip", [fe[s] + (-s * .004, -.0012, 0) for s in S2], .0017, zipm, .0032, .0016), C.dashes("A_st_front", [fo[s] for s in S2], .00045, nthread))
    pk = lambda pts, n=26, o=.0030, **k: [C.path(bv, [(s * a, b) for a, b in pts], n, o, **k) for s in S2]
    add(jk, C.tubes("A_pipe", pk([(.33, 1.383), (.62, 1.386), (.95, 1.396), (1.18, 1.404)]) + pk([(1.00, 1.392), (.93, 1.30), (.94, 1.18), (1.02, 1.036)], 40) + pk([(math.pi, 1.415), (2.6, 1.414), (2.15, 1.404), (1.95, 1.398)]) , .0011, pipe),
        C.dashes("A_st_back", pk([(2.10, 1.40), (2.28, 1.25), (2.34, 1.12), (2.36, 1.036)], 40) + pk([(2.14, 1.40), (2.32, 1.25), (2.38, 1.12), (2.40, 1.036)], 40), .00055, pipe), C.tubes("A_armseam", [C.path(bv, [(t, .196) for t in np.linspace(-1.8, 1.8, 9)], 50, .0010, "A", s) for s in S2], .0012, nthread), C.dashes("A_st_arm", [C.path(bv, [(t, .190) for t in np.linspace(-1.8, 1.8, 9)], 50, .0022, "A", s) for s in S2], .0005, nthread), C.tubes("A_hemseam", [C.path(bv, [(t, 1.030) for t in np.linspace(s * .40, s * 3.13, 9)], 60, .0008) for s in S2], .0009, nthread),
        C.dashes("A_st_hem", [C.path(bv, [(t, h) for t in np.linspace(s * .40, s * 3.13, 9)], 70, .0018) for s in S2 for h in (1.036, .990)], .00045, nthread))
    for s in S2:
        q = lambda *c: C.quad(*[(s * a, b) for a, b in c])
        add(jk, C.patch(f"A_pocket{s}", bv, q((.46, 1.345), (.94, 1.350), (.92, 1.235), (.48, 1.232)), navy, .0016, .0014, .005), C.patch(f"A_flap{s}", bv, q((.43, 1.376), (.97, 1.384), (.965, 1.335), (.435, 1.328)), navy, .0075, .0018, .003, pw=4),
            C.dashes(f"A_st_flap{s}", [C.path(bv, [(s * .45, 1.374), (s * .455, 1.334), (s * .70, 1.326), (s * .945, 1.341), (s * .95, 1.381)], 40, .0120)], .00045, nthread))
        for a, h in ((.47, 1.008), (2.05, 1.008), (2.25, 1.008)): p, n = W(s * a, h, .0016, full=True); add(jk, C.knob(f"A_btn{s}{a}", p, n, .0075, .0028, dark), rigid=p)
        sec = (.0555, .0600, .0605); pr = [(.452, .001), (.4505, .005), (.456, .0085), (.478, .0095), (.4985, .0090), (.5015, .0068), (.506, .0098), (.522, .0105), (.5335, .0090), (.536, .0045), (.531, -.001), (.49, -.002)]
        add(jk, C.band(f"A_cuff{s}", pr, sec, navy, s=s, wob=.006, level=2))
    add(jk, C.patch("A_slpocket", bv, C.quad((-.05, .265), (.95, .265), (.95, .385), (-.05, .385)), navy, .0016, .0015, .003, kind="A"), C.dashes("A_st_sl", [C.path(bv, [(0., .268), (.9, .268)], 20, .005, "A"), C.path(bv, [(.45, .27), (.45, .38)], 20, .0055, "A")], .0006, pipe),
        C.dashes("A_st_sleeve", [C.path(bv, [(-1.1, .215), (-1.15, .33), (-1.2, .45)], 50, .002, "A", s) for s in S2], .0005, pipe))
    def ring(u):
        t = -2.55 + 5.10 * u; a = abs(t)                        # 首の後ろ=0
        x = .0845 * math.sin(a) ** .95 * (1 if t > 0 else -1); y = .092 * math.cos(t) if a < 1.57 else .058 * math.cos(t); k = max(0, (a - 1.7) / .85); d = np.array((math.sin(t), math.cos(t) * .9 * (1 - .75 * k), 0)) + np.array((math.copysign(.5 * k, t), 0, 0)); return (x, y + .002, 1.512 - .052 * max(0, -math.cos(t)) ** 1.0), d / np.linalg.norm(d)
    def prof(u):
        e = abs(2 * u - 1); h = .032 * (1 - e ** 2.5) + .004; d = .044 + .034 * e ** 4; return [(.0, -.006), (-.002, h * .5), (-.001, h), (.004, h + .004), (.011, h * .9), (d * .6, h * .15), (d, -.030 - .012 * e)]
    add(jk, C.collar("A_collar", ring, prof, navy, bv, .0018, 48, 2, .005))

    # ---- Tシャツ(前だけ見える)
    ts = C.garment("A_teeshirt", body.build(TORSO=TE), tee, dict(T=(2, 13)), 3, lambda P, N: C.folds(P, N, [((-.05, -.13, 1.28), (.04, -.13, 1.10), .016, .003), ((.06, -.13, 1.22), (-.02, -.12, 1.03), .018, .003), ((-.07, -.12, 1.06), (.05, -.12, 1.02), .012, .003)], 7., .0015)); C.drape(ts, arm, m, lambda: stand(arm), lambda P: np.maximum(sm((1.0 - P[:, 2]) / .03), sm((P[:, 2] - 1.42) / .04)), .03); tb = C.tree(ts)
    rz = lambda t: 1.460 + .050 * ((1 - math.cos(t)) / 2) ** .75
    tb0 = tb; import bmesh; bm = bmesh.new(); bm.from_mesh(ts.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x) > .100 and v.co.z < 1.46 or v.co.y > .03 or v.co.z > rz(math.atan2(abs(v.co.x), .005 - v.co.y)) + .005], context="VERTS"); bm.to_mesh(ts.data); bm.free(); tb = C.tree(ts)   # 上着に隠れる脇は消す
    rr = lambda t, o: C.wrap(tb0, t, rz(t), o)
    C.bind(C.thick(ts, .0012), arm, m); obs.append(ts); add(ts, C.tubes("A_neckrib", [[rr(t, .0006) for t in np.linspace(-math.pi, math.pi, 72)[:-1]]], .0062, tee, 10, closed=True))

    # ---- パンツ
    pf = []
    for s in S2:
        x = lambda a: s * a
        pf += [((x(.03), -.10, .86), (x(.14), -.09, .80), .016, .005), ((x(.02), -.09, .82), (x(.11), -.10, .74), .016, .005), ((x(.04), .11, .84), (x(.16), .07, .80), .018, .006), ((x(.03), -.07, .58), (x(.15), -.07, .54), .014, .006), ((x(.15), -.06, .50), (x(.05), -.08, .46), .013, .006), ((x(.03), .05, .52), (x(.15), .06, .47), .014, .007),
               ((x(.14), .07, .44), (x(.04), .08, .39), .015, .007), ((x(.04), -.06, .40), (x(.16), -.04, .36), .015, .007), ((x(.16), .02, .34), (x(.05), -.06, .30), .014, .008), ((x(.03), .05, .35), (x(.15), .08, .32), .014, .008), ((x(.02), 0, .37), (x(.03), -.05, .32), .014, .006), ((x(.17), -.03, .62), (x(.12), -.09, .57), .016, .005), ((x(.17), .04, .42), (x(.16), -.04, .39), .014, .006)]
    pt = C.garment("A_pants", body.build(TORSO=PT, LEG=PL), cargo, dict(T=(0, 3), C=(0, 0), L=(0, 15)), 3, lambda P, N: C.folds(P, N, [(a, b, w * .8, h * 1.7) for a, b, w, h in pf], 3., .0026)); C.drape(pt, arm, m, lambda: stand(arm), lambda P: np.maximum(sm((P[:, 2] - .93) / .05), sm((.274 - P[:, 2]) / .036)), .05,
            calm=lambda P: np.maximum.reduce([.15 + 0 * P[:, 0], np.exp(-((P[:, 2] - .30) / .05) ** 2), .8 * np.exp(-((P[:, 2] - .50) / .05) ** 2), .6 * np.exp(-((P[:, 2] - .80) / .04) ** 2) * (abs(P[:, 0]) < .08)]) * (1 - .92 * np.maximum(C.boxes(P, [(.58, 1.90, .57, .78)], "L") * (P[:, 2] < .8), sm((P[:, 2] - .80) / .02))) * sm((P[:, 2] - .276) / .100), flat=True); pb = C.tree(pt); C.bind(C.thick(pt, .0014), arm, m); obs.append(pt)
    L = lambda pts, s, n=40, o=.0008: C.path(pb, pts, n, o, "L", s); P2 = lambda q, **k: C.patch(mt=cargo, bvh=pb, Q=q, kind="L", **k)
    add(pt, C.tubes("A_sideseam", [L([(1.62, .88), (1.62, .6), (1.62, .24)], s, 240) for s in S2], .0010, thread), C.dashes("A_st_side", [L([(1.56, .88), (1.56, .6), (1.56, .24)], s, 240) for s in S2], .00045, thread), C.tubes("A_fly", [C.path(pb, [(.0, 1.0), (.0, .90)], 20, .0008), C.path(pb, [(.16, 1.0), (.15, .93), (.02, .895)], 24, .0008)], .0009, thread))
    tm = C.garment("tmp", body.build(TORSO=PT, LEG=PL), cargo, dict(T=(0, 3), C=(0, 0), L=(0, 15)), 2); pb = C.tree(tm); bpy.data.objects.remove(tm)   # ポケット・革袋は、しわの無い面に沿わせて縁をまっすぐに
    for s in S2:                                                 # すその折り返し: つながった1本の帯。ズボンの切れ目と靴の履き口をおおう
        hm = C.band(f"A_hem{s}", [(.230, -.005), (.2264, -.0005), (.2268, .0016), (.231, .0030), (.250, .0036), (.266, .0032), (.2712, .0022), (.2722, .0002), (.268, -.005)], (.0665, .0985, .0765), cargo, "z", (.0955, 0), s, 48, .0040, 2); hb = C.tree(hm)
        add(pt, hm, C.dashes(f"A_st_hemp{s}", [[np.array(hb.ray_cast(Vector((s * .0955 + .3 * math.sin(t), -.3 * math.cos(t), .2650)), Vector((-math.sin(t), math.cos(t), 0)), .3)[0]) for t in np.linspace(-math.pi, math.pi, 90)]], .00045, thread))
        add(pt, P2(C.quad((.64, .735), (1.84, .735), (1.82, .572), (.66, .572), 10, 8), name=f"A_cargo{s}", s=s, off=.0015, t=.0016, puff=.011), P2(C.quad((1.08, .725), (1.38, .725), (1.38, .578), (1.08, .578), 4, 8), name=f"A_pleat{s}", s=s, off=.0125, t=.0014, puff=.003), P2(C.quad((.60, .778), (1.88, .778), (1.87, .716), (.61, .716), 10, 4), name=f"A_cflap{s}", s=s, off=.0135, t=.0020, puff=.003),
            C.dashes(f"A_st_cargo{s}", [L([(.665, .771), (.672, .7235), (1.24, .7225), (1.808, .7235), (1.815, .771)], s, 60, .0166)], .00045, thread), C.patch(f"A_bflap{s}", pb, C.quad((s * 2.20, .945), (s * 2.90, .945), (s * 2.88, .895), (s * 2.22, .895), 8, 4), cargo, .002, .002, .004))

    # ---- 工具ベルト
    bt = [[C.wrap(pb, t, z, .008) for t in np.linspace(-math.pi, math.pi, 73)] for z in (.998, .990, .966, .958)]
    add(pt, C.grid("A_belt", np.array(bt)[:, ::-1], lea, .0042, 1), C.dashes("A_st_belt", [[C.wrap(pb, t, z, .0128) for t in np.linspace(-3.1, 3.1, 90)] for z in (.994, .962)], .0006, lth, .006, .0042))
    p, n = C.wrap(pb, 0, .979, .0155, full=True); add(pt, C.box("A_buckle", (.060, .005, .024), p, (0, 0, 0), steel, .0022), C.box("A_buckle2", (.030, .007, .012), p + (0, -.002, 0), (0, 0, 0), dark, .0015), *[C.knob(f"A_rv{x}", p + (x, -.002, 0), (0, -1, 0), .0035, .002, steel) for x in (-.023, .023)], rigid=p)
    c0 = p + (0, 0, -.03); add(pt, C.patch("A_apron", pb, C.quad((-.30, .968), (.30, .968), (.16, .900), (-.16, .900), 8, 6), lea, .005, .0035, .002), C.dashes("A_st_apron", [C.path(pb, [(-.28, .962), (-.145, .905), (.145, .905), (.28, .962)], 50, .0105, sharp=True)], .0006, lth, .006, .0042), rigid=c0)
    BT = .95                                                                 # 革袋と中の工具を前から腰骨の外・後ろへ回す角度。下ろした手は角度 .2〜1.28 を通る
    for s in S2:
        hp = C.wrap(pb, s * (.95 + BT), .955, .0); Q = lambda *c, **k: C.quad(*[(s * (a + BT), b) for a, b in c], **k); pa = lambda pts, o: [C.path(pb, [(s * (a + BT), b) for a, b in pts], 60, o, sharp=True)]
        add(pt, C.patch(f"A_bag{s}", pb, Q((.30, .972), (1.50, .972), (1.46, .846), (.46, .812), nu=12), lea, .012, .0040, .004), C.patch(f"A_bagp{s}", pb, Q((.54, .936), (1.28, .944), (1.24, .856), (.60, .838), nu=14, nv=12), lea, .017, .0036, .020, True, pw=9), C.patch(f"A_bagq{s}", pb, Q((1.34, .948), (1.70, .948), (1.68, .85), (1.36, .85), nu=6), lea, .014, .0036, .022, True, pw=4),
            C.dashes(f"A_st_bag{s}", pa([(.325, .965), (.480, .819), (1.44, .852), (1.48, .965)], .0205) + pa([(.555, .930), (.612, .844), (1.228, .862), (1.268, .938)], .0235), .0007, lth, .0065, .0045), rigid=hp)
        for a, h in ((.345, .958), (.505, .826), (1.42, .858), (1.46, .958)): q, n = C.wrap(pb, s * (a + BT), h, .0165, full=True); add(pt, C.knob(f"A_rb{s}{a}", q, n, .0042, .0026, steel), rigid=hp)
    hp = C.wrap(pb, -.95 - BT, .955); o, n = C.wrap(pb, -.86 - BT, .930, .028, full=True); up = np.array((0, 0, 1.)); sd = np.cross(up, n); sd /= np.linalg.norm(sd); at = lambda a, b, c=0.: o + sd * a + up * b + n * c          # ペンチ(右腰)
    hd = [[at(k * (.004 + .016 * math.sin(t * 2.2)), .030 - .085 * t, 0) for t in np.linspace(0, 1, 14)] for k in S2]
    add(pt, *[C.tubes(f"A_plh{i}", [h], [.0062 + .0012 * math.sin(3 * t) for t in np.linspace(0, 1, 14)], red, 10) for i, h in enumerate(hd)], C.lathe("A_plj", [(.010, -.006), (.0125, -.004), (.0125, .004), (.010, .006)], at(0, .036), n, dark), *[C.box(f"A_plb{k}", (.0095, .0105, .038), at(k * .0055, .056), (0, k * .10, -.86), dark, .002) for k in S2], rigid=hp)
    for i, (a, mt_) in enumerate(((-1.52, blue), (-1.43, red), (1.52, orange), (1.43, blue))):                              # ドライバー
        a += math.copysign(BT, a); q, n = C.wrap(pb, a, .955, .028, full=True); add(pt, C.lathe(f"A_drv{i}", [(.003, -.06), (.003, -.012), (.006, -.010), (.0088, .002), (.0078, .016), (.0092, .030), (.0085, .046), (.005, .052)], q, (n[0] * .12, n[1] * .12, 1), mt_, 12), rigid=C.wrap(pb, math.copysign(.95 + BT, a), .955))
    q, n = C.wrap(pb, .92 + BT, .952, .027, full=True); add(pt, C.lathe("A_tape", [(.022, -.008), (.0235, -.0088), (.0330, -.0088), (.0345, -.0078), (.0345, .0078), (.0330, .0088), (.0235, .0088), (.022, .008)], q, n * (1, 1, 0) + (0, 0, .18), tape, 48, True), rigid=C.wrap(pb, .95 + BT, .955))
    p = C.wrap(pb, math.pi, .965); add(pt, C.patch("A_backbag", pb, C.quad((2.82, .992), (3.46, .992), (3.44, .922), (2.84, .922), 10, 8), lea, .012, .004, .022, pw=5), C.patch("A_backflap", pb, C.quad((2.80, .996), (3.48, .996), (3.47, .962), (2.81, .962), 10, 4), lea, .037, .003, .002, pw=4), rigid=p)

    # ---- 安全靴
    cage = body.build(LEG=BL, FOOT=BF, floor=.024, toe_tip=(.1005, -.200, .049))
    bo = C.garment("A_boots", cage, boot, dict(L=(12, 16), F=(0, 6)), 3, boot_shape); bb = C.tree(bo); C.bind(C.thick(bo, .0022), arm, m); obs.append(bo)
    def ray(x, z, y, s, o):                                      # 甲: 前ななめ上から当てる
        d = Vector((0, .75, -.66)); p, n, _, _ = bb.ray_cast(Vector((s * x, y, z)) - d * .3, d, .6); p, n = (p, n) if p else bb.find_nearest(Vector((s * x, y, z)))[:2]; return np.array(p) + np.array(n if n.y < .2 else -n) * o
    for s in S2:
        ey = [(.118 + .0 * i, y, z) for i, (y, z) in enumerate(((-.128, .09), (-.110, .104), (-.090, .118), (-.070, .135), (-.052, .158), (-.042, .185), (-.038, .212), (-.036, .240), (-.036, .268)))]
        R = lambda x, i, o: ray(.0965 + x, np.interp(i, range(9), [e[2] for e in ey]), np.interp(i, range(9), [e[1] for e in ey]), s, o); w = .0145; Z = np.linspace(-1, 1, 7)[:, None]
        def arch(a, c, b): n = np.array(bb.find_nearest(Vector(c))[1]); q = (a + b) / 2; c = q + n * .001 if (q - c) @ n > 0 else c; return c + (b - a) / 2 * Z + ((a + b) / 2 - c) * Z ** 2                 # 両はしと真ん中の3点だけ面に付ける(べろの溝に沿って波打たせない)
        add(bo, C.tubes(f"A_lace{s}", [arch(R(-w, i, .0040), R(0, i, .0066), R(w, i, .0040)) for i in range(9)] + [arch(R(-k * w, i, .0042), R(0, i + .5, .0070 + (k > 0) * .0030), R(k * w, i + 1, .0042)) for i in range(8) for k in S2], .0018, lace, 6))
        for i in range(9): [add(bo, C.knob(f"A_eye{s}{k}{i}", R(k * w, i, .0024), (0, -.8, .6) if i < 5 else (0, -1, 0), .0036, .0018, dark)) for k in S2]
        th = lambda y: math.atan2(.055, .005 - y); hz = np.linspace(.040, .1105, 14); e = [(th(ctr(z) + .004), z) for z in hz]; e += [(t, .1105) for t in np.linspace(e[-1][0], 2 * math.pi - e[-1][0], 40)[1:-1]] + [(2 * math.pi - t, z) for t, z in e[::-1]]
        def hit(o, d): p, n, _, _ = bb.ray_cast(Vector(o), Vector(d), .2); p, n = (p, n) if p else bb.find_nearest(Vector(o) + Vector(d) * .09)[:2]; return np.array(p) + np.array(n if n.dot(Vector(d)) < 0 else -n) * .0024
        side = lambda k, y, z: hit((s * (.0965 + k * .09), y, z), (-s * k, 0, 0)); down = lambda u, y: hit((s * (.0965 + u), y, .2), (0, 0, -1))
        add(bo, *boot_sole(f"A_sole{s}", bo, s, rub, lth), C.tubes(f"A_bootcollar{s}", [[C.wrap(bb, t, .288, .001, "L", s) for t in np.linspace(-math.pi, math.pi, 41)[:-1]]], .0045, lace, 10, closed=True),
            C.dashes(f"A_st_heel{s}", [[C.wrap(bb, t, z, .0024, "L", s) for t, z in e]], .0006, thread, .005, .0035), C.dashes(f"A_st_toe{s}", [[side(-1, -.1245 - k, z) for z in np.linspace(.038, .070, 10)] + [down(u, cap(u) - k) for u in np.linspace(-.0515, .0575, 46)] + [side(1, -.1245 - k, z) for z in np.linspace(.070, .038, 10)] for k in (.0035, .0070)], .0006, thread, .005, .0035))
    sk = C.body_part("A_body", m, C.skin_mat(), lambda P: (abs(P[:, 0]) > .470) | ((P[:, 2] > 1.455) | (P[:, 2] > 1.415) & (P[:, 1] < 0)) & (abs(P[:, 0]) < .115)); from rig import skin; C.arm_detail(sk, m); skin(sk, arm, m); obs.append(sk)
    nl = C.nails(sk, m, C.mat("A_nail", (184, 134, 114), .36, .004, .00002, .03, spec=.5)); skin(nl, arm, m); obs.append(nl)
    return obs
