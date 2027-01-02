"""A の服: 作業ジャケット・Tシャツ・工具ベルト・カーゴパンツ・安全靴。build(arm, m) で作って骨につなぐ。寸法は設定画 A(前・左・後ろ)を素体の単位で測ったもの"""
import bpy, math
import numpy as np
from mathutils import Vector
import body, cloth as C

# 高さ, 半幅, 前y, 後ろy, 前の下がり, 横の上がり(body.TORSO と同じ並び。腕は 9〜11段)
JK = [(.940, .180, -.130, .135), (.962, .180, -.130, .135), (.985, .181, -.134, .136, .020), (.992, .184, -.139, .140, .019), (1.028, .183, -.140, .138, .012), (1.046, .186, -.147, .142), (1.120, .184, -.150, .133),
      (1.210, .184, -.154, .131), (1.290, .187, -.155, .137), (1.345, .191, -.150, .143), (1.402, .190, -.133, .143), (1.452, .193, -.104, .130, 0, .046), (1.488, .126, -.074, .106, 0, .018), (1.508, .085, -.060, .088, .045, .008)]
SL = [(.205, .046, .080, .072, .004), (.235, .051, .072, .072, .003), (.275, .057, .066, .069, .002), (.325, .058, .062, .066, 0), (.375, .056, .060, .063, 0), (.420, .055, .059, .061, 0), (.446, .055, .059, .060, 0),
      (.465, .055, .060, .060, 0), (.484, .055, .060, .060, 0), (.506, .054, .058, .058, 0)] + body.ARM[10:]
PT = [(.912, .180, -.113, .139), (.945, .180, -.113, .137), (.985, .172, -.113, .121), (1.020, .163, -.113, .104)] + body.TORSO[4:]
PL = [(.868, .092, .0905, -.110, .125), (.845, .093, .0930, -.109, .120), (.815, .093, .0940, -.108, .114), (.750, .094, .0945, -.106, .106), (.680, .094, .0915, -.102, .099), (.610, .094, .0830, -.094, .090), (.560, .094, .0720, -.086, .082),
      (.532, .094, .0670, -.083, .077), (.500, .094, .0640, -.081, .075), (.468, .094, .0635, -.076, .079), (.430, .094, .0670, -.074, .088), (.375, .095, .0745, -.072, .096), (.318, .096, .0775, -.070, .100), (.270, .0955, .0760, -.065, .102),
      (.249, .0945, .0700, -.053, .099), (.236, .0935, .0605, -.039, .0905), (.100, .092, .0345, -.020, .058)]
TE = [(.940, .172, -.112, .128), (.955, .172, -.113, .126), (.970, .168, -.116, .118), (1.000, .163, -.120, .110), (1.060, .160, -.124, .104), (1.130, .162, -.127, .108), (1.190, .165, -.132, .113), (1.245, .170, -.138, .118), (1.300, .174, -.142, .124),
      (1.350, .174, -.137, .126), (1.402, .170, -.118, .124), (1.447, .162, -.096, .112, 0, .020), (1.478, .121, -.075, .095, .004, .012), (1.498, .082, -.063, .084, .016, .006)]
BL = body.LEG[:12] + [(.296, .092, .0560, -.033, .081), (.240, .092, .0515, -.032, .082), (.190, .092, .0475, -.030, .077), (.140, .092, .0450, -.031, .073), (.112, .092, .0450, -.036, .074)]
BF = [(.020, .080, 25, .0935, .0450, .055, .070), (-.018, .068, 62, .0955, .0470, .042, .050), (-.062, .058, 84, .0975, .0495, .036, .042), (-.110, .052, 90, .0990, .0515, .030, .035), (-.154, .047, 90, .0995, .0465, .025, .032), (-.191, .041, 90, .1000, .0340, .019, .027)]
SO = [(.090, 0, 0), (.083, -.024, .024), (.060, -.036, .036), (.010, -.036, .037), (-.040, -.038, .042), (-.090, -.048, .054), (-.135, -.050, .056), (-.170, -.041, .045), (-.194, -.024, .027), (-.208, 0, 0)]
OPEN = lambda z: float(np.interp(z, [.96, 1.05, 1.20, 1.36, 1.40, 1.43, 1.46, 1.51], [.094, .080, .056, .047, .052, .066, .082, .080]))
S2 = (1, -1)
LEATHER = ("A_bag", "A_st_bag", "A_loop", "A_rb", "A_plh", "A_plj", "A_plb", "A_drv", "A_tape", "A_apron", "A_st_apron"); TOOLS = ("A_loop", "A_rb", "A_pl", "A_drv", "A_tape")
def low(p): return np.array((p[0], p[1], min(p[2], .915)))      # 工具は、下の方の1点の動きで丸ごと動く
def slid(P): return P - np.outer(.085 * sm((.975 - P[:, 2]) / .05), (0, 0, 1.))   # 腰の革: 股を曲げると、帯より下がももの先へこれだけずれる。骨の重みもずれた先のズボンから取り、袋・工具・前当てが1つの組でももの面に沿う
sm = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


# ---- 安全靴の形
cap = lambda u: -.124 - .016 * np.sqrt(np.clip(1 - (u / .048) ** 2, 0, 1))         # つま先の切り替えの y(u=中心からの横)
ctr = lambda z: .020 + .40 * (z - .030)                          # かかとの当て革の前のふちの y


def boot_shape(P, N):
    """靴の面: 下側を靴底の輪郭までまっすぐ下ろし(素のままだと内へ丸まり、靴底が段になって見える)、切り替えの段と足首の折れじわを付ける"""
    P = P.copy(); q = np.column_stack([np.abs(P[:, 0]), P[:, 1]]); z = P[:, 2]; H = C.hull(q[z < .085]); A, B = H, np.roll(H, -1, 0); U = B - A
    t = np.clip(((q[:, None] - A) * U).sum(2) / (U * U).sum(1), 0, 1); E = A + U * t[..., None]; k = np.linalg.norm(q[:, None] - E, axis=2).argmin(1); E = E[np.arange(len(P)), k]; O = np.column_stack([U[k, 1] * np.sign(P[:, 0]), -U[k, 0], 0 * z]) / np.linalg.norm(U[k], axis=1)[:, None]
    z = z - np.maximum(z - .0243, 0) * sm((np.linalg.norm(q - E, axis=1) - .003) / .020) * (1 - sm((z - .050) / .030)); P[:, 2] = z   # かかとの裏の丸みは、広げずに靴底の中へ下げる(広げると面が折り重なる)
    g = (.97 * sm((z - .0242) / .0035) * (1 - sm((z - .035) / .044)))[:, None]; q = q + (E - q) * g; P[:, 0], P[:, 1] = np.sign(P[:, 0]) * q[:, 0], q[:, 1]; N = N * (1 - g) + O * g; N /= np.linalg.norm(N, axis=1, keepdims=True)   # 下ろした壁の向き
    y, u = P[:, 1], np.abs(P[:, 0]) - .0965; f = sm((np.maximum(-N[:, 1], N[:, 2]) - .25) / .2) * (y < 0) * sm((y + .142) / .004)
    d = .0018 * sm((cap(u) - y) / .003) + .0014 * sm((y - ctr(z)) / .003) * sm((.114 - z) / .003) + f * (.0022 * sm((.0265 - abs(u)) / .003) - .0026 * sm((.0075 - abs(u)) / .003))
    top = sm((z - .1985) / .003) * (1 - sm((z - .2310) / .004)); d += .0042 * top * np.clip((.2325 - z) * (z - .1965) / .00032, 0, 1) ** .5 * (1 - sm((.030 - np.abs(u)) / .004) * (y < .02)) - .0012 * np.exp(-((z - .1975) / .0016) ** 2)   # 履き口の綿入りのふち(前はべろの所で切れる)
    d += .0014 * sm((.0115 - np.abs(u)) / .0025) * (y > .03) * sm((z - .108) / .004) * (1 - sm((z - .1950) / .003))   # かかとの上の縦の当て革
    L = [((s * (.0965 - a), y0, h0), (s * (.0965 + b), y1, h1), w, h) for s in S2 for a, b, y0, h0, y1, h1, w, h in (
        (.050, .052, -.030, .116, -.034, .122, .0055, -.0042), (.048, .054, -.022, .134, -.026, .140, .0060, -.0040), (.050, .050, -.020, .152, -.016, .158, .0070, -.0030), (.046, .050, -.018, .176, -.022, .170, .0080, -.0024),
        (.044, .040, -.112, .076, -.116, .078, .0042, -.0030), (.046, .030, -.102, .084, -.105, .088, .0040, -.0026), (.030, .044, -.092, .092, -.088, .086, .0045, -.0026), (-.030, .052, -.098, .096, -.080, .070, .0060, -.0026), (.052, -.030, -.082, .070, -.098, .096, .0060, -.0026), (.040, .040, .070, .134, .070, .140, .0070, -.0030), (.042, .038, .072, .160, .072, .154, .0080, -.0026))]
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
    navy = C.mat("A_twill", (11, 17, 24), .90, bump=.00028, spec=.15, weave_="drill", crease=.0002); pipe = C.mat("A_copper", (168, 98, 72), .7, .0008, .0001); zipm = C.mat("A_zip", (120, 92, 70), .35, .004, .00002, .05, metal=1.)
    tee = C.mat("A_tee", (88, 96, 102), .92, bump=.00022, spec=.2, weave_="jersey"); cargo = C.mat("A_cargo", (53, 50, 55), .92, bump=.0003, spec=.18, wear=((72, 69, 74), .12), weave_="canvas", crease=.0002); thread = C.mat("A_thread", (52, 50, 52), .9); nthread = C.mat("A_nthread", (60, 50, 52), .9)
    lea = C.mat("A_leather", (44, 25, 18), .70, .0024, .00030, .34, spec=.22, wear=((76, 47, 34), .50)); tan = C.mat("A_tan", (176, 104, 54), .55, .0024, .0002, .15); lth = C.mat("A_lthread", (186, 150, 112), .8); steel = C.mat("A_steel", (150, 150, 152), .32, .003, .00002, .06, metal=1.); eye = C.mat("A_eyelet", (52, 50, 48), .62, .003, .00002, .1, metal=1.); dark = C.mat("A_dark", (40, 41, 44), .4, .003, .00002, .1, metal=1.)
    red = C.mat("A_red", (168, 26, 24), .42, .004, .00001, .03); blue = C.mat("A_blue", (32, 84, 160), .42, .004, .00001, .03); orange = C.mat("A_orange", (214, 92, 24), .42, .004, .00001, .03); tape = C.mat("A_tape", (206, 204, 198), .6, .004, .00001, .03)
    boot = C.mat("A_boot", (20, 19, 19), .76, .0030, .0003, .2, spec=.24, wear=((52, 47, 42), .20), mud=((88, 76, 60), .13)); rub = C.mat("A_sole", (31, 30, 29), .85, .003, .0002, .2, spec=.25, wear=((66, 60, 52), .15), mud=((88, 76, 60), .035)); lace = C.mat("A_lace", (24, 23, 24), .9, .001, .0002); seam = C.mat("A_bootseam", (96, 82, 62), .85)
    obs = []; add = lambda host, *o, rigid=None: [obs.append(C.bind(x, arm, m, host, rigid) if not x.name.startswith(LEATHER) else C.bind(x, arm, m, host, None if rigid is None else low(C.co(x).mean(0)), at=slid)) for x in o]

    # ---- ジャケット
    arm_ = lambda s: lambda P: sm((P[:, 0] * s - .185) / .03); trunk = lambda s=0: lambda P: (1 - sm((np.abs(P[:, 0]) - .185) / .03)) * (sm(P[:, 0] * s / .03 + .5) if s else 1)
    fams = lambda s: [("fan", 4, 2.6, .220, 105, 160, .010, .130, .0120, .0046), ("fan", 4, -2.6, .220, 20, 75, .010, .130, .0120, .0046), (3, 1.3, .355, .5, .035, 125, 14, .115, .0125, .0050), (3, -1.4, .360, .5, .035, 55, 14, .115, .0125, .0050), (7, 0, .422, 3.1, .018, 0, 16, .100, .0095, .0058), (4, 3.1, .395, .9, .030, 10, 25, .070, .0080, .0034)]   # わきから腕の外へ回る引っ張り(前・後ろ)・上腕からひじの斜め(前・後ろ)・まくった袖の上のたまり・ひじの外
    def jpose(s):                                                # 関節ごとのしわ。縮む側=たまり、張る側=引っ張り
        return [(f"elbow.{'L' if s > 0 else 'R'}", [("A", s, arm_(s), 41 + s, [("zig", 4, 1.57, .398, .95, .042, 14, .085, .0100, .0088), ("fan", 6, -1.57, .450, -150, -30, .025, .120, .0100, .0038)])], lambda P: .8 * sm((P[:, 0] * s - .33) / .05) * sm((P[:, 1] - .012) / .03)),
                (f"lift.{'L' if s > 0 else 'R'}", [("A", s, arm_(s), 43 + s, [("zig", 3, 0, .245, .85, .034, 8, .080, .0110, .0068)]), ("T", s, trunk(s), 45 + s, [("fan", 5, 1.30, 1.345, -170, -100, .012, .190, .0115, .0046), ("fan", 5, 1.85, 1.345, -80, -10, .012, .190, .0115, .0046)])], lambda P: .6 * sm((P[:, 0] * s - .10) / .05) * (P[:, 2] < 1.40)),
                (f"reach.{'L' if s > 0 else 'R'}", [("A", s, arm_(s), 47 + s, [("zig", 3, 1.40, .225, .70, .022, 12, .070, .0095, .0062)]), ("T", s, trunk(s), 49 + s, [(4, 1.08, 1.335, .18, .030, 80, 12, .085, .0095, .0060), ("fan", 6, 1.90, 1.350, -60, 12, .010, .210, .0120, .0046)])], lambda P: .7 * sm((P[:, 0] * s) / .05) * sm((P[:, 1] - .04) / .04) * sm((P[:, 2] - 1.24) / .05))]
    tw_ = lambda a, sd: [("T", 1, trunk(), sd, [(11, 0, 1.140, 3.14, .065, a, 10, .170, .0115, .0046)])]
    jk = C.rumple(C.garment("A_jacket", body.build(TORSO=JK, ARM=SL, front=OPEN), navy, dict(T=(2, 13), A=(0, 9)), 4), [*[("A", s, arm_(s), 11 + s, fams(s)) for s in S2], ("T", 1, trunk(), 5,
            [(5, 0, 1.078, 1.5, .012, 0, 9, .150, .0190, .0036), ('zig', 3, math.pi - .1, 1.088, .75, .032, 9, .190, .0200, .0074), (1, math.pi - .25, 1.135, 0, 0, -20, 0, .200, .0220, .0052), *[(2, (math.pi - .55) * k, 1.285, .13, .012, 90 - 5 * k, 5, .200, .0190, .0054) for k in S2], (1, math.pi, 1.300, 0, 0, 88, 0, .150, .0220, .0030), *[f for k in S2 for f in (("fan", 3, 1.25 * k, 1.335, -90 - 65 * k, -90 - 12 * k, .010, .140, .0165, .0044), ("fan", 3, 1.95 * k, 1.335, -90 + 8 * k, -90 + 62 * k, .010, .170, .0175, .0050), (2, 1.35 * k, 1.135, .22, .030, 22 * k, 8, .140, .0185, .0036), (1, .72 * k, 1.130, .10, .020, 55 * k, 10, .130, .0165, .0034))]], (1.2, 1.25, .75))],   # 帯のすぐ上のたまり・背中・わきの前後・ポケットの角から・前身頃
            pose=[*[q for s in S2 for q in jpose(s)], ("bend", [("T", s, trunk(s), 51 + s, [("zig", 4, .85, 1.110, .80, .055, 9, .130, .0120, .0078), ("fan", 3, 2.0, 1.350, -60, -25, .010, .230, .0130, .0042), ("fan", 2, 3.0, 1.390, -100, -80, .010, .240, .0140, .0034)]) for s in S2], lambda P: .7 * sm((P[:, 1] - .03) / .05)), ("twist.L", tw_(32, 55), None), ("twist.R", tw_(-32, 56), None)],
            quiet=lambda P: np.maximum.reduce([.75 * C.boxes(P, [(.38, 1.08, 1.225, 1.385)]), .8 * C.boxes(P, [(.92, 1.02, 1.036, 1.345), (.37, 3.15, 1.385, 1.415)]), .97 * sm((1.040 - P[:, 2]) / .012), .9 * sm((P[:, 2] - 1.405) / .03) * (abs(P[:, 0]) < .2), .9 * sm((OPEN(1.2) + .030 - abs(P[:, 0])) / .02) * (P[:, 1] < 0)])); bv = C.tree(jk); W = lambda *a, **k: C.wrap(bv, *a, **k)
    P, N = C.co(jk), C.nrm(jk)
    for s, k in ((1, "L"), (-1, "R")): x = P[:, 0] * s; C.FLEX["A_jacket"][1].append(("down." + k, "down." + k, -N * (.024 * np.exp(-((x - .200) / np.where(x < .200, .050, .045)) ** 2) * sm((N[:, 2] - .05) / .5))[:, None]))   # 腕を下ろすと袖山が丸く盛り上がる分を沈め、肩先へなだらかに下げる
    edge = lambda s, o=.0015: np.array([np.array(W(s * math.asin(min(1, (OPEN(z) + .001) / .19)), z, o)) for z in np.linspace(.986, 1.455, 60)])
    def front(s, o):                                             # 前端の線(服のふちの点を高さ順に)
        P = C.co(jk); q = P[(abs(P[:, 0] * s - np.array([OPEN(z) for z in P[:, 2]])) < .004) & (P[:, 1] < -.04)]; z = np.linspace(.972, 1.462, 70); i = np.argsort(q[:, 2]); q = q[i]; return np.stack([np.interp(z, q[:, 2], q[:, 0]) + s * o, np.interp(z, q[:, 2], q[:, 1]) - .0022, z], 1)
    ease_ = lambda q: np.stack([np.convolve(np.pad(q[:, i], 6, mode="reflect", reflect_type="odd"), np.ones(13) / 13, "valid") for i in range(3)], 1); fe = {s: ease_(front(s, .004)) for s in S2}; fo = {s: ease_(front(s, .024)) for s in S2}
    m["yoke"] = .012; C.bind(C.thick(jk, .0016), arm, m); m.pop("yoke"); obs.append(jk)
    snap = lambda q: [(lambda h: np.array(h[0]) + np.array(h[1]) * .0024)(bv.find_nearest(Vector(p))) for p in q]; fo = {s: np.array([b for a, b in zip(fo[s], snap(fo[s])) if abs(a[2] - b[2]) < .003]) for s in S2}   # 縫い目は布の面に乗せる。すその下にはみ出す分は縫わない
    line = lambda q: np.stack([np.convolve(np.pad(q[:, i], 9, mode="reflect", reflect_type="odd"), np.ones(19) / 19, "valid") for i in range(3)], 1)   # 縁取りは細かいしわに付いて波打たせない
    add(jk, C.tubes("A_ziptape", [fe[s] for s in S2], .0030, navy), C.dashes("A_zip", [fe[s] + (-s * .004, -.0012, 0) for s in S2], .0017, zipm, .0032, .0016), C.dashes("A_st_front", [fo[s] for s in S2], .00045, nthread))
    pk = lambda pts, n=26, o=.0030, **k: [C.path(bv, [(s * a, b) for a, b in pts], n, o, **k) for s in S2]
    add(jk, C.tubes("A_pipe", [line(np.array(q)) for q in pk([(.37, 1.383), (.62, 1.386), (.95, 1.396), (1.18, 1.404)], 120) + [np.array([C.wrap(bv, s * a, z, .0030 + .0050 * sm((z - 1.205) / .02)) for a, z in C.smooth([(.95, 1.345), (.93, 1.28), (.94, 1.18), (1.02, 1.036)], 130)]) for s in S2] + pk([(math.pi, 1.415), (2.6, 1.414), (2.15, 1.404), (1.95, 1.398)], 120)], .0006, pipe),
        C.dashes("A_st_back", pk([(2.10, 1.40), (2.28, 1.25), (2.34, 1.12), (2.36, 1.036)], 120) + pk([(2.14, 1.40), (2.32, 1.25), (2.38, 1.12), (2.40, 1.036)], 120), .00055, pipe), C.tubes("A_armseam", [C.path(bv, [(t, .196) for t in np.linspace(-1.8, 1.8, 9)], 110, .0022, "A", s) for s in S2], .0007, navy), C.dashes("A_st_arm", [C.path(bv, [(t, .190) for t in np.linspace(-1.8, 1.8, 9)], 110, .0022, "A", s) for s in S2], .0005, nthread), C.tubes("A_hemseam", [C.path(bv, [(t, 1.030) for t in np.linspace(s * .52, s * 3.13, 9)], 180, .0022) for s in S2], .0009, nthread),
        C.dashes("A_st_hem", [C.path(bv, [(t, h) for t in np.linspace(s * .52, s * 3.13, 9)], 180, .0022) for s in S2 for h in (1.036, .990)], .00045, nthread))
    for s in S2:
        q = lambda *c: C.quad(*[(s * a, b) for a, b in c])
        add(jk, C.patch(f"A_pocket{s}", bv, q((.43, 1.350), (1.06, 1.352), (1.03, 1.226), (.45, 1.222)), navy, .0016, .0014, .004), C.patch(f"A_flap{s}", bv, [[(s * (.39 + .69 * u), 1.374 + .006 * u - v * (.030 + .026 * (1 - abs(2 * u - 1)))) for u in np.linspace(0, 1, 15)] for v in np.linspace(0, 1, 7)], navy, .0070, .0020, .0030, pw=4),
            C.dashes(f"A_st_flap{s}", [C.path(bv, [(s * .41, 1.370), (s * .41, 1.3485), (s * .735, 1.3255), (s * 1.055, 1.3535), (s * 1.055, 1.376)], 50, .0115, sharp=True)], .00045, nthread))
        for a, h in ((.47, 1.008), (2.05, 1.008), (2.25, 1.008)): p, n = W(s * a, h, .0016, full=True); add(jk, C.knob(f"A_btn{s}{a}", p, n, .0075, .0028, dark), rigid=p)
        sec = (.0448, .0445, .0515); pr = [(.447, .0070), (.4480, .0120), (.4540, .0150), (.474, .0155), (.4885, .0145), (.4905, .0118), (.4925, .0138), (.510, .0122), (.527, .0098), (.5350, .0070), (.5370, .0035), (.5345, .0012), (.520, .0012), (.49, .0015)]   # 2回折った布。下へ行くほど腕に沿う
        add(jk, C.rumple(C.band(f"A_cuff{s}", pr, sec, navy, s=s, wob=.003, level=2, seg=48), [("A", s, lambda P: 1., 31 + s, [(10, 0, .490, 3.14, .035, 8, 22, .080, .0080, .0036)])], big=.0015, pose=[(f"elbow.{'L' if s > 0 else 'R'}", [("A", s, lambda P: 1., 37 + s, [(1, 1.57, .476, 0, 0, 10, 0, .150, .0120, .0100), (1, 1.50, .503, 0, 0, -12, 0, .160, .0120, .0095), ("fan", 3, 2.5, .490, -30, 30, .004, .110, .0125, .0082), ("fan", 3, .64, .490, 150, 210, .004, .110, .0125, .0082)], (1.1, 1.2, .7))], lambda P: np.full(len(P), .7))]))
    add(jk, C.patch("A_slpocket", bv, C.quad((-.05, .265), (.95, .265), (.95, .385), (-.05, .385)), navy, .0016, .0015, .003, kind="A"), C.dashes("A_st_sl", [C.path(bv, [(0., .268), (.9, .268)], 20, .005, "A"), C.path(bv, [(.45, .27), (.45, .38)], 20, .0055, "A")], .0006, pipe),
        C.dashes("A_st_sleeve", [C.path(bv, [(-1.1, .215), (-1.15, .33), (-1.2, .45)], 100, .0022, "A", s) for s in S2], .0005, pipe))
    k = [0, .30, .55, .80, 1]; u = np.linspace(-1, 1, 81); R = np.stack([np.interp(abs(u), k, x) for x in ((0, .056, .079, .088, .083), (.086, .064, .020, -.030, -.066), (1.510, 1.516, 1.517, 1.488, 1.450))], 1); R[:, 0] *= np.sign(u)   # えりの付け根。首の後ろ=0、前の端=±1
    for _ in range(12): R[1:-1] = .25 * R[:-2] + .5 * R[1:-1] + .25 * R[2:]
    for i in range(81): c, n, _, _ = bv.find_nearest(Vector(R[i])); f = sm((abs(u[i]) - .55) / .25); R[i] = R[i] * (1 - f) + (np.array(c) + np.array(n) * .003) * f   # 前は身頃の端に付ける
    def ring(t):
        p = np.array([np.interp(2 * t - 1, u, R[:, i]) for i in range(3)]); e = abs(2 * t - 1); d = p[:2] - (0, .010); d = d / np.linalg.norm(d) * (1 - e ** 3) + np.array((math.copysign(1, p[0]), -.10)) * e ** 3; return p, np.array((*(d / np.linalg.norm(d)), 0.))
    def prof(t):                                                 # 首に沿って立ち、短く折り返す。前の端だけ先のとがったえり先
        e = abs(2 * t - 1); h = .034 - .029 * e ** 3; i = .010 * (1 - e ** 4); w = .012 + .018 * e + .030 * e ** 4; b = -.012 - .006 * e + .014 * e ** 6; return [(.0, -.006), (-.55 * i, h * .5), (-i, h), (.004 - i, h + .0045), (.011 - i, h + .001), ((.011 - i + w) / 2 + .003, (h + b) / 2 + .002), (w, b)]
    cl = C.collar("A_collar", ring, prof, navy, bv, .0028, 56, 2, .0055, hug=lambda t: sm((abs(2 * t - 1) - .6) / .3)); cb = C.tree(cl); ce = []    # えり先のきわの縫い目
    for t in np.linspace(.03, .97, 130): (p, o), (w, b) = ring(t), prof(t)[-1]; q = p + o * (w - .006) + np.array((0, 0, b + .003)); q = q + np.array(bv.find_nearest(Vector(q))[1]) * .012; c = np.array(cb.find_nearest(Vector(q))[0]); ce.append(c + (q - c) / np.linalg.norm(q - c) * .0006)
    add(jk, cl, C.dashes("A_st_collar", [np.array(ce)], .0005, nthread))

    # ---- Tシャツ(前だけ見える)
    ts = C.garment("A_teeshirt", body.build(TORSO=TE), tee, dict(T=(2, 13)), 3, lambda P, N: C.folds(P, N, [((-.05, -.13, 1.28), (.04, -.13, 1.10), .016, .003), ((.06, -.13, 1.22), (-.02, -.12, 1.03), .018, .003), ((-.07, -.12, 1.06), (.05, -.12, 1.02), .012, .003)], 7., .0015)); C.rumple(ts, [("T", 1, lambda P: 1., 3, [(9, 0, 1.06, .5, .06, 0, 35, .070, .0090, .0020), (8, 0, 1.25, .5, .12, 60, 50, .080, .0100, .0014)])], big=0.); tb = C.tree(ts)
    rz = lambda t: 1.460 + .050 * ((1 - math.cos(t)) / 2) ** .75
    tb0 = tb; import bmesh; bm = bmesh.new(); bm.from_mesh(ts.data); bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x) > .100 and v.co.z < 1.46 or v.co.y > .03 or v.co.z > rz(math.atan2(abs(v.co.x), .005 - v.co.y)) + .005], context="VERTS"); bm.to_mesh(ts.data); bm.free(); tb = C.tree(ts)   # 上着に隠れる脇は消す
    rr = lambda t, o: C.wrap(tb0, t, rz(t), o)
    C.bind(C.thick(ts, .0012), arm, m); obs.append(ts); add(ts, C.tubes("A_neckrib", [[rr(t, .0006) for t in np.linspace(-math.pi, math.pi, 72)[:-1]]], .0062, tee, 10, closed=True))

    # ---- パンツ
    def legs(s):                                                 # 股から放射・ひざ裏・ひざの内外・すね・すその上のたまり・ももの弱いしわ・革袋の角から。外側=1.57
        return [("fan", 5, -1.25, .838, -40, 22, .012, .135, .0100, .0044), ("fan", 5, -1.95, .838, 150, 212, .012, .150, .0120, .0060), (3, -.35, .660, .40, .050, -55, 10, .160, .0130, .0042), (3, 2.9, .690, .55, .060, 35, 12, .150, .0130, .0042), (3, 3.14, .505, .80, .035, 0, 14, .150, .0150, .0056), (2, -.75, .478, .12, .020, 40, 5, .150, .0170, .0075), (1, .95, .455, 0, 0, -42, 0, .160, .0180, .0080),
                (1, .35, .395, 0, 0, -33, 0, .190, .0210, .0085), (1, -.55, .325, 0, 0, 24, 0, .200, .0230, .0082), (1, .75, .292, 0, 0, -14, 0, .190, .0210, .0074), (1, 2.85, .375, 0, 0, 24, 0, .190, .0210, .0075), (1, -2.5, .313, 0, 0, -20, 0, .200, .0230, .0076), (1, 2.9, .286, 0, 0, 7, 0, .190, .0190, .0064), (14, 0, .247, 3.14, .004, 90, 14, .034, .0045, .0017)]
    def lpose(s):
        k = "L" if s > 0 else "R"; on = lambda P: sm(P[:, 0] * s / .012) * sm((.885 - P[:, 2]) / .03)
        return [("knee." + k, [("L", s, on, 61 + s, [("zig", 5, 3.14, .505, .98, .050, 13, .110, .0105, .0092), ("fan", 5, 2.25, .505, 148, 212, .005, .130, .0110, .0048), ("fan", 5, -2.25, .505, -32, 32, .005, .130, .0110, .0048), ("fan", 5, 0, .530, 40, 140, .030, .130, .0110, .0042), ("fan", 3, 0, .465, -130, -50, .030, .100, .0105, .0036), (1, .2, .365, 0, 0, -26, 0, .180, .0190, .0046)])], lambda P: .8 * sm((P[:, 0] * s) / .01) * sm((.02 - P[:, 1]) / .04) * sm((P[:, 2] - .36) / .05) * sm((.66 - P[:, 2]) / .05), lambda P: 1 - .78 * sm((P[:, 1] + .03) / .05) * np.exp(-((P[:, 2] - .49) / .042) ** 2)),
                ("hip." + k, [("L", s, on, 63 + s, [("zig", 3, -.15, .775, 1.05, .055, 10, .190, .0180, .0140), ("zig", 2, -.25, .680, .85, .026, 13, .180, .0190, .0095), ("fan", 4, -1.15, .825, -75, -12, .010, .230, .0180, .0078), ("fan", 3, 1.25, .800, 200, 250, .010, .170, .0165, .0066), ("fan", 4, 2.9, .850, -130, -50, .014, .230, .0185, .0085), ("fan", 3, -1.95, .825, 160, 215, .010, .170, .0165, .0080)], (1.15, 1.2, .75)), ("T", s, lambda P: sm(P[:, 0] * s / .02 + .3) * sm((P[:, 2] - .870) / .02), 65 + s, [("zig", 2, .50, .905, .42, .016, 9, .090, .0100, .0058)])], lambda P: .85 * sm((P[:, 0] * s) / .01) * sm((P[:, 1] - .015) / .04) * sm((P[:, 2] - .55) / .05))]
    pt = C.rumple(C.garment("A_pants", body.build(TORSO=PT, LEG=PL), cargo, dict(T=(0, 3), C=(0, 0), L=(0, 15)), 4), [*[("L", s, lambda P, s=s: sm(P[:, 0] * s / .012) * sm((.885 - P[:, 2]) / .03), 21 + s, legs(s), (1.05, 1.25, .75)) for s in S2], ("T", 1, lambda P: sm((P[:, 2] - .855) / .03), 8, [(8, 0, .895, .9, .030, 0, 22, .080, .0085, .0022), (9, math.pi, .890, 1.0, .030, 0, 25, .090, .0090, .0022)])],
            pose=[q for s in S2 for q in lpose(s)],
            quiet=lambda P: np.maximum.reduce([.9 * C.boxes(P, [(.58, 1.90, .57, .78)], "L") * (P[:, 2] < .8), .97 * sm((P[:, 2] - .935) / .02), .92 * (P[:, 1] > 0) * sm((P[:, 2] - .805) / .055) * sm((abs(P[:, 0]) - .030) / .02), .95 * sm((.250 - P[:, 2]) / .010)]), big=.0022); pb = C.tree(pt); C.bind(C.thick(pt, .0014), arm, m); obs.append(pt)
    L = lambda pts, s, n=40, o=.0008: C.path(pb, pts, n, o, "L", s); P2 = lambda q, **k: C.patch(mt=cargo, bvh=pb, Q=q, kind="L", **k)
    add(pt, C.tubes("A_sideseam", [L([(1.62, .88), (1.62, .6), (1.62, .24)], s, 240, .0020) for s in S2], .0010, thread), C.dashes("A_st_side", [L([(1.56, .88), (1.56, .6), (1.56, .24)], s, 240, .0020) for s in S2], .00045, thread), C.tubes("A_fly", [C.path(pb, [(.0, 1.0), (.0, .90)], 40, .0020), C.path(pb, [(.16, 1.0), (.15, .93), (.02, .895)], 60, .0020)], .0009, thread))
    tm = C.garment("tmp", body.build(TORSO=PT, LEG=PL), cargo, dict(T=(0, 3), C=(0, 0), L=(0, 15)), 2); pb = C.tree(tm); bpy.data.objects.remove(tm)   # ポケット・革袋は、しわの無い面に沿わせて縁をまっすぐに
    for s in S2:
        add(pt, C.dashes(f"A_st_hemp{s}", [L([(t, .2440) for t in np.linspace(-math.pi, math.pi, 25)], s, 90, .0018)], .00045, thread))
        add(pt, P2(C.quad((.64, .735), (1.84, .735), (1.82, .572), (.66, .572), 10, 8), name=f"A_cargo{s}", s=s, off=.0015, t=.0016, puff=.011), P2(C.quad((1.08, .725), (1.38, .725), (1.38, .578), (1.08, .578), 4, 8), name=f"A_pleat{s}", s=s, off=.0125, t=.0014, puff=.003), P2(C.quad((.60, .778), (1.88, .778), (1.87, .716), (.61, .716), 10, 4), name=f"A_cflap{s}", s=s, off=.0135, t=.0020, puff=.003),
            C.dashes(f"A_st_cargo{s}", [L([(.665, .771), (.672, .7235), (1.24, .7225), (1.808, .7235), (1.815, .771)], s, 60, .0166)], .00045, thread), C.patch(f"A_bflap{s}", pb, C.quad((s * 2.20, .945), (s * 2.90, .945), (s * 2.88, .895), (s * 2.22, .895), 8, 4), cargo, .0045, .0024, .004), C.dashes(f"A_st_bflap{s}", [C.path(pb, [(s * 2.235, .942), (s * 2.245, .9035), (s * 2.29, .899), (s * 2.81, .899), (s * 2.855, .9035), (s * 2.865, .942)], 50, .0115, sharp=True)], .00045, thread), C.patch(f"A_bpocket{s}", pb, C.quad((s * 2.26, .925), (s * 2.84, .925), (s * 2.82, .805), (s * 2.28, .805), 8, 8), cargo, .0010, .0014, .003))

    # ---- 工具ベルト
    bt = [[C.wrap(pb, t, z, .008) for t in np.linspace(-math.pi, math.pi, 73)] for z in (.998, .990, .966, .958)]
    add(pt, C.grid("A_belt", np.array(bt)[:, ::-1], lea, .0042, 1), C.dashes("A_st_belt", [[C.wrap(pb, t, z, .0128) for t in np.linspace(-3.1, 3.1, 90)] for z in (.994, .962)], .0006, lth, .006, .0042))
    tip = lambda u: .902 + .010 * abs(u) + .024 * float(sm((abs(u) - .30) / .25))                    # 前当ての下のふち: 真ん中が下へとがる
    p, n = C.wrap(pb, 0, .979, .0155, full=True); add(pt, C.box("A_buckle", (.060, .005, .024), p, (0, 0, 0), steel, .0022), C.box("A_buckle2", (.030, .007, .012), p + (0, -.002, 0), (0, 0, 0), dark, .0015), *[C.knob(f"A_rv{x}", p + (x, -.002, 0), (0, -1, 0), .0035, .002, steel) for x in (-.023, .023)], rigid=p)
    add(pt, C.patch("A_apron", pb, [[(u * (.46 - .05 * v), .972 - v * (.972 - tip(u))) for u in np.linspace(-1, 1, 21)] for v in np.linspace(0, 1, 7)], lea, .005, .0035, .002), C.dashes("A_st_apron", [[C.wrap(pb, u * .41, tip(u) + .007, .0105) for u in np.linspace(-.93, .93, 60)]], .0006, lth, .006, .0042))
    for s in S2:
        Q = lambda *c, **k: C.quad(*[(s * a, b) for a, b in c], **k); pa = lambda pts, o: [C.path(pb, [(s * a, b) for a, b in pts], 60, o, sharp=True)]
        add(pt, C.patch(f"A_bag{s}", pb, Q((.30, .972), (1.50, .972), (1.46, .856), (.46, .822), nu=12), lea, .012, .0040, .004), C.patch(f"A_bagp{s}", pb, Q((.54, .936), (1.28, .944), (1.24, .862), (.60, .844), nu=14, nv=12), lea, .016, .0036, .026, True, pw=9), C.patch(f"A_bagq{s}", pb, Q((1.34, .948), (1.70, .948), (1.68, .856), (1.36, .856), nu=6), lea, .013, .0036, .008, True, pw=4),
            C.dashes(f"A_st_bag{s}", pa([(.325, .965), (.480, .829), (1.44, .862), (1.48, .965)], .0205) + pa([(.555, .930), (.612, .850), (1.228, .868), (1.268, .938)], .0235), .0007, lth, .0065, .0045))   # 革袋は面に沿って曲がる(固いままだと、しゃがんだとき太ももに埋まる)
        lp = [[C.wrap(pb, s * a, z, o) for a, o in ((1.40, .020), (1.43, .036), (1.50, .043), (1.58, .043), (1.65, .034), (1.68, .016))] for z in (.908, .904, .884, .880)]; add(pt, C.fix(C.grid(f"A_loop{s}", lp, tan, .0030, 1)), rigid=C.wrap(pb, s * 1.5, .894))   # 金づち掛け
        for a, h in ((.345, .958), (.505, .836), (1.42, .868), (1.46, .958)): q, n = C.wrap(pb, s * a, h, .0165, full=True); add(pt, C.knob(f"A_rb{s}{a}", q, n, .0042, .0026, steel), rigid=C.wrap(pb, s * a, h))
    hp = C.wrap(pb, -.86, .905); o, n = C.wrap(pb, -.86, .950, .0255, full=True); up = np.array((0, 0, 1.)); sd = np.cross(up, n); sd /= np.linalg.norm(sd); at = lambda a, b, c=0.: o + sd * a + up * b + n * c          # ペンチ(右前)
    hd = [[at(k * (.004 + .016 * math.sin(t * 2.2)), .030 - .085 * t, 0) for t in np.linspace(0, 1, 14)] for k in S2]
    add(pt, *[C.tubes(f"A_plh{i}", [h], [.0062 + .0012 * math.sin(3 * t) for t in np.linspace(0, 1, 14)], red, 10) for i, h in enumerate(hd)], C.lathe("A_plj", [(.010, -.006), (.0125, -.004), (.0125, .004), (.010, .006)], at(0, .036), n, dark), *[C.box(f"A_plb{k}", (.0095, .0105, .038), at(k * .0055, .056), (0, k * .10, -.86), dark, .002) for k in S2], rigid=hp)
    for i, (a, mt_) in enumerate(((-1.52, blue), (-1.43, red), (1.52, orange), (1.43, blue))):                              # ドライバー
        q, n = C.wrap(pb, a, .945, .024, full=True); add(pt, C.lathe(f"A_drv{i}", [(.003, -.06), (.003, -.012), (.006, -.010), (.0088, .002), (.0078, .016), (.0092, .030), (.0085, .046), (.005, .052)], q, (n[0] * .12, n[1] * .12, 1), mt_, 12), rigid=C.wrap(pb, a, .905))
    q, n = C.wrap(pb, .92, .930, .0275, full=True); add(pt, C.lathe("A_tape", [(.0180, -.0050), (.0190, -.0056), (.0290, -.0056), (.0300, -.0048), (.0300, .0048), (.0290, .0056), (.0190, .0056), (.0180, .0050)], q, n, tape, 48, True), rigid=C.wrap(pb, .92, .905))
    p = C.wrap(pb, math.pi, .965); add(pt, C.patch("A_backbag", pb, C.quad((2.72, .976), (3.56, .976), (3.52, .893), (2.76, .893), 12, 10), lea, .005, .004, .027, pw=5), C.patch("A_backflap", pb, C.quad((2.73, .932), (3.55, .932), (3.57, .981), (2.71, .981), 12, 6), lea, .0150, .003, .0205, True, pw=5), C.dashes("A_st_backbag", [C.path(pb, [(2.80, .9375), (3.48, .9375)], 30, .0395)], .0006, lth, .006, .0042), rigid=p)
    q = C.wrap(pb, -2.38, .978); add(pt, C.tubes("A_dring", [[C.wrap(pb, -2.38 + .085 * math.copysign(abs(math.cos(t)) ** .5, math.cos(t)), .976 + .017 * math.copysign(abs(math.sin(t)) ** .5, math.sin(t)), .0155) for t in np.linspace(0, 2 * math.pi, 25)[:-1]]], .0020, steel, 8, closed=True), rigid=q)

    # ---- 安全靴
    cage = body.build(LEG=BL, FOOT=BF, floor=.024, toe_tip=(.1005, -.210, .040))
    bo = C.garment("A_boots", cage, boot, dict(L=(12, 16), F=(0, 6)), 3, boot_shape); bb = C.tree(bo); C.bind(C.thick(bo, .0022), arm, dict(m, unwarp=lambda P: P - np.outer(sm((-.035 - P[:, 1]) / .04) * np.maximum(0, P[:, 2] - .045), (0, 0, 1)))); obs.append(bo)   # つま先の高い所を、すねの骨に付けない(足首を曲げると甲がつぶれる)
    def ray(x, z, y, s, o):                                      # 甲: 前ななめ上から当てる
        d = Vector((0, .75, -.66)); p, n, _, _ = bb.ray_cast(Vector((s * x, y, z)) - d * .3, d, .6); p, n = (p, n) if p else bb.find_nearest(Vector((s * x, y, z)))[:2]; return np.array(p) + np.array(n if n.y < .2 else -n) * o
    for s in S2:
        ey = [(.118 + .0 * i, y, z) for i, (y, z) in enumerate(((-.128, .09), (-.110, .104), (-.090, .118), (-.070, .135), (-.052, .158), (-.042, .185), (-.038, .212), (-.036, .240), (-.036, .268)))]
        R = lambda x, i, o: ray(.0965 + x, np.interp(i, range(9), [e[2] for e in ey]), np.interp(i, range(9), [e[1] for e in ey]), s, o); w = .0145; Z = np.linspace(-1, 1, 7)[:, None]
        def arch(a, c, b): n = np.array(bb.find_nearest(Vector(c))[1]); q = (a + b) / 2; c = q + n * .001 if (q - c) @ n > 0 else c; return c + (b - a) / 2 * Z + ((a + b) / 2 - c) * Z ** 2                 # 両はしと真ん中の3点だけ面に付ける(べろの溝に沿って波打たせない)
        add(bo, C.tubes(f"A_lace{s}", [arch(R(-w, i, .0040), R(0, i, .0066), R(w, i, .0040)) for i in range(7)] + [arch(R(-k * w, i, .0042), R(0, i + .5, .0070 + (k > 0) * .0030), R(k * w, i + 1, .0042)) for i in range(6) for k in S2], .0023, lace, 6))
        for i in range(7): [add(bo, C.knob(f"A_eye{s}{k}{i}", R(k * (w + .004), i, .0026), (0, -.8, .6) if i < 5 else (0, -1, 0), .0040, .0022, eye)) for k in S2]
        bw = lambda pts: np.array([ray(.0965 + x, z, np.interp(z, [e[2] for e in ey], [e[1] for e in ey]), s, o) for x, z, o in C.smooth(pts, 24)])   # ちょう結び
        add(bo, C.tubes(f"A_bow{s}", [bw(p) for k in S2 for p in ([(0, .192, .010), (k * .012, .199, .013), (k * .026, .193, .011), (k * .029, .176, .009), (k * .019, .170, .010), (k * .006, .184, .012), (0, .191, .010)], [(0, .191, .011), (k * .008, .176, .012), (k * .013, .156, .010), (k * .017, .140, .007)])], .0021, lace, 6), C.knob(f"A_bowknot{s}", R(0, 4.95, .0085), (0, -1, 0), .0052, .0050, lace),
            C.dashes(f"A_st_eye{s}", [np.array([R(k * .0295, i, .0030) for i in np.linspace(0, 6, 40)]) for k in S2], .0006, seam, .0045, .0034), C.dashes(f"A_st_rim{s}", [[C.wrap(bb, t, .1950, .0026, "L", s) for t in np.linspace(.62, 2 * math.pi - .62, 60)]], .0006, seam, .0045, .0034),
            C.dashes(f"A_st_stay{s}", [[C.wrap(bb, math.pi + k * .155, z, .0026, "L", s) for z in np.linspace(.116, .192, 20)] for k in S2], .0006, seam, .0045, .0034))
        th = lambda y: math.atan2(.055, .005 - y); hz = np.linspace(.040, .1105, 14); e = [(th(ctr(z) + .004), z) for z in hz]; e += [(t, .1105) for t in np.linspace(e[-1][0], 2 * math.pi - e[-1][0], 40)[1:-1]] + [(2 * math.pi - t, z) for t, z in e[::-1]]
        def hit(o, d): p, n, _, _ = bb.ray_cast(Vector(o), Vector(d), .2); p, n = (p, n) if p else bb.find_nearest(Vector(o) + Vector(d) * .09)[:2]; return np.array(p) + np.array(n if n.dot(Vector(d)) < 0 else -n) * .0024
        side = lambda k, y, z: hit((s * (.0965 + k * .09), y, z), (-s * k, 0, 0)); down = lambda u, y: hit((s * (.0965 + u), y, .2), (0, 0, -1))
        add(bo, *boot_sole(f"A_sole{s}", bo, s, rub, lth), 
            C.dashes(f"A_st_heel{s}", [[C.wrap(bb, t, z, .0024, "L", s) for t, z in e]], .0006, seam, .005, .0035), C.dashes(f"A_st_toe{s}", [[side(-1, -.1245 - k, z) for z in np.linspace(.038, .070, 10)] + [down(u, cap(u) - k) for u in np.linspace(-.0485, .0525, 46)] + [side(1, -.1245 - k, z) for z in np.linspace(.070, .038, 10)] for k in (.0035, .0070)], .0006, seam, .005, .0035))
    sk = C.body_part("A_body", m, C.skin_mat(), lambda P: (abs(P[:, 0]) > .470) | ((P[:, 2] > 1.455) | (P[:, 2] > 1.415) & (P[:, 1] < 0)) & (abs(P[:, 0]) < .115)); from rig import skin; C.arm_detail(sk, m); skin(sk, arm, m); obs.append(sk)
    nl = C.nails(sk, m, C.mat("A_nail", (184, 134, 114), .36, .004, .00002, .03, spec=.5)); skin(nl, arm, m); obs.append(nl)
    for o in obs:                                               # 腰の革: ももを上げると、ももの上に乗ったまま、ひざの方へずれる
        if not o.name.startswith(LEATHER): continue
        P = C.co(o); q = low(P.mean(0))[None] if o.name.startswith(TOOLS) else P; d = slid(q) - q; w = [sm(.5 + s * q[:, 0] / .08)[:, None] for s in S2]; C.HANG[o.name] = [(f"hip.{k}", np.broadcast_to(d * v, P.shape)) for k, v in zip("LR", w) if v.max() > .01]
    fl = [f"A_{k}{s}" for k in ("pocket", "flap") for s in S2]; C.SEAT.update({k: ["A_jacket", *fl] for k in ("A_st_front", "A_pipe", "A_st_back", "A_armseam", "A_st_arm", "A_hemseam", "A_st_hem", "A_st_sleeve")}, A_st_sl=["A_slpocket", "A_jacket"], A_st_collar=["A_collar"], A_st_apron=["A_apron"], **{f"A_st_bag{s}": [f"A_bag{s}", f"A_bagp{s}"] for s in S2}, **{f"A_st_flap{s}": [f"A_flap{s}"] for s in S2},
        **{k: ["A_pants"] for k in ("A_sideseam", "A_st_side", "A_fly", "A_st_hemp1", "A_st_hemp-1")}, **{f"A_st_{a}{s}": [f"A_{b}{s}"] for s in S2 for a, b in (("cargo", "cflap"), ("bflap", "bflap"))})
    C.flex(obs, arm); return obs
