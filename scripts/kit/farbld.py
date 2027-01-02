"""通りの裏の街の建物。画面に大きく写る棟は、近くの建物と同じ部品(窓の奥行き・サッシ・屋上の設備・看板)の型を複製して置く。
VIEWS=映画のカメラ。px_per_m() で「1080p で 1m が何画素になるか」を出し、作り込みの段を決める。python farbld.py で計算だけの自己検査。"""
import math
import numpy as np

# 位置, 見る先, 縦画角。film.py の配置表から写した物(人に付くカメラは決めコマの位置)。カメラを変えたら、ここも直す
VIEWS = {'c08': ((-7, -7.3, 2.2), (17, 15, 11), 55), 'c31': ((-5.5, -10.5, 37.2), (-15.5, -15.6, 35.2), 42), 'c35': ((-7, -23, 38.6), (-18, 4, 38.5), 44), 'c41': ((-22, -40, 35), (-29.8, -17.2, 34.1), 9), 'c42': ((-49, -40, 41), (-14, -14, 27), 46), 'c43': ((-38, -22.5, 34.6), (-12, -6, 24), 50),
         'c45': ((-22.5, -10, 32.8), (-32, -16, 32.1), 17), 'c47': ((7., -74, 9), (-6, -12, 15), 44), 'c49': ((-36.5, -18.8, 33.3), (-30.2, -14.9, 31.8), 28), 'c53': ((-26.5, -19, 33.3), (-60, -10, 37), 46), 'c55': ((-309.9, -8, 3.5), (-316.9, 0, 6.8), 42), 'c56': ((-62, -34, 52), (-330, 0, 92), 44), 'c57': ((-318.9, -7.8, 199.3), (-330, 0, 200.8), 26.8),
         'c58': ((0, 0, 40), (0, .01, 0), 42), 'c59': ((-312.4, -39, 25), (-312.4, -9, 28), 15.2), 'c60': ((-225, -165, 98), (-290, 0, 92), 62), 'c61': ((-166.2, -6.5, 17.6), (-182.2, .6, 16.8), 42), 'c67': ((-1.5, -4.5, 1.6), (-11.6, 0, 6.6), 42), 'c82': ((17, -7.5, 5.5), (-40, 4, 8.5), 50), 'axis': ((15, -2.5, 9.5), (-30, 0, 13.5), 55)}
A_PX, B_PX = 2.5, 1.4                                                         # これ以上=形で作る / これ以上=屋上と箱の形だけ足す
HS = [8.6, 11.5, 15.3, 20.3, 27., 36., 48., 64., 85., 113.]; WS = [15.6, 25.]  # 型の高さと幅。置くときに少し伸び縮みさせて合わせる


def px_per_m(x, y, w, l, h):
    """棟ごとの、いちばん大きく写るカメラでの 画素/m(写らなければ0)"""
    R, best = np.hypot(w, l) / 2, np.zeros(len(x))
    for p, q, f in VIEWS.values():
        p = np.array(p, float); d = np.array(q, float) - p; d /= np.linalg.norm(d); r = np.array([d[1], -d[0], 0]); r /= np.linalg.norm(r); u = np.cross(r, d); t = math.tan(math.radians(f / 2)); C = np.column_stack([x, y, h / 2]) - p; z = C @ d
        vis = (z > -R) & (abs(C @ r) < t * 16 / 9 * np.maximum(z, 0) + R * 1.5) & (abs(C @ u) < t * np.maximum(z, 0) + np.hypot(R, h / 2) * 1.3); best = np.maximum(best, np.where(vis, 540 / (np.maximum(z - R, 4.) * t), 0.))
    return best


def fit(w, l, h):
    """棟の大きさ -> (高さの型, 幅の型, 倍率xyz)"""
    i = int(np.argmin([abs(math.log(h / q)) for q in HS])); j = int(w * l > 19.7 ** 2); return i, j, (w / WS[j], l / WS[j], h / HS[i])


_C = [(0, 2), (1, 2), (1, 3), (0, 3)]
_I = np.array([[(*_C[k], 4), (*_C[(k + 1) % 4], 4), (*_C[(k + 1) % 4], 5), (*_C[k], 5)] for k in range(4)] + [[(*c, 5) for c in _C]])


def boxes(*a):
    """箱の並び(x0, x1, y0, y1, z0, z1) -> (N*5, 4, 3) の面と UV(m)。前から 4*N 枚が壁、残りが上。底は無し"""
    B = np.stack(np.broadcast_arrays(*a), -1).astype(float).reshape(-1, 6); V = B[:, _I].transpose(1, 0, 2, 3); U = V[..., :2].copy(); w = np.stack([B[:, 1] - B[:, 0], B[:, 3] - B[:, 2]])
    U[:4, :, :, 1] = V[:4, :, :, 2]; U[:4, :, :, 0] = w[[0, 1, 0, 1]][:, :, None] * np.array([0, 1, 1, 0]); return V.reshape(-1, 4, 3), U.reshape(-1, 4, 2)


# ================================================================ ここから Blender の中だけで使う
def setup(roof):
    """roof=屋上の材質を返す関数"""
    global rl, F, bk, bpy, ROOF; import bpy, real as rl, forms as F, building_kit as bk
    ROOF = roof


def bx(m, *a): rl.quads(m, *boxes(*a))


def cyl(m, x, y, r, z0, z1, n=10, top=None):
    th = np.arange(n + 1) / n * math.tau; X, Y = x + r * np.cos(th), y + r * np.sin(th); z = X * 0
    rl.quads(m, np.stack([np.stack(q, -1) for q in ((X[:-1], Y[:-1], z[1:] + z0), (X[1:], Y[1:], z[1:] + z0), (X[1:], Y[1:], z[1:] + z1), (X[:-1], Y[:-1], z[1:] + z1))], 1)); C = np.stack([X, Y, z + z1], -1); rl.quads(top or m, [[C[0], C[k], C[k + 1], C[k + 2]] for k in range(1, n - 2, 2)])


def copy(m, lit=None):
    """遠景用の複製: 棟(オブジェクト)ごとに壁の明るさと窓の明かりを変える。光源として数えない。角の丸めは省く"""
    k = 'fx_' + m.name
    if k in bpy.data.materials: return bpy.data.materials[k]
    n = m.copy(); n.name = k; n.cycles.emission_sampling = 'NONE'; nt = n.node_tree; nb = bk.NB(nt); M = nb.m; rnd = nb.node('ShaderNodeObjectInfo').outputs['Random']; old = [q for q in nt.nodes]
    for q in old:
        if q.type == 'BEVEL':
            g = nb.node('ShaderNodeNewGeometry').outputs['Normal']; [nt.links.new(g, s) for s in [l.to_socket for l in q.outputs[0].links]]
    if m.name.startswith('rw_'):
        b = next(q for q in old if q.type == 'BSDF_PRINCIPLED'); s = b.inputs['Base Color']; r2 = nb.white(rnd, 3., 1.); nt.links.new(nb.vop('MULTIPLY', s.links[0].from_socket, nb.vscale(nb.vmix(nb.rgb((1.06, .98, .88)), nb.rgb((.90, .98, 1.08)), r2), M('ADD', .48, M('MULTIPLY', rnd, .55)))), s)
    if m.name.startswith('rg_'):
        off = nb.vec(M('FLOOR', M('MULTIPLY', rnd, 991.)), M('FLOOR', M('MULTIPLY', rnd, 87.)), 0.); uv = [q for q in old if q.type == 'TEX_COORD'][0].outputs['UV']; to = [l.to_socket for l in uv.links]; a = nb.vop('ADD', uv, off); [nt.links.new(a, s) for s in to]
        _, cv, _ = nb.sep(a); cv = M('FLOOR', cv); k2 = nb.white(rnd, 7., 2.); t = M('MULTIPLY', M('ADD', .03, M('MULTIPLY', M('MULTIPLY', k2, k2), .62)), M('ADD', .35, M('MULTIPLY', nb.white(cv, rnd, 4.), 1.3))); hit = 0      # 棟ごと・階ごとの点灯率
        for q in old:
            if q.type == 'MATH' and q.operation == 'LESS_THAN' and lit is not None and not q.inputs[1].links and abs(q.inputs[1].default_value - lit) < 1e-5: nt.links.new(t, q.inputs[1]); hit += 1
        assert lit is None or hit == 1, (m.name, hit)
    return n


LIT = .2137                                                                   # 複製のときに見つける目印の値


def styles():
    G = rl.glass; home, off, cur = G('far_home', 1.6, 2.2, lit=LIT, blind=.55, E=.9), G('far_off', 3., 2.4, (.70, .80, .80), .16, LIT, (3900, 5600), .8, blind=.45), G('far_cur', 2.4, 3.6, (.56, .72, .80), .36, LIT, (3700, 5300), .8, blind=.25); dk, al = F.mat('sash', (.045, .046, .05), .4, .6), F.mat('alu', (.42, .43, .44), .38, .8); W = rl.wall
    s = lambda w, f, g, **k: dict(dict(wall=w, frame=f, glass=g, bay=2.9, floor=3.5, win=(.2, .8, .27, .80), d=.16, bars=(1, 0), sill=0.), **k); w = lambda n: F.fac(n)['wall']; fin = lambda a, b, o, k='w': [(k, a, b, 0., 1., o)]
    return dict(white=s(w('white'), al, home), beige=s(w('beige'), dk, home, win=(.24, .76, .26, .78), d=.2), old=s(w('old'), al, home, bay=2.4, win=(.10, .90, .30, .80), bars=(1, 1)), grey=s(w('grey'), dk, off, bay=3.4, win=(.06, .94, .28, .80), bars=(2, 0)), band=s(w('band'), al, off, bay=3., win=(0., 1., .36, .82)), brick=s(w('brick'), dk, off, bay=3.2, win=(0., 1., .34, .84)),
                pier=s(w('beige'), dk, off, bay=3.6, win=(.14, .97, .24, .84), bars=(2, 0), extra=fin(0., .11, .38)), frame_=s(w('hotel'), al, off, bay=3.3, floor=3.6, win=(.13, .87, .22, .86), d=.5, extra=fin(0., .09, .30)), balcony=s(w('balcony'), dk, home, bay=5.4, floor=3.2, win=(.05, .95, .36, .94), d=1.1, bars=(3, 0), extra=fin(0., .03, .05)),
                rail=s(w('white'), dk, home, bay=4.8, floor=3.1, win=(.04, .96, .30, .93), d=1.2, bars=(3, 0), extra=[('f', 0., 1., .26, .31, .08)]), dark=s(w('dark'), dk, cur, bay=1.9, win=(.04, .96, .10, .92), bars=(0, 1)), curtain=s(w('curtain'), al, cur, bay=1.7, win=(.03, .97, .03, .97), d=.05, bars=(0, 1)), silver=s(w('hikarie'), al, cur, bay=1.9, floor=4., win=(.03, .97, .26, .97), d=.1, bars=(0, 0)), shop=dict(F.fac('shop'), glass=off, sill=0.))


LOW, MID, HIGH = ('white', 'beige', 'old', 'grey', 'balcony', 'rail', 'band', 'brick'), ('balcony', 'grey', 'pier', 'rail', 'band', 'dark', 'frame_', 'beige', 'brick', 'white'), ('frame_', 'curtain', 'pier', 'band', 'silver', 'dark', 'balcony', 'grey')


def rooftop(r, x0, x1, y0, y1, z, signs):
    """屋上1面: 塔屋・階段の扉・空調の列・受水槽・配管・ダクト・手すり・アンテナ"""
    gv, dk, cr, wh, tk = F.mat('galv_f', (.40, .41, .42), .45, .7), F.mat('sw_dark', (.03, .03, .035), .6), F.mat('sw_ac', (.58, .57, .53), .6), F.fac('white')['wall'], F.mat('tank_f', (.50, .53, .50), .6); W, L = x1 - x0, y1 - y0; occ = []
    for q in (.55, 1.0):                                                       # 手すり壁の上の手すり
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))): a, b = np.array(a), np.array(b); i = np.sign([x0 + x1 - a[0] - b[0], y0 + y1 - a[1] - b[1]]) * .16; F.bar(gv, (*(a + i), z + 1.0 + q), (*(b + i), z + 1.0 + q), .022)
    for s in np.arange(.2, W, 1.9): [F.bar(gv, (x0 + s, y, z + 1.0), (x0 + s, y, z + 2.0), .018) for y in (y0 + .16, y1 - .16)]
    for s in np.arange(1.2, L - .5, 1.9): [F.bar(gv, (x, y0 + s, z + 1.0), (x, y0 + s, z + 2.0), .018) for x in (x0 + .16, x1 - .16)]

    def spot(w, l, n=30):
        if W < w + 2.2 or L < l + 2.2: return
        for _ in range(n):
            x, y = r.uniform(x0 + 1. + w / 2, x1 - 1. - w / 2), r.uniform(y0 + 1. + l / 2, y1 - 1. - l / 2)
            if all(abs(x - a) > (w + c) / 2 + .5 or abs(y - b) > (l + d) / 2 + .5 for a, b, c, d in occ): occ.append((x, y, w, l)); return x, y
    w, l, h = min(r.uniform(3.2, 6.5), W * .42), min(r.uniform(3., 5.), L * .42), r.uniform(2.6, 3.4); q = spot(w, l)
    if q:
        x, y = q; bx(wh, x - w / 2, x + w / 2, y - l / 2, y + l / 2, z, z + h); bx(gv, x - w / 2 - .12, x + w / 2 + .12, y - l / 2 - .12, y + l / 2 + .12, z + h, z + h + .16); bx(dk, x - .45, x + .45, y - l / 2 - .04, y - l / 2, z + .1, z + 2.1); bx(F.mat('glow_roofl', (1., .86, .62), .4, 0., 2.5, (1., .86, .62)), x - .2, x + .2, y - l / 2 - .14, y - l / 2, z + 2.25, z + 2.37)
        for i in range(7): bx(gv, x + w / 2, x + w / 2 + .05, y - .7, y + .7, z + .8 + i * .17, z + .88 + i * .17)
        t = z + h + .16
        if r.random() < .5: bx(dk, x - 1., x + 1., y - 1., y + 1., t, t + .35); bx(tk, x - .95, x + .95, y - .95, y + .95, t + .35, t + 2.2); [bx(tk, x - 1., x + 1., y - 1., y + 1., t + .35 + k, t + .42 + k) for k in (0., .6, 1.2, 1.78)]
        else:
            F.bar(gv, (x, y, t), (x, y, t + 5.), .035)
            for k in (3.1, 3.7, 4.4): F.bar(gv, (x - .75, y, t + k), (x + .75, y, t + k), .014); [F.bar(gv, (x - .7 + .28 * i, y - .32, t + k), (x - .7 + .28 * i, y + .32, t + k), .009) for i in range(6)]
    for _ in range(1 + int(W * L / 120)):                                       # 室外機の列: 架台、前面の格子、上のファン、つなぐ配管
        n, m = int(r.integers(3, 7)), int(r.integers(1, 3)); w, l = n * 1.06, m * 1.5; q = spot(w, l) or spot(w := 2.12, l := 1., 12)
        if not q: continue
        for i in range(int(w / 1.06)):
            for j in range(max(1, int(l / 1.5))):
                X, Y = q[0] - w / 2 + .53 + i * 1.06, q[1] - l / 2 + .5 + j * 1.5; bx(cr, X - .47, X + .47, Y - .38, Y + .38, z + .18, z + 1.72); bx(dk, X - .42, X + .42, Y - .40, Y - .38, z + .5, z + 1.45); cyl(dk, X, Y, .33, z + 1.72, z + 1.77, 10); [F.bar(cr, (X - .33, Y + e, z + 1.79), (X + .33, Y + e, z + 1.79), .012) for e in (-.15, 0., .15)]
        bx(gv, q[0] - w / 2, q[0] + w / 2, q[1] - l / 2, q[1] + l / 2, z + .1, z + .18); [F.bar(cr, (q[0] - w / 2 - .6, q[1] + l / 2 + e, z + .22), (q[0] + w / 2, q[1] + l / 2 + e, z + .22), .05) for e in (.12, .28)]
    q = spot(3.2, 1.3)
    if q: bx(cr, q[0] - 1.6, q[0] + 1.6, q[1] - .6, q[1] + .6, z + .12, z + 2.3); [bx(dk, q[0] + e - .012, q[0] + e + .012, q[1] - .62, q[1] - .6, z + .2, z + 2.2) for e in (-.8, 0., .8)]                # 受変電の箱
    if W * L > 300:
        q = spot(3., 3.)
        if q: cyl(tk, *q, 1.35, z + .5, z + 2.9, 16); cyl(dk, *q, .9, z + 2.9, z + 3.3, 14); [F.bar(gv, (q[0] + a, q[1] + b, z), (q[0] + a, q[1] + b, z + .5), .06) for a in (-.9, .9) for b in (-.9, .9)]      # 冷却塔
    a, b = r.uniform(x0 + 1, x1 - 1, 2), r.uniform(y0 + 1, y1 - 1, 2); bx(gv, min(a), max(a) + .5, b[0], b[0] + .45, z + .35, z + .8); [F.bar(cr, (x0 + .6, b[1] + e, z + .15), (x1 - .6, b[1] + e, z + .15), .045) for e in (0., .16)]
    if signs:                                                                  # 屋上の広告塔
        w = min(W - 1.5, 9.); c = (x0 + x1) / 2; F.panel('s', int(r.integers(6)), (c - w / 2, y0 + .9), (c + w / 2, y0 + .9), z + 2.2, z + 2.2 + w * .4, .1); [F.bar(gv, (c + e * w, y0 + .9, z), (c + e * w, y0 + .9, z + 2.3), .07) for e in (-.45, -.15, .15, .45)]; [F.bar(gv, (c + e * w, y0 + .9, z + 2.), (c + e * w, y0 + 2.9, z), .05) for e in (-.45, .45)]


def proto(i, j, v):
    """型1つ: 高さ i・幅 j・番号 v -> メッシュ(原点=足元の中心)"""
    H, W = HS[i], WS[j]; r = np.random.default_rng(i * 100 + j * 10 + v); T = styles(); K = LOW if H < 16 else MID if H < 40 else HIGH; st = T[K[(v * 3 + i + j * 2) % len(K)]]; h = W / 2; z0 = -.3; shape = 'box set wing stair core'.split()[(v + i) % 5]; F.OPEN[:] = []; F.USE_ROOM[0] = False; g = 4.4 if r.random() < .6 and H > 10 else 0.
    R = lambda a, b, c, d: [(a, c), (b, c), (b, d), (a, d)]; parts = [(-h, h, -h, h, H)]; st2 = 0.
    if shape == 'set' and H > 14: parts = [(-h, h, -h, h, H * .68), (-h * .72, h * .8, -h * .62, h * .8, H)]
    if shape == 'wing': parts = [(-h, h * .35, -h, h, H), (h * .35, h, -h, h * .45, H * (.55 if H > 14 else .7))]
    if shape == 'stair': st2 = 1.5; parts = [(-h, h - st2, -h, h, H)]
    if shape == 'core': parts = [(-h, h, -h, h, H - 3.), (-h * .5, h * .1, h * .1, h * .9, H)]
    low = z0
    for n, (a, b, c, d, top) in enumerate(parts):
        if shape in ('set', 'core') and n: low = parts[0][4]
        s = low
        if g and low < 0: F.prism(R(a, b, c, d), z0, g, T['shop']); F.prism(R(a - .1, b + .1, c - .1, d + .1), g, g + .35, F.mat('fascia', (.10, .10, .105), .5, .3)); s = g + .35
        F.prism(R(a, b, c, d), s, top - 1.0, st if not (shape == 'core' and n) else dict(st, blank=True), ROOF(), parapet=1.0)
        if not (shape == 'core' and n) and min(b - a, d - c) > 4: rooftop(r, a, b, c, d, top - 1.0, n == len(parts) - 1 and v % 4 == 1 and H > 16)
    a, b, c, d, top = parts[0]; top = top - 1.0
    if st2:                                                                    # 外階段: 踊り場、斜めの段板、手すり
        gv = F.mat('galv_f', (.40, .41, .42), .45, .7); fl = 3.5
        for k in range(int((top - .5) / fl)):
            z = .1 + k * fl; bx(gv, b + .05, b + 1.35, -2.9, -1.8, z + fl - .08, z + fl); bx(gv, b + .05, b + 1.35, 1.8, 2.9, z + fl / 2 - .08, z + fl / 2)
            for x, y, y2, q in ((b + .05, -1.8, 1.8, z), (b + .72, 1.8, -1.8, z + fl / 2)):
                e = .62; f = q + fl / 2; P = [(x, y, q), (x + e, y, q), (x + e, y2, f), (x, y2, f)]; F.quad(gv, P); F.quad(gv, P[::-1]); [F.bar(gv, (x + w, y, q + 1.), (x + w, y2, f + 1.), .025) for w in (0., e)]
            [F.bar(gv, (b + 1.35, y, z + q), (b + 1.35, y, z + q + 1.1), .025) for q, y in ((fl, -2.9), (fl, -1.8), (fl / 2, 1.8), (fl / 2, 2.9))]; F.bar(gv, (b + 1.35, -2.9, z + fl + 1.05), (b + 1.35, -1.8, z + fl + 1.05), .03); F.bar(gv, (b + 1.35, 1.8, z + fl / 2 + 1.05), (b + 1.35, 2.9, z + fl / 2 + 1.05), .03)
        [F.bar(gv, (b + 1.3, y, 0), (b + 1.3, y, top), .07) for y in (-2.9, 2.9)]
    pp = F.mat('pipe_f', (.34, .34, .33), .5)
    for x in (a + .35, a + .6, b - .5): F.bar(pp, (x, d + .09, 0), (x, d + .09, top), .05)
    if g:                                                                      # 店の看板
        for x in np.arange(a + 1., b - 4.2, 5.4): F.panel('h', int(r.integers(24)), (x, c), (x + 4., c), g + .5, g + 1.5, .22)
        if v % 2: F.vsign(int(r.integers(16)), (b - .5, c), None, (0., -1.), 6.5, min(9., H - 8.), 1.) if H > 14 else 0
    me = bake('FARB_%d%d%d' % (i, j, v)); return me


def bake(name):
    """ためた面を、材質つきの1メッシュにする"""
    A = list(rl.ACC.values()); V, U = np.concatenate([q for a in A for q in a[1]]), np.concatenate([q for a in A for q in a[2]]); n = len(V); I = np.repeat(np.arange(len(A)), [sum(map(len, a[1])) for a in A]); me = bpy.data.meshes.new(name); me.vertices.add(n * 4); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.add(n * 4); me.loops.foreach_set('vertex_index', np.arange(n * 4, dtype=np.int32)); me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * 4, 4, dtype=np.int32))
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', U.astype(np.float32).ravel()); [me.materials.append(copy(a[0], LIT if a[0].name.startswith('rg_far_') else None)) for a in A]; me.polygons.foreach_set('material_index', I.astype(np.int32)); me.update(calc_edges=True); rl.ACC.clear(); return me


NV = [3, 4, 6, 7, 7, 5, 4, 3, 3, 2]                                            # 高さの型ごとの種類の数


def test():
    x = np.array([-60., 0., 3000.]); y = np.array([110., 60., -3000.]); o = np.full(3, 15.); p = px_per_m(x, y, o, o, o * 2); assert p[0] > 30 and 2 < p[1] < 40 and p[2] < .5, p
    for w, l, h in ((12.7, 18.8, 7.5), (20.5, 30.4, 22.), (30., 21., 118.), (14., 14., 31.)): i, j, s = fit(w, l, h); assert .78 < min(s) and max(s) < 1.26, (w, l, h, s)
    V, U = boxes([0, 5], [1, 7], 0, 1, 0, [2, 3]); assert V.shape == (10, 4, 3) == (*U.shape[:2], 3); n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); c = np.tile([[.5, .5, 1], [6, .5, 1.5]], (5, 1)); assert ((n * (V.mean(1) - c)).sum(1) > 0).all(), '面の向き'; print('farbld OK', p.round(1))


if __name__ == '__main__': test()
