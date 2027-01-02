"""街の形の部品(自作。渋谷の街の組み立てコードから、実在の建物・地図に関わらない部分だけを抜き出した)。"""
import bpy, math, os, random, types
import numpy as np
from mathutils import Vector
import city_kit as ck, building_kit as bk, real as rl, props

NIGHT = True
TEXDIR = ''
ROOT = None
HP = None
OPEN = []                                                                 # 窓を付ける向き。空なら全部。それ以外の壁は窓なし
CUR = []
USE_ROOM = [False]
BACK = [False]                                                            # True なら、開いていない向きにも小窓を付ける(屋上から見える側面と裏)


MATS = {}


def mat(name, col=(.5, .5, .5), rough=.7, metal=0., emit=0., ecol=None):
    if name not in MATS:
        MATS[name] = ck.plain_mat('sb_' + name, col, rough, metal, ecol or col if emit else None, emit)
    return MATS[name]


def imat(name, file, day=0.25, night=1.3):
    """絵を貼る材質(看板・ビジョン)。夜は光る"""
    if name in MATS: return MATS[name]
    m, nt, out = bk.new_material('sb_' + name); t = nt.nodes.new('ShaderNodeTexImage')
    t.image = bpy.data.images.load(os.path.join(TEXDIR, file), check_existing=True); t.image.pack()
    b = bk.principled(nt, **{'Roughness': .35, 'Emission Strength': night if NIGHT else day})
    nt.links.new(t.outputs['Color'], b.inputs['Emission Color'])
    if name == 'screen': b.inputs['Base Color'].default_value = (.02, .02, .022, 1); b.inputs['Roughness'].default_value = .9; b.inputs['Specular IOR Level'].default_value = .1      # LEDの面は消えると黒くつやがない。つやがあると夕空が映って白い板に見える
    else: nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
    nt.links.new(b.outputs[0], out.inputs['Surface'])
    MATS[name] = m; return m


def styles():
    """外壁の様式"""
    W, G = rl.wall, rl.glass; al = mat('alu', (.42, .43, .44), .38, .8); dk = mat('sash', (.045, .046, .05), .4, .6); wh = mat('sash_w', (.62, .63, .63), .45, .2)
    clear = G('clear', 1.6, 2.2); office = G('office', 3., 2.4, (.70, .80, .80), .16, .55, (3900, 5600), blind=.45); tower = G('tower', 2.4, 4., (.55, .72, .82), .42, .50, (3600, 5200), blind=.25); green = G('green', 3., 3., (.58, .74, .70), .26, .5); store = G('store', 3.6, 4., (.95, .97, .95), .05, .96, (3900, 6000), 1.5, 7., True, 0., .10)
    A = lambda wall, frame=dk, glass=clear, **k: dict(dict(wall=wall, frame=frame, glass=glass, bay=2.8, floor=3.6, win=(.2, .8, .27, .80), d=.16, bars=(1, 0), sill=.05), **k)
    r = dict(
        white=A(W('tile_white', (.66, .66, .62), 'tile'), al), grey=A(W('conc_grey', (.40, .41, .41)), dk, office, bay=3.4, win=(.06, .94, .28, .80), bars=(2, 0)), beige=A(W('tile_beige', (.52, .43, .32), 'tile'), dk, win=(.24, .76, .26, .78), d=.2),
        dark=A(W('panel_dark', (.07, .073, .078), 'panel', .4, .4), dk, green, bay=1.7, win=(.04, .96, .10, .90), bars=(0, 1), sill=0.), brick=A(W('brick', (.30, .145, .085), 'brick'), wh, office, bay=3.2, win=(0., 1., .34, .84), bars=(1, 0)), band=A(W('panel_white', (.64, .65, .65), 'panel', .5), al, office, bay=3., win=(0., 1., .36, .82), bars=(1, 0), d=.10, sill=.08),
        balcony=A(W('tile_grey', (.46, .46, .44), 'tile'), dk, clear, bay=5.6, floor=3.3, win=(.08, .92, .34, .93), d=1.1, bars=(3, 0), sill=.04), old=A(W('conc_old', (.36, .35, .33), 'conc', .85, 0., 1.8), al, clear, bay=2.2, win=(.08, .92, .32, .82), bars=(1, 1), d=.12), curtain=A(W('panel_steel', (.24, .26, .28), 'panel', .35, .6), al, green, bay=1.5, win=(.025, .975, .03, .97), d=.05, bars=(0, 1), sill=0.),
        q=A(W('q', (.50, .52, .53), 'panel', .35, .5), al, G('q', 1.5, 3., (.72, .78, .80), .30, .30, (3000, 4200), .7, 6., blind=.12), bay=1.5, floor=3., win=(.03, .97, .02, .98), d=.09, bars=(0, 0), sill=0.),
        silver=A(W('panel_s', (.68, .69, .71), 'panel', .36, .55, .7), al, p=0.), fin_=A(W('fin_', (.56, .56, .54), 'conc', .75, 0., 1.7), dk, clear, bay=1.75, floor=3.55, win=(.13, .87, .10, .90), d=.62, cham=.26, bars=(1, 0), sill=0.),
        magnet=A(W('magnet', (.70, .71, .71), 'panel', .42, .15, 1.2), dk, clear, bay=4.6, floor=4.4, win=(.14, .86, .44, .60), d=.35, bars=(3, 0), p=.30), ekimae=A(W('ekimae', (.74, .72, .69), 'conc', .7, 0., .8), mat('red', (.42, .035, .045), .5), clear, bay=2.5, floor=3.3, win=(.12, .88, .12, .88), d=.42, bars=(1, 1), sill=0., extra=[('x', .12, .88, .12, .40, -.24)], x=mat('red', (.42, .035, .045), .5)),
        sss=A(W('sss', (.34, .41, .46), 'panel', .3, .7), al, tower, bay=1.55, floor=4.4, win=(.02, .98, .015, .985), d=.05, bars=(0, 0), sill=0., fin=.16), hikarie=A(W('hikarie', (.60, .62, .63), 'panel', .4, .2), al, tower, bay=1.6, floor=4.3, win=(.03, .97, .26, .98), d=.10, bars=(0, 0), sill=0.),
        hotel=A(W('hotel', (.62, .61, .58), 'conc', .7, 0., .8), al, clear, bay=3.3, floor=3.3, win=(.27, .73, .25, .82), d=.55, extra=[('w', 0., .10, 0., 1., .55)]), cerulean=A(W('cerulean', (.43, .38, .33), 'panel', .6), dk, clear, bay=2.6, floor=3.5, win=(.18, .82, .22, .84), d=.22),
        shop=A(W('shopw', (.22, .22, .22), 'panel', .5), dk, store, bay=3.6, floor=4.8, win=(.04, .96, .03, .72), d=.35, bars=(1, 0), sill=0.), station=A(W('station', (.55, .56, .57), 'panel', .5, .2), al, green, bay=6., floor=5., win=(.05, .95, .45, .75), bars=(3, 0)))
    for k, u in {'white': 'mix', 'grey': 'office', 'beige': 'mix', 'dark': 'office', 'brick': 'food', 'band': 'office', 'balcony': 'hotel', 'old': 'mix', 'curtain': 'office', 'q': 'qfront', 'fin_': 'depart', 'magnet': 'depart', 'ekimae': 'mix', 'sss': 'office', 'hikarie': 'office', 'hotel': 'hotel', 'cerulean': 'hotel', 'shop': 'shop'}.items(): r[k]['use'] = u      # 窓の奥に並べる内装の業種
    r['magnet']['x'] = dk; r['ekimae']['frame'] = al; return r


F_ = {}


def fac(n):
    if not F_: F_.update(styles())
    return F_[n]


ROOF = lambda: rl.roofmat('roof', (.25, .24, .22))
CONC = lambda: rl.wall('conc', (.42, .42, .40), 'conc', .9)

# ---------------------------------------------------------------- 形をためる(材質ごとに1メッシュ)
ACC = rl.ACC


def quad(m, P, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    P, uv = [tuple(p) for p in P], [tuple(q) for q in uv]
    if len(P) == 3: P.append(P[2]); uv = uv[:3] + [uv[2]]
    if isinstance(m, dict): m = m['wall']
    rl.quads(m, [P], [uv[:4]])


def flat(m, poly, z):
    """水平な多角形(へこみがあってもよい)"""
    from mathutils.geometry import tessellate_polygon
    P = [Vector((p[0], p[1], 0)) for p in poly]
    for t in tessellate_polygon([P]):
        q = [P[i] for i in t]
        if (q[1] - q[0]).cross(q[2] - q[0]).z < 0: q = q[::-1]
        quad(m, [(p.x, p.y, z) for p in q], [(p.x, p.y) for p in q])


def ccw(P):
    P = [tuple(p[:2]) for p in P]; a = sum(P[i - 1][0] * P[i][1] - P[i][0] * P[i - 1][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def rounded(P, r=.07, n=4):
    """反時計回りの多角形の角を半径 r で丸める -> [(点, 外向き, 元の角の番号)]"""
    out = []; N = len(P)
    for i in range(N):
        a, p, b = (np.array(P[k % N], float) for k in (i - 1, i, i + 1)); u, v = p - a, b - p; lu, lv = np.hypot(*u), np.hypot(*v)
        if min(lu, lv) < 1e-6: continue
        u, v = u / lu, v / lv; nu, nv = np.array([u[1], -u[0]]), np.array([v[1], -v[0]]); m = nu + nv; m /= np.hypot(*m) + 1e-9
        if u @ v > .98 or min(lu, lv) < 4 * r: out.append((p, m, i)); continue
        for t in np.linspace(0, 1, n): q = nu * (1 - t) + nv * t; out.append(((1 - t) ** 2 * (p - u * r) + 2 * t * (1 - t) * p + t * t * (p + v * r), q / (np.hypot(*q) + 1e-9), i))
    return out


def prism(poly, z0, z1, wall, roof=None, v0=None, parapet=0.):
    """多角形を立ち上げる。縦の角と笠木は丸める。壁のUVは m 単位"""
    P = ccw(poly); CUR[:] = [P]; K = rounded(P); s = 0.; w = wall['wall'] if isinstance(wall, dict) else wall; N = len(P); mit = []
    for i in range(N):                                                        # 元の角ごとの内向きの留め
        a, p, b = (np.array(P[k % N], float) for k in (i - 1, i, i + 1)); u, v = (p - a) / (math.dist(a, p) + 1e-9), (b - p) / (math.dist(b, p) + 1e-9); m = np.array([-u[1], u[0]]) + np.array([-v[1], v[0]]); mit.append(m / max(m @ m / 2, .5))
    at = lambda k, o: K[k][0] - K[k][1] * o if o < .1 else np.array(P[K[k][2]], float) + mit[K[k][2]] * o
    for k in range(len(K)):
        k2 = (k + 1) % len(K); a, b = K[k][0], K[k2][0]; L = math.dist(a, b)
        if isinstance(wall, dict): relief(a, b, z0, z1, wall)
        else: quad(wall, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(s, z0), (s + L, z0), (s + L, z1), (s, z1)])
        if parapet:                                                          # 手すり壁: 外・笠木(角を落とす)・内
            t = z1 + parapet; cap = mat('cap', (.52, .53, .53), .45, .6)
            for m, pr in ((w, [(0, z1), (0, t - .1)]), (cap, [(0, t - .1), (-.035, t - .1), (-.035, t - .02), (-.015, t), (.265, t), (.285, t - .02), (.285, t - .1)]), (w, [(.28, t - .1), (.28, z1)])):
                for (o, h), (o2, h2) in zip(pr, pr[1:]): quad(m, [(*at(k, o), h), (*at(k2, o), h), (*at(k2, o2), h2), (*at(k, o2), h2)], [(s, h + o), (s + L, h + o), (s + L, h2 + o2), (s, h2 + o2)])
        s += L
    flat(roof or ROOF(), P, z1 + (.02 if z1 > 2 else 0))                      # 最上階の部屋の天井と同じ高さにしない


def relief(a, b, z0, z1, st):
    """開いた向きの壁だけ窓を付ける。USE_ROOM なら奥に本物の部屋を置く"""
    L = max(math.dist(a, b), 1e-6); n = ((b[1] - a[1]) / L, (a[0] - b[0]) / L)
    if OPEN and max(n[0] * p + n[1] * q for p, q in OPEN) < .5:
        st = dict(wall=st['wall'], frame=st['frame'], glass=rl.glass('back', 1.4, 2., lit=.13, blind=.6, E=.8), bay=3.3, floor=st['floor'], win=(.30, .70, .30, .74), d=.14, bars=(1, 0), p=.85 if min(n[0] * p + n[1] * q for p, q in OPEN) < -.5 else .4) if BACK[0] else dict(st, blank=True)
    elif USE_ROOM[0] and 'use' in st and L > 1.3: P = np.array(CUR[0]); c = P.mean(0); st = dict(st, room=dict(bid=int(abs(c[0] * 131 + c[1] * 17)), use=st['use'], depth=min(np.ptp(P[:, 0]), np.ptp(P[:, 1])), poly=P))
    rl.relief(a, b, z0, z1, st)


def bar(m, p, q, r=.12):
    """2点を結ぶ角材(鉄骨)"""
    p, q = [float(v) for v in p], [float(v) for v in q]; x, y, z = q[0] - p[0], q[1] - p[1], q[2] - p[2]; l = math.sqrt(x * x + y * y + z * z) + 1e-9; x, y, z = x / l, y / l, z / l
    a = (y, -x, 0.) if abs(z) < .9 else (0., z, -y); l = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2); a = (a[0] / l * r, a[1] / l * r, a[2] / l * r); b = (y * a[2] - z * a[1], z * a[0] - x * a[2], x * a[1] - y * a[0])
    K = [(s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]) for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))]; at = lambda o, k: (o[0] + k[0], o[1] + k[1], o[2] + k[2]); rl.quads(m, [[at(p, i), at(p, j), at(q, j), at(q, i)] for i, j in zip(K, K[1:] + K[:1])], [((0, 0), (1, 0), (1, 1), (0, 1))] * 4)


def box(m, c, u, sx, sy, z0, z1):
    """中心 c、向き u(単位)の箱。UVは面ごとに m 単位"""
    u = np.array(u, float); v = np.array([-u[1], u[0]]); c = np.array(c, float)
    P = [c - u * sx / 2 - v * sy / 2, c + u * sx / 2 - v * sy / 2, c + u * sx / 2 + v * sy / 2, c - u * sx / 2 + v * sy / 2]
    e = min(.03, .1 * min(sx, sy, z1 - z0)) if min(sx, sy, z1 - z0) > .2 else 0.
    if not e:
        for a, b in zip(P, P[1:] + P[:1]):
            L = float(np.hypot(*(b - a))); quad(m, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], [(0, z0), (L, z0), (L, z1), (0, z1)])
        quad(m, [(*p, z1) for p in P], [(0, 0)] * 4); quad(m, [(*p, z0) for p in P[::-1]], [(0, 0)] * 4); return
    S = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; I = [p - u * a * e - v * b * e for p, (a, b) in zip(P, S)]                 # 角を落とした箱
    for k in range(4):
        k2 = (k + 1) % 4; d = P[k2] - P[k]; L = float(np.hypot(*d)); d = d / L; o = np.array([d[1], -d[0]]); a, b = P[k] + d * e, P[k2] - d * e; c2 = P[k2] - o * e
        quad(m, [(*a, z0), (*b, z0), (*b, z1 - e), (*a, z1 - e)], [(0, z0), (L, z0), (L, z1), (0, z1)]); quad(m, [(*b, z0), (*c2, z0), (*c2, z1 - e), (*b, z1 - e)], [(L, z0), (L + e, z0), (L + e, z1), (L, z1)])
        quad(m, [(*a, z1 - e), (*b, z1 - e), (*I[k2], z1), (*I[k], z1)], [(0, z1), (L, z1), (L, z1 + e), (0, z1 + e)]); quad(m, [(*b, z1 - e), (*c2, z1 - e), (*I[k2], z1)], [(L, z1)] * 3)
    quad(m, [(*p, z1) for p in I], [(0, 0), (sx, 0), (sx, sy), (0, sy)]); quad(m, [(*p, z0) for p in P[::-1]], [(0, 0)] * 4)


def ngon(c, r, n=40): return [(c[0] + r * math.cos(i / n * math.tau), c[1] + r * math.sin(i / n * math.tau)) for i in range(n)]


def ribbon(m, line, w, z0, z1, off=0., side=None, zf=None):
    """折れ線に沿う帯(厚み z0〜z1)。 zf(点番号)=高さの加算"""
    P = np.array(line, float); t = np.gradient(P, axis=0); t /= np.hypot(*t.T)[:, None] + 1e-9; n = np.stack([-t[:, 1], t[:, 0]], 1); P = P + n * off
    L, Rr = P + n * w / 2, P - n * w / 2; s = 0.; h = zf or (lambda i: 0.)
    for i in range(len(P) - 1):
        d = math.dist(P[i], P[i + 1]); a, b = h(i), h(i + 1)
        if d < .01: continue
        quad(m, [(*Rr[i], z1 + a), (*Rr[i + 1], z1 + b), (*L[i + 1], z1 + b), (*L[i], z1 + a)], [(0, s), (0, s + d), (w, s + d), (w, s)])
        if z1 - z0 > .02:
            sm = side or m
            quad(sm, [(*L[i], z1 + a), (*L[i + 1], z1 + b), (*L[i + 1], z0 + b), (*L[i], z0 + a)], [(s, z1), (s + d, z1), (s + d, z0), (s, z0)])
            quad(sm, [(*Rr[i + 1], z1 + b), (*Rr[i], z1 + a), (*Rr[i], z0 + a), (*Rr[i + 1], z0 + b)], [(s + d, z1), (s, z1), (s, z0), (s + d, z0)])
            quad(sm, [(*L[i], z0 + a), (*L[i + 1], z0 + b), (*Rr[i + 1], z0 + b), (*Rr[i], z0 + a)])
        s += d


flush = rl.flush


def tile(sheet, i):
    nx, ny = {'v': (16, 1), 'h': (4, 6), 's': (3, 2)}[sheet]; x, y = i % nx, ny - 1 - i // nx % ny
    return [(x / nx, y / ny), ((x + 1) / nx, y / ny), ((x + 1) / nx, (y + 1) / ny), (x / nx, (y + 1) / ny)]


SM = {'v': lambda: imat('sign_v', 'sign_v.png', .08, 1.3), 'h': lambda: imat('sign_h', 'sign_h.png', .08, 1.2), 's': lambda: imat('screen', 'screen.png', .45, 2.0)}


def panel(sheet, i, a, b, z0, z1, out=.25, back=True):
    """壁の a→b(反時計回りの壁の向き)に、外へ out 離して絵を貼る"""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / math.dist(a, b); n = np.array([d[1], -d[0]]); A, B = a + n * out, b + n * out
    quad(SM[sheet](), [(*A, z0), (*B, z0), (*B, z1), (*A, z1)], tile(sheet, i))
    if back:
        m = mat('frame', (.06, .06, .065), .6, .3); e = .02; A2, B2 = a + n * .02, b + n * .02
        quad(m, [(*B2, z0), (*A2, z0), (*A2, z1), (*B2, z1)]); quad(m, [(*A, z1), (*B, z1), (*B2, z1), (*A2, z1)]); quad(m, [(*A2, z0), (*A, z0), (*A, z1), (*A2, z1)]); quad(m, [(*B, z0), (*B2, z0), (*B2, z1), (*B, z1)])


def vsign(i, p, d, n, z0, h, w=1.3):
    """袖看板: 壁の点 p から外向き n に張り出す(両面)"""
    p, n = np.array(p, float), np.array(n, float); d = np.array([-n[1], n[0]]); a, b = p + n * .25, p + n * (.25 + w); t = d * .16
    for s, (x, y) in ((1, (b, a)), (-1, (a, b))):
        quad(SM['v'](), [(*(x + t * s), z0), (*(y + t * s), z0), (*(y + t * s), z0 + h), (*(x + t * s), z0 + h)], tile('v', i))
    m = mat('frame', (.06, .06, .065), .6, .3)
    quad(m, [(*(b - t), z0), (*(b + t), z0), (*(b + t), z0 + h), (*(b - t), z0 + h)]); quad(m, [(*(a - t), z0 + h), (*(b - t), z0 + h), (*(b + t), z0 + h), (*(a + t), z0 + h)])


def zebra(a, b, w, z=.022):
    """横断歩道: 歩く向き a→b に、幅45cmの白線を45cmおき"""
    a, b = np.array(a, float), np.array(b, float); L = math.dist(a, b); d = (b - a) / L; n = np.array([-d[1], d[0]]); m = rl.paint('white')
    for s in np.arange(.2, L - .45, .9):
        p, q = a + d * s, a + d * (s + .45); quad(m, [(*(p - n * w / 2), z), (*(q - n * w / 2), z), (*(q + n * w / 2), z), (*(p + n * w / 2), z)])

