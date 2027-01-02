"""戦う街。架空の東京の繁華街(OSM・実在の建物は使わない)。単位m。
向き: +X=画面右(Bの側)、-X=画面左(Aの側。広い通りが延び、突き当たりに塔)、-Y=手前、+Y=奥。交差点の中心=原点=Bの立ち位置。
build(near=True) で全部作り、pose(t) で「作品の時刻 t 秒」の形と明かりにする(どのコマからでも描ける)。個別: pose_bldg / pose_tower / pose_road / pose_rig / pose_glass / pose_dark / power。
明かりの区画はオブジェクトの pw(0〜1)。set_pw(区画, 値) で手動でも変えられる。"""
import bpy, math, os, random, sys, tarfile, time, types
import numpy as np
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, 'kit')]
import building_kit as bk, city_kit as ck, real as rl, props, rooms, vehicles, forms as F, farbld as fb, debris as db
import fracture as fr

TEX = os.path.abspath('base/tex')
MH, MF, CH, CF = 8., 13., 7., 11.5                                            # 広い通りの車道の半分・壁まで / 交わる道の車道の半分・壁まで
WEST, EAST, NS = -292., 132., 168.                                            # 通りの長さ
DB = (-28., -11.5, -29.5, -13.)                                               # 投げるビル(交差点の左手前の角)
EB = (-45.5, -28.6, -29.5, -13.)                                              # 隣(Aが飛びこむ店と、跳び移る屋上)
BRIDGE = 29.                                                                  # 歩道橋の位置(交わる道の奥)
PW = {}                                                                       # 区画 -> [オブジェクト]
LAMPS = []                                                                    # (オブジェクト, 点光源, x, 側)
S = types.SimpleNamespace(side=[], hmaps=[], Dshop=[], ft=None, fires=[])
TAU, T0 = math.tau, time.time()


def log(*a):
    try: import resource; g = '%.1fGB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576)
    except ImportError: g = ''
    print('CITY', *a, g, '%d秒' % (time.time() - T0), flush=True)


# ================================================================ 材質
def attr(nb, name): return nb.node('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name=name).outputs['Fac']


def wet(name, file, col, scale, tiles=None, puddle=.5):
    """雨上がりの路面: 低い所に水がたまり、街の灯りが映る"""
    m = rl.ground(name, file, col, scale, .55, tiles, patch=0. if tiles else .25); nt = m.node_tree; nb = bk.NB(nt); M = nb.m; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); P = nb.node('ShaderNodeNewGeometry').outputs['Position']
    Q = nb.vop('ADD', P, nb.vscale(nb.vec(nb.noise(P, .19, 3.), nb.noise(nb.vop('ADD', P, nb.vec(31., 7., 0.)), .23, 3.), 0.), 9.)); w = nb.sstep(M('ADD', M('ADD', M('MULTIPLY', nb.noise(Q, .085, 2., .5), .62), M('MULTIPLY', nb.noise(Q, .47, 5., .6), .26)), M('MULTIPLY', nb.noise(P, .031, 2.), .12)), puddle - .035, puddle + .125); fine = nb.noise(P, 3., 4.)
    q = b.inputs['Base Color']; nt.links.new(nb.vscale(q.links[0].from_socket, M('SUBTRACT', .80, M('MULTIPLY', w, .42))), q); nt.links.new(M('ADD', M('MULTIPLY', w, .03), M('MULTIPLY', M('SUBTRACT', 1., w), M('ADD', .20, M('MULTIPLY', fine, .22)))), b.inputs['Roughness'])
    if 'AB_DUST' not in bpy.data.node_groups: g = bpy.data.node_groups.new('AB_DUST', 'ShaderNodeTree'); g.interface.new_socket('dust', in_out='OUTPUT', socket_type='NodeSocketFloat'); v = g.nodes.new('ShaderNodeValue'); g.links.new(v.outputs[0], g.nodes.new('NodeGroupOutput').inputs[0]); S.dust = v.outputs[0]; S.dust.default_value = 0.
    # 崩れたあと: 粉のむら、砂粒、細かいひび。座標は物の上(割れて浮いた路面と一緒に動く)
    B = nb.node('ShaderNodeGroup'); B.node_tree = bpy.data.node_groups['AB_DUST']; O = nb.node('ShaderNodeTexCoord').outputs['Object']; r = nb.node('ShaderNodeVectorMath', operation='LENGTH'); nt.links.new(O, r.inputs[0]); on = M('MULTIPLY', B.outputs[0], nb.sstep(r.outputs['Value'], 34., 9.)); mid = nb.noise(O, 1.9, 6., .7)
    d = M('MULTIPLY', on, M('MULTIPLY', nb.sstep(M('ADD', M('MULTIPLY', nb.noise(O, .35, 6., .65), .7), M('MULTIPLY', nb.noise(O, 5., 4.), .3)), .36, .62), M('ADD', .30, M('MULTIPLY', nb.sstep(mid, .40, .60), .70))))
    V = nb.vop('ADD', O, nb.vscale(nb.vec(nb.noise(O, 2.6, 5., .7), nb.noise(nb.vop('ADD', O, nb.vec(9., 4., 2.)), 2.6, 5., .7), 0.), .5)); cr = None
    for k, e in ((.9, .009), (3.4, .016)): v = nb.node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE'); v.inputs['Scale'].default_value = k; nt.links.new(V, v.inputs['Vector']); q = M('MULTIPLY', nb.sstep(v.outputs['Distance'], e, e * .3), nb.sstep(nb.noise(O, .7 * k, 3.), .47, .55)); cr = q if cr is None else M('MAXIMUM', cr, q)
    gr = nb.node('ShaderNodeTexVoronoi'); gr.inputs['Scale'].default_value = 48.; nt.links.new(O, gr.inputs['Vector']); cs = nb.node('ShaderNodeSeparateColor'); nt.links.new(gr.outputs['Color'], cs.inputs[0]); cr = M('MULTIPLY', cr, on)
    grain = M('MULTIPLY', M('MULTIPLY', M('LESS_THAN', gr.outputs['Distance'], M('MULTIPLY', cs.outputs[0], .48)), nb.sstep(M('ADD', mid, M('MULTIPLY', cr, .2)), .42, .58)), on)      # 2〜15mm の砂粒。粉の多い所とひびの中に
    c0, r0 = b.inputs['Base Color'], b.inputs['Roughness']; c = nb.vmix(c0.links[0].from_socket, nb.rgb((.21, .195, .17)), M('MULTIPLY', d, .80)); tone = M('MULTIPLY', M('SUBTRACT', 1., M('MULTIPLY', cr, .85)), M('ADD', 1., M('MULTIPLY', grain, M('SUBTRACT', M('MULTIPLY', cs.outputs[1], 2.0), .70)))); nt.links.new(nb.vscale(c, tone), c0); nt.links.new(M('ADD', r0.links[0].from_socket, M('MULTIPLY', M('MAXIMUM', d, M('MAXIMUM', grain, cr)), .75)), r0)
    bp = next(n for n in nt.nodes if n.type == 'BUMP'); nt.links.new(M('SUBTRACT', .55, M('MULTIPLY', w, .53)), bp.inputs['Strength']); b.inputs['Specular IOR Level'].default_value = .6
    n = nb.node('ShaderNodeBump'); n.inputs['Distance'].default_value = .012; nt.links.new(M('MULTIPLY', on, .9), n.inputs['Strength']); nt.links.new(M('SUBTRACT', M('ADD', M('MULTIPLY', grain, .45), M('ADD', M('MULTIPLY', nb.noise(O, 55., 3., .8), .35), M('MULTIPLY', d, .5))), cr), n.inputs['Height']); nt.links.new(bp.outputs[0], n.inputs['Normal']); nt.links.new(n.outputs[0], b.inputs['Normal']); return m


def rubble():
    if 'rubble' in rl.MATS: return rl.MATS['rubble']
    m, nt, out = bk.new_material('rw_rubble'); nb = bk.NB(nt); M = nb.m; P = nb.node('ShaderNodeTexCoord').outputs['Object']; b = bk.principled(nt, Roughness=.92); a, f = nb.noise(P, 1.1, 6., .65), nb.noise(P, 14., 7., .78); v = nb.node('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = 26.; nt.links.new(P, v.inputs['Vector'])
    k = M('ADD', .52, M('ADD', M('MULTIPLY', a, .55), M('MULTIPLY', v.outputs['Distance'], .55))); nt.links.new(nb.vscale(nb.rgb((.20, .188, .170)), k), b.inputs['Base Color']); rl.bump(nt, b, M('ADD', M('MULTIPLY', a, 3.), M('ADD', M('MULTIPLY', f, 1.6), M('MULTIPLY', v.outputs['Distance'], .15))), .05, 1.); nt.links.new(b.outputs[0], out.inputs[0]); rl.MATS['rubble'] = m; return m


def steel(name, col, rough=.45, metal=.6, heat=True):
    """塗った鋼。heat=オブジェクトの値(0〜1)で、焼き切った端(heat_z)から赤く光る"""
    k = 'st_' + name
    if k in rl.MATS: return rl.MATS[k]
    m, nt, out = bk.new_material('rw_' + k); nb = bk.NB(nt); M = nb.m; P = nb.node('ShaderNodeTexCoord').outputs['Object']; b = bk.principled(nt, Roughness=rough, Metallic=metal); a, f = nb.noise(P, .5, 6., .65), nb.noise(P, 7., 5., .7); c = nb.vscale(nb.rgb(col), M('ADD', .72, M('MULTIPLY', a, .5)))
    rust = M('MULTIPLY', nb.sstep(f, .62, .74), .6); nt.links.new(nb.vmix(c, nb.rgb((.13, .06, .03)), rust), b.inputs['Base Color']); nt.links.new(M('ADD', rough - .1, M('MULTIPLY', f, .25)), b.inputs['Roughness']); rl.bump(nt, b, f, .004, .4)
    if heat:
        h = attr(nb, 'heat'); _, _, z = nb.sep(P); d = M('ABSOLUTE', M('SUBTRACT', z, attr(nb, 'heat_z'))); g = M('MULTIPLY', h, nb.sstep(M('ADD', M('DIVIDE', d, -230.), M('ADD', M('MULTIPLY', h, .95), M('MULTIPLY', M('SUBTRACT', a, .5), .5))), 0., 1.))
        e = M('MULTIPLY', h, nb.sstep(d, 9., 0.)); lw = nb.node('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; core = M('POWER', M('SUBTRACT', 1., lw.outputs['Facing']), 3.); s = M('MULTIPLY', M('MULTIPLY', core, M('MULTIPLY', g, g)), M('ADD', .05, M('MULTIPLY', nb.sstep(f, .42, .62), .70))); nt.links.new(nb.blackbody(M('ADD', 950., M('ADD', M('MULTIPLY', g, 250.), M('MULTIPLY', e, 600.)))), b.inputs['Emission Color']); nt.links.new(M('ADD', s, M('MULTIPLY', M('MULTIPLY', e, e), 5.)), b.inputs['Emission Strength']); m['keep_emit'] = 1
    nt.links.new(b.outputs[0], out.inputs[0]); m.cycles.emission_sampling = 'NONE'; rl.MATS[k] = m; return m


def glow(name, col, e): return F.mat('glow_' + name, col, .4, 0., e, col)


def objspace(m):
    """動く物の材質: 模様と窓の奥行きを、世界でなく物に固定する"""
    k = m.name + '_mv'
    if k in bpy.data.materials: return bpy.data.materials[k]
    n = m.copy(); n.name = k; nt = n.node_tree; nb = bk.NB(nt)
    for g in [q for q in nt.nodes if q.type == 'NEW_GEOMETRY']:
        for s in ('Position', 'Incoming', 'True Normal'):
            L = [l.to_socket for l in g.outputs[s].links]
            if not L: continue
            if s == 'Position': src = nb.node('ShaderNodeTexCoord').outputs['Object']
            else: t = nb.node('ShaderNodeVectorTransform', vector_type='VECTOR', convert_from='WORLD', convert_to='OBJECT'); nt.links.new(g.outputs[s], t.inputs[0]); src = t.outputs[0]
            for q in L: nt.links.new(src, q)
    return n


def wire_power():
    """全部の光る材質に、オブジェクトの pw を掛ける"""
    n = 0
    for m in bpy.data.materials:
        nt = m.node_tree
        if nt is None or m.get('keep_emit') or m.name.startswith('ab_mic'): continue
        for q in list(nt.nodes):
            if q.type == 'EMISSION': s = q.inputs['Strength']
            elif q.type == 'BSDF_PRINCIPLED' and (q.inputs['Emission Strength'].links or q.inputs['Emission Strength'].default_value > 0): s = q.inputs['Emission Strength']
            else: continue
            nb = bk.NB(nt); a = attr(nb, 'pw'); nt.links.new(nb.m('MULTIPLY', s.links[0].from_socket if s.links else s.default_value, a), s); n += 1
    log('明かりを区画で消せる材質', n)


def wire_break():
    """窓ガラスが割れる仕掛け。S.brk=割れの先端の x(これより -X 側の、通りに面した低い窓が割れる)、S.hole=1 で A が飛びこんだ店の1階のガラスが割れる"""
    g = bpy.data.node_groups.new('AB_BREAK', 'ShaderNodeTree'); g.interface.new_socket('front', in_out='OUTPUT', socket_type='NodeSocketFloat'); g.interface.new_socket('hole', in_out='OUTPUT', socket_type='NodeSocketFloat'); o = g.nodes.new('NodeGroupOutput'); v = [g.nodes.new('ShaderNodeValue') for _ in range(2)]; [g.links.new(q.outputs[0], o.inputs[i]) for i, q in enumerate(v)]; S.brk, S.hole = [q.outputs[0] for q in v]; S.brk.default_value = -9999.; n = 0
    for m in list(bpy.data.materials):
        if not m.name.startswith('rg_') or m.name.endswith('_mv'): continue
        nt = m.node_tree; nb = bk.NB(nt); M = nb.m; out = next(q for q in nt.nodes if q.type == 'OUTPUT_MATERIAL'); src = out.inputs[0].links[0].from_socket; B = nb.node('ShaderNodeGroup'); B.node_tree = g; x, y, z = nb.sep(nb.node('ShaderNodeNewGeometry').outputs['Position']); u, w = nb.uv(); fu, fw = M('FRACT', u), M('FRACT', w)
        over = None
        for i, (along, dist) in enumerate(((fw, fu), (fw, M('SUBTRACT', 1., fu)), (fu, fw), (fu, M('SUBTRACT', 1., fw)))):    # 4辺に残る、まっすぐな辺のとがった破片
            a = M('MULTIPLY', along, (6.3, 7.7, 8.6, 5.4)[i]); ce = M('ADD', M('FLOOR', a), M('MULTIPLY', M('FLOOR', u), 31.)); v0, v1 = [M('POWER', nb.white(M('ADD', ce, float(j)), M('FLOOR', w), 5.3 + 7.1 * i), 3.5) for j in (0, 1)]; h = M('ADD', .006, M('MULTIPLY', M('ADD', v0, M('MULTIPLY', M('SUBTRACT', v1, v0), M('FRACT', a))), .42)); o = M('SUBTRACT', dist, h); over = o if over is None else M('MINIMUM', over, o)
        hit = M('GREATER_THAN', over, 0.); rim = M('LESS_THAN', M('ABSOLUTE', over), .0016)
        street = M('MULTIPLY', M('MULTIPLY', M('LESS_THAN', x, B.outputs[0]), M('LESS_THAN', M('ABSOLUTE', y), 16.)), M('LESS_THAN', z, 27.)); inbox = lambda q, a, b: M('MULTIPLY', M('GREATER_THAN', q, a), M('LESS_THAN', q, b)); shop = M('MULTIPLY', B.outputs[1], M('MULTIPLY', M('MULTIPLY', inbox(x, -41.2, -33.), inbox(y, -15., -12.)), M('LESS_THAN', z, 4.7)))
        q = nb.node('ShaderNodeBsdfTransparent') if 'open_' in m.name else nb.node('ShaderNodeBsdfDiffuse'); q.inputs[0].default_value = (1, 1, 1, 1) if 'open_' in m.name else (.006, .006, .007, 1); mx = nb.node('ShaderNodeMixShader'); zone = M('MAXIMUM', street, shop); nt.links.new(M('MULTIPLY', hit, zone), mx.inputs[0]); nt.links.new(src, mx.inputs[1]); nt.links.new(q.outputs[0], mx.inputs[2]); ed = nb.node('ShaderNodeBsdfDiffuse'); ed.inputs[0].default_value = (.55, .72, .70, 1); m2 = nb.node('ShaderNodeMixShader'); nt.links.new(M('MULTIPLY', M('MULTIPLY', rim, zone), .8), m2.inputs[0]); nt.links.new(mx.outputs[0], m2.inputs[1]); nt.links.new(ed.outputs[0], m2.inputs[2]); nt.links.new(m2.outputs[0], out.inputs[0]); n += 1
    log('割れる窓の材質', n)


def shards():
    """落ちるガラス片。通り420枚+店90枚"""
    g = np.random.default_rng(21); m, nt, out = bk.new_material('rw_shard'); b = bk.principled(nt, Roughness=.03, Metallic=.35); b.inputs['Base Color'].default_value = (.50, .62, .62, 1); nt.links.new(b.outputs[0], out.inputs[0]); P = []
    for k in range(5):
        n = 3 + k % 3; a = np.sort(g.uniform(0, TAU, n)) + np.arange(n) * .01; V = [(math.cos(q) * .5, math.sin(q) * .5, h) for h in (-.004, .004) for q in a]; me = bpy.data.meshes.new('shard%d' % k); me.from_pydata(V, [], [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]); me.materials.append(m); P.append(me)
    S.shards = []
    for i in range(510):
        shop = i >= 420; side = g.choice((-1, 1)); x = g.uniform(-41, -33) if shop else g.uniform(WEST, -32 if side < 0 else -13); st = np.array([x, -13.2 if shop else side * 12.8, g.uniform(.5, 4.4) if shop else g.uniform(3, 22)]); end = np.array([x + g.normal(0, .8), -14.2 - abs(g.normal(0, 1.5)) if g.random() < .7 else -12.6 + abs(g.normal(0, .5)), .18]) if shop else np.array([x + g.normal(2.5, 1.5), side * (12. - abs(g.normal(0, 2.6))), .17])
        if abs(end[1]) < MH: end[2] = .02
        o = bpy.data.objects.new('SHARD', P[i % 5]); bpy.context.scene.collection.objects.link(o); tag(o, 'chip'); q = fr.qmul(fr.quat((0, 0, 1), g.uniform(0, 6)), fr.quat((1, 0, 0), g.normal(0, .05))); S.shards.append((o, shop, st, end, fr.quat(g.normal(size=3), g.uniform(1, 9)), q, (.12 + .5 * g.random() ** 2) * (.6 if shop else 1.4), g.random() * .18))


def front(t):
    """割れの先端。塔の先が通った所まで"""
    return -9999. if t < 205.6 else float(np.interp(t, (205.6, 207.), (WEST, -222.))) if t < 207. else min(-11., float((lance(min(t, 219.)) @ (0, 0, 199., 1))[0]))


def pose_glass(t):
    S.brk.default_value = front(t); S.hole.default_value = float(t >= 82.)
    if S.ft is None: T = np.arange(205.6, 219.01, .04); S.ft = np.maximum.accumulate([front(q) for q in T]), T
    for o, shop, st, end, q0, q1, k, dl in S.shards:
        t0 = (82. if shop else float(np.interp(st[0], *S.ft))) + dl * (.4 if shop else 1.); M = fr.fall(t, t0, fr.about(fr.qmat(q0), np.zeros(3), st), np.zeros(3), q1, end); o.hide_render = M is None
        if M is not None: M[:3, :3] = M[:3, :3] * k; o.matrix_world = Matrix(M)


# ================================================================ 区画と明かり
def block(x, y):
    """場所 -> 明かりの区画。k=最後まで残る1区画(Aの側の手前)、w1〜w4=広い通り、c=交差点の奥と右、f*=遠くの街"""
    r = math.hypot(x, y)
    if x < WEST - 22: return 'f%d_%d' % (min(3, int((-x - 300) / 350)), 9) if r > 420 else 'tb'
    if r < 420 and abs(y) < 75 and x < -11: return 'k' if x > -62 else 'w%d' % min(4, 1 + int((-x - 62) / 58))
    if r < 150: return 'c'
    return 'f%d_%d' % (min(3, int((r - 150) / 320)), int((math.atan2(y, x) / TAU + .5) * 8) % 8)


def tag_link(o, b): bpy.context.scene.collection.objects.link(o); return tag(o, b)
def tag(o, b=None): b = b or block(o.location.x, o.location.y); o['pw'] = 1.; o['bk'] = b; PW.setdefault(b, []).append(o); return o


def set_pw(b, v):
    for o in PW.get(b, ()):
        if o.type == 'LIGHT': o.data.energy = o['e'] * v
        elif o.get('pw') != v: o['pw'] = float(v); o.update_tag()


def flush(b, name):
    """ためた面を、区画 b のオブジェクトにする"""
    n0 = set(bpy.data.objects); rl.flush(S.root); new = [o for o in bpy.data.objects if o not in n0]
    for o in new: o.name = f'{name}_{o.name}'; tag(o, b)
    return new


def light(kind, loc, e, col, b, size=.3, target=None, **k):
    l = bpy.data.lights.new('L', kind); l.energy = e; l.color = col; o = bpy.data.objects.new('L_' + b, l); bpy.context.scene.collection.objects.link(o); o.location = loc; o['e'] = float(e); o.parent = S.root
    if kind == 'AREA': l.size = size
    else: l.shadow_soft_size = size
    if kind == 'SPOT': l.spot_size = k.get('angle', 2.4); l.spot_blend = .6
    if target: o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return tag(o, b)


# ================================================================ 建物
FR = random.Random(77)
ZAK = ('white', 'grey', 'beige', 'brick', 'old', 'band', 'dark', 'curtain', 'balcony')


def vstack(p, d, n, z0, z1, w=1.25):
    """袖看板を縦に積む"""
    h = w * 6.; z = z0
    while z + h < z1: F.vsign(FR.randrange(16), p, d, n, z, h, w); z += h + .25


def building(x0, x1, y0, y1, h, st, front, signs=True, room=False, roof=True, shop=True, name='B', b=None):
    """長方形のビル。front=道に向いた向きの列"""
    F.OPEN[:] = [(float(a), float(c)) for a, c in front]; F.USE_ROOM[0] = room; P = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; b = b or block((x0 + x1) / 2, (y0 + y1) / 2); g = 4.7
    if shop: F.prism(P, .15, g, F.fac('shop')); F.prism(F.ccw([(x0 - .12, y0 - .12), (x1 + .12, y0 - .12), (x1 + .12, y1 + .12), (x0 - .12, y1 + .12)]), g, g + .38, F.mat('fascia', (.10, .10, .105), .5, .3))
    F.BACK[0] = True; F.prism(P, g + .38 if shop else .15, h, F.fac(st), parapet=1.05); F.USE_ROOM[0] = F.BACK[0] = False
    for nx, ny in front if signs else ():
        d = np.array([-ny, nx], float); n = np.array([nx, ny], float); c = np.array([x1 if nx > 0 else x0 if nx < 0 else (x0 + x1) / 2, y1 if ny > 0 else y0 if ny < 0 else (y0 + y1) / 2]); W = (y1 - y0) if nx else (x1 - x0)
        for k in range(max(1, int(W / 7))):                                                              # 店の上の横看板
            w = min(5.6, W / max(1, int(W / 7)) - .7); m = c + d * ((k + .5) / max(1, int(W / 7)) - .5) * W; F.panel('h', FR.randrange(24), m - d * w / 2, m + d * w / 2, g + .5, g + .5 + w / 4, .22)
        if FR.random() < .8: s = FR.choice((-1, 1)); vstack(c + d * s * (W / 2 - .35), d, n, 6.8, min(h - 1, FR.choice((15, 23, 31))))
        if W > 8 and FR.random() < .45:                                                                  # 階ごとの看板
            s = FR.choice((-1, 1)); w = min(5., W * .42)
            for j in range(FR.randint(2, 4)):
                z = 7.2 + j * 3.6
                if z + 1.4 < h - 1: m = c + d * s * (W / 2 - w / 2 - 1.9); F.panel('h', FR.randrange(24), m - d * w / 2, m + d * w / 2, z, z + w / 4, .2)
    new = flush(b, name)
    if roof:
        n0 = set(bpy.data.objects); props.roof(P, h, FR, .8, F.HP); new += [tag(o, b) for o in bpy.data.objects if o not in n0]
    return new


def lots(a, b, rng, lo=7.5, hi=17.):
    """a から b(a<b)までを敷地に分ける"""
    x = a
    while b - x > lo * .7: w = rng.uniform(lo, hi); w = b - x if b - x - w < lo else w; yield x, x + w - rng.choice((.25, .25, .4, 1.6)); x += w


def street_walls(near):
    r = FR; N, So, E_, W_ = (0, 1), (0, -1), (1, 0), (-1, 0); H = lambda: r.choice((17.5, 21., 24.5, 28., 31.5, 35., 42.)) + r.uniform(-.5, .5)
    # 交差点の4つの角(手で決める)。左手前は投げるビル
    building(11.5, 31., 13., 31., 38.3, 'beige', (So, W_), signs=False, room=near, name='NE'); building(-29.5, -11.5, 13., 31.5, 35., 'dark', (So, E_), room=near, name='NW'); building(11.5, 29., -31., -13., 31.6, 'band', (N, W_), room=near, name='SE')
    building(EB[0], EB[1], EB[2], EB[3], 30.9, 'brick', (N,), room=near, name='SHOP', b='k'); S.side.append(((EB[1], EB[2]), (0, 1), (1, 0), EB[3] - EB[2], 30.9))
    for side, x_ in ((1, -29.8), (-1, -45.8)):                                                           # 広い通りの左側
        for x0, x1 in lots(WEST, x_, r):
            d = r.uniform(13, 19); building(x0, x1, *((13., 13. + d) if side > 0 else (-13. - d, -13.)), H(), r.choice(ZAK), ((0, -side),), room=near and x1 > -62, roof=x1 > -130)
    for side, x_ in ((1, 31.3), (-1, 29.3)):                                                             # 右側
        for x0, x1 in lots(x_, EAST, r): d = r.uniform(13, 19); building(x0, x1, *((13., 13. + d) if side > 0 else (-13. - d, -13.)), H(), r.choice(ZAK), ((0, -side),), roof=x0 < 80)
    for sx in (1, -1):                                                                                   # 交わる道の奥と手前
        for a, b in ((31.8, NS), (-NS, -31.3)):
            for y0, y1 in lots(a, b, r): d = r.uniform(12, 17); building(*((11.5, 11.5 + d) if sx > 0 else (-11.5 - d, -11.5)), y0, y1, (hh := H()), r.choice(ZAK), ((-sx, 0),), roof=min(abs(y0), abs(y1)) < 90); sx < 0 and y1 > -34 and S.side.append(((-11.5 - d, y1), (1, 0), (0, 1), d, hh))
    # 大型ビジョンと屋上の広告
    for i, a, b, z0, z1, k in ((5, (-28.3, 13), (-12.6, 13), 15.5, 24.3, 'c'), (2, (11.5, 30), (11.5, 14.5), 17., 25.7, 'c'), (4, (28.5, -13), (14.5, -13), 15., 22.9, 'c')): F.panel('s', i, a, b, z0, z1, .45); flush(k, 'SCREEN')
    log('通りのビル', sum(len(v) for v in PW.values()))


def sidewall(p0, u, n, W, H):
    """隣のビルに隠れていた側面。打ち継ぎの線、雨だれ、小窓、配管、ダクト、室外機。p0=端、u=横、n=外向き"""
    g = np.random.default_rng(int(W * 100)); p0, u, n = (np.array(q, float) for q in (p0, u, n)); m, nt, out = bk.new_material('rw_sidewall_%d' % (W * 100)); nb = bk.NB(nt); M = nb.m; P = nb.node('ShaderNodeNewGeometry').outputs['Position']; x, y, z = nb.sep(P); a = y if abs(u[1]) > .5 else x; b = bk.principled(nt, Roughness=.9)
    st = nb.noise(nb.vec(M('MULTIPLY', a, 2.2), M('MULTIPLY', z, .07), 1.), 1., 6., .65); big = nb.noise(P, .22, 5.); fine = nb.noise(P, 11., 5.); fl = M('FRACT', M('DIVIDE', z, 3.45)); ln = M('MAXIMUM', M('LESS_THAN', fl, .010), M('LESS_THAN', M('FRACT', M('DIVIDE', a, 4.2)), .006)); drip = M('MULTIPLY', nb.sstep(st, .46, .72), M('ADD', .35, M('MULTIPLY', fl, .65)))             # 階の線の下ほど濃い雨だれ
    k = M('MULTIPLY', M('MULTIPLY', M('SUBTRACT', 1.12, M('MULTIPLY', drip, .62)), M('ADD', .62, M('MULTIPLY', big, .76))), M('MULTIPLY', M('SUBTRACT', 1., M('MULTIPLY', ln, .6)), M('ADD', .85, M('MULTIPLY', fine, .3)))); patch = nb.sstep(nb.noise(P, .45, 2.), .60, .62); nt.links.new(nb.vscale(nb.vmix(nb.rgb((.30, .285, .26)), nb.rgb((.40, .385, .36)), patch), k), b.inputs['Base Color']); rl.bump(nt, b, fine, .004, .4); nt.links.new(b.outputs[0], out.inputs[0])
    at = lambda s, e: p0 + u * s + n * e; F.box(m, at(W / 2, .02), u, W - .02, .05, .2, H + 1.0); al, dk, gs, cb = F.mat('sw_alu', (.42, .43, .44), .4, .7), F.mat('sw_dark', (.03, .03, .035), .6), F.mat('sw_glass', (.03, .04, .05), .15, .3), F.mat('sw_ac', (.58, .57, .53), .6); L = []; cols = np.sort(g.choice(np.arange(1.6, W - 1.2, 2.3), size=min(3, int((W - 2.8) / 2.3)), replace=False))
    for j in range(1, int((H - 1.5) / 3.45)):
        for s in cols:
            if g.random() < .22: continue
            z = j * 3.45 + 1.25; w = .62; F.box(al, at(s, .08), u, w + .12, .10, z - .06, z + .96); F.box(gs, at(s, .12), u, w, .05, z, z + .90); F.box(al, at(s, .15), u, .03, .03, z, z + .90); F.box(al, at(s, .17), u, w + .2, .16, z - .10, z - .06)
            if g.random() < .5: [F.box(dk, at(s + q, .19), u, .018, .018, z - .02, z + .92) for q in np.linspace(-.28, .28, 6)]                                                   # 面格子
            if g.random() < .5:                                                                        # 室外機
                q = s + .95; F.box(dk, at(q, .22), u, .86, .40, z - .44, z - .40); F.box(cb, at(q, .24), u, .80, .30, z - .40, z + .18); c = at(q - .12, .40); L += [(dk, np.array([*c, z - .11]), np.array([*(c + n * .012), z - .11]), .23, .23, 20), (cb, np.array([*(c + n * .012), z - .11]), np.array([*(c + n * .02), z - .11]), .05, .05, 10)]; L.append((cb, np.array([*at(q + .44, .14), z + .05]), np.array([*at(q + .44, .14), z + 1.6]), .03, .03, 6))
    for s, rad, mt in ((.55, .075, al), (.82, .045, al), (W - .7, .09, cb), (W * .52, .05, dk)):        # 縦の配管と留め金
        L.append((mt, np.array([*at(s, .06 + rad), .3]), np.array([*at(s, .06 + rad), H + .6]), rad, rad, 12)); [F.box(dk, at(s, .06 + rad), u, rad * 2.8, rad * 2.2, z, z + .05) for z in np.arange(1.5, H, 2.3)]
    F.box(al, at(W - 1.5, .20), u, .55, .32, 5.5, H - 1.2); [F.box(dk, at(W - 1.5, .20), u, .60, .36, z, z + .05) for z in np.arange(6.5, H - 2, 2.4)]                                     # 厨房の排気ダクト
    flush(None, 'SIDE'); bars('SIDE_pipes', L, None).location = (0, 0, 0)


def far_city():
    """通りの裏と、地平線までの街。映画のカメラに写る大きさで3段に分ける: 大きい棟=近くの建物と同じ部品の型を複製 / 中=壁は材質、箱の形と屋上は形 / 小=壁の材質と塔屋だけ"""
    rr = np.random.RandomState(3); MT = [rl.farmat(i) for i in range(5)]; B = []
    for R0, R1, step in ((0, 620, 21.), (620, 3400, 34.)):
        g = np.arange(-R1, R1, step); X, Y = [a.ravel() + rr.uniform(-4, 4, a.size) for a in np.meshgrid(g, g)]; r = np.hypot(X, Y); w, l = rr.uniform(.30, .45, len(X)) * step, rr.uniform(.30, .45, len(X)) * step
        k = (np.maximum(abs(X), abs(Y)) >= R0) & (r < R1) & ~((abs(Y) < 33 + l) & (X > -400) & (X < EAST)) & ~((abs(X) < 30 + w) & (abs(Y) < NS)) & ~((abs(X) < 9 + w) | ((abs(Y) < 10 + l) & (X > 0))) & ~((abs(X + 330) < 48 + w) & (abs(Y) < 48 + l)) & ((X // (step * 5)) * step * 5 + 11 < X - w) & ((Y // (step * 5)) * step * 5 + 9 < Y - l) | ((np.maximum(abs(X), abs(Y)) >= 620) & (R0 > 0) & (r < R1) & (rr.rand(len(X)) < .85))
        for x, y, a, c in zip(X[k], Y[k], w[k], l[k]):
            d = math.hypot(x, y); h = rr.uniform(14, 34) if d < 620 else 7 + rr.gamma(1.6, 4.) + (rr.uniform(20, 110) if rr.rand() < .035 + .05 * (math.sin(x / 500 + 1) * math.sin(y / 430 + 2) > .4) else 0)
            if d < 620 and rr.rand() < .06: h += rr.uniform(20, 60)
            B.append((x, y, 2 * a, 2 * c, h, rr.randint(5)))
    B = np.array(B); px = fb.px_per_m(*B.T[:5]); g = np.random.default_rng(17); fb.setup(F.ROOF); PR, G, used = {}, {}, 0
    for k in np.flatnonzero(px >= fb.A_PX):                                                              # 大きく写る棟
        x, y, w, l, h, _ = B[k]; r = int(g.integers(4)); w, l = (l, w) if r % 2 else (w, l); i, j, sc = fb.fit(w, l, h); key = (i, j, int(g.integers(fb.NV[i])))
        if key not in PR: PR[key] = fb.proto(*key)
        o = bpy.data.objects.new('FARB', PR[key]); o.location = (x, y, 0); o.rotation_euler = (0, 0, r * math.pi / 2); o.scale = sc; o.parent = S.root; tag_link(o, block(x, y)); used += len(PR[key].polygons)
    log('作り込んだ遠くの棟', int((px >= fb.A_PX).sum()), '型', len(PR), '型の面', sum(len(m.polygons) for m in PR.values()), '見かけの面', used)
    for q, p in zip(B, px):
        if p < fb.A_PX: G.setdefault((block(q[0], q[1]), int(q[5])), []).append((*q[:5], p))
    eq, eq2, lit, nw = F.mat('farbox', (.30, .30, .29), .8), F.mat('farbox2', (.50, .50, .48), .7), glow('roofl', (1., .86, .62), 2.5), 0
    for (b, i), L in G.items():
        Q, E1, E2, E3 = [], [], [], []                                                                   # 壁の箱(x0, x1, y0, y1, z0, 上, 棟の番号)、屋上の物
        for x, y, w, l, h, p in L:
            x0, x1, y0, y1 = x - w / 2, x + w / 2, y - l / 2, y + l / 2; n = int(g.integers(400)) * 200; k = g.random() if p > fb.B_PX or h > 40 else 0.; T = [(x0, x1, y0, y1, h)]
            if k > .75: m = h * g.uniform(.55, .8); T = [(x0, x1, y0, y1, m), (x0 + w * .15, x1 - w * .1, y0 + l * .2, y1 - l * .08, h)]; Q += [(*T[0][:4], -.3, m, n), (*T[1][:4], m, h, n)]                     # セットバック
            elif k > .5: c = g.choice((-1, 1)); m = x + c * w * .18; T = [(x0, m, y0, y1, h), (m, x1, y0, y0 + l * .7, h * g.uniform(.5, .8))]; T = T if c > 0 else [(x0, m, y0, y0 + l * .7, T[1][4]), (m, x1, y0, y1, h)]; Q += [(*t[:4], -.3, t[4], n) for t in T]      # L字
            else: Q.append((x0, x1, y0, y1, -.3, h, n))
            if p < .9: continue
            for a, c, d, e, z in T:
                W, D = c - a, e - d
                if min(W, D) < 4: continue
                u, v = g.uniform(a + 2.5, c - 2.5) if W > 5 else (a + c) / 2, g.uniform(d + 2., e - 2.) if D > 4 else (d + e) / 2; E2.append((max(a, u - 2.2), min(c, u + 2.2), max(d, v - 1.8), min(e, v + 1.8), z, z + 3.))
                if p < fb.B_PX: continue
                E1 += [(a, c, d, d + .25, z, z + .95), (a, c, e - .25, e, z, z + .95), (a, a + .25, d, e, z, z + .95), (c - .25, c, d, e, z, z + .95)]                                              # 手すり壁
                for _ in range(int(g.integers(2, 6))):                                                   # 室外機の列・受変電・水槽
                    t = g.integers(3); r, q = ((3.6, .9), (2.6, 1.2), (1.9, 1.9))[t]; r, q = (q, r) if g.random() < .5 else (r, q)
                    if W > r + 1.2 and D > q + 1.2: u, v = g.uniform(a + .5, c - .5 - r), g.uniform(d + .5, e - .5 - q); (E1 if t else E2).append((u, u + r, v, v + q, z + .15, z + (1.7, 2.3, 2.6)[t]))
                if g.random() < .3: E3.append((a + 1, a + 1 + g.choice((.4, 2.)), d + .3, d + .4, z + 1., z + 1.5))
        Q = np.array(Q); V, UV = fb.boxes(*Q.T[:6]); N = len(Q); UV[:4 * N, :, 0] += np.tile(Q[:, 6], 4)[:, None] + np.repeat(np.arange(4) * 45., N)[:, None]; rl.quads(MT[i], V[:4 * N], UV[:4 * N]); rl.quads(F.ROOF(), V[4 * N:], UV[4 * N:]); nw += N
        for m, K in ((eq, E1), (eq2, E2), (lit, E3)):
            if K: rl.quads(m, *fb.boxes(*np.array(K).T))
        flush(b, 'FAR')
    road = F.mat('farroad', (.06, .05, .045), .8, 0., .10, (1., .62, .33)); lp = glow('farlamp', (1., .72, .42), 22.); hd, tl = glow('farhead', (1., .95, .85), 12.), glow('fartail', (1., .03, .02), 7.); GR = {}; pl, car = F.mat('farpole', (.22, .22, .21), .8), [F.mat('farcar%d' % i, c, .3, .3) for i, c in enumerate(((.55, .55, .56), (.03, .03, .035), (.20, .21, .23), (.28, .04, .04)))]      # 裏の道: 街灯、車
    for k in range(-6, 6):
        for s in np.arange(-610, 610, 30.):
            for ax in (0, 1):
                w = 9. if ax == 0 else 7.; p = np.array([k * 105 + 5.5, s]) if ax == 0 else np.array([s, k * 105 + 4.5])
                if (abs(p[1]) < 36 and -400 < p[0] < EAST + 30) or (abs(p[0]) < 36 and abs(p[1]) < NS + 15) or (abs(p[0] + 330) < 50 and abs(p[1]) < 50): continue
                GR.setdefault(block(*p), []).append((ax, w, p))
    for b, L in GR.items():
        for ax, w, p in L:
            u = (0, 1) if ax == 0 else (1, 0); n = np.array(u[::-1]); u = np.array(u); a, c = p - u * 15 - n * w / 2, p + u * 15 + n * w / 2; F.quad(road, [(min(a[0], c[0]), min(a[1], c[1]), -.25 + .01 * ax), (max(a[0], c[0]), min(a[1], c[1]), -.25 + .01 * ax), (max(a[0], c[0]), max(a[1], c[1]), -.25 + .01 * ax), (min(a[0], c[0]), max(a[1], c[1]), -.25 + .01 * ax)])
            pv, ln = F.mat('farpave', (.20, .19, .18), .9), F.mat('farline', (.55, .55, .53), .7)
            for q in (-1, 1):                                                                            # 歩道・外側線・電柱と街灯
                e = p + n * q * w * .46 + u * q * 7; h0, h1 = sorted((q * (w / 2 - .1), q * (w / 2 + 1.5))); l0, l1 = sorted((q * (w / 2 - .45), q * (w / 2 - .33)));
                f = lambda lo, hi, z0, z1: (*((p[0] - 15, p[0] + 15, p[1] + lo, p[1] + hi) if ax else (p[0] + lo, p[0] + hi, p[1] - 15, p[1] + 15)), z0, z1); (abs((s0 := p[1 - ax]) - (o0 := (4.5, 5.5)[ax]) - round((s0 - o0) / 105) * 105) > 21) and rl.quads(pv, *fb.boxes(*f(h0, h1, -.3, -.1))); rl.quads(ln, *fb.boxes(*f(l0, l1, -.3, -.228)))
                F.box(lp, e, (1, 0), .45, .45, 6.6, 6.9); rl.quads(pl, *fb.boxes(e[0] - .09, e[0] + .09, e[1] - .09, e[1] + .09, -.2, 6.6)); rl.quads(pl, *fb.boxes(e[0] - .9, e[0] + .9, e[1] - .04, e[1] + .04, 6.2, 6.3))
            for _ in range(rr.randint(0, 3)): q = rr.choice((-1, 1)); z = p + n * q * 1.8 + u * rr.uniform(-14, 14); F.box(hd, z + u * q * 2, (1, 0), 1.2, .5, .5, .8); F.box(tl, z - u * q * 2, (1, 0), 1.2, .5, .5, .8); cm = car[rr.randint(4)]; d = (abs(u) * 2.15 + abs(n) * .85); c2 = z - u * q * .2; d2 = abs(u) * 1.2 + abs(n) * .74; rl.quads(cm, *fb.boxes(z[0] - d[0], z[0] + d[0], z[1] - d[1], z[1] + d[1], .05, .75)); rl.quads(F.mat('sw_glass', (.03, .04, .05), .15, .3), *fb.boxes(c2[0] - d2[0], c2[0] + d2[0], c2[1] - d2[1], c2[1] + d2[1], .75, 1.25)); rl.quads(cm, *fb.boxes(c2[0] - d2[0] * .9, c2[0] + d2[0] * .9, c2[1] - d2[1] * .9, c2[1] + d2[1] * .9, 1.2, 1.3))
        flush(b, 'FARROAD')
    red = glow('obst', (1., .03, .02), 30.); T = B[B[:, 4] > 62]
    for c in (-1, 1): rl.quads(red, *fb.boxes(*(T[:, 0] + c * T[:, 2] * .47 + np.array([[-.4], [.4]])), *(T[:, 1] + c * T[:, 3] * .47 + np.array([[-.4], [.4]])), T[:, 4] + .9, T[:, 4] + 1.7))      # 航空障害灯(屋上の角)
    flush('red', 'FAR'); log('遠くのビル', len(B), '壁の箱', nw)


# ================================================================ 道
def corner(sx, sy):
    """1つの街区の歩道。交差点の角は丸い"""
    x1, y1 = (WEST if sx < 0 else EAST + 40), sy * NS; r = 5.5; cx, cy = sx * (CH + r), sy * (MH + r); arc = [(cx - sx * r * math.cos(a), cy - sy * r * math.sin(a)) for a in np.linspace(0, math.pi / 2, 9)]; return [(sx * CH, y1)] + arc + [(x1, sy * MH), (x1, y1)]


def roadcut():
    """路面の切り口: 上の8cmほどはアスファルト、その下は土と細粒に半分ほど埋まった、角ばった砕石(0.5〜4cm)"""
    m, nt, out = bk.new_material('rw_roadcut'); nb = bk.NB(nt); M = nb.m; P = nb.node('ShaderNodeTexCoord').outputs['Object']; _, _, z = nb.sep(P); b = bk.principled(nt, Roughness=.93); n3 = lambda s, d: nb.vec(*[M('SUBTRACT', nb.noise(nb.vop('ADD', P, nb.vec(*o)), s, d, .6), .5) for o in ((0., 0., 0.), (7., 3., 1.), (2., 8., 5.))])
    W = nb.vop('ADD', P, nb.vop('ADD', nb.vscale(n3(7., 2.), .09), nb.vscale(n3(70., 3.), .008))); f = nb.noise(P, 150., 4., .8); g = nb.noise(P, 6., 5., .65); col = nb.vscale(nb.rgb((.098, .090, .078)), M('ADD', .45, M('ADD', M('MULTIPLY', g, .6), M('MULTIPLY', f, .5)))); h = M('ADD', M('MULTIPLY', f, .22), M('MULTIPLY', g, .8))
    for k, rate, amp in ((130., .40, .22), (58., .34, .5), (27., .36, 1.)):                                # 細かい順に重ねる。rate=見えている割合、残りは土の中
        v = nb.node('ShaderNodeTexVoronoi'); e = nb.node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE')
        for q in (v, e): q.inputs['Scale'].default_value = k; nt.links.new(W, q.inputs['Vector'])
        c = nb.node('ShaderNodeSeparateColor'); nt.links.new(v.outputs['Color'], c.inputs[0]); r1, r2, r3 = c.outputs[0], c.outputs[1], c.outputs[2]; on = M('MULTIPLY', M('LESS_THAN', r1, rate), M('GREATER_THAN', e.outputs['Distance'], M('ADD', .02, M('MULTIPLY', r2, .16))))
        x, y, w = nb.sep(nb.vscale(nb.vop('SUBTRACT', W, v.outputs['Position']), k)); tilt = M('ADD', M('MULTIPLY', x, M('SUBTRACT', r2, .5)), M('ADD', M('MULTIPLY', y, M('SUBTRACT', r3, .5)), M('MULTIPLY', w, M('SUBTRACT', M('MULTIPLY', r1, 1. / rate), .5))))      # 石ごとに向きの違う平らな面
        col = nb.vmix(col, nb.vscale(nb.rgb((.128, .121, .108)), M('ADD', .62, M('MULTIPLY', r3, .65))), on); h = M('ADD', h, M('MULTIPLY', on, M('MULTIPLY', M('ADD', .45, M('MULTIPLY', tilt, 1.3)), amp)))
    v = nb.node('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = 62.; nt.links.new(W, v.inputs['Vector']); c = nb.node('ShaderNodeSeparateColor'); nt.links.new(v.outputs['Color'], c.inputs[0]); c2 = c.outputs[0]
    top = nb.sstep(M('ADD', z, M('MULTIPLY', M('SUBTRACT', nb.noise(P, 5., 4.), .5), .05)), -.088, -.078); a = nb.vscale(nb.rgb((.034, .034, .036)), M('ADD', .6, M('MULTIPLY', M('GREATER_THAN', c2, .62), M('MULTIPLY', c2, 3.2))))
    nt.links.new(nb.vmix(col, a, top), b.inputs['Base Color']); rl.bump(nt, b, M('ADD', M('MULTIPLY', h, M('SUBTRACT', 1., top)), M('MULTIPLY', M('MULTIPLY', M('SUBTRACT', 1., v.outputs['Distance']), .5), top)), .02, 1.); nt.links.new(b.outputs[0], out.inputs[0]); return m


def road_edges(FS, g):
    """切り口の上のふちを欠けさせ、下の層から砕石を出す(割れる前は隣の路面の中で、上面より下)"""
    A, N, I = [], [], []
    for i, F_ in enumerate(FS):
        for P, m in F_:
            V = P[:, :3]; W = np.roll(V, -1, 0); n = np.cross(V - V.mean(0), W - V.mean(0)).sum(0)
            if m != 'cut' or abs(n[2]) > .5 * np.linalg.norm(n): continue
            j = np.flatnonzero((V[:, 2] > -.01) & (W[:, 2] > -.01)); lo = V[:, 2].min(); p = [V[k] + (W[k] - V[k]) * g.random((int(np.linalg.norm(W[k] - V[k]) / .12) + 1, 1)) for k in j]
            for q in p: k = len(q) // 2; A += [q, q[:k] + np.stack([np.zeros(k), np.zeros(k), g.uniform(lo, -.1, k)], 1)]; N += [.030 + .08 * g.random(len(q)) ** 2, g.uniform(.02, .06, k)]; I += [i] * (len(q) + k)
    A, R = np.concatenate(A), np.concatenate(N); T = [db.chunk(g, 2) for _ in range(12)]; k = g.integers(12, size=len(A)); V, Q = db.merge(T, k, db.turn(g.normal(size=(len(A), 4))), R * 2, A); V[:, 2] = np.minimum(V[:, 2], -.004); P = np.zeros((len(Q), 3, 5)); P[:, :, :3] = V[Q]; o = np.argsort(k, kind='stable')
    for q, i in zip(P, np.repeat(np.array(I)[o], np.array([len(q) for _, q in T])[k[o]])): FS[i].append((q, 'cut'))
    log('路面のふちの欠け', len(A), '面', len(Q))


def roads():
    asp = wet('asphalt', 'asphalt', (.060, .060, .063), .28); pave = wet('pave', 'concrete', (.34, .31, .285), .3, (.3, .3, .006), .60); S.asp = asp; W = rl.paint('white', wear=.60); q = lambda m, x0, x1, y0, y1, z: F.quad(m, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    X, Y = S.patch = (9.5, 7.6)                                                                          # 割れる路面の範囲(半分)
    for a in ((-420., -X, -MH - .3, MH + .3), (X, EAST + 60, -MH - .3, MH + .3), (-X, X, Y, NS + 40), (-X, X, -NS - 40, -Y)): q(asp, *a, 0.)
    far = F.mat('ground', (.05, .05, .052), .9); F.flat(far, F.ngon((0, 0), 6000, 48), -.35); q(asp, -400., WEST, -60, 60, -.02)
    for sx in (1, -1):
        for sy in (1, -1):
            P = corner(sx, sy); F.OPEN[:] = []; F.prism(P, -.05, .15, F.CONC(), pave); ty = wet('tactile', 'concrete', (.66, .44, .05), .3, (.3, .3, .02), .8); y = sy * (MH + 1.1); x = sx * (CH + 1.0); e = (WEST if sx < 0 else EAST + 30)
            q(ty, *sorted((sx * (CH + 6), e)), *sorted((y, y + sy * .3)), .157); q(ty, *sorted((x, x + sx * .3)), *sorted((sy * (MH + 6), sy * NS)), .1575)
    for s in (1, -1):                                                                                    # 横断歩道・停止線・車線
        F.zebra((s * (CH + 3.4), -MH + .3), (s * (CH + 3.4), MH - .3), 4.2, .006); F.zebra((-CH + .3, s * (MH + 3.4)), (CH - .3, s * (MH + 3.4)), 4.2, .006)
        q(W, *sorted((s * (CH + 7.4), s * (CH + 7.85))), *sorted((s * .25, s * (MH - .4))), .006); q(W, *sorted((-s * .25, -s * (CH - .4))), *sorted((s * (MH + 7.4), s * (MH + 7.85))), .006)
        for x in np.arange(CH + 9, 300 if s < 0 else EAST, 1e9): pass
        xs = np.arange(CH + 8.5, -WEST if s < 0 else EAST + 40, 10.)
        for x in xs: [q(W, *sorted((s * x, s * (x + 5.))), y - .075, y + .075, .006) for y in (-4., 4.)]
        q(rl.paint('yellow', (.72, .46, .03), .60), *sorted((s * (CH + 8), s * (-WEST if s < 0 else EAST + 40))), -.09, .09, .0062); q(rl.paint('yellow'), -.09, .09, *sorted((s * (MH + 8), s * NS)), .0062)
        for y in (-MH + .5, MH - .5): q(W, *sorted((s * (CH + 8), s * (-WEST if s < 0 else EAST + 40))), y - .07, y + .07, .006)
        for x in (-CH + .5, CH - .5): q(W, x - .07, x + .07, *sorted((s * (MH + 8), s * NS)), .006)
    flush('road', 'ROAD')
    # 割れる交差点: 1枚に見える区画の集まり
    g = np.random.default_rng(5); sd = np.array([(x + g.uniform(-.75, .75), y + g.uniform(-.75, .75), -.2 + g.uniform(-.05, .05)) for x in np.arange(-X - 1.1, X + 2, 2.1) for y in np.arange(-Y - 1.1, Y + 2, 2.1)]); O = fr.shatter(sd, [('r', fr.box((-X, -Y, -.42), (X, Y, 0), 'cut', 'asp'))], [], 9., 'cut'); C = {i: fr.piece_pts(f).mean(0) for (i, _), f in O.items()}; cut = roadcut(); road_edges([f for _, f in sorted(O.items())], g)
    S.road = []; S.road_sd = np.array([sd[i] for i, _ in sorted(O)])
    for (i, _), Fc in sorted(O.items()): o = mesh_piece('ROADP_%d' % i, Fc, {'asp': asp, 'cut': cut}, 'road'); c = C[i]; S.road.append((o, c, g.uniform(-1, 1, 5)))
    log('路面', len(S.road))


def mesh_piece(name, Fc, mats, b):
    """[(多角形(K,5), 材質名)] -> オブジェクト(頂点は世界の座標のまま。行列=動き)"""
    V = np.concatenate([f for f, _ in Fc]); n = np.array([len(f) for f, _ in Fc]); me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V[:, :3].astype(np.float32).ravel()); me.loops.add(len(V)); me.loops.foreach_set('vertex_index', np.arange(len(V), dtype=np.int32)); me.polygons.add(len(n)); me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int32))
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', V[:, 3:].astype(np.float32).ravel()); K = sorted({m for _, m in Fc}); [me.materials.append(mats[k]) for k in K]; me.polygons.foreach_set('material_index', np.array([K.index(m) for _, m in Fc], np.int32)); me.update(calc_edges=True); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return tag(o, b)


# ================================================================ 道ばた
def put(key, x, y, z=.15, rot=0., b=None): return tag(props.put(key, F.HP, x, y, z, rot), b)


def face(nx, ny): return math.atan2(-nx, ny)


def pole_wires():
    """交わる道の電柱と電線。S.wires=ビルが倒れたあと(c40〜)に消す分"""
    conc = 'conc'; S.wires = []; r = random.Random(4); P = {}
    g = props.G(); g.lathe(conc, [(.19, 0), (.175, 3), (.12, 11.6), (.10, 11.65), (0, 11.66)], n=14); g.lathe('yellow', [(.1835, .5), (.176, 2.)], n=14, smooth=True)
    for z, w in ((11.1, 1.9), (10.2, 1.9)):
        g.box('galv', (0, 0, z), (w, .09, .09), .006)
        for x in (-.85, -.3, .85): g.lathe('white', [(.03, 0), (.055, .04), (.035, .08), (.055, .12), (.03, .18), (0, .19)], (x, 0, z + .045), 10)
    for x in (-.42, .42): g.lathe('ac2', [(0, 0), (.27, .01), (.28, .05), (.28, .86), (.25, .92), (0, .95)], (x, .28, 8.2), 16); g.box('galv', (x, .1, 8.3), (.08, .4, .08), .004)
    g.box('galv', (0, .12, 8.1), (1.5, .5, .07), .006); g.box('dark', (.16, 0, 6.4), (.16, .3, .5), .02)
    for z in np.arange(2.4, 10., .45): g.tube('galv', [(-.2, 0, z), (.2, 0, z)], .012, 5)
    me = g.mesh('pole', True)
    for s in (1, -1):
        for y in (17.5, 46, 75, 104, 133, -36, -64, -92, -120, -148): o = bpy.data.objects.new('POLE', me); bpy.context.scene.collection.objects.link(o); o.location = (s * 8.5, y, .15); o.rotation_euler.z = math.pi / 2 * s; tag(o); P[s, y] = o
    def cable(a, b, sag, rad): a, b = np.array(a, float), np.array(b, float); return [tuple(a + (b - a) * t - np.array([0, 0, sag * 4 * t * (1 - t)])) for t in np.linspace(0, 1, 13)], rad
    def wires(name, L, keep):
        g = props.G(); [g.tube('black', p, q, 5, False) for p, q in L]; o = bpy.data.objects.new(name, g.mesh(name, True)); bpy.context.scene.collection.objects.link(o); tag(o, 'wire'); keep or S.wires.append(o)
    for s in (1, -1):
        for ys in ((17.5, 46, 75, 104, 133), (-36, -64, -92, -120, -148)):
            for a, b in zip(ys, ys[1:]): wires('WIRE', [cable((s * 8.5 + dx, a, z), (s * 8.5 + dx, b, z), .45 + r.random() * .3, q) for z, q in ((11.45, .011), (10.5, .011)) for dx in (-.85, -.3, .85)] + [cable((s * 8.5 + .2, a, z), (s * 8.5 + .2, b, z), .6 + r.random() * .4, .022) for z in (7.4, 6.9, 6.6)], True)
        wires('WIREX', [cable((s * 8.5 + dx, 17.5, z), (s * 8.5 + dx, -36, z), 1.3, .012) for z in (11.45, 10.5) for dx in (-.85, .85)] + [cable((s * 8.5, 17.5, 7.4), (s * 8.5, -36, 7.4), 1.5, .024)], False)
    wires('WIREX', [cable((8.5, y, z), (-8.5, y, z), .5, .014) for y in (17.5, 46, -36, -64) for z in (9.6, 7.1)], False)
    L = [cable((s * 8.4, y, 7.), (s * 11.4, y + r.uniform(-7, 7), r.uniform(6, 9)), .35, .012) for s in (1, -1) for y in (17.5, 46, 75, 104, -36, -64, -92) for _ in range(3)]; wires('WIREIN', L, True)


def street_items(near):
    H = F.HP; r = random.Random(8)
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):                                                  # 信号機
        props.signal((sx * (CH + 1.6), sy * (MH + .9)), (-sx, 0), (0, sy), H); props.signal((sx * (CH + .9), sy * (MH + 1.7)), (0, -sy), (sx, 0), H)
    for x in [*np.arange(-22., WEST, -26.), *np.arange(24., EAST, 26.)]:                                 # 街灯
        for s in (1, -1):
            x_ = x - 13 * (s < 0); o = put(('lamp', 0), x_, s * (MH + .75), rot=0., b='lamp'); l = light('POINT', (x_, s * (MH + .7), 6.75), 420 if abs(x_) < 150 else 260, (1., .80, .58), 'lamp', .22); LAMPS.append((o, l, x_, s))
    for y in (-52, -80, -108, 40, 66, 92):
        for s in (1, -1): o = put(('lamp', 0), s * (CH + .8), y + 4 * s, rot=math.pi / 2, b='lampy'); l = light('POINT', (s * (CH + .8), y + 4 * s, 6.75), 300, (1., .80, .58), 'lampy', .22)
    for x in [*np.arange(-20, -150, -2.), *np.arange(20, 90, 2.)]:                                       # ガードパイプ
        for s in (1, -1):
            if int(abs(x) / 2) % 9 > 1: put('guard', x, s * (MH + .35))
    for y in [*np.arange(36, 90, 2.), *np.arange(-36, -90, -2.)]:
        for s in (1, -1):
            if int(abs(y) / 2) % 8 > 1: put('guard', s * (CH + .35), y, rot=math.pi / 2)
    for sx in (1, -1):
        for sy in (1, -1): [put(('bollard', 0), sx * (CH + 5.5 - 5.15 * math.cos(a)), sy * (MH + 5.5 - 5.15 * math.sin(a))) for a in (.35, .78, 1.2)]
    for i, (x, s) in enumerate([(-33, 1), (-34.3, 1), (-58, -1), (-59.3, -1), (-84, 1), (-120, -1), (40, 1), (41.3, 1), (52, -1), (-150, 1)]): put(('vending', ('red', 'blue', 'white')[i % 2], i), x, s * (MF - .55), rot=face(0, -s))
    for i, (x, s) in enumerate([(-36, 1), (-70, 1), (-95, -1), (35, -1), (60, 1)]): put(('bins', i % 2), x, s * (MF - .5), rot=face(0, -s)); put(('trafo', 0), x - 9, s * (MH + 1.6), rot=face(0, -s))
    for i in range(26): x = r.choice((-1, 1)) * r.uniform(15, 120); s = r.choice((1, -1)); put(('nobori', r.choice(('red', 'yellow', 'green', 'blue')[:1]), r.choice(('営業中', '生ビール', '中華', '大安売'))) if i % 3 else ('astand', i % 3), x, s * (MF - .9), rot=face(0, -s) + r.uniform(-.3, .3))
    for k, x, y, f in (('nopark', -46, -MH - .6, (0, 1)), ('speed', 18, MH + .6, (0, -1)), ('oneway', CH + .6, -40, (-1, 0)), ('nopark', -70, MH + .6, (0, -1))): put(('sign', k), x, y, rot=face(*f))
    o = put(('sign', 'stop'), 4.6 + CH - 4., MH + 1.5, rot=face(0, -1)); o.name = 'AB_sign'                 # 引き抜く標識(奥の右の角)。原点=根元
    tl, tr = F.rl.leaf_material(types.SimpleNamespace(reg=lambda m: m)), None; T = rl.tree_protos(tl, tr)
    for i, x in enumerate([-29, -55, -81, -107, -133, -159, -185, -211, 37, 63, 89]):
        for s in (1, -1): me, h = T[(i + (s > 0)) % 4]; o = bpy.data.objects.new('TREE', me); bpy.context.scene.collection.objects.link(o); k = r.uniform(6., 7.6); o.location = (x + 7 * (s > 0), s * (MH + 1.9), .12); o.scale = (k,) * 3; o.rotation_euler.z = r.random() * 6; tag(o)


def cars():
    """止まっている車。AB_car1〜3=Aが浮かせる車、AB_car3_L/R=3台目を前後に焼き切った半分"""
    K = vehicles.load(False); M = {m.name: m for m, *_ in K['cars']}; log('車の型', len(M)); pick = M.__getitem__; S.cars = {}
    def put_(me, x, y, rot, name): o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.location = (x, y, .004); o.rotation_euler.z = rot; return tag(o)
    W = math.pi / 2
    for n, k, x, y, a in (('AB_car1', 'veh_sedan', -19.5, 6.2, W), ('AB_car2', 'veh_minivan_black', -26.6, 6.25, W), ('AB_car3', 'veh_hatch_red', -33.0, 6.2, W)): S.cars[n] = put_(pick(k), x, y, a, n)
    r = random.Random(6); A = [m for n, m in M.items()] + [K['taxi'][0], K['taxi'][1]]
    for x, s in [(-52, 1), (-75, 1), (-68, -1), (-101, -1), (-112, 1), (-140, 1), (-150, -1), (-186, 1), (-205, -1), (-240, 1), (38, 1), (54, -1), (62, 1), (84, -1), (100, 1)]: put_(r.choice(A), x, s * 6.25, W if s > 0 else -W, 'CAR')
    for y, s in ((48, 1), (70, -1), (-58, 1), (-86, -1), (88, 1)): put_(r.choice(A), s * 5.5, y, 0 if s > 0 else math.pi, 'CAR')
    import bmesh                                                                                          # 焼き切った3台目
    src = S.cars['AB_car3']; edge = steel('carcut', (.05, .05, .055), .5, .7); edge.name = 'rw_carcut'
    for n, s in (('AB_car3_F', 1), ('AB_car3_R', -1)):
        bm = bmesh.new(); bm.from_mesh(src.data); q = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, .1, 0), plane_no=(.06 * s, -s, .04), clear_outer=True, dist=1e-4); cut = [e for e in q['geom_cut'] if isinstance(e, bmesh.types.BMEdge)]; me = bpy.data.meshes.new(n); i = len(src.data.materials)
        old = set(bm.faces); bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=cut)
        for f in bm.faces:
            if f not in old: f.material_index = i if f.calc_area() < .25 else i
        bm.to_mesh(me); bm.free(); [me.materials.append(m) for m in src.data.materials]; me.materials.append(edge); o = put_(me, -33.0, 6.2, W, n); o.hide_render = o.hide_viewport = True; o['heat'] = 1.; o['heat_z'] = .6; S.cars[n] = o
        assert len(me.polygons) > 500, n


def footbridge():
    """歩道橋。交わる道の奥をまたぐ。上の床 z=5.6"""
    st = steel('bridge', (.22, .36, .34), .5, .2, False); gr = F.mat('deck', (.18, .18, .17), .8); y = BRIDGE; x = CH + 3.3; B = lambda m, a, b, r: F.bar(m, a, b, r)
    F.box(st, (0, y), (1, 0), 2 * x, .35, 4.7, 5.5); [F.box(st, (0, y + s * 1.35), (1, 0), 2 * x, .22, 4.75, 5.55) for s in (1, -1)]; F.box(gr, (0, y), (1, 0), 2 * x, 2.9, 5.5, 5.6); steel('rail', (.55, .58, .58), .4, .6, False); rm = rl.MATS['st_rail']
    for s in (1, -1):
        for z, r in ((6.75, .035), (5.72, .02)): B(rm, (-x, y + s * 1.38, z), (x, y + s * 1.38, z), r)
        for u in np.arange(-x, x + .01, .14): B(rm, (u, y + s * 1.38, 5.6), (u, y + s * 1.38, 6.75), .009)
        F.box(st, (s * (x - .2), y), (1, 0), .7, .7, .15, 4.7); F.box(F.CONC(), (s * (x - .2), y), (1, 0), 1.1, 1.1, .15, .55)
        n = 26; L = 8.6                                                                                  # 階段は奥へ下りる
        for i in range(n): h = 5.6 - (i + 1) * 5.45 / n; F.box(gr, (s * (x - .9), y + 1.5 + L * (i + .5) / n), (1, 0), 1.7, L / n + .03, h - .12, h)
        for d in (-.87, .87):
            a, b = (s * (x - .9) + d, y + 1.5, 5.35), (s * (x - .9) + d, y + 1.5 + L, .2); B(st, a, b, .13); B(rm, (a[0], a[1], a[2] + 1.35), (b[0], b[1], b[2] + 1.05), .03)
            for t in np.linspace(0, 1, 40): p = [a[k] + (b[k] - a[k]) * t for k in range(3)]; B(rm, p, (p[0], p[1], p[2] + 1.1), .009)
    F.panel('h', 11, (-4.5, y - 1.55), (4.5, y - 1.55), 4.55, 5.5, .05); flush('c', 'BRIDGE')


# ================================================================ 投げるビル
def dbuilding(near):
    """左手前の角のビル。柱・床・梁・壁の中身まで作ってから割る。0=まるごとの見た目のまま、pose_bldg(t) で壊れる"""
    x0, x1, y0, y1 = DB; G_, FH, NF = 4.8, 3.7, 8; H = G_ + FH * NF; S.DH = H; ZC = G_ + 3 * FH + .2; st = dict(F.fac('white'), bay=3.3, floor=FH); F.fac('grey'); st = dict(F.fac('grey'), bay=3.3, floor=FH); F.OPEN[:] = [(0., 1.), (1., 0.), (0., -1.)]; assert not rl.ACC
    P = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; F.USE_ROOM[0] = near; F.prism(P, .15, G_, F.fac('shop')); F.USE_ROOM[0] = False; F.prism(P, G_, H, st, parapet=1.05)
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); hw = (x1 - x0) / 2
    for i, (a, b, z, w) in enumerate((((x1, y0 + 1), (x1, y0 + 9), 17., 7.), ((x1 - 9.5, y1), (x1 - 1.2, y1), 17.5, 7.))): a, b = np.array(a), np.array(b); F.panel('h', 8 + i * 5, *((a, b) if i == 0 else (b, a)), 5.0, 7.0, .25); F.panel('s', i * 3, *((a, b) if i == 0 else (b, a)), 20., 24.6, .3)
    vstack(np.array([x1 - .4, y1]), np.array([1., 0]), np.array([0., 1.]), 7.2, 31.); vstack(np.array([x1, y0 + .6]), np.array([0., 1.]), np.array([1., 0]), 7.2, 31.)
    mats, sheets = {}, []
    for nm, (m, V, UV) in rl.ACC.items():
        V, UV = np.concatenate(V), np.concatenate(UV); mats[nm] = objspace(m); q = V.mean(1); D = np.stack([q[:, 1] - y0, x1 - q[:, 0], y1 - q[:, 1], q[:, 0] - x0], 1); k = np.where((V[:, :, 2].min(1) > H - .1) & (D.min(1) > .5), 4, D.argmin(1))
        for s in range(5):
            if (k == s).any(): sheets.append(('f%d' % s, nm, V[k == s], UV[k == s]))
    rl.ACC.clear(); mats['rubble'] = rubble(); mats['conc'] = objspace(rl.wall('conc_in', (.25, .24, .225), 'conc', .9, 0., 1.6)); mats['plaster'] = objspace(rl.wall('plaster', (.40, .385, .35), 'conc', .85, 0., 1.6)); mats['floor'] = F.mat('carpet', (.11, .12, .14), .95)
    sol = []; gx = np.linspace(x0 + .55, x1 - .55, 4); gy = np.linspace(y0 + .55, y1 - .55, 4); Z = [.15, G_] + [G_ + FH * i for i in range(1, NF + 1)]
    for z, zt in zip(Z, Z[1:]):
        for x in gx:
            for y in gy: sol.append(('c', fr.box((x - .36, y - .36, z), (x + .36, y + .36, zt - .24), 'conc')))
        sol.append(('s', fr.box((x0 + .24, y0 + .24, zt - .38), (x1 - .24, y1 - .24, zt - .02 - .001 * (zt == H)), 'conc', 'floor')))
        for x in gx: sol.append(('s', fr.box((x - .2, y0 + .26, zt - .75), (x + .2, y1 - .26, zt - .223), 'conc')))
        for y in gy: sol.append(('s', fr.box((x0 + .26, y - .2, zt - .74), (x1 - .26, y + .2, zt - .224), 'conc')))
        if z > 1:                                                                                        # 腰壁・垂れ壁・間仕切り
            for k, (lo, hi) in enumerate((((x0 + .02, y0 + .02), (x1 - .02, y0 + .36)), ((x1 - .36, y0 + .36), (x1 - .02, y1 - .36)), ((x0 + .02, y1 - .36), (x1 - .02, y1 - .02)), ((x0 + .02, y0 + .36), (x0 + .36, y1 - .36)))):
                sol.append(('f%d' % k, fr.box((*lo, z + .001), (*hi, z + .27 * FH), 'conc'))); sol.append(('f%d' % k, fr.box((*lo, z + .81 * FH), (*hi, zt), 'conc')))
            sol.append(('w', fr.box((gx[1] - .06, y0 + 5.6, z), (gx[1] + .06, y1 - .8, zt - .76), 'plaster'))); sol.append(('w', fr.box((gx[1] + .07, gy[2] - .06, z), (x1 - 2.5, gy[2] + .06, zt - .76), 'plaster')))
    g = np.random.default_rng(11); sd = []                                                               # 区画の種: 折れ目の高さで上下に分かれる
    for zi, zz in enumerate([*np.arange(1.4, ZC - 1., 2.8), *np.arange(ZC + 1.5, H + 1.3, 2.8)]):
        for x in np.linspace(x0 + 1.7, x1 - 1.7, 5):
            for y in np.linspace(y0 + 1.7, y1 - 1.7, 5): sd.append((x + g.uniform(-1.3, 1.3), y + g.uniform(-1.3, 1.3), zz + g.uniform(-1.1, 1.1)))
    sd = np.array(sd); O = fr.shatter(sd, sol, sheets, 9.); up = sd[:, 2] > ZC; log('ビルの破片', len(O), '区画', len(sd)); pc = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (ZC + H) / 2]); S.Dc = pc
    mats['rebar'] = steel('rebar', (.16, .07, .035), .7, .5, False); [rebar(f, g) for (_, q), f in O.items() if q in 'cs']; it = sorted(O.items()); pts = [fr.piece_pts(f) for _, f in it]; cen = [p.mean(0) for p in pts]; U = [k for k, ((i, _), _) in enumerate(it) if up[i]]; Lw = [k for k in range(len(it)) if k not in set(U)]
    side = {k: 1 if (j % 2) else -1 for j, k in enumerate(sorted(U, key=lambda k: cen[k][1]))}
    def whereU(j): s = side[U[j]]; return np.clip(g.normal(0, 4.6), -10, 10), s * np.clip(11.6 + g.normal(0, 2.7), 6.8, 18.5)
    def whereL(j): return np.clip(g.normal(-19, 5.2), -32, -9.6), np.clip(g.normal(-20.5, 4.6), -31, -10.2)
    maps = []; RU, RL = fr.pile([pts[k] for k in U], whereU, g, maps=maps), fr.pile([pts[k] for k in Lw], whereL, g, top=3.8, maps=maps); ge = np.random.default_rng(43); rough_edges([f for _, f in it], ge); [dusty(mats[k]) for k in sorted(mats)]; S.mound = [mound(*q, 'MOUND%d' % i) for i, q in enumerate(maps)]; S.D = []
    for L, R, u in ((U, RU, True), (Lw, RL, False)):
        for k, (q, p) in zip(L, R): (i, grp), f = it[k]; o = mesh_piece('D_%d_%s' % (i, grp), f, mats, 'D'); S.D.append((o, cen[k], q, p, u, (.02 + .30 * g.random() + (.012 * (cen[k][2] - ZC) if u else .05 * cen[k][2]))))
    # 屋上の設備は、真下の破片と一緒に動く
    n0 = set(bpy.data.objects); props.roof(P, H, FR, .8, F.HP); top = [j for j, d in enumerate(S.D) if d[4]]; C = np.array([S.D[j][1] for j in top]); S.Droof = []
    for o in [o for o in bpy.data.objects if o not in n0]:
        tag(o, 'D'); bpy.context.view_layer.update(); m = np.array(o.matrix_world); v = np.array([m[:3, :3] @ np.array(q) + m[:3, 3] for q in o.bound_box]).mean(0); o.parent = None; S.Droof.append((o, m, top[int(np.argmin(np.linalg.norm(C - v, axis=1)))], max(o.dimensions) > 8))
    torn_bottom(g, gx, gy, ZC, C, top, mats); F_ = [it[k][1] for L in (U, Lw) for k in L]; front_edges(F_, mats); at = surface(F_); S.chips = chips(g, at); bpy.context.view_layer.update(); S.grit = gravel(at); log('ビル 部品', len(S.D), '屋上', len(S.Droof), '小片', len(S.chips))


def mound(X0, cell, Hm, name):
    """がれきの下を埋める土と小石の山。破片の高さの地図をならして少し下げた形"""
    h = Hm.copy(); g = np.random.default_rng(len(name) + int(Hm.sum())); K = lambda a: (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5
    for _ in range(9): h = K(h)
    n = g.normal(0, 1, h.shape); f = K(n) * .16 + K(K(K(K(n)))) * .35; h = np.where(h > .10, h * .52 - .15 + f * np.minimum(1., h), -.5); S_ = lambda a: np.min([np.roll(a, k, x) for k in (1, -1) for x in (0, 1)], 0); h = h.copy(); core = h > -.4; x, y = np.meshgrid(*[X0 + (np.arange(k) + .5) * cell for k in h.shape], indexing='ij')
    for a, b, z, u, v in SIGHT:                                                  # 低いカメラが山に埋まらないよう、写す向きを先に崩しておく
        d = math.hypot(u - a, v - b); k = np.clip(((x - a) * (u - a) + (y - b) * (v - b)) / d ** 2, 0, 1); r = np.hypot(x - a - k * (u - a), y - b - k * (v - b)); h = np.where(core, np.minimum(h, z - .55 + .85 * np.maximum(0, r - .9 - .45 * k * d)), h)
    for _ in range(24): h = np.where(core, np.minimum(h, S_(h) + .85 * cell), h)                         # 崩れて止まる角度(約40度)まで削り、角をならす
    for _ in range(3): h = np.where(core, K(h), h)
    I = np.argwhere(core); lo, hi = I.min(0) - 1, I.max(0) + 2; q = h[lo[0]:hi[0], lo[1]:hi[1]]
    for ax in (0, 1): q = np.moveaxis(q, ax, 0); w = np.empty((2 * len(q) - 1, q.shape[1])); w[::2] = q; w[1::2] = (q[1:] + q[:-1]) / 2; q = np.moveaxis(w, 0, ax)      # 目を半分にして、石まじりの土の凸凹を足す
    a, b = q.shape; X, Y = np.meshgrid(X0 + (lo[0] + .5 + np.arange(a) / 2) * cell, X0 + (lo[1] + .5 + np.arange(b) / 2) * cell, indexing='ij'); J = np.arange(a * b).reshape(a, b); M_ = np.max([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], 0) > -.4; Q = np.stack([J[:-1, :-1], J[1:, :-1], J[1:, 1:], J[:-1, 1:]], -1)[M_]
    V = np.stack([X, Y, q], -1); N = np.stack([-np.gradient(q, cell / 2, axis=0), -np.gradient(q, cell / 2, axis=1), np.ones(q.shape)], -1); N /= np.linalg.norm(N, axis=-1)[..., None]; e = db.noise3(V, .95) * .17 + db.noise3(V, .37) * .085 + np.abs(db.noise3(V, .17)) * .06 - .03; V = V + N * np.where(q > -.3, e, 0.)[..., None]      # 面に垂直な向きの立体のむら(高さだけのむらは縦の筋に見える)
    me = bpy.data.meshes.new(name); me.from_pydata(V.reshape(-1, 3).tolist(), [], Q.tolist()); me.materials.append(rubble()); me.shade_smooth(); S.hmaps.append((X0, cell, h)); return tag_link(bpy.data.objects.new(name, me), 'chip')


def ground(x, y): return max(.02, *(float(h[int((x - X0) / c), int((y - X0) / c)]) for X0, c, h in S.hmaps if 0 <= x - X0 < c * len(h) and 0 <= y - X0 < c * len(h)), .02)


def rebar(F_, g):
    """コンクリートの切り口から、鉄筋を出す(壊れる前は隣の区画のコンクリートの中)"""
    for P, m in [q for q in F_ if q[1] == 'rubble']:
        V = P[:, :3]; c = V.mean(0); n = np.cross(V - c, np.roll(V, -1, 0) - c).sum(0); A = np.linalg.norm(n) / 2
        if A < .03: continue
        n /= 2 * A
        for _ in range(min(5, 2 + int(A * 6))):
            w = g.dirichlet(np.ones(len(V))); a = V.T @ w; a = c + (a - c) * .8; d = n + g.normal(0, .10, 3); b = a + d * g.uniform(.12, .55); u = np.cross(d, (.3, .5, .8)); u /= np.linalg.norm(u); v = np.cross(d / np.linalg.norm(d), u); R = [(u * math.cos(t) + v * math.sin(t)) * .011 for t in (0, TAU / 3, 2 * TAU / 3)]
            for i in range(3): F_.append((np.column_stack([[a + R[i], a + R[(i + 1) % 3], b + R[(i + 1) % 3], b + R[i]], np.zeros((4, 2))]), 'rebar'))


def bent(m, p, d, L, rad, g, n=5, k=.5, droop=0., sides=6):
    """ちぎれて曲がった棒 -> bars() 用の列"""
    out = []; p = np.array(p, float); d = np.array(d, float); d /= np.linalg.norm(d); c = g.normal(0, k, 3)
    for i in range(n): d = d + c / n + np.array([0, 0, -droop / n]); d /= np.linalg.norm(d); q = p + d * L / n; out.append((m, p, q, rad * (1 - .10 * i), rad * (1 - .10 * (i + 1)), sides)); p = q
    return out


def torn_bottom(g, gx, gy, ZC, C, top, mats):
    """引きちぎれた底: 柱の根、鉄筋の束、配管、ダクト、垂れた電線。持ち上がる時刻まで隠す"""
    S.Dtorn = []; rb, pipe, duct, cab = rl.MATS['st_rebar'], steel('dpipe', (.34, .35, .36), .5, .7, False), steel('dduct', (.42, .43, .44), .4, .8, False), F.mat('cable', (.015, .015, .016), .5); z0 = ZC + .5
    def add(o, c): S.Dtorn.append((o, top[int(np.argmin(np.linalg.norm(C - c, axis=1)))]))
    for x in gx:
        for y in gy:
            h = g.uniform(1.0, 2.9); b = fr.box((x - .37, y - .37, z0 - h), (x + .37, y + .37, z0), 'conc')
            for _ in range(3): n = np.array([*g.normal(0, .7, 2), -1.]); n /= np.linalg.norm(n); b = fr.clip_solid(b, n, n @ np.array([x, y, z0 - h * g.uniform(.55, .95)]), 'rubble') or b
            add(mesh_piece('D_stub', b, mats, 'D'), np.array([x, y, z0])); L = [q for i, j in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)) for q in bent(rb, (x + i * .28, y + j * .28, z0 - h * .5), (i * .12, j * .12, -1), h * .5 + g.uniform(.5, 1.5), .016, g, 5, .55)]
            o = bars('D_rebar', L, 'D'); o.location = (0, 0, 0); add(o, np.array([x, y, z0]))
    for i in range(46):
        x, y = g.uniform(gx[0], gx[-1]), g.uniform(gy[0], gy[-1]); k = i % 4; L = bent(pipe, (x, y, z0), (0, 0, -1), g.uniform(1., 3.2), g.uniform(.04, .09), g, 4, .5, 0, 10) if k == 0 else bent(duct, (x, y, z0), (0, 0, -1), g.uniform(.7, 1.8), g.uniform(.18, .32), g, 3, .4, 0, 14) if k == 1 else bent(cab, (x, y, z0), (*g.normal(0, .5, 2), -1), g.uniform(2., 5.), .018, g, 9, .5, 1.) if k == 2 else bent(rb, (x, y, z0), (*g.normal(0, .5, 2), -1), g.uniform(.6, 1.8), .013, g, 5, .9)
        o = bars('D_pipe', L, 'D'); o.location = (0, 0, 0); add(o, np.array([x, y, z0]))
    S.crumb = []                                                                                         # 底からこぼれ続ける土とかけら
    for i in range(260): S.crumb.append((np.array([g.uniform(DB[0] + .5, DB[1] - .5), g.uniform(DB[2] + .5, DB[3] - .5), ZC - g.uniform(0, 1.)]), 138.9 + 13. * g.random() ** 1.6, .04 + .30 * g.random() ** 4, g.normal(size=4), g.normal(0, .8, 2)))


def nearcam(x, y, side=1.8):
    """c82 のカメラ(17, -7.5)のすぐ前か。0〜1。side=横の余り"""
    d = 17. - x; return np.clip((17. - d) / 4., 0, 1) * (d > -1.) * (abs(y + 7.5 - .2 * d) < side + .5 * np.maximum(d, 0))


def front_edges(F_, mats):
    """c82 の手前に来る破片だけ、ふちを細かく欠けさせ、折れた面から短い鉄筋を出す。落ち始めるまで出さない(S.Dtorn)"""
    g = np.random.default_rng(47); T = [db.chunk(g, 2) for _ in range(12)]; L_ = []; nf = 0
    for j, (d, f) in enumerate(zip(S.D, F_)):
        w = nearcam(*d[3][:2], 3.5)
        if w < .1: continue
        big = [(P, m) for P, m in f if m in ('rubble', 'conc', 'plaster', 'floor') and np.ptp(P[:, :3], 0).max() > .3]; new = [q for q in big if q[1] == 'rubble']; n0 = len(new); rebar(new, g); A = [np.zeros((0, 3))]
        for P, _ in big: V = P[:, :3]; W = np.roll(V, -1, 0); k = np.repeat(np.arange(len(V)), (np.linalg.norm(W - V, axis=1) / .28 + g.random(len(V))).astype(int)); A.append(V[k] + (W - V)[k] * g.random((len(k), 1)))
        A = np.concatenate(A); A = A[g.random(len(A)) < w ** 2]; L_.append((j, new[n0:], A[db.noise3(A, .6) > .02]))                         # 等間隔に並ばないよう、所々へ固める
    keep = min(1., 5800 / max(1, sum(len(A) for *_, A in L_)))                                           # 面の数の上限
    for j, new, A in L_:
        A = A[g.random(len(A)) < keep]
        if len(A): V, Q = db.merge(T, g.integers(12, size=len(A)), db.turn(g.normal(size=(len(A), 4))), .035 + .15 * g.random(len(A)) ** 2.5, A); P = np.zeros((len(Q), 3, 5)); P[:, :, :3] = V[Q]; new += [(x, 'rubble') for x in P]
        if new: S.Dtorn.append((mesh_piece('FRONT_%d' % j, new, mats, 'D'), j)); nf += len(new)
    log('c82の手前の破片', len(L_), 'ふちと鉄筋の面', nf)


def rough_edges(FS, g):
    """割れ口のふちに、欠け残りのこぶを付けて、まっすぐな線を崩す(壊れる前は隣の区画のコンクリートの中)。FS=区画ごとの面の列"""
    A, N, R, I = [], [], [], []
    for i, F_ in enumerate(FS):
        for P, m in F_:
            if m != 'rubble' or len(P) < 3: continue
            V = P[:, :3]; c = V.mean(0); W = np.roll(V, -1, 0); n = np.cross(V - c, W - c).sum(0); k = math.sqrt(n @ n)
            if k < .08: continue
            L = np.sqrt(((W - V) ** 2).sum(1)); j = np.repeat(np.arange(len(V)), (L / .7 + g.random(len(V)) * .7).astype(int)); e = V[j] + (W - V)[j] * g.random((len(j), 1)); r = .018 + .075 * g.random((len(j), 1)) ** 3; d = c - e; A.append(e + d / (np.linalg.norm(d, axis=1)[:, None] + 1e-9) * r * .7 + n / k * r * .2); R.append(r[:, 0]); I += [i] * len(j)
    A, R = np.concatenate(A), np.concatenate(R); V, Q = db.merge(T := [db.chunk(g, 3) for _ in range(12)], kk := g.integers(12, size=len(A)), db.turn(g.normal(size=(len(A), 4))), R * 2.2, A); P = np.zeros((len(Q), 3, 5)); P[:, :, :3] = V[Q]
    for q, i in zip(P, np.repeat(np.array(I)[o := np.argsort(kk, kind='stable')], np.array([len(q) for _, q in T])[kk[o]])): FS[i].append((q, 'rubble'))
    log('割れ口のふちのこぶ', len(A))


def dusty(m):
    """崩れたあと(S.dust)の汚れ: 割れ目、表面のはがれ、しみ、上を向いた面に積もる粉と砂利"""
    if m.get('dusty'): return
    nt = m.node_tree; nb = bk.NB(nt); M = nb.m; out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'); g = nb.node('ShaderNodeNewGeometry'); P = g.outputs['Position']; _, _, z = nb.sep(g.outputs['Normal']); B = nb.node('ShaderNodeGroup'); B.node_tree = bpy.data.node_groups['AB_DUST']; O = nb.node('ShaderNodeTexCoord').outputs['Object']
    w = nb.vop('ADD', O, nb.vscale(nb.vec(nb.noise(O, 1.7, 5., .7), nb.noise(nb.vop('ADD', O, nb.vec(9., 4., 2.)), 1.7, 5., .7), nb.noise(O, 2.3, 4.)), .55)); cr = None
    for s, e in ((.75, .010), (2.1, .009)):                                    # 割れ目(太いのと細いの。細い方は所々だけ)
        v = nb.node('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE'); v.inputs['Scale'].default_value = s; nt.links.new(w, v.inputs['Vector']); q = nb.sstep(v.outputs['Distance'], e, e * .25); cr = q if cr is None else M('MAXIMUM', cr, M('MULTIPLY', q, nb.sstep(nb.noise(O, .6, 3.), .50, .58)))
    sp = nb.sstep(nb.noise(O, 1.5, 7., .72), .57, .60); a = M('ADD', M('MULTIPLY', nb.noise(P, .9, 6., .65), .7), M('MULTIPLY', nb.noise(P, 11., 5., .7), .3)); up = nb.sstep(z, .10, .80)      # はがれて中の砂利が出た所 / 粉のむら
    gr = nb.node('ShaderNodeTexVoronoi'); gr.inputs['Scale'].default_value = 75.; nt.links.new(P, gr.inputs['Vector']); cs = nb.node('ShaderNodeSeparateColor'); nt.links.new(gr.outputs['Color'], cs.inputs[0]); grain = M('MULTIPLY', M('MULTIPLY', M('LESS_THAN', gr.outputs['Distance'], M('MULTIPLY', cs.outputs[0], .42)), nb.sstep(a, .36, .58)), up)      # 粉にまじる 2〜8mm の粒
    k = M('MINIMUM', M('MULTIPLY', B.outputs[0], M('ADD', M('ADD', .30, M('MULTIPLY', a, .30)), M('ADD', M('MULTIPLY', up, .28), M('ADD', M('MULTIPLY', cr, .6), M('MULTIPLY', sp, .25))))), .96)
    tone = M('MULTIPLY', M('ADD', .30, M('MULTIPLY', nb.sstep(nb.noise(P, .55, 6., .7), .34, .66), .85)), M('ADD', .65, M('MULTIPLY', nb.noise(P, 38., 4., .75), .7))); tone = M('MULTIPLY', M('MULTIPLY', tone, M('SUBTRACT', 1., M('MULTIPLY', sp, .35))), M('SUBTRACT', 1., M('MULTIPLY', cr, .88))); tone = M('ADD', tone, M('MULTIPLY', grain, M('SUBTRACT', M('MULTIPLY', cs.outputs[1], .9), .30)))
    # c82 の手前だけ: 粉だまりと、1〜3cm のかけら
    r = nb.node('ShaderNodeVectorMath', operation='DISTANCE'); nt.links.new(P, r.inputs[0]); r.inputs[1].default_value = (9.5, -9., 3.); near = M('MULTIPLY', nb.sstep(r.outputs['Value'], 11., 8.), nb.sstep(z, .10, .55)); soil = M('MULTIPLY', near, nb.sstep(nb.noise(P, 1.4, 8., .75), .46, .56)); ck = nb.node('ShaderNodeTexVoronoi'); ck.inputs['Scale'].default_value = 32.; nt.links.new(P, ck.inputs['Vector']); cc = nb.node('ShaderNodeSeparateColor'); nt.links.new(ck.outputs['Color'], cc.inputs[0])
    crumb = M('MULTIPLY', M('LESS_THAN', ck.outputs['Distance'], M('MULTIPLY', cc.outputs[0], .46)), M('MULTIPLY', near, M('GREATER_THAN', M('ADD', soil, M('MULTIPLY', cc.outputs[2], .5)), .36))); k = M('MAXIMUM', k, M('MULTIPLY', B.outputs[0], M('MULTIPLY', M('MAXIMUM', soil, crumb), .94)))
    c = nb.vmix(nb.vscale(nb.rgb((.118, .114, .106)), M('MAXIMUM', tone, .03)), nb.vscale(nb.rgb((.070, .065, .057)), M('ADD', .45, M('MULTIPLY', nb.noise(P, 24., 5., .8), 1.1))), M('MULTIPLY', soil, .9)); c = nb.vscale(c, M('ADD', 1., M('MULTIPLY', crumb, M('SUBTRACT', M('MULTIPLY', cc.outputs[1], 1.5), .70))))
    d = nb.node('ShaderNodeBsdfDiffuse'); nt.links.new(c, d.inputs[0]); rl.bump(nt, d, M('ADD', M('ADD', M('ADD', M('MULTIPLY', M('ADD', soil, crumb), .6), M('MULTIPLY', nb.noise(P, 60., 3., .8), .25)), M('MULTIPLY', grain, .35)), M('SUBTRACT', M('MULTIPLY', M('SUBTRACT', 1., sp), .8), M('MULTIPLY', cr, 1.2))), .014, .8)
    mx = nb.node('ShaderNodeMixShader'); nt.links.new(k, mx.inputs[0]); nt.links.new(out.inputs[0].links[0].from_socket, mx.inputs[1]); nt.links.new(d.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0]); m['dusty'] = 1


def pebble():
    """小石の材質。1粒ずつ明るさの違うコンクリートの灰色と、少しのアスファルト"""
    m, nt, out = bk.new_material('rw_pebble'); nb = bk.NB(nt); M = nb.m; g = nb.node('ShaderNodeNewGeometry'); r, P = g.outputs['Random Per Island'], g.outputs['Position']; b = bk.principled(nt, Roughness=.93); c = nb.rgb((.155, .151, .143))
    for lo, col in ((.40, (.105, .103, .099)), (.70, (.215, .210, .198)), (.93, (.045, .045, .047))): c = nb.vmix(c, nb.rgb(col), M('GREATER_THAN', r, lo))
    nt.links.new(nb.vscale(c, M('ADD', .60, M('MULTIPLY', nb.noise(P, 21., 5., .7), .75))), b.inputs['Base Color']); rl.bump(nt, b, nb.noise(P, 55., 5., .75), .006, .8); nt.links.new(b.outputs[0], out.inputs[0]); return m


STAND = ((-9., 0.), (-6.2, 0.), (-5.4, 1.2), (-6.2, .4))                       # 最後に A・B が立つ所
LOWCAM = ((-11.3, -1.5), (-7.6, -7.2), (-11.6, -2.6), (-5.4, -3.6), (-7.2, -7.), (-6.6, -5.), (-10.4, -5.8), (-3.4, -7.5), (-9.3, -2.2), (-1.5, -4.5))      # 崩れたあとの低いカメラ


SIGHT = ((-7.2, -7., 1.4, -8.3, 0.), (-6.6, -5., .7, -8.9, 0.), (-10.4, -5.8, 1.5, -7., .3), (-3.4, -7.5, 1.6, -7.6, 0.))      # そのうち山ぎわの物: カメラの x, y, 高さ と、見る先


def cap(x, y):
    """そこに置いてよい石の大きさの上限。人の足元は5cm以下"""
    c = np.where((abs(y) < 3.2) & (x > -16) & (x < 13), .12, 9.); c = np.where(np.min([np.hypot(x - a, y - b) for a, b in LOWCAM], 0) < 1., .08, c); return np.where((np.min([np.hypot(x - a, y - b) for a, b in STAND], 0) < 1.3) | ((abs(y) < 2.2) & (x > -11) & (x < 5)), .05, c)


def walk_z(x, y):
    """路面と歩道の高さ"""
    a, b = abs(x), abs(y); return .15 if a > CH and b > MH and (a > CH + 5.5 or b > MH + 5.5 or math.hypot(a - CH - 5.5, b - MH - 5.5) < 5.5) else 0.


def surface(F_):
    """落ち着いたあとのがれきの表面。返す関数は (x, y) -> (高さ, 法線, 何の上か: 0=投げたビル 1=下の階 2,3=その山 4=地面)"""
    from mathutils.bvhtree import BVHTree
    V, I, own, n = [], [], [], 0
    for (o, c, q, p, u, _), f in zip(S.D, F_):
        M = fr.about(fr.qmat(q), c, p)
        for P, m in f:
            if m != 'rebar' and np.ptp(P[:, :3], 0).max() > .25: V.append(P[:, :3] @ M[:3, :3].T + M[:3, 3]); I.append(range(n, n + len(P))); own.append(0 if u else 1); n += len(P)
    for j, o in enumerate(S.mound): W = np.array([v.co for v in o.data.vertices]); V.append(W); I += [[n + k for k in q.vertices] for q in o.data.polygons]; own += [2 + j] * len(o.data.polygons); n += len(W)
    T = BVHTree.FromPolygons(np.concatenate(V).tolist(), I)
    def at(x, y):
        z = walk_z(x, y); p, m, i, _ = T.ray_cast(Vector((x, y, 12.)), Vector((0, 0, -1)), 14.)
        if p is None or p.z < z: return z, (0., 0., 1.), 4
        return p.z, (m if m.z > 0 else -m)[:], own[i]
    return at


def gravel(at):
    """細かいがれき: 頭大から砂利まで切れ目のない大きさで、小さいほど多い。くぼみ・段差の足元・すき間に吹きだまり、外へ行くほど減る。ガラス片・タイル・サッシ・鉄筋の切れ端もまぜる。
    落ちて止まったあとの時刻に出す -> [(物, 出る時刻)]。割れる路面に載った物は S.grit_road=(物, 路面の番号) で一緒に動かす"""
    g = np.random.default_rng(41); c = .18; X, Y = np.meshgrid(np.arange(-38., 27., c), np.arange(-32., 30., c), indexing='ij'); H = [at(*q) for q in zip(X.ravel().tolist(), Y.ravel().tolist())]; Z, NZ, O = [np.array(v, float).reshape(X.shape) for v in zip(*((z, n[2], o) for z, n, o in H))]
    free = (abs(Y) < 12.8) | (abs(X) < 11.2) | ((X > DB[0] + .3) & (X < DB[1]) & (Y > DB[2]) & (Y < DB[3] + 1)); road = (O == 4) & (abs(X) < S.patch[0]) & (abs(Y) < S.patch[1]); CP = cap(X, Y); up = (O == 0) | (O == 2) | ((O == 4) & ((X > -9) | (Y > -9.5))); T3 = np.stack([X, Y, Z], -1)
    hol = np.clip(db.soft(Z, .55 / c) - Z, 0, .6); occ = (O < 4).astype(float); den = np.clip(db.soft(occ, .8 / c) + .5 * db.soft(occ, 4. / c) + .12 * ((X > -18) & (X < 15) & (abs(Y) < 9)), 0, 1.3); clump = np.clip(db.noise3(T3, 1.1) * .8 + db.noise3(T3, .45) * .5 + .35, 0, 1) ** 2      # hol=まわりより低い深さ
    dr = np.where(free & (CP > 1) & ~road & (O != 2) & (O != 3), np.clip(hol * .62 - .03, 0, .32) * (1 + .5 * db.noise3(T3, .5)), 0.)                                          # 吹きだまりの厚み
    base = np.where(free & (NZ > np.where((O == 2) | (O == 3), .22, .5)), den, 0.); pit = np.minimum(hol / .12, 2.5); near = 1 + 5 * np.exp(-np.hypot(X - 9, Y + 6) / 5) + 1.5 * (np.hypot(X + 7, Y) < 8) + 6 * np.exp(-np.hypot(X + 6, Y) / 3.5); G, S.grit_at = {}, []      # near=c82 の手前と、最後の場面のまわりは細かい粒まで見える

    def on_road(n):
        """通りの路面の (x, y)。割れ目と段差に沿って筋になり、あとはむらのある吹きだまり"""
        m = n * 8; x, y = g.uniform(-15, 15, m), g.uniform(-7.5, 7.5, m); q = np.stack([x, y, x * 0], -1); D = np.partition((S.road_sd ** 2).sum(1) - 2 * q @ S.road_sd.T, 1, 1)[:, :2]; e = np.where((abs(x) < S.patch[0]) & (abs(y) < S.patch[1]), (D[:, 1] - D[:, 0]) / 4.2, 9.)      # e=割れ目までのおよその距離(区画の間は約2.1m)
        u = np.clip(db.noise3(q, .9) + .6 * db.noise3(q, .3) + .15, 0, 1) ** 2; w = (.03 + u) * (.35 + 2.2 * np.exp(-e / .07)) * (1 + 1.5 * np.exp(-np.hypot(x + 5, y) / 4)); k = g.choice(m, n, False, w / w.sum()); return x[k], y[k]

    def add(mat, T, n, lo, hi, sink, tilt, w, drop=False):
        if w is None: x, y = on_road(n); k = np.ravel_multi_index((np.rint((x - X[0, 0]) / c).astype(int), np.rint((y - Y[0, 0]) / c).astype(int)), X.shape)
        else: W = (base * w).ravel(); k = g.choice(len(W), n, p=W / W.sum()); x, y = X.ravel()[k] + g.uniform(-.5, .5, n) * c, Y.ravel()[k] + g.uniform(-.5, .5, n) * c
        s = db.sizes(g, n, lo, hi, 2.5); m = cap(x, y); ok = (s < m) | (not drop); s = np.where(s > m, m * g.uniform(.15, .95, n), s); x, y, s, k = x[ok], y[ok], s[ok], k[ok]
        h = [at(*q) for q in zip(x.tolist(), y.tolist())]; z, N, o = np.array([q[0] for q in h]), np.array([q[1] for q in h]), np.array([q[2] for q in h]); z = z + dr.ravel()[k] * (abs(z - Z.ravel()[k]) < .2); ok = N[:, 2] > np.where((o == 2) | (o == 3), .22, .5); x, y, z, N, o, s = [q[ok] for q in (x, y, z, N, o, s)]
        u = (o == 0) | (o == 2) | ((x > -9) & (y > -9)) | ((o == 4) & (x > -9)); on = (o == 4) & (abs(x) < S.patch[0]) & (abs(y) < S.patch[1]); t = np.where(on, 154.1, np.where(u, np.where(o == 4, g.choice((153.7, 154.5), len(x)), 155.2), np.where(o == 4, g.choice((139.7, 140.3), len(x)), 141.5))); r = np.full(len(x), -1)
        if on.any(): r[on] = np.argmin(((np.stack([x, y, x * 0], -1)[on][:, None] - S.road_sd) ** 2).sum(-1), 1)
        k, R, p = g.integers(len(T), size=len(x)), db.lay(g, N, tilt), np.stack([x, y, z], -1) + N * (s * sink)[:, None]; key = t * 1000 + r
        for q in np.unique(key): i = key == q; G.setdefault((float(t[i][0]), int(r[i][0])), []).append((mat, *db.merge(T, k[i], R[i], s[i], p[i])))
        S.grit_at.append(np.stack([x, y, s, t], -1))
    bx = lambda a, j=0.: (lambda V, Q: ((V * 3 ** .5 / 2 + np.tile(g.normal(0, j, (8, 2)), 1) @ np.eye(2, 3)) * a, Q))(*db.grid(1)); big, fine = (.03 + pit ** 1.5) * (.08 + clump), (.14 + pit) * (.05 + 1.6 * clump) * near
    add('pebble', [db.chunk(g, 6, 7) for _ in range(24)], 2600, .09, .40, .16, .45, big); add('pebble', [db.chunk(g, 3, 1) for _ in range(32)], 11000, .035, .10, .18, .5, (big + fine) / 2); add('pebble', [db.chunk(g, 2) for _ in range(32)], 32000, .013, .037, .2, .6, fine); grit = [db.chunk(g, 1) for _ in range(10)] + [(g.normal(0, .36, (4, 3)), np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])) for _ in range(20)]; add('pebble', grit, 42000, .005, .014, .25, .6, fine * near)
    add('pebble', grit, 24000, .008, .03, .2, .5, None); add('pebble', [db.chunk(g, 3, 1) for _ in range(24)], 4000, .025, .12, .17, .4, None)
    add('shard', [bx((1., .7, .03), .16) for _ in range(8)], 1500, .02, .20, .05, .16, fine); add('tile', [bx((1., .6, .10), .05) for _ in range(5)], 900, .03, .10, .08, .2, fine); add('alu', [bx((1., .05, .04))], 170, .25, 1.3, .03, .12, big, True); add('rebar', [db.bent(g, 5, .022, .28) for _ in range(6)], 260, .22, 1.1, .03, .14, big, True)
    fw = nearcam(X, Y) * (.12 + clump + pit); add('pebble', grit, 11000, .008, .032, .2, .5, fw); add('pebble', [db.chunk(g, 3, 1) for _ in range(20)], 1600, .03, .13, .17, .4, fw)
    sh, nt, out = bk.new_material('rw_gshard'); b = bk.principled(nt, Roughness=.04, Metallic=.3); b.inputs['Base Color'].default_value = (.42, .55, .55, 1); nt.links.new(b.outputs[0], out.inputs[0]); M = dict(pebble=pebble(), shard=sh, tile=F.mat('gtile', (.36, .355, .33), .5), alu=F.mat('alu', (.42, .43, .44), .38, .8), rebar=rl.MATS['st_rebar'], drift=rubble())
    # 吹きだまりの面。下の面が平らな升だけを6cmに割り、厚みにむらを付けて、ふちをちぎる
    C4 = [(slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None))]; q4 = lambda A: np.stack([A[i] for i in C4], -1); z4, d4 = q4(Z), q4(dr); ok = (np.ptp(z4, axis=-1) < .14) & (d4.max(-1) > .02) & (q4(CP).min(-1) > 1)
    for u, t in ((True, 155.2), (False, 141.5)):
        I = np.argwhere(ok & (up[:-1, :-1] == u)); V = []
        for a in range(3):
            for b in range(3):
                for s, r in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)): s, r = s / 3, r / 3; w = np.array([(1 - s) * (1 - r), s * (1 - r), s * r, (1 - s) * r]); V.append(np.column_stack([X[0, 0] + (I[:, 0] + s) * c, Y[0, 0] + (I[:, 1] + r) * c, z4[I[:, 0], I[:, 1]] @ w, d4[I[:, 0], I[:, 1]] @ w]))
        V = np.stack(V, 1).reshape(-1, 4, 4); e = V[..., 3] * (1 + .5 * db.noise3(V[..., :3], .16)) + .03 * db.noise3(V[..., :3], .11) - .03; V[..., 2] += e; V = V[e.max(-1) > 0][..., :3]; G.setdefault((t, -1), []).append(('drift', V.reshape(-1, 3), np.arange(len(V) * 4).reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)))
    res, S.grit_road = [], []
    for (t, r), L in sorted(G.items()):
        V = np.concatenate([v for _, v, _ in L]); n0 = np.cumsum([0] + [len(v) for _, v, _ in L]); Q = np.concatenate([q + k for (_, _, q), k in zip(L, n0)]); n = len(Q); K = sorted({m for m, _, _ in L}); me = bpy.data.meshes.new('GRIT'); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.add(n * 3); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel()); me.polygons.add(n); me.polygons.foreach_set('loop_start', np.arange(0, n * 3, 3, dtype=np.int32))
        [me.materials.append(M[k]) for k in K]; me.polygons.foreach_set('material_index', np.repeat([K.index(m) for m, _, _ in L], [len(q) for _, _, q in L]).astype(np.int32)); me.update(calc_edges=True); me.shade_flat(); o = tag_link(bpy.data.objects.new('GRIT', me), 'chip'); res.append((o, t)); r >= 0 and S.grit_road.append((o, r))      # shade_flat が無いと、角の法線がならされて丸石に見える
    A = np.concatenate(S.grit_at); f = np.min([np.hypot(A[:, 0] - a, A[:, 1] - b) for a, b in STAND], 0) < 1.3; assert A[f, 2].max() <= .05, '足元に大きい石'; assert A[:, 3].min() > 139 and (A[(A[:, 1] > -9) & (A[:, 0] > -9), 3] > 153.5).all(), '落ちる前に出る石'
    log('細かいがれき', len(A), '4cm未満', round(float((A[:, 2] < .04).mean()), 2), '足元', int(f.sum()), '面', sum(len(o.data.polygons) for o, _ in res), '物', len(res)); return res


def chips(g, at):
    """飛び散って落ちる小さながれき。14種類の形を使い回す"""
    P = []
    for k in range(14): V, Q = db.chunk(g, 6, 6); me = bpy.data.meshes.new('chip%d' % k); me.from_pydata(V.tolist(), [], Q.tolist()); me.materials.append(rubble()); P.append(me)
    S.crumb = [(tag_link(bpy.data.objects.new('CRUMB', P[i % 14]), 'chip'), *c) for i, c in enumerate(S.crumb)]; out = []
    for i in range(1100):
        u = i < 800; s = g.choice((-1, 1)); q = g.normal(size=4); q /= np.linalg.norm(q); k = .12 + g.random() ** 3.5 * .95; end = np.array([g.normal(0, 6.5), s * (5.2 + abs(g.normal(0, 7.5))), 0.]) if u else np.array([g.normal(-19, 9), -12.5 + abs(g.normal(0, 3.5)) if g.random() < .5 else g.normal(-20, 6), 0.])
        if u and abs(end[0]) < 2.2 and abs(end[1]) < 4: end[1] = 5. * s
        k = min(k, float(cap(end[0], end[1]))); end[2] = at(end[0], end[1])[0] + .15 * k
        o = bpy.data.objects.new('CHIP', P[i % 14]); bpy.context.scene.collection.objects.link(o); tag(o, 'chip'); st = np.array([g.uniform(-7, 7), g.uniform(-7, 7), g.uniform(-8, 6)]) if u else np.array([g.uniform(DB[0], DB[1]), g.uniform(DB[2], DB[3]), g.uniform(1, 15)]); out.append((o, u, st, end, q, k, g.random() * .9, g.uniform(4, 12)))
    return out


AX = np.array([-.6, .8, 0.])                                                  # 倒れる向き(.8,.6,0)に直交する回転軸
PIV = np.array([DB[1], DB[3], .15])


def tilt(t):
    """足元が折れてからの傾き(度)"""
    return 0. if t <= 128.4 else 24. * fr.ease(t, 128.4, 139.2)


def rigid(t, L=False):
    """ビル全体(下半分)と、つかまれた上半分の姿勢"""
    R0 = fr.qmat(fr.quat(AX, math.radians(tilt(min(t, 138.8))))); M0 = fr.about(R0, PIV, PIV)
    if L or t <= 138.8: return M0
    c0 = M0[:3, :3] @ S.Dc + M0[:3, 3]; q0 = fr.mat2q(R0); K = [(138.8, c0, q0), (140.0, c0 + (.9, .6, -.7), fr.quat(AX, math.radians(27))), (142.6, c0 + (.9, .6, -.4), fr.quat(AX, math.radians(27))), (143.8, c0 + (-1.5, -1., 2.6), fr.quat(AX, math.radians(20))), (147.0, np.array([0., 0., 17.2]), fr.quat(AX, math.radians(62))), (147.5, np.array([.5, .2, 15.6]), fr.quat(AX, math.radians(66))), (150.8, np.array([.4, .2, 16.2]), fr.quat(AX, math.radians(65))), (152.4, np.array([.4, .2, 14.6]), fr.quat(AX, math.radians(68)))]
    for (a, p, q), (b, p2, q2) in zip(K, K[1:]):
        if t <= b: k = (t - a) / (b - a); k = k * k * k if (a, b) == (143.8, 147.0) else 1 - (1 - k) ** 2 if b in (140.0, 147.5) else k * k * (3 - 2 * k); return fr.about(fr.qmat(fr.slerp(q, q2, k)), S.Dc, p + (p2 - p) * k)
    return fr.about(fr.qmat(K[-1][2]), S.Dc, K[-1][1])


def pose_bldg(t):
    ML, MU = rigid(t, True), rigid(t); W = []
    for o, c, q, p, u, dl in S.D:
        t0 = (152.4 if u else 138.5) + dl; M = fr.fall(t, t0, rigid(t0, not u), c, q, p); M = (MU if u else ML) if M is None else M; o.matrix_world = Matrix(M); W.append(M)
    for o, m, j, big in S.Droof: o.matrix_world = Matrix(W[j] @ m); o.hide_render = big and t > 152.9                       # 防水面など大きな一枚物は、ばらけたら消す
    for o, u, st, end, q, k, dl, sp in S.chips:
        t0 = (152.6 if u else 128.5 + 10.6 * min(1, st[2] / 9)) + dl; a = (rigid(152.4)[:3, :3] @ np.zeros(3) + np.array([.4, .2, 14.6]) + st) if u else st; o.hide_render = t < t0
        if t >= t0: M = fr.fall(t, t0, fr.about(fr.qmat(fr.quat(st + .1, sp)), np.zeros(3), a), np.zeros(3), q, end); M = fr.M4(np.eye(3), a) if M is None else M; M[:3, :3] = M[:3, :3] * k; o.matrix_world = Matrix(M)
    for o, j in S.Dtorn: o.matrix_world = Matrix(W[j]); o.hide_render = t < (152.6 if S.D[j][4] and o.name.startswith('FRONT') else 138.7)
    for o, c, t0, k, q, v in S.crumb:
        o.hide_render = not t0 <= t < 153.
        if not o.hide_render: a = (rigid(t0) @ (*c, 1))[:3]; h = t - t0; z = max(.03, a[2] - 4.905 * h * h); h = min(h, math.sqrt(max(a[2], .1) / 4.905)); o.matrix_world = Matrix(fr.M4(fr.qmat(fr.qmul(fr.quat(c, 6 * h), q)) * k, (a[0] + v[0] * h, a[1] + v[1] * h, z)))
    for o, t0 in S.grit: o.hide_render = t < t0
    for o, t0 in zip(S.mound, (153.5, 129.6)): k = fr.ease(t, t0, t0 + (2. if t0 > 150 else 10.)); o.hide_render = k <= 0; o.location.z = -4.2 * (1 - k)
    S.dust.default_value = fr.ease(t, 153.4, 156.5)
    for o in S.wires: o.hide_render = t > 131.
    for o in S.Dshop: o.hide_render = t > 128.9
    on = lamp_on('D', t); set_pw('D', on)


# ================================================================ 塔
TX, CUT, TOP = -330., 24., 200.
HWZ = ((0, 15.), (10, 11.8), (24, 8.6), (60, 5.4), (100, 3.9), (140, 2.7), (172, 1.7), (196, .55), (200, .45))
BRK = (80., 131.)                                                             # 折れる高さ


def hwz(z): return float(np.interp(z, *zip(*HWZ)))


def tower():
    """3本脚の架空の電波塔。高さ200m。実在の塔(4本脚の紅白・白い円筒の編み目+丸い展望台)に似せない: 青みの黒い三角の骨組み+三角の展望床2枚"""
    wh, dk, am = steel('tw', (.16, .23, .25), .38, .45), steel('twd', (.12, .17, .18), .45, .5), glow('tw_amber', (1., .55, .16), 9.); wl, bl = glow('tw_white', (.45, 1., .85), 12.), glow('tw_blue', (.10, .80, .75), 8.); gl = F.mat('tw_glass', (.05, .09, .10), .08, .6, 1.1, (1., .78, .48)); g = np.random.default_rng(2); B = []                       # (材質, 点の列, 太さ0, 太さ1, 角の数)
    A = [math.pi, math.pi / 3, -math.pi / 3]; leg = lambda k, z: np.array([math.cos(A[k % 3]) * hwz(z) * 1.16, math.sin(A[k % 3]) * hwz(z) * 1.16, z])
    Z = [0.]; 
    while Z[-1] < 196: Z.append(min(196., Z[-1] + max(1.5, hwz(Z[-1]) * .92)))
    for z, z2 in zip(Z, Z[1:]):
        for k in range(3):
            r = lambda q: .62 - .46 * q / 172; B.append((wh, leg(k, z), leg(k, z2), r(z), r(z2), 14)); a, b, c, d = leg(k, z), leg(k + 1, z), leg(k, z2), leg(k + 1, z2); w = .20 - .12 * z / 172
            B.append((wh, c, d, w, w, 6)); B.append((wh, a, d, w * .8, w * .8, 6)); B.append((wh, b, c, w * .8, w * .8, 6)); m, n = (a + d) / 2, (c + d) / 2
            B.append((dk, m, n, w * .5, w * .5, 5)); B.append((dk, (a + c) / 2, (a + d) / 2 * .5 + (b + c) / 2 * .5, w * .5, w * .5, 5)); B.append((dk, (b + d) / 2, (a + d) / 2 * .5 + (b + c) / 2 * .5, w * .5, w * .5, 5))
            B.append((wl if int(z * 7) % 2 else bl, c + np.array([0, 0, .0]), c * (1.03, 1.03, 1) + np.array([0, 0, .34]), .17, .17, 6))
    for z in np.arange(0, 172, 2.4):                                                                     # 真ん中の昇降機の筒
        a, b = np.array([0, 0, z]), np.array([0, 0, min(172, z + 2.34)]); r = min(1.45, hwz(z) * .55); B.append((dk, a, b, r, r, 16)); B.append((wl, a + (0, 0, 2.20), a + (0, 0, 2.30), r + .03, r + .03, 16))
    B += [(dk, np.array([0, 0, z]), np.array([0, 0, min(198.8, z + 3)]), .20, .20, 10) for z in np.arange(172, 198.7, 3.)]
    for z in np.arange(176, 194, 3.4):                                                                   # 先の送信機
        for k in range(4): a = k * math.pi / 2 + z; p = np.array([math.cos(a) * (hwz(z) * 1.16 + .25), math.sin(a) * (hwz(z) * 1.16 + .25), z]); B.append((wh, p, p + (0, 0, 1.9), .13, .13, 6)); B.append((wh, p + (0, 0, .9), np.array([0, 0, z + .9]), .04, .04, 5))
    D = lambda m, z0, r0, z1, r1, n=40: B.append((m, np.array([0, 0, z0]), np.array([0, 0, z1]), r0, r1, n))
    T3 = (3, math.pi / 2); T = lambda m, z0, r0, z1, r1: D(m, z0, r0, z1, r1, T3)                          # 角が3本の脚の向きに来る三角の床
    def grid(z, R, n, w_):                                                                               # 三角の格子。向こうが透ける
        c = [np.array([math.cos(a) * R, math.sin(a) * R, z]) for a in A]
        for k in range(3): o, p, q = c[k], c[(k + 1) % 3], c[(k + 2) % 3]; B.extend((dk, o + (p - o) * i / n, o + (q - o) * i / n, w_, w_, 5) for i in range(1, n))
    for z, R in ((72., 9.), (140., 13.)):
        grid(z, R, 9, .07); grid(z + 3.3, R, 6, .06)
        for k in range(3):
            p, q = [np.array([math.cos(A[(k + d) % 3]) * R, math.sin(A[(k + d) % 3]) * R, 0]) for d in (0, 1)]; B += [(m, p + (0, 0, z + h), q + (0, 0, z + h), w_, w_, n) for m, h, w_, n in ((wh, 0., .20, 8), (wh, 3.3, .20, 8), (am, -.35, .10, 6), (am, 3.65, .10, 6), (gl, 1.5, .28, 4))]
        for k in range(3):
            p, q = [np.array([math.cos(A[(k + d) % 3]) * R * .975, math.sin(A[(k + d) % 3]) * R * .975, z]) for d in (0, 1)]
            for u in np.linspace(0, 1, 23)[:-1]: a = p + (q - p) * u; B.append((wh, a, a + (0, 0, 3.2), .06, .06, 5)); B.append((dk, a * (.92, .92, 1) + (0, 0, 3.7), a * (.92, .92, 1) + (0, 0, 4.9), .025, .025, 4))
            for u in np.linspace(0, 1, 12): a = p + (q - p) * u; B.append((dk, a * (.97, .97, 1) - (0, 0, .62), np.array([a[0] * .30, a[1] * .30, z - 2.9]), .11, .11, 6))                     # 床の下の斜めの梁
            for h, w_ in ((1.1, .05), (2.1, .05), (4.9, .035)): B.append((wh, p * (.985, .985, 1) + (0, 0, h) if h < 4 else p * (.92, .92, 1) + (0, 0, h), q * (.985, .985, 1) + (0, 0, h) if h < 4 else q * (.92, .92, 1) + (0, 0, h), w_, w_, 5))
            for f in (.45, .72): B.append((wh, p * (f, f, 1) - (0, 0, 1.9 - f), q * (f, f, 1) - (0, 0, 1.9 - f), .14, .14, 6))
        for k in range(3):                                                                               # 床の屋根: 放射の骨、輪の骨、機械の箱、手すり
            p, q = [np.array([math.cos(A[(k + d) % 3]) * R, math.sin(A[(k + d) % 3]) * R, 0]) for d in (0, 1)]
            for u in np.linspace(0, 1, 9)[:-1]: a = p + (q - p) * u; B.append((dk, a * .93 + (0, 0, z + 3.85), a * .20 + (0, 0, z + 5.6), .13, .13, 6))
            for f, h in ((.90, 4.0), (.76, 4.4), (.62, 4.8), (.46, 5.1)): B.append((wh, p * f + (0, 0, z + h), q * f + (0, 0, z + h), .11, .11, 6))
            for _ in range(3): u, f = g.uniform(.1, .9), g.uniform(.5, .85); a = (p + (q - p) * u) * f + (0, 0, z + 4.2); B.append((dk, a, a + (0, 0, g.uniform(.8, 1.9)), g.uniform(.3, .75), g.uniform(.3, .6), 4))
    grid(171.5, hwz(171.5) * 1.9, 5, .05)
    D(wh, 196., .62, 198.6, .30, 12); D(dk, 198.86, .95, 199.0, .95, 6)
    for k in range(6):                                                                                   # 先端を囲む6本の爪(避雷針)。Aはこの中に立つ
        a = k * TAU / 6 + .3; e = np.array([math.cos(a), math.sin(a), 0]); q = [e * .5 + (0, 0, 194.5), e * 1.25 + (0, 0, 197.6), e * 1.30 + (0, 0, 199.4), e * 1.02 + (0, 0, 202.2 + 1.3 * (k % 2))]; rr_ = (.10, .085, .065, .035, .004); B.extend((wh, q[i], q[i + 1], rr_[i], rr_[i + 1], 8) for i in range(3)); B.append((dk, e * .2 + (0, 0, 198.7), e * 1.27 + (0, 0, 198.7), .045, .045, 6)); f = np.array([math.cos(a + TAU / 6), math.sin(a + TAU / 6), 0]); B.append((wh, q[1], f * 1.25 + (0, 0, 197.6), .035, .035, 6))                                 # 人が立つ先端の円い床 z=199.0
    S.T = []; PARTS = [(-1, CUT), (CUT, BRK[0]), (BRK[0], BRK[1]), (BRK[1], 999)]; names = ('T_stump', 'T_a', 'T_b', 'T_c'); acc = [dict() for _ in names]; frag = []
    for m, a, b, r0, r1, n in B:
        cuts = []
        for j, z in enumerate((CUT, *BRK)):
            if a[2] > b[2]: a, b, r0, r1 = b, a, r1, r0
            zz = z + (g.normal(0, .12) if j == 0 else g.normal(0, 1.5))
            if a[2] < zz < b[2] and b[2] - a[2] > .5: cuts.append((zz - a[2]) / (b[2] - a[2]))
        T = [0., *cuts, 1.]
        for u, v in zip(T, T[1:]):
            p, q = a + (b - a) * u, a + (b - a) * v; z = (p[2] + q[2]) / 2; j = next(i for i, (lo, hi) in enumerate(PARTS) if z < hi)
            near = min(abs(z - k) for k in BRK)
            if near < 3.2 and r0 < .3 and g.random() < .5 and n < 12: frag.append((m, p, q, r0 + (r1 - r0) * u, r0 + (r1 - r0) * v, n)); continue
            acc[j].setdefault(m.name, (m, []))[1].append((p, q, r0 + (r1 - r0) * u, r0 + (r1 - r0) * v, n))
    for nm, a in zip(names, acc): o = bars(nm, [(m, *b) for m, L in a.values() for b in L], 'tower'); o['heat'] = 0.; o['heat_z'] = CUT; S.T.append(o)
    S.Ttorn = []                                                                                         # 折れ口の曲がった鉄骨。折れる時刻まで隠す
    for j, z in ((1, BRK[0]), (2, BRK[0]), (2, BRK[1]), (3, BRK[1])):
        up = 1. if j == 1 or (j == 2 and z == BRK[1]) else -1.; L = []
        for k in range(3):
            c = leg(k, z); e = c * (1, 1, 0) / np.linalg.norm(c[:2]); L += bent(wh, c - (0, 0, up * 1.5), (*e[:2] * .25, up), g.uniform(3., 5.), .26, g, 6, .9, 0, 12)
            for _ in range(13): u = g.random(); p = c + (leg(k + 1, z) - c) * u - (0, 0, up * g.uniform(.3, 2.)); L += bent(wh if g.random() < .5 else dk, p, (*(e[:2] * g.uniform(-.2, .9)), up), g.uniform(1.2, 4.2), g.uniform(.05, .12), g, 6, 1.5)
        o = bars('T_torn', L, 'tower'); o['heat'] = 1.; o['heat_z'] = float(z); S.Ttorn.append((o, j, 230.0 if z == BRK[1] else 231.9))
    S.Tf = []
    for i, f in enumerate(frag): o = bars('T_frag%d' % i, [f], 'tower'); o['heat'] = 0.; o['heat_z'] = CUT; S.Tf.append((o, (f[1] + f[2]) / 2, g.uniform(0, 1, 6)))
    b0 = rl.wall('tw_base', (.40, .40, .39), 'conc', .8)                                                # 足元の建物
    for k in range(3): p = leg(k, 0); F.prism([(TX + p[0] + x, p[1] + y) for x, y in F.ngon((0, 0), 2.8, 8)], -.1, 1.8, b0)
    F.OPEN[:] = []; F.prism([(TX + x, y) for x, y in F.ngon((0, 0), 11., 24)], -.05, 6.2, F.fac('shop'), parapet=.8); flush('tower', 'TBASE')
    for k in range(3): p = leg(k, 0); light('SPOT', (TX + p[0] * 1.9, p[1] * 1.9, 2.), 90000, (1., .86, .66), 'tower', 1.2, (TX, 0, 95), angle=.75)
    light('SPOT', (TX + 40, 0, 2.), 60000, (.55, .88, 1.), 'tower', 1.2, (TX, 0, 130), angle=.6); log('塔 部材', len(B), '折れて散る部材', len(S.Tf))


def bars(name, L, b):
    """棒・円盤の集まりを1つのオブジェクトに(塔の座標。位置は行列で)"""
    V, I, M, SM = [], [], [], []; K = []; n0 = 0
    for m, p, q, r0, r1, n in L:
        if m not in K: K.append(m)
        n, ph = n if isinstance(n, tuple) else (n, 0.); d = q - p; d = d / (np.linalg.norm(d) + 1e-9); a = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (1., 0, 0)); a /= np.linalg.norm(a); c = np.cross(d, a); th = np.arange(n) / n * TAU + ph; C = np.cos(th)[:, None] * a + np.sin(th)[:, None] * c; V += [p + C * r0, q + C * r1]
        I += [(n0 + j, n0 + (j + 1) % n, n0 + n + (j + 1) % n, n0 + n + j) for j in range(n)] + [tuple(n0 + j for j in range(n))[::-1], tuple(n0 + n + j for j in range(n))]; M += [K.index(m)] * (n + 2); SM += [n > 7] * n + [False] * 2; n0 += 2 * n
    me = bpy.data.meshes.new(name); me.from_pydata(np.concatenate(V).tolist(), [], I); [me.materials.append(m) for m in K]; me.polygons.foreach_set('material_index', M); me.polygons.foreach_set('use_smooth', SM); me.update(); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o.location = (TX, 0, 0); return tag(o, b)


REST = fr.M4(np.eye(3), (TX, 0, 0)); LC = np.array([0, 0, 95.])


def axis_rot(az, pitch, roll=0.):
    """塔の上向き(+Z)を、+X から az 回し pitch 下げた向きへ"""
    d = np.array([math.cos(pitch) * math.cos(az), math.cos(pitch) * math.sin(az), -math.sin(pitch)]); return fr.qmul(fr.quat((0, 1, 0), math.pi / 2 + pitch), fr.quat((0, 0, 1), roll)) if az == 0 else fr.qmul(fr.quat((0, 0, 1), az), fr.qmul(fr.quat((0, 1, 0), math.pi / 2 + pitch), fr.quat((0, 0, 1), roll)))


def lance(t):
    """切り離された塔(1本の槍)の姿勢。先端が tip を通る"""
    q0 = np.array([1., 0, 0, 0]); q1 = axis_rot(0., math.radians(2.6)); tipL = np.array([0, 0, 199.])
    if t <= 202.4: return REST
    if t <= 207.0: k = fr.ease(t, 202.4, 207.0); up = fr.ease(t, 202.4, 204.8); return fr.about(fr.qmat(fr.slerp(q0, q1, fr.ease(t, 203.4, 207.0))), LC, np.array([TX + 6 * k, 0, 95 + 26 * up - 101.6 * fr.ease(t, 204.4, 207.) + 0.]))
    c = REST[:3, 3]; x207 = TX + 6 + 104 * math.cos(math.radians(2.6)); z = 14.7
    x = float(np.interp(t, *zip((207., x207), (208.2, x207 + 14), (213., -66.), (219., -11.), (219.5, -7.6), (223., -7.2), (225.2, -4.6), (228., -13.), (228.6, -13.4), (400., -13.4))))
    roll = math.radians(70) * fr.ease(t, 228.2, 230.); return fr.about(fr.qmat(axis_rot(0., math.radians(2.6), roll)), tipL, (x, 0, z))


LIE = ((CUT, BRK[0]), BRK, (BRK[1], 199.))


def pose_tower(t):
    L = lance(t); heat = fr.ease(t, 200.2, 203.) * (.35 + .65 * fr.ease(t, 203., 207.)) * (1. - .3 * fr.ease(t, 229., 230.)) * (1. if t < 232 else max(.0, 1 - (t - 232) / 26)); S.T[0].matrix_world = Matrix(REST); S.T[0]['heat'] = heat * .5
    T0 = (232.0, 231.9, 230.0); ends = ((-196., 1.5, .04, (4.95, .5)), (-112., -3.2, -.10, 0.), (-46., 1.8, .17, (3.9, 5.9)))         # 落ちて止まる場所 (中心x, y, 向き)
    for j, ((a, b), t0, (x, y, az, up)) in enumerate(zip(LIE, T0, ends)):
        ra, rb = hwz(a) * .62, hwz(b) * .62; c = np.array([0, 0, (a + b) / 2]); q = axis_rot(az, math.radians(up[1]) if up else math.atan2(ra - rb, b - a), math.radians(122 - 2 * j)); z = up[0] if up else (ra + rb) / 2; M = fr.fall(t, t0, lance(t0), c, q, (x, y, z)) if t > t0 else L; o = S.T[j + 1]; o.matrix_world = Matrix(L if M is None else M); o['heat'] = heat; o['heat_z'] = (CUT, BRK[0], BRK[1])[j] if t >= 230. else CUT; o.update_tag()
    bpy.context.view_layer.update()
    for o, j, t0 in S.Ttorn: o.matrix_world = S.T[j].matrix_world.copy(); o.hide_render = t < t0; o['heat'] = heat; o.update_tag()
    for o, c, r in S.Tf:
        k = 1 if c[2] > 105 else 0; t0 = (230.0 if k else 231.9) + r[0] * .35
        if t <= t0: M = L
        else: M = fr.fall(t, t0, lance(t0), c, fr.qmul(fr.quat((0, 0, 1), r[1] * 6), fr.quat((0, 1, 0), 1.4 + r[2] * .3)), ((-70 if k else -150) + 34 * (r[3] - .5), 15 * (r[4] - .5), .2))
        o.matrix_world = Matrix(L if M is None else M); o['heat'] = heat; o.update_tag()


def pose_road(t):
    """c64: 受け止めた力で、交差点の路面が割れて浮く。割れたまま残る"""
    k = fr.ease(t, 219.4, 219.75)
    R = []
    for o, c, r in S.road:
        d = math.hypot(c[0] + 3, c[1]); a = k * math.exp(-(d / 7.) ** 2); calm = min(1., max(0., (math.hypot(c[0], c[1]) - 1.2) / 2.2)); ax = np.array([-(c[1] + r[0]), c[0] + 3 + r[1], .05]); M = fr.about(fr.qmat(fr.quat(ax, math.radians(a * calm * (9 + 9 * r[2])))), c, c + np.array([r[3] * .06, r[4] * .06, (.10 + .22 * r[2]) * calm - .05]) * a); o.matrix_world = Matrix(M); R.append(M)
    for o, i in S.grit_road: o.matrix_world = Matrix(R[i])                                               # 路面に載った小石は、割れて浮く路面と一緒に動く


# ================================================================ 看板・クレーン・鉄骨
def rig():
    """奥の左のビルの屋上: 大型看板 AB_board、クレーン AB_crane、鉄骨 AB_beam0〜9(原点=重心)"""
    S.rig = []; H = 35.; a, b = (-27.5, 13.6), (-14.5, 13.6); n0 = set(bpy.data.objects); props.billboard(a, b, H + 2.1, H + 9.4, F.HP, H + 1.1); F.panel('s', 1, a, b, H + 2.1, H + 9.4, .02, False); new = [o for o in bpy.data.objects if o not in n0] + flush('c', 'BOARD'); bpy.context.view_layer.update(); c = Vector((-21, 14.2, H + 5.5)); e = bpy.data.objects.new('AB_board', None); bpy.context.scene.collection.objects.link(e); e.location = c
    for o in new: m = o.matrix_world.copy(); o.parent = e; o.matrix_parent_inverse = Matrix.Translation(-c); o.matrix_basis = m; o.get('bk') or tag(o, 'c')
    yel = steel('crane', (.72, .42, .04), .45, .3); g = bk; L = []; X, Y = -24.5, 25.
    def lat(p, q, w, n, r=.05):
        p, q = np.array(p, float), np.array(q, float); d = q - p; u = np.array([0, 1., 0]); v = np.cross(d / np.linalg.norm(d), u); K = [(u * i + v * j) * w / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in K: L.append((yel, p + k, q + k, r * 1.5, r * 1.5, 6))
        for s in range(n):
            a_, b_ = p + d * s / n, p + d * (s + 1) / n
            for i in range(4): L.append((yel, a_ + K[i], b_ + K[(i + 1) % 4] if s % 2 else a_ + K[(i + 1) % 4], r, r, 5)); L.append((yel, a_ + K[(i + s) % 4], b_ + K[(i + s + 1) % 4], r, r, 5))
    o3 = np.array; lat((0, 0, 0), (0, 0, 17), 1.5, 11); lat((0, 0, 17.6), (26, 0, 18.4), 1.1, 20, .035); lat((0, 0, 17.6), (-8.5, 0, 17.6), 1.1, 7, .035); lat((0, 0, 18), (0, 0, 23.5), .9, 5, .035); [L.append((yel, o3([0, 0, 23.5]), o3(p), .025, .025, 5)) for p in ((17., 0, 18.7), (-8, 0, 18.1))]
    L += [(steel('cw', (.30, .30, .29), .8, 0.), o3([-8.3, 0, 15.8]), o3([-6.6, 0, 15.8]), .95, .95, 4), (steel('hook', (.10, .10, .11), .4, .8), o3([20, 0, 17.6]), o3([20, 0, 9.]), .02, .02, 5), (rl.MATS['st_hook'], o3([20, 0, 9.]), o3([20, 0, 8.2]), .28, .22, 10), (yel, o3([.95, -.9, 15.3]), o3([.95, -.9, 17.3]), .8, .8, 4), (glow('obst', (1., .03, .02), 30.), o3([0, 0, 23.6]), o3([0, 0, 23.9]), .16, .16, 8), (rl.MATS['glow_obst'] if 'glow_obst' in rl.MATS else F.MATS['glow_obst'], o3([25.9, 0, 18.9]), o3([25.9, 0, 19.15]), .14, .14, 8)]
    cr = bars('AB_crane', [(m, p - (0, 0, 12), q - (0, 0, 12), *r) for m, p, q, *r in L], 'red'); cr.location = (X, Y, H + .1 + 12)
    be = steel('beam', (.33, .10, .05), .6, .5); S.beam = []
    for i in range(10):
        W, Hh, l = .30, .36, 6.6; f = []
        for lo, hi in (((-l / 2, -W / 2, Hh / 2 - .024), (l / 2, W / 2, Hh / 2)), ((-l / 2, -W / 2, -Hh / 2), (l / 2, W / 2, -Hh / 2 + .024)), ((-l / 2, -.009, -Hh / 2 + .024), (l / 2, .009, Hh / 2 - .024))): f += fr.box(lo, hi, 'b')
        if i == 0: o = mesh_piece('AB_beam0', f, {'b': be}, 'c'); me = o.data
        else: o = tag(bpy.data.objects.new('AB_beam%d' % i, me), 'c'); bpy.context.scene.collection.objects.link(o)
        S.beam.append(o)
    g = np.random.default_rng(9); bpy.context.view_layer.update(); R = lambda o: np.array(o.matrix_world)
    for i, o in enumerate(S.beam): o.location = (-15.5, 20 + .42 * (i % 5), H + .30 + .40 * (i // 5)); o.rotation_euler.z = .02 * (i % 3)
    bpy.context.view_layer.update()
    for i, o in enumerate([e, cr, *S.beam]):
        rest = R(o); q0 = fr.mat2q(rest[:3, :3]); k = i - 2
        if k < 0: q1, p1, t0, t1 = [(fr.quat((1, 0, .2), -1.35), (14.5, 7.5, 1.9), 115.0, 118.0), (fr.quat((0, 1, .12), 1.50), (2., 11.6, 1.6), 116.0, 119.6)][i]; J = [(t0, rest[:3, 3], q0), (t1, np.array(p1), q1)]
        else: t0 = 115.6 + .12 * k; t1 = 117.6 + .42 * k; J = [(t0, rest[:3, 3], q0), (t1, np.array([6.4, 5.2 + .36 * (k % 4), .25 + .37 * (k // 4)]), fr.quat((0, 0, 1), .05 * (k % 3))), (126.9 + .02 * k, None, None), (128.2 + .03 * k, np.array([-13.6 + .5 * (k % 3), -11.2 + .55 * (k % 4), .35 + .30 * (k // 4)]), fr.qmul(fr.quat((0, 0, 1), -2.2 + g.uniform(-.5, .5)), fr.quat((0, 1, 0), g.uniform(-.2, .2))))]
        S.rig.append((o, J))


def pose_rig(t):
    for o, J in S.rig:
        p, q = J[0][1:]
        for (a, pa, qa), (b, pb, qb) in zip(J, J[1:]):
            if pb is None: J2 = (b, p, q); continue
            if pa is None: pa, qa = p, q
            if t <= a: break
            k = min(1., (t - a) / (b - a)); flat = abs(pb[2] - pa[2]) < 4; e = k * k * (3 - 2 * k) if flat else k * k; xy = k if not flat else e; p = np.array([*(pa[:2] + (pb[:2] - pa[:2]) * xy), pa[2] + (pb[2] - pa[2]) * e + (2.6 * math.sin(math.pi * k) if flat else 3. * math.sin(math.pi * k) * (1 - k))]); q = fr.slerp(qa, qb, e)
        o.matrix_world = Matrix(fr.M4(fr.qmat(q), p))


# ================================================================ 明かりの時刻表
def lamp_on(b, t):
    """区画 b が時刻 t に点いているか(0〜1)。字コンテ c29・c31・c45・c56・c82"""
    st = lambda a, w=.06: 1. - fr.ease(t, a, a + w); w = {'w1': 93.9, 'w2': 94.5, 'w3': 95.0, 'w4': 95.4}; v = 1.
    if b in w: v = st(w[b])
    elif b == 'c' or b == 'road': v = st(100.6)
    elif b == 'k': v = st(150.6)
    elif b == 'shopemg': return 1. if t >= 83. else 0.                                                 # 店の非常灯(電池)
    elif b == 'shop': return 1. if t < 82. or 82.25 < t < 82.4 or 82.9 < t < 83. else .0                      # c25 で店に突っこみ、照明が切れる
    elif b == 'D': v = st(150.9) if t >= 139 else st(128.5, .4) + (fr.ease(t, 139., 139.5) * .0)
    elif b == 'red' or b == 'wire' or b == 'chip': return 1. if t < 190 else 0.
    elif b == 'tb': v = st(187.8)
    elif b == 'tower': v = (1. + 1.2 * fr.ease(t, 186., 189.)) * st(190.2, .3)
    elif b[0] == 'f':
        r, s = int(b[1]), int(b[3]); west = s in (0, 7, 9)                                               # 塔の向こう(西)だけは c56 まで残る
        v = st(186.4 + (3 - r) * .9) if west else st(100.6 + .55 * ((s * 3 + r) % 8))
        if t > 286: v = max(v, fr.ease(t, 286.3 + (3 - r) * .55, 286.5 + (3 - r) * .55))
    if t > 286 and b[0] in 'wck': v = max(v, fr.ease(t, 288.2, 288.4) * .55)
    return v


def power(t):
    for b in list(PW):
        if b not in ('lamp', 'lampy', 'D', 'emg', 'fire'): set_pw(b, lamp_on(b, t))
    for o, l, x, s in LAMPS:                                                                             # 街灯: c03 でAの横の1本ずつ、c29 で手前から奥へ
        on = 1.
        if 7.6 <= t < 35 and -62 < x < -18: on = 0. if t > 7.6 + (x + 62) / 44 * 3.0 else 1.
        if t >= 93.2: on = 0. if t > 93.2 + min(abs(x), 290) / 290 * 2.4 else 1.
        if t > 288.3: on = 1. if abs(x) > 60 else 0.
        o['pw'] = on; l.data.energy = l['e'] * on * (5. if 6.9 <= t < 11 and -62 < x < -18 else 1.);      # c03: 消えたことが分かるよう、消える前を強くする
        o.update_tag()
    set_pw('lampy', 0. if t >= 93.6 else 1.); k = sum(lamp_on(f'f1_{s}', t) for s in range(8)) / 8; S.sky.default_value = 3.6 - 1.9 * k; S.moon.data.energy = .85 - .81 * k


def pose(t): power(t); pose_bldg(t); pose_tower(t); pose_road(t); pose_rig(t); pose_glass(t); pose_dark(t); bpy.context.view_layer.update()


def dark_lights():
    """停電のあとに残る光: 非常灯(電池)、残り火、切れた電線の火花"""
    g = np.random.default_rng(31); gr = glow('emg', (.10, 1., .45), 5.); S.emg = []; S.fires = []
    for i, (x, s) in enumerate([(x + 3 * (s > 0), s) for x in np.arange(-34, -250, -24.) for s in (1, -1)] + [(18, 1), (22, -1), (44, 1), (50, -1), (-16, 1)]):
        F.box(gr, (x, s * (MF - .06)), (1, 0), .62, .07, 3.05, 3.27); l = light('POINT', (x, s * (MF - .5), 3.0), 26, (.35, 1., .62), 'emg', .15); S.emg.append(l)
    S.emg += flush('emg', 'EMG'); em, nt, out = bk.new_material('rw_ember'); nb = bk.NB(nt); b = bk.principled(nt, Roughness=.95); b.inputs['Base Color'].default_value = (.02, .016, .014, 1); f = nb.noise(nb.node('ShaderNodeTexCoord').outputs['Object'], 3.5, 5., .7); nt.links.new(nb.blackbody(nb.m('ADD', 1000., nb.m('MULTIPLY', f, 900.))), b.inputs['Emission Color']); nt.links.new(nb.m('MULTIPLY', nb.sstep(f, .5, .66), 14.), b.inputs['Emission Strength']); nt.links.new(b.outputs[0], out.inputs[0])
    me = [m.copy() for m in {o.data.name: o.data for o, *_ in S.chips}.values()]; [(m.materials.clear(), m.materials.append(em)) for m in me]
    for i, (x, y) in enumerate(((-6.5, 7.6), (5.5, 8.4), (-9.5, -8.2), (3.8, -8.0), (-17., -10.6), (-22.5, -9.4))):        # がれきの際
        z = ground(x, y); l = light('POINT', (x, y, z + .9), 420, (1., .42, .12), 'fire', .35); E = []
        for _ in range(16): o = tag_link(bpy.data.objects.new('EMBER', me[int(g.integers(len(me)))]), 'fire'); o.matrix_world = Matrix(fr.M4(fr.qmat(g.normal(size=4)) * (.10 + .30 * g.random() ** 2), (x + g.normal(0, .55), y + g.normal(0, .45), z + .06 + .25 * g.random()))); E.append(o)
        S.fires.append((l, E, i))


def panel():
    """c28 の分電盤。割れた窓の内側、柱に付く。扉は開いている。AB_panel=手を入れる所(中の中心)"""
    x, y = -40.2, -15.6; u = (1, 0); c, d, k, w, r = F.mat('pillar', (.42, .41, .39), .8), steel('pbox', (.46, .48, .47), .45, .5, False), F.mat('breaker', (.03, .03, .035), .4), F.mat('lever', (.75, .75, .72), .4), glow('plamp', (1., .12, .05), 6.)
    F.box(c, (x, y - .32), u, .7, .5, .1, 4.4); [F.box(d, (x + a, y + .02), u, b, .18, lo, hi) for a, b, lo, hi in ((-.29, .02, 1., 1.8), (.29, .02, 1., 1.8), (0, .6, .98, 1.), (0, .6, 1.8, 1.82))]; F.box(d, (x, y - .06), u, .6, .02, 1., 1.8)
    F.box(d, (x - .36, y + .38), (-.17, .985), .60, .02, .98, 1.82); F.box(w, (x, y - .01), u, .06, .03, 1.1, 1.66)                                                              # 開いた扉、母線
    for i in range(8):
        for s in (-1, 1): z = 1.1 + i * .072; F.box(k, (x + s * .13, y), u, .16, .09, z, z + .062); F.box(w, (x + s * .10, y + .055), u, .03, .03, z + .018, z + .044)
    F.box(k, (x, y), u, .2, .1, 1.69, 1.78); F.box(r, (x + .2, y + .05), u, .03, .02, 1.72, 1.75)
    for q in (-.2, -.08, .16): F.box(d, (x + q, y - .02), u, .04, .04, 1.82, 4.4)
    flush(None, 'PANEL'); F.box(glow('emg', (.10, 1., .45), 5.), (-36.2, -17.6), u, .62, .07, 3.0, 3.22); flush('shopemg', 'PANEL'); light('POINT', (-36.2, -17.2, 2.8), 60, (.45, 1., .68), 'shopemg', .2); light('POINT', (-39.2, -14.2, 3.4), 22, (.75, .85, 1.), 'shopemg', .5); o = bpy.data.objects.new('AB_panel', None); o.location = (x, y + .06, 1.4); bpy.context.scene.collection.objects.link(o)


def pose_dark(t):
    on = 1. if 100.7 < t < 288. else 0.; fire = fr.ease(t, 153.6, 155.) * (1. if t < 286 else .5)
    set_pw('emg', on)
    for l, E, i in S.fires:
        f = fire * (.78 + .14 * math.sin(t * 9.1 + i * 2.1) + .08 * math.sin(t * 23.7 + i)); l.data.energy = l['e'] * f                                                              # 揺れる炎の光
        for o in E: o.hide_render = fire <= 0; o['pw'] = f; o.update_tag()


# ================================================================ 組み立て
def world():
    sc = bpy.context.scene; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); bg, out = nt.nodes.new('ShaderNodeBackground'), nt.nodes.new('ShaderNodeOutputWorld'); nt.links.new(bg.outputs[0], out.inputs[0]); nb = bk.NB(nt); _, _, z = nb.sep(nb.node('ShaderNodeTexCoord').outputs['Generated']); nt.links.new(nb.vmix(nb.rgb((.030, .025, .030)), nb.rgb((.005, .008, .020)), nb.sstep(z, 0., .35)), bg.inputs[0]); S.sky = bg.inputs[1]; S.sky.default_value = 1.7; l = bpy.data.lights.new('MOON', 'SUN'); l.color = (.55, .70, 1.); l.angle = .03; S.moon = bpy.data.objects.new('MOON', l); sc.collection.objects.link(S.moon); S.moon.rotation_euler = Vector((-.74, -.06, -.67)).to_track_quat('-Z', 'Y').to_euler(); S.moon['pw'] = 1.


def build(near=True):
    if not os.path.isdir(TEX):
        os.makedirs(TEX); tarfile.open('base/city_tex.tgz').extractall(TEX, filter='data')
    bpy.ops.wm.read_factory_settings(use_empty=True); rl.TEX = rooms.TEX = F.TEXDIR = TEX; rl.NIGHT = F.NIGHT = True; rooms.HERE = os.path.join(HERE, 'kit'); S.root = bpy.data.objects.new('CITY', None); bpy.context.scene.collection.objects.link(S.root); props.KEEP_ROOF = []
    F.ROOT = S.root; F.HP = types.SimpleNamespace(ROOT=S.root, NIGHT=True)
    roads(); dbuilding(near); street_walls(near); rig(); footbridge(); tower(); n0 = set(bpy.data.objects); pole_wires(); street_items(near); cars()
    if near:
        n0 = set(bpy.data.objects); rooms.place(S.root, True); bpy.context.view_layer.update()
        for o in [o for o in bpy.data.objects if o not in n0]:
            if o.type == 'LIGHT': o['e'] = float(o.data.energy)
            x, y = o.location[:2]; d = DB[0] - .1 < x < DB[1] + .1 and DB[2] - .1 < y < DB[3] + .1; tag(o, 'D' if d else 'shop' if EB[0] - .1 < x < EB[1] + .1 and -20 < y < -12.5 and o.location.z < 4. else None); d and S.Dshop.append(o)
    [sidewall(*q) for q in S.side]; far_city(); world()
    for o in bpy.data.objects:
        if o.type == 'MESH' and 'pw' not in o: tag(o)
    wire_break(); shards(); dark_lights(); panel(); wire_power(); rl.haze(True); log('できた', len(bpy.data.objects), '面', sum(len(m.polygons) for m in bpy.data.meshes), '区画', sorted(PW)); check(); pose(0.); return S


def check():
    """時刻の関数の自己検査"""
    I = Matrix.Identity(4); near = lambda a, b: max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4)) < 1e-4; pose(50.); assert all(near(d[0].matrix_world, I) for d in S.D) and all(near(d[0].matrix_world, I) for d in S.road) and near(S.T[1].matrix_world, Matrix(REST))
    pose(170.); A = [d[0].matrix_world.copy() for d in S.D]; lo = min((d[0].matrix_world @ v.co).z for d in S.D[::7] for v in d[0].data.vertices); hi = max((d[0].matrix_world @ v.co).z for d in S.D[::7] for v in d[0].data.vertices); mid = [d for d in S.D if d[4] and abs(d[3][1]) < 6.]; pose(280.); assert all(near(a, d[0].matrix_world) for a, d in zip(A, S.D)), 'がれきが動き続ける'; assert lo > -3.2, lo; assert not mid, 'がれきが通りの真ん中に落ちる'
    for t in (50., 138., 153.5): pose(t); assert all(o.hide_render for o, t0 in S.grit if t0 > t), ('落ちる前に出る石', t)
    pose(240.); assert S.grit_road and all(near(o.matrix_world, S.road[i][0].matrix_world) and not o.hide_render for o, i in S.grit_road) and not all(near(o.matrix_world, I) for o, _ in S.grit_road), '小石が路面と一緒に動かない'
    for t in (128.4, 138.8, 140., 142.6, 143.8, 147., 147.5, 150.8, 152.4, 202.4, 207., 213., 219.5, 228.): a = rigid(t - 1e-4), rigid(t + 1e-4), lance(t - 1e-4), lance(t + 1e-4); assert abs(a[0] - a[1]).max() < .05 and abs(a[2] - a[3]).max() < .05, ('とぶ', t)
    log('検査OK がれきの高さ', round(lo, 2), round(hi, 2))
