"""街の確認。part=名前:時刻:カメラ,... 引数: 幅 サンプル数。 時刻の前の ! は、確認用の閃光を足す。例 parts='["a:0:street","b:0:top+145:dwide"]'。part=save で全部入りの blend を保存"""
import bpy, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_city as ab
from mathutils import Vector

PART, *A = sys.argv[sys.argv.index('--') + 1:]; W, SP = int(A[0]) if A else 960, int(A[1]) if len(A) > 1 else 24
V = {  # 位置, 注視点, 縦画角。A=左、B=右。-Y 側から撮る
    'street': ((9.5, -7.5, 1.9), (-30, 3.5, 6.5), 46), 'duel': ((-5., -17., 2.6), (-5.5, 6, 4.2), 50), 'top': ((0, 0, 62), (0, 0, 0), 42), 'towerv': ((13, -6, 2.2), (-100, 2, 22), 38), 'right': ((-7, -7.3, 2.2), (17, 15, 11), 55),
    'dwide': ((7., -74, 9), (-6, -12, 15), 44), 'dstreet': ((34, -9, 4), (-16, -10, 13), 52), 'roof': ((-62, -34, 52), (30, 30, 8), 48), 'aerial': ((70, -120, 130), (-70, 10, 0), 42), 'bridge': ((-1, -6, 2), (0, 29, 6.5), 50), 'tbase': ((-215, -5, 12), (-330, 0, 96), 72), 'lance': ((11, -2.2, 1.6), (-22, 0, 9.5), 62), 'rub': ((3, 3.5, 1.7), (-3, -14, 1.6), 60), 'win': ((-62, -5, 2.5), (-105, 9, 10), 62), 'under': ((-4, 8, 1.7), (-9, -10, 17), 62), 'night': ((10, -2.6, 1.7), (-30, 1, 4.5), 54), 'cars': ((-16, -7, 1.7), (-27, 6, 1.2), 40), 'shop': ((-37, 3, 1.8), (-37, -13, 3.2), 50), 'axis': ((15, -2.5, 9.5), (-30, 0, 13.5), 55), 'hole': ((-37.4, -7.5, 1.6), (-38.2, -15, 1.9), 52), 'panel': ((-39.5, -13.9, 1.55), (-40.2, -15.6, 1.4), 45), 'tipc': ((-4, -5, 11), (-24, 1.5, 14), 60), 'tip': ((-300, -60, 205), (-330, 0, 192), 20)}
V.update({k: v for k, v in ab.fb.VIEWS.items() if k != 'axis'})                # 映画のカットと同じカメラ(c08 c41 c42 c43 c45 c47 c49 c53 c55〜c61 c67 c82 …)
V.update(grit=((-3.4, -7.5, 1.6), (-8, 0, .6), 46), gritc=((9, -4, 1.6), (3, -9, .4), 50))      # 細かいがれきの寄り


def dummy(name, x, y, h, col):
    """人の大きさの目安"""
    import mdl_lib as ml, bmesh
    bm = bmesh.new(); ml.lathe(bm, [(.10 * h, 0), (.11 * h, .45 * h), (.13 * h, .78 * h), (.05 * h, .84 * h), (.065 * h, .93 * h), (.02 * h, h)], 20); m, b = ml.principled(name, col, .6); o = ml.obj_from_bm(name, bm, [m], 1); o.location = (x, y, 0); return o


def setup():
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; c = sc.cycles; c.device = 'CPU'; c.samples = SP; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 5; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transmission_bounces = 2; c.sample_clamp_indirect = 5.; c.debug_use_compact_bvh = True; c.use_light_tree = True
    sc.render.resolution_x, sc.render.resolution_y = W, W * 9 // 16; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.view_settings.exposure = 1.1; sc.render.use_persistent_data = True; cd = bpy.data.cameras.new('cam'); cd.sensor_fit = 'VERTICAL'; cd.clip_start = .1; cd.clip_end = 12000; o = bpy.data.objects.new('cam', cd); sc.collection.objects.link(o); sc.camera = o; return o


t0 = time.time(); ab.build(near=True); ab.log('組み立て', round(time.time() - t0), '秒'); cam = setup(); os.makedirs('out', exist_ok=True)
if PART == 'save':
    bpy.context.scene['credit'] = '街: 自作。質感 asphalt/concrete/roof = Poly Haven (CC0)。文字 = Noto Sans JP (OFL)。OpenStreetMap は不使用'; bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath('out/city.blend'), compress=True)
else:
    fl = bpy.data.objects.new('FLASH', bpy.data.lights.new('FLASH', 'POINT')); bpy.context.scene.collection.objects.link(fl); fl.location = (-3, -12, 24); fl.data.color = (.75, .86, 1.); fl.data.shadow_soft_size = .5; dummy('A', -12, 1, 1.8, (.05, .06, .10)); dummy('B', 0, 0, 1.73, (.18, .02, .03))
    for s in PART.split('+'):
        fl.data.energy = 45000. * ('!' in s); s = s.replace('!', ''); tm, k = s.split(':'); p, q, f = V[k]; ab.pose(float(tm)); cam.location = p; d = Vector(q) - Vector(p); cam.rotation_euler = (0, 0, 0) if k == 'top' else d.to_track_quat('-Z', 'Y').to_euler(); cam.data.angle = math.radians(f); t = time.time(); bpy.context.scene.render.filepath = os.path.abspath(f'out/{k}_{tm}.png'); bpy.ops.render.render(write_still=True); ab.log('描画', s, W, SP, round(time.time() - t, 1), '秒')
