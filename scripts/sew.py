"""服を縫って作る: 服の面を縫い目で型紙に切り、平らに開いて体のまわりに置き、Blenderの布の計算で縫い閉じて垂らす。
入力の面(C.garment の panel= で型紙の番号を付けた物)は、裁断の寸法を決めるためだけに使う。できる形は布の計算の結果。
面と点の並びは入力と同じまま返すので、あとの部品(えり・ボタン・ポケット)は今までの作り方で貼れる。"""
import bpy, math, time
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import body, rig, cloth as C
# 生地: 重さ(1点kg)、伸び、せん断、曲げ、芯地の曲げ、空気抵抗
FAB = dict(jersey=(.15, 12, 4, .15, .5, 1.5), cotton=(.22, 20, 8, .6, 6, 1.5), wool=(.35, 45, 18, 5, 60, 1.5), twill=(.40, 45, 18, 4, 40, 1.5), coat=(.60, 60, 25, 14, 90, 1.5))


SNAP = False                                                    # True: 途中の形を stage_* の物体に残す(確認用)


def side(c): return int(c > 0)
def jacket(k, r, c, x): return 2 * ((4 if c in (3, 4, 5, 6) else 5) if k == "A" else min(c // 2, 3)) + side(x)
def tee(k, r, c, x): return (2 + 2 * (c not in (3, 4, 5, 6)) + side(x)) if k == "A" else int(c > 3)
def pants(k, r, c, x): return 2 * int(4 <= c < (10 if k == "L" else 8)) + side(x)


def flatten(P, F, it=150):
    """型紙を平らに開く(ARAP)。伸び縮みがいちばん少ない平面の形を返す"""
    n = len(P); c = P.mean(0); T = np.array([t for f in F for t in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))]); N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).sum(0); N /= np.linalg.norm(N)
    u, _, v = np.linalg.svd((P - c) - np.outer((P - c) @ N, N), full_matrices=False); a = v[0]; b = np.cross(N, a); U = np.stack([(P - c) @ a, (P - c) @ b], 1)
    X = np.zeros((len(T), 3, 2)); e1 = P[T[:, 1]] - P[T[:, 0]]; e2 = P[T[:, 2]] - P[T[:, 0]]; l = np.linalg.norm(e1, axis=1); X[:, 1, 0] = l; X[:, 2, 0] = (e1 * e2).sum(1) / l; X[:, 2, 1] = np.linalg.norm(np.cross(e1, e2), axis=1) / l
    W = np.zeros((len(T), 3)); L = np.zeros((n, n))
    for k in range(3):                                          # 辺 k→k+1 の向かいの角の cot
        i, j, o = k, (k + 1) % 3, (k + 2) % 3; p, q = X[:, i] - X[:, o], X[:, j] - X[:, o]; W[:, k] = np.clip((p * q).sum(1) / np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).clip(1e-12), .05, 20) / 2
        for s, t, w in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)): np.add.at(L, (T[:, s], T[:, t]), w * W[:, k])
    L[0, 0] += 1.; Li = np.linalg.inv(L)
    for _ in range(it):
        S = sum(W[:, k, None, None] * (U[T[:, (k + 1) % 3]] - U[T[:, k]])[:, :, None] * (X[:, (k + 1) % 3] - X[:, k])[:, None, :] for k in range(3)); a = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1]); R = np.stack([np.stack([np.cos(a), -np.sin(a)], 1), np.stack([np.sin(a), np.cos(a)], 1)], 1)
        B = np.zeros((n, 2))
        for k in range(3): d = W[:, k, None] * np.einsum("nij,nj->ni", R, X[:, (k + 1) % 3] - X[:, k]); np.add.at(B, T[:, (k + 1) % 3], d); np.add.at(B, T[:, k], -d)
        B[0] += U[0]; U = Li @ B
    A = lambda Q: (Q[T[:, 1], 0] - Q[T[:, 0], 0]) * (Q[T[:, 2], 1] - Q[T[:, 0], 1]) - (Q[T[:, 1], 1] - Q[T[:, 0], 1]) * (Q[T[:, 2], 0] - Q[T[:, 0], 0]); E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]); s = np.linalg.norm(U[E[:, 0]] - U[E[:, 1]], axis=1) / np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    return U, int((A(U) <= 0).sum()), float(np.percentile(abs(s - 1), 95))


def place(U, P):
    """平らな型紙を、もとの場所にいちばん近い向きで立てる"""
    Q = np.c_[U - U.mean(0), np.zeros(len(U))]; u, _, v = np.linalg.svd(Q.T @ (P - P.mean(0))); D = np.diag([1, 1, np.sign(np.linalg.det(u @ v))]); R = u @ D @ v; return Q @ R + P.mean(0), R[2]


def collider(arm, m, level=2, pad=(), ease=.003, colliders=()):
    """衝突用の体(起伏つき)。pad=肩パッドなど足すふくらみ[(中心, 広がり, 高さmm)](共通の空間)"""
    me = bpy.data.meshes.new("sew_body"); me.from_pydata(m["V"].tolist(), [], m["F"]); bd = bpy.data.objects.new("sew_body", me); bpy.context.scene.collection.objects.link(bd); C.sub(bd, level); C.setco(bd, body.sculpt(C.co(bd), C.nrm(bd), m=m))
    if pad: C.setco(bd, body.sculpt(C.co(bd), C.nrm(bd), m=dict(m, muscle=pad)))
    rig.skin(bd, arm, m); bd.modifiers.new("c", "COLLISION")
    for o in (bd, *colliders): o.collision.thickness_outer = ease; o.collision.thickness_inner = .03; o.collision.cloth_friction = 15; o.collision.damping = .5
    bd.hide_render = True; return bd


def stand(arm, up=78, sh=3):
    """腕を下ろした立ち姿"""
    for n, d in (("shoulder", sh), ("upper_arm", up)):
        for s, k in (("L", 1), ("R", -1)): pb = arm.pose.bones[f"{n}.{s}"]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(d * k), 3, "Y") @ L).to_quaternion()


def ev(ob):
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); a = np.empty(len(q.vertices) * 3); q.vertices.foreach_get("co", a); e.to_mesh_clear(); return a.reshape(-1, 3)


def make(ob, arm, m, pose, fab="wool", warp=None, unwarp=None, pad=(), stiff=None, hold=None, frames=(60, 90, 115, 160), force=12., quality=10, yoke=0., colliders=()):
    """ob(panel の番号つき)を縫って、腕を下ろした姿で落ち着いた形にする(点はTポーズへ戻して入れる)。stiff(P)=芯地0〜1、hold(P)=縮めて止める所0〜1(ウエストなど)。
    frames=(縫い終わり, Tポーズで落ち着く, 腕を下ろし終わる, 終わり)"""
    def snap(nm, Q, G):
        if SNAP: o = C.mesh(f"stage_{ob.name}_{nm}", Q, G, ob.data.materials[0]); o.hide_render = True
    t0 = time.time(); sc = bpy.context.scene; warp = warp or (lambda P: P); unwarp = unwarp or (lambda P: P); D = warp(C.co(ob)); me = ob.data; F = [tuple(p.vertices) for p in me.polygons]; pid = np.empty(len(F), int); me.attributes["panel"].data.foreach_get("value", pid); wp = m.get("unwarp", lambda P: np.array(P, float))
    bd = collider(arm, m, pad=pad, colliders=colliders); bt = C.tree(bd); V, src, G, rep = [], [], [], []
    for k in sorted(set(pid)):
        f = [F[i] for i in np.nonzero(pid == k)[0]]; use = sorted({i for q in f for i in q}); re = {o: i for i, o in enumerate(use)}; P = D[use]; fl = [[re[i] for i in q] for q in f]; U, flip, st = flatten(P, fl); Q, n = place(U, P); d = .03
        def gap(Q): return min(((Vector(p) - q).dot(nn) for p in Q[::3] for q, nn, _, _ in [bt.find_nearest(Vector(p))]), default=1)
        while d < .30 and gap(Q + n * d) < .012: d += .02
        rep.append((int(k), len(use), flip, round(100 * st, 1), round(d, 2))); G += [tuple(len(V) + i for i in q) for q in fl]; V += (Q + n * d).tolist(); src += use
    src = np.array(src); cp = {}; [cp.setdefault(s, []).append(i) for i, s in enumerate(src)]; E = [(a, b) for c in cp.values() for i, a in enumerate(c) for b in c[i + 1:]]
    print("@型紙(番号, 点, 裏返り, 伸び95%点%, 離した距離m)", ob.name, rep, "縫う点", len(E)); assert sum(r[2] for r in rep) == 0, "型紙が折れている"
    sm_ = bpy.data.meshes.new("sew"); sm_.from_pydata(V, E, G); so = bpy.data.objects.new("sew_" + ob.name, sm_); sc.collection.objects.link(so); Dc = wp(D)[src]
    snap("flat", C.co(so), G)
    c = so.modifiers.new("cloth", "CLOTH"); s = c.settings; s.quality = quality; s.mass, s.tension_stiffness, s.shear_stiffness, s.bending_stiffness, s.bending_stiffness_max, s.air_damping = FAB[fab]; s.compression_stiffness = s.tension_stiffness; s.tension_damping = s.compression_damping = 10; s.shear_damping = 8; s.bending_damping = 1.5
    s.use_sewing_springs = True; s.sewing_force_max = force; q = c.collision_settings; q.distance_min = .003; q.collision_quality = 4; q.use_self_collision = True; q.self_distance_min = .0025; q.self_friction = 5
    for nm, fn, at in (("stiff", stiff, "vertex_group_bending"), ("hold", hold, "vertex_group_shrink")):
        if fn: g = so.vertex_groups.new(name=nm); [g.add([i], float(w), "REPLACE") for i, w in enumerate(np.clip(fn(Dc), 0, 1)) if w > .002]; setattr(s, at, nm)
    if hold: s.shrink_min, s.shrink_max = 0., .06
    a, b, d, e = frames; c.point_cache.frame_start, c.point_cache.frame_end = 1, e; w = s.effector_weights
    for f, g in ((1, .0), (a * .6, .05), (a, 1.)): w.gravity = g; so.keyframe_insert('modifiers["cloth"].settings.effector_weights.gravity', frame=f)
    PB = arm.pose.bones
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix(); pb.keyframe_insert("rotation_quaternion", frame=b)
    pose(); [pb.keyframe_insert("rotation_quaternion", frame=d) for pb in PB]; keep = {}
    for f in range(1, e + 1):
        sc.frame_set(f)
        if f in (a // 3, a, b, e): keep[f] = ev(so); snap({a // 3: "sewing", a: "sewn", b: "tpose", e: "done"}[f], keep[f], G)
    def weld(Q): R = np.zeros((len(D), 3)); np.add.at(R, src, Q); return R / np.bincount(src, minlength=len(D))[:, None]
    gp = np.array([np.linalg.norm(keep[e][i] - keep[e][j]) for i, j in E]); v = np.linalg.norm(keep[e], axis=1).max()
    print("@縫製", ob.name, fab, "点", len(src), "秒", round(time.time() - t0), "縫い目のすき間mm 平均", round(1000 * gp.mean(), 1), "95%点", round(1000 * float(np.percentile(gp, 95)), 1), "最大", round(1000 * gp.max(), 1), "いちばん遠い点m", round(float(v), 2)); assert v < 2.6, "布が飛んだ"
    T, A = weld(keep[b]), weld(keep[e]); e_ = np.array([x.vertices[:] for x in me.edges]); dg = np.bincount(e_.ravel(), minlength=len(D))[:, None]; seam = np.zeros(len(D)); seam[[k for k, c_ in cp.items() if len(c_) > 1]] = 1; seam = seam > 0
    for Q in (T, A):                                            # 縫い目の段差だけ、となりとならす
        for _ in range(2): z = np.zeros_like(Q); np.add.at(z, e_[:, 0], Q[e_[:, 1]]); np.add.at(z, e_[:, 1], Q[e_[:, 0]]); Q[seam] = (.5 * Q + .5 * z / dg)[seam]
    # 腕を下ろした形になるTポーズの点を、実際の変形を使って逆に求める
    arm.animation_data_clear()
    for pb in PB: pb.matrix_basis = Matrix()
    pose(); bpy.context.view_layer.update(); X = T.copy(); m2 = dict(m, yoke=yoke); M = None
    for _ in range(3):
        C.setco(ob, X); ob.vertex_groups.clear(); ob.modifiers.clear(); rig.skin(ob, arm, m2, hand=False)
        nm = [g.name for g in ob.vertex_groups if g.name in arm.data.bones]; M = np.zeros((len(X), len(nm)))
        for v_ in me.vertices:
            for g in v_.groups:
                if g.group < len(nm): M[v_.index, g.group] = g.weight
        R = np.einsum("nj,jab->nab", M, np.array([np.array((PB[k].matrix @ PB[k].bone.matrix_local.inverted()).to_3x3()) for k in nm])); u, _, vt = np.linalg.svd(R); R = u @ vt
        for _ in range(8): C.setco(ob, X); bpy.context.view_layer.update(); X = X + .8 * np.einsum("nji,nj->ni", R, A - ev(ob))
    C.setco(ob, X); bpy.context.view_layer.update(); er = np.linalg.norm(A - ev(ob), axis=1); print("@骨へ戻す 誤差mm 平均", round(1000 * er.mean(), 2), "最大", round(1000 * er.max(), 1))
    for pb in PB: pb.matrix_basis = Matrix()
    ob.vertex_groups.clear(); ob.modifiers.clear(); ob.parent = None; sc.frame_set(1); [bpy.data.objects.remove(o) for o in (so, bd)]; bpy.context.view_layer.update()
    C.setco(ob, unwarp(X)); at = me.attributes.new("tpose", "FLOAT_VECTOR", "POINT"); at.data.foreach_set("vector", T.ravel()); return ob


if __name__ == "__main__":
    u, v = np.meshgrid(np.linspace(0, 1.2, 13), np.linspace(0, .3, 9)); P = np.stack([.2 * np.sin(u), -.2 * np.cos(u), v], -1).reshape(-1, 3); F = [(a * 13 + b, a * 13 + b + 1, a * 13 + b + 14, a * 13 + b + 13) for a in range(8) for b in range(12)]
    U, flip, st = flatten(P, F); w = np.ptp(U @ np.linalg.svd(U - U.mean(0), full_matrices=False)[2].T, axis=0); assert flip == 0 and st < .005 and abs(w.min() - .2399) < .003, (flip, st, w); print("型紙の自己検査 ok", w)
