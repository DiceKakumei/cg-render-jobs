"""布の計算。
1) 肩で留めて垂らす布(bake・Wear。Bのコートで使う)。2) 服を縫って作る(make。今は使っていない): 服の面を縫い目で型紙に切って平らに開き、体に沿わせて少し離して置き(CLOなどと同じ置き方)、Blenderの布の計算で縫い閉じて垂らす。
入力の面(C.garment の panel= で型紙の番号を付けた物)は、裁断の寸法を決めるためだけに使う。できる形は布の計算の結果。
面と点の並びは入力と同じまま返すので、あとの部品(えり・ボタン・ポケット)は今までの作り方で貼れる。"""
import bpy, math, time
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import body, rig, cloth as C
# 生地: 重さ(1点kg)、伸び、せん断、曲げ、芯地の曲げ、空気抵抗
FAB = dict(jersey=(.15, 12, 4, .15, .5, 1.5), cotton=(.22, 20, 8, .6, 6, 1.5), wool=(.35, 45, 18, 5, 60, 1.5), twill=(.40, 45, 18, 4, 40, 1.5), coat=(.60, 60, 25, 3, 60, .4))


FAILED = []                                                     # 合格の数値に届かなかった服
SEW = 45                                                        # 縫う姿勢: 上腕を水平から何度下げるか(0=Tポーズ)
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


def collider(arm, m, level=2, pad=(), ease=.003, colliders=(), box=None):
    """衝突用の体(起伏つき)。pad=肩パッドなど足すふくらみ[(中心, 広がり, 高さmm)](共通の空間)"""
    me = bpy.data.meshes.new("sew_body"); me.from_pydata(m["V"].tolist(), [], m["F"]); bd = bpy.data.objects.new("sew_body", me); bpy.context.scene.collection.objects.link(bd); C.sub(bd, level); C.setco(bd, body.sculpt(C.co(bd), C.nrm(bd), m=m))
    if pad: C.setco(bd, body.sculpt(C.co(bd), C.nrm(bd), m=dict(m, muscle=pad)))
    if box is not None:                                         # 服から遠い所は消して速くする
        import bmesh
        P = C.co(bd); k = ((P > box[0] - .12) & (P < box[1] + .12)).all(1); bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not k[v.index]], context="VERTS"); bm.to_mesh(me); bm.free(); me.update()
    rig.skin(bd, arm, m); bd.modifiers.new("c", "COLLISION")
    for o in (bd, *colliders): o.collision.thickness_outer = ease; o.collision.thickness_inner = .03; o.collision.cloth_friction = 15; o.collision.damping = .5
    bd.hide_render = True; return bd


def stand(arm, up=78, sh=3):
    """腕を下ろした立ち姿"""
    for n, d in (("shoulder", sh), ("upper_arm", up)):
        for s, k in (("L", 1), ("R", -1)): pb = arm.pose.bones[f"{n}.{s}"]; L = pb.bone.matrix_local.to_3x3(); pb.rotation_quaternion = (L.inverted() @ Matrix.Rotation(math.radians(d * k), 3, "Y") @ L).to_quaternion()


def reach(arm, s, T):
    """手首を T(骨の空間、m)へ。2関節の計算、ひじは外と下へ"""
    PB = arm.pose.bones; k = 1 if s == "L" else -1; bpy.context.view_layer.update(); S, E, W = (np.array(PB[f"{n}.{s}"].head) for n in ("upper_arm", "forearm", "hand")); la, lb = np.linalg.norm(E - S), np.linalg.norm(W - E); v = np.array(T) - S; d = min(np.linalg.norm(v), la + lb - .004); u = v / np.linalg.norm(v); c = (la * la + d * d - lb * lb) / (2 * la * d); w = np.array((k * .5, .1, -.9)); w -= u * (w @ u); w /= np.linalg.norm(w); K = S + u * la * c + w * la * math.sqrt(1 - c * c)
    for n, a, b in (("upper_arm", S, K), ("forearm", K, S + u * d)):
        pb = PB[f"{n}.{s}"]; bpy.context.view_layer.update(); M = pb.matrix.copy(); q = (M.to_3x3() @ Vector((0, 1, 0))).normalized().rotation_difference(Vector(b - a)); R = (q.to_matrix() @ M.to_3x3()).to_4x4(); R.translation = M.translation; pb.matrix = R
    bpy.context.view_layer.update()


def ev(ob):
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh(); a = np.empty(len(q.vertices) * 3); q.vertices.foreach_get("co", a); e.to_mesh_clear(); return a.reshape(-1, 3)


def cloth(o, fab, a, b, quality=10):
    """布の計算を付ける。点の組 stiff=芯地、hold=縮める所、pin=骨に留める所 があれば使う"""
    c = o.modifiers.new("cloth", "CLOTH"); s = c.settings; s.quality = quality; s.mass, s.tension_stiffness, s.shear_stiffness, s.bending_stiffness, s.bending_stiffness_max, s.air_damping = FAB[fab]; s.compression_stiffness = s.tension_stiffness; s.tension_damping = s.compression_damping = 10; s.shear_damping = 8; s.bending_damping = 1.5
    q = c.collision_settings; q.distance_min = .003; q.collision_quality = 3; q.self_distance_min = .0025; q.self_friction = 5; c.point_cache.frame_start, c.point_cache.frame_end = a, b
    for nm, at in (("stiff", "vertex_group_bending"), ("hold", "vertex_group_shrink"), ("pin", "vertex_group_mass")):
        if nm in o.vertex_groups: setattr(s, at, nm)
    return c, s, q


def group(o, nm, w):
    if nm in o.vertex_groups: o.vertex_groups.remove(o.vertex_groups[nm])
    g = o.vertex_groups.new(name=nm); [g.add([i], float(x), "REPLACE") for i, x in enumerate(np.clip(w, 0, 1)) if x > .002]


def near(Q, bd):
    """布の点から体までの距離(内側は負)"""
    bpy.context.view_layer.update(); t = BVHTree.FromPolygons(ev(bd).tolist(), [p.vertices[:] for p in bd.data.polygons]); r = []
    for p in Q: p = Vector(p); q, n, _, d = t.find_nearest(p); r.append(-d if (p - q).dot(n) < 0 and d < .06 else d)
    return np.array(r)


def pen(nm, d): print("@衝突", nm, "体へめり込んだ点", int((d < -1e-4).sum()), "/", len(d), "最大の深さmm", round(1000 * max(0, -float(d.min())), 1))


def make(ob, arm, m, pose, fab="wool", warp=None, unwarp=None, pad=(), stiff=None, hold=None, pin=None, layer=0, sew_pose=None, reach=.15, frames=(30, 50, 75, 115), force=8., quality=10, yoke=0., colliders=()):
    """ob(panel の番号つき)を縫って、腕を下ろした姿で落ち着いた形にする(点はTポーズへ戻して入れる)。stiff(P)=芯地0〜1、hold(P)=縮めて止める所0〜1(ウエストなど)。
    sew_pose()=縫うときの姿勢(省略=上腕を SEW 度下げる)。型紙はその姿勢に変形した面から切る。
    frames=(縫い終わり, Tポーズで落ち着く, 腕を下ろし終わる, 終わり)"""
    def snap(nm, Q, G):
        if SNAP: o = C.mesh(f"stage_{ob.name}_{nm}", Q, G, C.mat("stage", (120, 128, 150), .9)); o.hide_render = True
    t0 = time.time(); sc = bpy.context.scene; warp = warp or (lambda P: P); unwarp = unwarp or (lambda P: P); D0 = warp(C.co(ob)); me = ob.data; PB = arm.pose.bones; m2 = dict(m, yoke=yoke)
    for pb in PB: pb.rotation_mode = "QUATERNION"; pb.matrix_basis = Matrix()
    (sew_pose or (lambda: stand(arm, SEW, 3 * SEW / 78)))(); C.setco(ob, D0); rig.skin(ob, arm, m2, hand=False); D = ev(ob); ob.vertex_groups.clear(); ob.modifiers.clear(); ob.parent = None   # 型紙のもとの面を、縫う姿勢へ
    F = [tuple(p.vertices) for p in me.polygons]; pid = np.empty(len(F), int); me.attributes["panel"].data.foreach_get("value", pid); wp = m.get("unwarp", lambda P: np.array(P, float))
    bd = collider(arm, m, pad=pad, colliders=colliders, box=(D0.min(0), D0.max(0))); N_ = np.zeros_like(D); q_ = np.array(F); n_ = np.cross(D[q_[:, 2]] - D[q_[:, 0]], D[q_[:, 3]] - D[q_[:, 1]]); [np.add.at(N_, q_[:, j], n_) for j in range(4)]; N_ /= np.linalg.norm(N_, axis=1, keepdims=True); V, src, G, rep, flat = [], [], [], [], []
    for k in sorted(set(pid)):
        f = [F[i] for i in np.nonzero(pid == k)[0]]; use = sorted({i for q in f for i in q}); re = {o: i for i, o in enumerate(use)}; P = D[use]; fl = [[re[i] for i in q] for q in f]; U, flip, st = flatten(P, fl); Q, n = place(U, P)
        rep.append((int(k), len(use), flip, round(100 * st, 1))); G += [tuple(len(V) + i for i in q) for q in fl]; flat += (Q + n * .12).tolist(); V += (P + N_[use] * .008 + n * .012).tolist(); src += use
    src = np.array(src); cp = {}; [cp.setdefault(s, []).append(i) for i, s in enumerate(src)]; E = [(a, b) for c in cp.values() for i, a in enumerate(c) for b in c[i + 1:]]
    print("@型紙(番号, 点, 裏返り, 伸び95%点%)", ob.name, rep, "縫う点", len(E)); assert sum(r[2] for r in rep) == 0, "型紙が折れている"
    me1 = bpy.data.meshes.new("sew"); me1.from_pydata(V, E, G); so = bpy.data.objects.new("sew_" + ob.name, me1); sc.collection.objects.link(so); Dc = wp(D0); print("@衝突 有効", all(x.show_viewport for x in bd.modifiers) and bd.collision.use, "体の面", len(bd.data.polygons)); pen(ob.name + " 開始時", near(V, bd))
    snap("flat", flat, G); so.shape_key_add(name="Basis"); kb = so.shape_key_add(name="rest"); kb.value = 0.; kb.data.foreach_set("co", np.array(flat).ravel()); bpy.context.view_layer.update(); assert np.abs(ev(so) - V).max() < 1e-4, "始まりの形が型紙の置き場所と違う"   # Blender 5はキーの初期値が1。伸び縮みと曲げの基準=平らな型紙
    a, b, d, e = frames; keep = {}
    # 1. 縫う: 重さなし・縫う姿勢のまま、縫い目を引き寄せる
    extra = lambda o, P: [group(o, nm, fn(P)) for nm, fn in (("stiff", stiff), ("hold", hold)) if fn]; extra(so, Dc[src]); c, s, q = cloth(so, fab, 1, a, quality); s.rest_shape_key = kb; s.use_sewing_springs = True; s.sewing_force_max = force; s.effector_weights.gravity = 0.
    if hold: s.shrink_min, s.shrink_max = 0., .06
    for f in range(1, a + 1):
        sc.frame_set(f)
        if f in (a // 4, a): keep[f] = ev(so); snap("sewing" if f < a else "sewn", keep[f], G)
    S = keep[a]; gp = 1000 * np.array([np.linalg.norm(S[i] - S[j]) for i, j in E]); hi = E[int(gp.argmax())][0]
    ds = near(S, bd); pen(ob.name + " 縫い終わり", ds)
    r = dict(p95=float(np.percentile(gp, 95)), mx=float(gp.max()), far=float(ds.max())); ok = r["p95"] <= 2 and r["mx"] <= 5 and r["far"] <= reach
    print("@縫製", ob.name, fab, "点", len(src), "秒", round(time.time() - t0), "縫い目のすき間mm 平均", round(float(gp.mean()), 2), "95%点", round(r["p95"], 2), "最大", round(r["mx"], 2), "最大の場所", np.round(Dc[src[hi]], 2).tolist(), "体からの距離m", round(r["far"], 3), "合格" if ok else "不合格")
    def weld(Q): R = np.zeros((len(D), 3)); np.add.at(R, src, Q); return R / np.bincount(src, minlength=len(D))[:, None]
    # 2. 縫い目の点を結合してから、重さをかけて垂らし、腕を下ろす
    T = weld(S); md = bpy.data.meshes.new("hang"); md.from_pydata(T.tolist(), [], F); ho = bpy.data.objects.new("hang_" + ob.name, md); sc.collection.objects.link(ho); bpy.data.objects.remove(so)
    extra(ho, Dc); c, s, q = cloth(ho, fab, 1, e - a, quality); q.use_self_collision = True
    for pb in PB: pb.keyframe_insert("rotation_quaternion", frame=b - a)
    pose(); [pb.keyframe_insert("rotation_quaternion", frame=d - a) for pb in PB]
    for f in range(1, e - a + 1):
        sc.frame_set(f)
        if f + a in (b, e): keep[f + a] = ev(ho); snap("tpose" if f + a == b else "done", keep[f + a], F)
    T, A = keep[b], keep[e]; dd = near(A, bd); fr = float(dd.max()); pen(ob.name + " 垂らし終わり", dd); g_ = lambda c, r: dd[np.linalg.norm((np.abs(Dc) * (1, 0, 1) + Dc * (0, 1, 0) - c) / r, axis=1) < 1]; sh, pt = g_((.195, .005, 1.49), (.05, .07, .035)), g_((.185, .005, 1.385), (.05, .07, .035)); len(sh) and len(pt) and print("@肩とわき", ob.name, "肩先の張り出しmm 平均", round(1000 * sh.mean(), 1), "最大", round(1000 * sh.max(), 1), "わきの余りmm 平均", round(1000 * pt.mean(), 1), "最大", round(1000 * pt.max(), 1)); ok = ok and fr <= reach; print("@垂らし", ob.name, "秒", round(time.time() - t0), "体からの距離m", round(fr, 3), "合格" if ok else "不合格"); bpy.data.objects.remove(ho)
    if not ok: FAILED.append(ob.name)
    # 腕を下ろした形になるTポーズの点を、実際の変形を使って逆に求める
    arm.animation_data_clear()
    for pb in PB: pb.matrix_basis = Matrix()
    pose(); bpy.context.view_layer.update(); X = D0.copy(); M = None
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
    k = ob.copy(); k.data = ob.data.copy(); k.name = "core_" + ob.name; sc.collection.objects.link(k); k.hide_render = True; k["fab"], k["layer"] = fab, layer; k.shape_key_add(name="Basis"); r_ = k.shape_key_add(name="rest"); r_.value = 0.; r_.data.foreach_set("co", T.ravel()); stiff and group(k, "stiff", stiff(Dc)); pin and group(k, "pin", pin(Dc))   # 動かすときに計算する1枚布
    ob.vertex_groups.clear(); ob.modifiers.clear(); ob.parent = None; sc.frame_set(1); [bpy.data.objects.remove(o) for o in (bd,)]; bpy.context.view_layer.update()
    C.setco(ob, unwarp(X)); at = me.attributes.new("tpose", "FLOAT_VECTOR", "POINT"); at.data.foreach_set("vector", T.ravel()); return ob


# ---- 肩で留めて垂らす布(Bのコート)。えりぐりと肩だけ骨に留め、下は布の計算。着ている服の外側に当てる
def outer(names, arm, poses, ratio=.15):
    """当たりの相手: 着ている服の外側の面だけを粗くした写し(見た目の部品は変えない)。poses=手の塊を作る姿勢(指の曲がりを全部包む)"""
    import bmesh
    out, L = [], {"L": [], "R": []}
    for g in (bpy.data.objects[n] for n in names if n.endswith("gloves")):   # 手の点を手の骨から見た位置で集める。姿勢を動かすので、当たりの相手を作る前に済ませて元へ戻す
        x = C.co(g)[:, 0]; M0 = [b.matrix_basis.copy() for b in arm.pose.bones]
        for p in poses:
            blend(arm, {}, p, 1.); bpy.context.view_layer.update(); V = ev(g)
            for s, k in (("L", 1), ("R", -1)): b = arm.pose.bones[f"hand.{s}"]; I = b.bone.matrix_local @ b.matrix.inverted(); L[s] += [(I @ Vector(v))[:] for v in V[x * k > 0]]
        for b, M in zip(arm.pose.bones, M0): b.matrix_basis = M
        bpy.context.view_layer.update()
    for nm in names:
        a = bpy.data.objects[nm]; o = a.copy(); o.data = a.data.copy(); o.name = "col_" + nm; bpy.context.scene.collection.objects.link(o); P = C.co(o); o.data.shape_keys and (o.shape_key_clear(), C.setco(o, P)); n = len(P) // 2
        if nm.endswith(("jacket", "slacks")):                    # 厚みの付いた服: 前半と後半の点が内と外の殻。外だけ残す
            big = [np.linalg.norm(Q - P.mean(0), axis=1).mean() for Q in (P[:n], P[n:])]; off = range(n, 2 * n) if big[0] > big[1] else range(n); bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[k] for k in off], context="VERTS"); bm.to_mesh(o.data); bm.free()
        if nm.endswith("gloves"):                                # 指の間に布がはさまるので、片手ずつ指ごと包む1つの塊にして、手の骨だけに付ける。休止の形(指を伸ばした手)で包むと、指を曲げたとき塊がゆがみ、親指が2〜3cmはみ出して布を突き抜ける
            bm = bmesh.new()
            for Q in L.values(): bmesh.ops.convex_hull(bm, input=[bm.verts.new(v) for v in np.unique(np.round(Q, 5), axis=0)])   # 同じ姿勢が続くと点が重なるので、1つにする
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); o.vertex_groups.clear(); X = C.co(o)
            for s, k in (("L", 1), ("R", -1)): o.vertex_groups.new(name=f"hand.{s}").add(np.nonzero(X[:, 0] * k > 0)[0].tolist(), 1., "REPLACE")
        d = o.modifiers.new("dec", "DECIMATE"); d.ratio = 1 if nm.endswith("gloves") else ratio; bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_move_to_index(modifier="dec", index=0); bpy.ops.object.modifier_apply(modifier="dec")
        o.modifiers.new("c", "COLLISION"); k = o.collision; k.thickness_outer = .006; k.thickness_inner = .03; k.cloth_friction = .5; k.damping = .1; o.hide_render = True; out.append(o)
    return out


def inside(Q, cols):
    """服の面より内側へ入った点の深さ(入っていなければ0)"""
    bpy.context.view_layer.update(); D = np.zeros(len(Q))
    for o in cols:
        V = ev(o); F = [p.vertices[:] for p in o.data.polygons]; t = BVHTree.FromPolygons(V.tolist(), F); rim = hem(V, F)
        for i, p in enumerate(Q):
            p = Vector(p); q, n, _, d = t.find_nearest(p)
            if q is None or d >= .05 or (p - q).dot(n) >= 0 or rim(q) < .004: continue   # すそや袖口のふちの先にある点は、中ではない
            n = sum((m * polyarea(V[F[k][0]], V[F[k][1]], V[F[k][2]]) for _, m, k, _ in t.find_nearest_range(q, 1e-4)), Vector((0, 0, 0)))   # 角では、つながる面の向きを広さで平均する(細い三角の向きは当てにならない)
            if (p - q).dot(n) < 0: D[i] = max(D[i], d)
    return D


def polyarea(a, b, c): return float(np.linalg.norm(np.cross(b - a, c - a)) / 2)


def hem(V, F):
    """開いたふち(すそ・袖口・えりぐり)までの距離を返す関数"""
    n = {}
    for f in F:
        for a, b in zip(f, [*f[1:], f[0]]): k = (min(a, b), max(a, b)); n[k] = n.get(k, 0) + 1
    E = [k for k, c in n.items() if c == 1]
    if not E: return lambda q: 9.
    A, B = V[[a for a, _ in E]], V[[b for _, b in E]]; U = B - A; L = (U * U).sum(1) + 1e-12
    def dist(q): q = np.array(q); t = np.clip(((q - A) * U).sum(1) / L, 0, 1); return float(np.linalg.norm(q - A - U * t[:, None], axis=1).min())
    return dist


def clear(core, cols, gap=.010, n=40):
    """始まりの形を、服の面から gap 以上外へ出す(留めた点は動かさない)。中から始まった布は手や腕に引っかかる"""
    bpy.context.view_layer.update(); X = C.co(core); X0 = X.copy(); free = np.ones(len(X)); g = core.vertex_groups["pin"].index; E = np.array([e.vertices[:] for e in core.data.edges]); deg = np.bincount(E.ravel(), minlength=len(X))[:, None]
    for v in core.data.vertices:
        for a in v.groups:
            if a.group == g: free[v.index] = 1 - a.weight
    T = [BVHTree.FromPolygons(ev(o).tolist(), [p.vertices[:] for p in o.data.polygons]) for o in cols]
    for _ in range(n):
        for t in T:
            for i, p in enumerate(X):
                q, nn, _, d = t.find_nearest(Vector(p), .08)
                if q is None: continue
                s = (Vector(p) - q).dot(nn)
                if s < 0 or d < gap: X[i] += np.array(nn) * (gap - (d if s > 0 else -d)) * free[i]
        D = X - X0; S = np.zeros_like(D); np.add.at(S, E[:, 0], D[E[:, 1]]); np.add.at(S, E[:, 1], D[E[:, 0]]); X = X0 + (.5 * D + .5 * S / deg) * free[:, None]
    print("@始まり", core.name, "外へ出した最大mm", round(1000 * float(np.linalg.norm(X - X0, axis=1).max()), 1)); core.data.shape_keys.key_blocks["Basis"].data.foreach_set("co", X.astype("f4").ravel()); core.data.vertices.foreach_set("co", X.astype("f4").ravel()); core.data.update()


def where(Q, cols, D, n=4):
    """深く入った点の場所: 布の点の番号、位置、いちばん近い服の面と骨"""
    for i in np.argsort(-D)[:n]:
        if D[i] < 1e-3: break
        b = None
        for o in cols:
            V = ev(o); k = int(np.argmin(np.linalg.norm(V - Q[i], axis=1))); d = np.linalg.norm(V[k] - Q[i]); g = max(o.data.vertices[k].groups, key=lambda x: x.weight, default=None)
            if b is None or d < b[0]: b = (d, o.name, o.vertex_groups[g.group].name if g else "?")
        print("@めり込みの場所 点", int(i), "位置", np.round(Q[i], 3).tolist(), "深さmm", round(1000 * D[i], 1), "面", b[1], "骨", b[2])


def report(nm, D): print("@衝突", nm, "めり込んだ点", int((D > 1e-3).sum()), "/", len(D), "最大の深さmm", round(1000 * float(D.max()), 1))


def blend(arm, A, B, t):
    """姿勢 A→B の途中。{骨: (位置, 向き)}"""
    for n, (l, q) in B.items(): pb = arm.pose.bones[n]; pb.rotation_mode = "QUATERNION"; l0, q0 = A.get(n, (l, q)); pb.location = l0.lerp(l, t); pb.rotation_quaternion = q0.slerp(q, t)


def along(K, t):
    """K=[(時刻, 向き)...] を順に通る。節ごとに、ゆっくり出てゆっくり着く"""
    for (a, p), (b, q) in zip(K, K[1:]):
        if t <= b: x = (t - a) / (b - a); return p.slerp(q, x * x * (3 - 2 * x))
    return K[-1][1]


def grab(arm): return {pb.name: (pb.location.copy(), (pb.rotation_quaternion if pb.rotation_mode == "QUATERNION" else pb.matrix_basis.to_quaternion()).copy()) for pb in arm.pose.bones if not pb.name.startswith("coat_")}


def bake(arm, core, names, poses, start, f0=1, path=None, run=24, quality=8, wide=False, follow=None, via=None):
    """poses=[grab(arm), ...](1コマ1つ)に合わせて布を計算する。頭に run コマ、立ち姿 start からの助走。返り値 (コマ, 点, 3)。path があれば npz に焼く。via={骨: [(助走の割合, 向き), ...]}: 助走でまっすぐ行かず、途中に通す向き"""
    sc = bpy.context.scene; t0 = time.time(); act = arm.animation_data.action if arm.animation_data else None
    if act: arm.animation_data.action = None
    for pb in arm.pose.bones: pb.matrix_basis = Matrix()
    s0 = {n: (poses[0][n][0], q) for n, (l, q) in start.items()}; cols = outer(names, arm, [poses[i] for i in sorted({0, len(poses) // 2, len(poses) - 1})])
    follow = follow or (lambda: None); blend(arm, s0, s0, 1.); follow(); bpy.context.view_layer.update(); report(f"{core.name} 始まり", inside(ev(core), cols))
    if wide: clear(core, cols); report(f"{core.name} 直した始まり", inside(ev(core), cols))
    k = min(5, len(poses) - 1); go = (poses[k]["hips"][0] - poses[0]["hips"][0]) * (run / max(1, k))   # 助走の間に、止まった所から最初のコマの速さまで進ませる(急に動き出すと布が跳ね上がる)
    def pose(i):
        t = min(1., (i - 1) / max(1, run)); p = poses[max(0, i - run - 1)]; d = go * (.5 - t ** 3 + t ** 4 / 2)
        if t < 1: p = {**p, "hips": (p["hips"][0] - d, p["hips"][1])}
        blend(arm, {**s0, "hips": (p["hips"][0], s0["hips"][1])}, p, t * t * (3 - 2 * t))
        if t < 1:
            for n, k in (via or {}).items(): arm.pose.bones[n].rotation_quaternion = along([(0., s0[n][1]), *k, (1., p[n][1])], t)
        follow(); return [pb.matrix_basis.copy() for pb in arm.pose.bones]
    # 姿勢は先に全コマ分を決めておく。コマの途中で場面を更新すると、当たりの相手が1コマに2回評価され、前のコマからの動きが消えて布をすり抜ける(Blender の MOD_collision は評価のたびに「前の位置」を入れ替える)
    K = [pose(i) for i in range(1, run + len(poses) + 1)]
    def put(M):
        for pb, b in zip(arm.pose.bones, M): pb.matrix_basis = b
    put(K[0]); bpy.context.view_layer.update()
    c, s, q = cloth(core, core["fab"], 1, run + len(poses), quality); s.rest_shape_key = core.data.shape_keys.key_blocks["rest"]; s.pin_stiffness = 8.; s.bending_damping = 5.; q.collision_quality = 3 if quality <= 8 else 5; q.use_self_collision = True; q.self_distance_min = .004; q.vertex_group_self_collisions = "noself"; out = []
    for i, M in enumerate(K, 1):
        put(M); sc.frame_set(i)
        if i > run: out.append(ev(core).astype("f4"))
    out = np.array(out); pn = np.array([v.groups[k].weight for v in core.data.vertices for k in range(len(v.groups)) if v.groups[k].group == core.vertex_groups["pin"].index]); report(f"{core.name} 最後のコマ 当たりの面{sum(len(o.data.polygons) for o in cols)}", D := inside(out[-1], cols)); where(out[-1], cols, D)
    print("@布", core.name, "点", len(out[0]), "固定した点(重さ1)", int((pn > .99).sum()), "弱く留めた点", int((pn <= .99).sum()), "コマ", run, "+", len(poses), "秒", round(time.time() - t0), "1コマの最大の動きmm", round(1000 * float(np.linalg.norm(np.diff(out, axis=0), axis=2).max())) if len(out) > 1 else 0, "いちばん低い点m", round(float(out[-1][:, 2].min()), 3)); assert np.isfinite(out).all() and abs(out).max() < 6, "布が飛んだ"
    core.modifiers.remove(c); [bpy.data.objects.remove(o) for o in cols]; sc.frame_set(f0)
    if act: arm.animation_data.action = act
    if path: np.savez_compressed(path, f0=f0, core=out)
    return out


class Wear:
    """1枚の芯の布に、見える布と部品(えり・ボタン・袖)を付いて行かせる。組み合わせは作った直後の形(属性 design と芯の rest)で決める"""
    def __init__(self, obs, core, path=None):
        self.T = np.array([t for p in core.data.polygons for t in ((p.vertices[0], p.vertices[1], p.vertices[2]), (p.vertices[0], p.vertices[2], p.vertices[3]))]); X = np.array([v.co[:] for v in core.data.shape_keys.key_blocks["rest"].data]); part = np.empty(len(X), int); core.data.attributes["part"].data.foreach_get("value", part); N = self.nrm(X, self.T); self.items = []; self.f0, self.data = 0, None
        if path: z = np.load(path); self.f0, self.data = int(z["f0"]), z["core"]
        for k in sorted({o["part"] for o in obs}):
            T = self.T[part[self.T[:, 0]] == k]; bt = BVHTree.FromPolygons(X.tolist(), T.tolist())
            for o in (o for o in obs if o["part"] == k):
                P = np.empty(len(o.data.vertices) * 3); o.data.attributes["design"].data.foreach_get("vector", P); P = P.reshape(-1, 3); H = [bt.find_nearest(Vector(p)) for p in (P.mean(0)[None] if o["rigid"] else P)]; t = T[np.array([h[2] for h in H])]; c = np.array([h[0][:] for h in H]); A, B_, C_ = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]]; v0, v1, v2 = B_ - A, C_ - A, c - A
                d00, d01, d11, d20, d21 = ((a * b).sum(1) for a, b in ((v0, v0), (v0, v1), (v1, v1), (v2, v0), (v2, v1))); dn = d00 * d11 - d01 ** 2; b1, b2 = (d11 * d20 - d01 * d21) / dn, (d00 * d21 - d01 * d20) / dn; w = np.stack([1 - b1 - b2, b1, b2], 1); c_, R = self.at(X, N, t, w); self.items.append((o, t, w, np.einsum("nji,nj->ni", np.broadcast_to(R, (len(P), 3, 3)), P - c_)))
    @staticmethod
    def nrm(X, T): n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); N = np.zeros_like(X); [np.add.at(N, T[:, i], n) for i in range(3)]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    @staticmethod
    def at(X, N, t, w):
        """三角形の上の点と向き[列=横, 法線, 縦]"""
        c = (X[t] * w[:, :, None]).sum(1); n = (N[t] * w[:, :, None]).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True); e = X[t[:, 1]] - X[t[:, 0]]; e -= n * (e * n).sum(1, keepdims=True); e /= np.linalg.norm(e, axis=1, keepdims=True); return c, np.stack([e, n, np.cross(e, n)], 2)
    def put(self, X):
        X = np.asarray(X, float); E = self.T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2); dg = np.bincount(E.ravel(), minlength=len(X))[:, None]
        for _ in range(2): S = np.zeros_like(X); np.add.at(S, E[:, 0], X[E[:, 1]]); np.add.at(S, E[:, 1], X[E[:, 0]]); X = .5 * X + .5 * S / dg   # 厚みより鋭い折れをならす(裏地が表へ出るのを防ぐ)
        N = self.nrm(X, self.T)
        for o, t, w, r in self.items: c, R = self.at(X, N, t, w); C.setco(o, c + np.einsum("nij,nj->ni", np.broadcast_to(R, (len(r), 3, 3)), r))
    def __call__(self, f):
        """焼いた布のコマ f。骨の変形は切る(布の点がそのまま答え)"""
        for o, *_ in self.items:
            for md in o.modifiers: md.show_viewport = md.show_render = md.type != "ARMATURE"
        self.put(self.data[min(max(f - self.f0, 0), len(self.data) - 1)])


if __name__ == "__main__":
    u, v = np.meshgrid(np.linspace(0, 1.2, 13), np.linspace(0, .3, 9)); P = np.stack([.2 * np.sin(u), -.2 * np.cos(u), v], -1).reshape(-1, 3); F = [(a * 13 + b, a * 13 + b + 1, a * 13 + b + 14, a * 13 + b + 13) for a in range(8) for b in range(12)]
    U, flip, st = flatten(P, F); w = np.ptp(U @ np.linalg.svd(U - U.mean(0), full_matrices=False)[2].T, axis=0); assert flip == 0 and st < .005 and abs(w.min() - .2399) < .003, (flip, st, w); print("型紙の自己検査 ok", w)
