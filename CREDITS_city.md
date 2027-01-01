# 街・壊れる物・小道具の素材とライセンス

| 物 | 出どころ | ライセンス |
|---|---|---|
| マイクスタンド(mic_stand) | このリポジトリのコードで自作 | 自作 |
| 確認の照明・検査(mdl_lib.py) | 自作の道具 | 自作 |

## 街(ab_city.py)
| 物 | 出どころ | ライセンス |
|---|---|---|
| 街の部品 `scripts/kit/`(外壁・屋上の設備・信号・標識・自販機・車・店の内装) | 自作の Blender Python。アセット庫 id: shibuya_city(組み立て部分のみ)、shibuya_props_street、shibuya_props_roof、shibuya_cars、shibuya_rooms。地名は架空に変えた | 自作 |
| 外壁の様式(窓の割り付け・色) | 自作。元の部品を作ったとき、実在の街並みの写真を見て寸法を決めた。写真は使っていない | 自作 |
| 看板・ビジョン・内装の絵 | 自作の描画スクリプト `kit/sign_tex.py`・`kit/rooms.py`。店名は架空 | 自作 |
| 看板の文字 | Noto Sans JP | SIL OFL 1.1 |
| asphalt / concrete / roof の質感 | Poly Haven(アセット庫 id: tex_asphalt、tex_concrete、tex_roof) | CC0 1.0 |
| 通り・投げるビル・塔・歩道橋・電柱・クレーン・鉄骨・破片 | 自作 `scripts/ab_city.py`・`scripts/fracture.py` | 自作 |

OpenStreetMap のデータ、実在のビル・塔・店のロゴは使っていない。

## 場所・物の一覧(物の名前と、動く時刻。時刻は映画の秒)
座標: 交差点の中心=原点=B。画面右=+X、左(Aと塔の側)=-X、手前=-Y。呼び方は `ab_city.build()` のあと `ab_city.pose(t)`。

| 物 | 名前・区画 | 時刻 |
|---|---|---|
| 街灯が1本ずつ消える | LAMPS | 7.6〜10.6 |
| 店のガラスが割れる、店の照明が切れる | AB_BREAK の hole、SHARD、区画 shop | 82〜83 |
| 分電盤(手を入れる所) | AB_panel | 91(c28) |
| 通りの街灯が手前から奥へ消える | LAMPS、w1〜w4 | 93.2〜95.4 |
| 歩道橋、車、標識、看板、クレーン、鉄骨 | AB_* | 姿勢は pose_rig |
| ビルを引き抜く・投げる・砕ける | S.D(破片)、D_stub・D_rebar・D_pipe(底)、CRUMB(土) | 128.5〜153.4 |
| がれきの山、小石、残り火 | MOUND*、GRIT、EMBER | 153.5〜 |
| 遠くの街が区画ごとに消える | f0〜f3 | 100.6〜、186.4〜 |
| 塔を焼き切る・飛ばす・折る | T_stump、T_a〜T_c、T_torn、T_frag* | 200.2〜232 |
| 通りの窓が順に割れる | AB_BREAK の front、SHARD | 205.6〜219 |
| 道路が割れる | ROADP_* | 219〜 |
| マイクスタンド | mic_stand.blend(MIC、MIC_hands、MIC_top、MIC_floor) | 動きは役者の担当 |
