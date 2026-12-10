# 有限要素法による並列的逆動力学

磯部・加藤の節点力を用いた逆動力学を Python と NumPy で実装しています。目標運動から弾性変形を計算し、節点力を関節トルク・力に換算します。直列と分岐の違いは、要素を組み立てるときの接続データで表します。

## MG996R 例を実行する

Python 3.10 以降、NumPy、Choreonoid の `cnoid` Python バインディングを使います。グラフも出力する場合は Matplotlib を使います。下記は親ディレクトリでの実行例です。取得済みの場合は `git clone` の行を省略してください。

```sh
git clone https://github.com/egotistical-penguin/prallel-inv-dynamics-fem.git parallel_inverse_dynamics
python3 -B -m parallel_inverse_dynamics.examples.mg996r.compare_joint_torques --plot
```

`examples/mg996r/` の `.body` からリンク・関節の接続、軸、取付位置、モーターや手先の質量・慣性を取得します。部材長は取付位置から求めます。はりに指定したリンクでは材質と断面から分布質量を求め、サーボなどは `.body` の剛体部品として扱います。

`link_materials_and_sections.json` の `materials` に密度・ヤング率・ポアソン比を定義し、`sections` に角パイプ寸法を定義します。各 `beams.<リンク名>` が `material` と `section` を個別に選びます。配布例は全リンクで6061-T6を使用します。

`cartesian_line_trajectory.json` で手先の目標座標 [m]、開始関節角 [rad]、移動時間 [s] を指定します。初期姿勢の手先位置から目標までを世界座標系の直線で結び、各時刻で Body を使った位置逆運動学を解きます。配布例では手先位置を保ったまま S4 を進行方向にそろえてから、5秒間の直線運動を始めます。始終端は0.5秒ずつ加減速し、中央4秒の手先速度は一定です。S1・S0 は開始角を維持します。

剛体・柔軟条件のトルク CSV と再生データは `examples/mg996r/results/` に出力します。`--plot` の比較グラフは左列が剛体、右列が柔軟リンクで、各関節の左右は同じ縦軸を使います。`mg996r_joint_torques.csv`、`mg996r_joint_torque_comparison.png`、`mg996r_choreonoid_replay.npz` が各出力ファイルです。`--body`、`--sections`、`--motion`、`--output` で入出力先を変更できます。

```sh
choreonoid --python "$PWD/parallel_inverse_dynamics/examples/mg996r/replay_in_choreonoid.py"
```

Choreonoid のタイムバーで姿勢を再生すると、手先のたわみがタイトルに mm で表示されます。アイテム一覧で `FEM flexible centerline (actual scale)` をチェックすると柔軟リンクの中心線を実寸で重ねます。`--output` を変更した場合は、起動時に `MG996R_ARM_DATA` に出力ディレクトリを指定します。

## 別の Body に使う

`ChoreonoidFEM.load(path, beams)` に `.body` と、リンク名から `BodyBeam` への辞書を渡します。各はりはリンク原点から始まります。子の取付位置が複数ある場合は `end_link`、子リンクがなく先端座標で指定する場合は `tip` を使います。剛体・柔軟の比較は `compare(time, q, qd, qdd)` で実行し、関節の並びは `joint_names` で確認できます。

標準モデルの対象は、小さな弾性ひずみを持つはりと、固定基底のツリー機構です。回転・直動・固定関節を扱えます。剛体トルクだけが必要な場合は `from_choreonoid_body()` と `inverse_dynamics()` を使えます。

## ファイルの役割

| ファイル | 役割 |
| --- | --- |
| `__init__.py` / `fem/__init__.py` | 剛体 API / FEM API の公開窓口。 |
| `rigid_link_model.py` | 剛体リンク、慣性、ツリー構造の定義と検査。 |
| `choreonoid_body_adapter.py` | Choreonoid Body を剛体計算用のモデルに変換。 |
| `rigid_inverse_dynamics.py` | 剛体の Newton–Euler 逆動力学。 |
| `fem/choreonoid_fem_model.py` | Body の接続・取付位置からはりメッシュを作り、剛体・柔軟条件を比較。 |
| `fem/beam_element.py` | はりの断面、形状関数、要素質量・剛性行列。 |
| `fem/moving_beam_assembly.py` | 時刻ごとの要素座標で質量・剛性・減衰・内力を組み立てる。 |
| `fem/isobe_trajectory_solver.py` | Newmark 法で変形増分を解き、合成軌道と節点力を求める。 |
| `fem/nodal_inverse_dynamics.py` | 目標運動の運動学、節点ヤコビアン、トルクへの換算。 |
| `fem/flexible_beam_solver.py` | 固定参照配置のはり組み立てと弾性計算。 |
| `fem/isobe_two_link_demo.py` | Body に依存しない2リンクの小さな実行例。 |
| `MG996R_Tabletop_5DOF.body` | 卓上アームの形状、関節、部品の質量・慣性。 |
| `link_materials_and_sections.json` | リンク別に指定する材質、角パイプ断面と減衰。 |
| `cartesian_line_trajectory.json` | 手先の目標座標、関節の開始角、動作時間、加減速時間。 |
| `compare_joint_torques.py` | 比較計算、トルク CSV、再生データ、グラフの出力。 |
| `replay_in_choreonoid.py` | Choreonoid での剛体姿勢と FEM 中心線の再生。 |

## 参考文献

- [磯部 (2002)「有限要素法を用いたリンク機構の逆動力学計算」](https://doi.org/10.7210/jrsj.20.647)
- [磯部・加藤 (2007)「フレキシブル・リンク系のモデルベースド・フィードフォワード制御」](https://doi.org/10.7210/jrsj.25.625)
