# 有限要素法による並列的逆動力学

磯部・加藤の節点力を用いた逆動力学を Python と NumPy で実装しています。目標運動から弾性変形を計算し、節点力を関節トルク・力に換算します。直列と分岐の違いは、要素を組み立てるときの接続データで表します。

## はじめに

Python 3.10 以降と NumPy を用意します。以下のコマンドは、`parallel_inverse_dynamics/` の親ディレクトリで実行します。取得済みの場合は `git clone` の行を省略してください。

```sh
git clone https://github.com/egotistical-penguin/prallel-inv-dynamics-fem.git parallel_inverse_dynamics
python3 -m parallel_inverse_dynamics.examples.isobe_two_link_demo
```

2リンクの例では、手先の最大たわみ、剛体と柔軟リンクの最大トルク差、増分型運動方程式の残差が表示されます。この例は NumPy だけで実行できます。時間刻みを変更する場合は `--dt-s 0.005` のように秒で指定します。

## MG996R 5関節アームを実行する

Choreonoid の `cnoid` Python バインディングを利用できる環境で実行します。`--plot` を使う場合は Matplotlib も用意してください。

```sh
python3 -m parallel_inverse_dynamics.examples.mg996r.compare_joint_torques --plot
```

利用できる引数は `python3 -m parallel_inverse_dynamics.examples.mg996r.compare_joint_torques --help` で確認できます。

`compare_joint_torques.py` は Choreonoid の Python API を Body の読み込みと運動学に使い、トルクと弾性変形をライブラリで全時刻分まとめて計算します。Choreonoid の GUI を開かずに実行できます。

`examples/mg996r/` の `.body` からリンク・関節の接続、軸、取付位置、モーターや手先の質量・慣性を取得します。部材長は取付位置から求めます。配布 Body の S4・S3・S2・S1・S0 に対応する長さは順に 144、224、73.36、0、78.4 mm です。はりに指定したリンクでは材質と断面から分布質量を求め、サーボなどは `.body` の剛体部品として扱います。

`link_materials_and_sections.json` の `materials` に密度・ヤング率・ポアソン比を定義し、`sections` に角パイプ寸法を定義します。各 `beams.<リンク名>` が `material` と `section` を個別に選びます。配布例は全リンクで6061-T6を使用します。

`mg996r_trajectory.json` で手先の目標座標 [m]、開始関節角 [rad]、移動時間 [s] を指定します。配布例の `target_m` は卓上アームの目標 `[0.047093416, 0.21764792, 0.32]` m です。

配布例の `interpolation: joint` は、手先の目標座標で位置逆運動学を解き、全関節が 0° の姿勢から目標角まで同時に補間します。動く関節の角速度は、それぞれの角度の変化量を動作時間で割った値で、5秒の全区間で一定です。S1・S0 は開始角を維持し、手先は曲線を通って目標座標へ到達します。

軌道設定の `dt_s` が時間刻み [s] です。軌道の計算と Newmark 積分は同じ時刻列を使い、動作時間が割り切れなければ最後の区間を短くします。既定値は **0.01 秒**です。磯部・加藤が並列的解法の精度の目安に挙げた毎秒50〜100ステップのうち、細かい側を選びました。対象モデルの数値精度は、刻みを半分にした結果と比較できます。 [磯部・加藤 (2007), p. 627](https://doi.org/10.7210/jrsj.25.625)

剛体・柔軟条件のトルク CSV と再生データは `examples/mg996r/results/` に出力します。`--plot` の比較グラフは左列が剛体、右列が柔軟リンクで、各関節の左右は同じ縦軸を使います。`mg996r_joint_torques.csv`、`mg996r_joint_torque_comparison.png`、`mg996r_choreonoid_replay.npz` が各出力ファイルです。`--body`、`--sections`、`--motion`、`--output` で入出力先を変更できます。

```sh
choreonoid --python "$PWD/parallel_inverse_dynamics/examples/mg996r/replay_in_choreonoid.py"
```

`replay_in_choreonoid.py` は、計算済みの関節軌道と弾性変形を `mg996r_choreonoid_replay.npz` から読み込みます。CSV は時系列データの確認・分析に使えます。

Choreonoid は起動時に0秒を表示します。タイムバーで姿勢を再生すると、手先のたわみがタイトルに mm で表示されます。アイテム一覧で `FEM flexible centerline (actual scale)` をチェックすると柔軟リンクの中心線を実寸で重ねます。`--output` を変更した場合は、起動時に `MG996R_ARM_DATA` に出力ディレクトリを指定します。

## Python から使う

使う機能のパッケージから直接 import します。

`compare_body_motion()` に `.body`、材質・断面の JSON、軌道の JSON を渡すと、剛体・柔軟の結果を配列で取得できます。MG996R の設定を使う最小例です。

```python
from pathlib import Path

from parallel_inverse_dynamics.motion_comparison import compare_body_motion

example = Path("parallel_inverse_dynamics/examples/mg996r")
run = compare_body_motion(
    example / "MG996R_Tabletop_5DOF.body",
    example / "link_materials_and_sections.json",
    example / "mg996r_trajectory.json",
)
print(run.model.joint_names)
print(run.result.rigid.tau.shape, run.result.flexible.tau.shape)
```

各結果の `tau` は時刻 × 関節の順です。時刻と目標の関節状態は `run.trajectory`、世界座標系の手先弾性変位 [m] は `run.tip_displacement` で参照できます。保存する場合は `parallel_inverse_dynamics.motion_comparison` の `save_torque_csv()`、`save_replay_data()`、`plot_joint_torques()` に `run` と保存先を渡します。

### 自分の Body や軌道で計算する

上の例の3つのパスを差し替えます。材質・断面 JSON のリンク名と、軌道 JSON の `tip_link` や関節名は、使用する Body に合わせてください。位置 IK に使う関節は `position_joints` で選びます。`interpolation: cartesian` を指定すると、手先の直線上の各時刻で位置 IK を解きます。

関節の軌道をすでに持っていれば、FEM API に時刻・変位・速度・加速度を直接渡せます。

`ChoreonoidFEM.load(path, beams)` に `.body` と、リンク名から `BodyBeam` への辞書を渡します。各はりはリンク原点から始まります。子の取付位置が複数ある場合は `end_link`、子リンクがなく先端座標で指定する場合は `tip` を使います。剛体・柔軟の比較は `compare(time, q, qd, qdd)` で実行し、関節の並びは `joint_names` で確認できます。

標準モデルの対象は、小さな弾性ひずみを持つはりと、固定基底のツリー機構です。回転・直動・固定関節を扱えます。剛体トルクを計算する場合は、`rigid_dynamics` の API を使います。

```python
from parallel_inverse_dynamics.rigid_dynamics import from_choreonoid_body, inverse_dynamics
```

## 剛性とトルク換算

はりの接線剛性は、材料剛性に初期応力による幾何剛性 `∫ Gᵀ S G dx` を加えて組み立てます。前ステップの弾性変位から断面力を求め、軸力による曲げ・ねじり剛性の変化と、曲げモーメントによる曲げ・ねじりの連成を2点積分で評価します。断面力の評価には、目標姿勢に追従する要素座標系と微小弾性ひずみを用います。 [磯部研究室の配布コード](https://www.kz.tsukuba.ac.jp/~isobe/parasol.html)

Body モデルの関節トルクは `LTP` で求めます。先に算出する `P` はリンクと子孫の合力およびリンク原点まわりのモーメント、`T` は各リンク座標系への変換、`L` は取付位置を使った親リンク側へのモーメントの換算です。Body の親子関係に沿って換算し、各関節の運動軸に射影します。 [磯部・加藤 (2007)](https://doi.org/10.7210/jrsj.25.625)

## ファイルの役割

- `fem/` ははり要素の組み立てと有限要素逆動力学です。
- `rigid_dynamics/` は剛体リンクモデルと Newton–Euler 逆動力学です。
- `motion_planning/` は目標軌道と時刻列の生成です。
- `motion_comparison/` は同じ軌道での剛体・柔軟の比較と、結果の保存・再生です。
- `examples/` はその実行例です。

| ファイル | 役割 |
| --- | --- |
| `fem/__init__.py` | FEM の公開 API。 |
| `fem/beam_element.py` | はりの断面、形状関数、要素質量・剛性行列。 |
| `fem/choreonoid_fem_model.py` | Body の接続・取付位置からはりメッシュを作り、剛体・柔軟条件を比較。 |
| `fem/flexible_beam_solver.py` | 固定参照配置のはり組み立てと弾性計算。 |
| `fem/geometric_stiffness.py` | 軸力と曲げモーメントによる幾何剛性。 |
| `fem/isobe_trajectory_solver.py` | Newmark 法で変形増分を解き、合成軌道と節点力を求める。 |
| `fem/ltp_projection.py` | Body の節点力・モーメントから LTP で関節駆動力を算出。 |
| `fem/moving_beam_assembly.py` | 時刻ごとの要素座標で質量・剛性・減衰・内力を組み立てる。 |
| `fem/nodal_inverse_dynamics.py` | 目標運動の運動学、節点ヤコビアン、トルクへの換算。 |
| `rigid_dynamics/__init__.py` | 剛体モデルと剛体計算の公開 API。 |
| `rigid_dynamics/choreonoid_body_adapter.py` | Choreonoid Body を剛体計算用のモデルに変換。 |
| `rigid_dynamics/rigid_inverse_dynamics.py` | 剛体の Newton–Euler 逆動力学。 |
| `rigid_dynamics/rigid_link_model.py` | 剛体リンク、慣性、ツリー構造の定義と検査。 |
| `motion_planning/__init__.py` | 軌道と時刻列の公開 API。 |
| `motion_planning/joint_trajectory.py` | 手先の目標座標から関節変位・速度・加速度を計画。 |
| `motion_planning/time_grid.py` | 動作時間と時間刻みから、終点を含む時刻列を作る。 |
| `motion_comparison/__init__.py` | Body と設定から計算する API の公開窓口。 |
| `motion_comparison/beam_section_config.py` | 材質・断面の JSON を、リンク別のはり設定に変換。 |
| `motion_comparison/body_motion_comparison.py` | Body と設定を読み、同一軌道の剛体・柔軟トルクを比較。 |
| `motion_comparison/comparison_output.py` | 比較結果を CSV、再生用 NPZ、グラフに保存。 |
| `motion_comparison/flexible_replay.py` | 保存した剛体姿勢と FEM 中心線を Choreonoid で再生。 |
| `MG996R_Tabletop_5DOF.body` | 卓上アームの形状、関節、部品の質量・慣性。 |
| `compare_joint_torques.py` | MG996R の入力を選び、比較計算と保存を呼び出す。 |
| `examples/isobe_two_link_demo.py` | Body に依存しない2リンクの小さな実行例。 |
| `link_materials_and_sections.json` | リンク別に指定する材質、角パイプ断面と減衰。 |
| `mg996r_trajectory.json` | 手先の目標座標、関節の開始角、動作時間、加減速時間。 |
| `replay_in_choreonoid.py` | MG996R の再生データを開き、カメラを設定する。 |

## 参考文献

- [磯部 (2002)「有限要素法を用いたリンク機構の逆動力学計算」](https://doi.org/10.7210/jrsj.20.647)
- [磯部・加藤 (2007)「フレキシブル・リンク系のモデルベースド・フィードフォワード制御」](https://doi.org/10.7210/jrsj.25.625)
