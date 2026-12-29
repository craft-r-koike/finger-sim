# 連続膜型の腱鞘で接触を検証する

[停止状態からの復元・再開](../../docs/fem/IP-SHEATH-HANDOFF.md) ・ [比較結果](../../docs/fem/ip-sheath-contact.md) ・ [元の形状と付着](../../docs/fem/ip-sheath.md) ・ [FEBio R5 の導入](../../docs/fem/running.md)

今回の停止点からは [resume.py](resume.py) を使う。`--solve` を付けない復元は保存済みの終端だけを検算する。以下は初期状態から再現する場合の手順。補助接触なしの2試行では曲面の交差を確認済みで、非貫入の判定から除外した。

## FEBio 比較

Ubuntu x86-64 でリポジトリ直下から実行する。Python 3.12、`uv`、C++17、FEBio 4.13 R5 のバイナリと同一のヘッダが必要。各試行の出力先には新しいディレクトリを使う。下の例では R5 のインストール先を `engine` とする。

```bash
uv sync --frozen --extra fem --extra ipc
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1
engine="$HOME/.local/opt/fingersim/febio-4.13-contact-r5"
lib="$engine/lib"
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
out="$(mktemp -d)"
c++ -std=c++17 -O2 -DNDEBUG -shared -fPIC -I"$engine/include" \
  tools/sheath/profile.cpp -L"$lib" -lfebiomech -lfecore -liomp5 -o "$out/profile.so"
python tools/sheath/refine.py "$out/probe" A B C D E F G
for trial in A B C D E F G
do
  python tools/sheath/run_trial.py "$out/probe/$trial" --plugin "$out/profile.so" --engine "$engine/run"
  python tools/sheath/compare.py "$out/check" "$out/probe/$trial"
done
python tools/sheath/report.py "$out/check"
```

- `refine.py` は標準 `WideCase(sheath="full")` の XML を [保存済みの SHA-256](../../docs/fem/measurements/ip-glide/standard-summary.json) と比較する。初期時刻から 33 ms までは標準の刻み。後続区間は FEBio の `dtmax` の必須時刻を追加し、外力の折れ線を変えずに再求解する。既定の終了時刻は 39 ms。延長する場合は `--stop-ms` に 39 以上 600 以下の 3 の倍数を指定する。
- D〜G は鞘の主接触面のうち、PIP 遠位側と A5 出口付近の計72面を細分する。各親要素の表裏と中間層で同じ自然座標を使う。厚さ2層、親の材料座標と係数、付着節点、腱の格子は同一。粗細の境界だけに [節点の線形拘束](https://febiosoftware.github.io/febio-docs/features/features/core_bc_linear_constraint/) を置く。
- `profile.cpp` は [R5](../febio-4.13-contact.patch) の `sliding-elastic` を継承し、接触面に含まれる従属節点が参照する自由度まで剛性行列の領域を確保する。通常の行列構築は [立体要素の結合](https://github.com/febiosoftware/FEBio/blob/v4.13/FECore/FELinearConstraintManager.cpp#L138-L251) と [接触の結合](https://github.com/febiosoftware/FEBio/blob/v4.13/FEBioMech/FESlidingElasticInterface.cpp#L388-L453) を別に扱う。追加の行列成分が必要になるのは、接触点が粗細の境界に隣接するとき。プラグインに力や剛性値を計算する処理はない。試行用のプロセスに限って `-import` で読み込む。
- `--native` はプラグインなしでの比較用。D・F は初回に進行が止まったため、未完了の保存状態は本比較に含めない。`check_profile.py ROOT OUT.json E D F` は `ROOT/{E,D,F}` と `ROOT/matrix/{E,D,F}` の XML と XPLT を照合し、共通時刻の変位・反力の最大差を出す。
- `compare.py` は収束記録と保存時刻、入力、実行バイナリ、接触面と節点番号を確認する。鞘の全外面・側面を閉じ、細分境界の辺にも対応する節点を挿入して三角形に分け、組織の両側から頂点・辺中点・四辺形中心を検査する。最大点と A5 遠位縁中央では巻き数と半直線による交差回数を照合する。軟組織の全 HEX8 の内部には [体積下界の検査](../check-ip-volume.py) を適用する。F・G では、反力の更新回数の上限で停止した場合にも最後の乗数と隙間の判定値を再検査する。
- `screen_pass` は短い区間の健全性に限定した判定。正常終了や関節の角度だけで合格にしない。検査スクリプトが正常に結果を記録できた場合も、試行が未達になることがある。

## 交差を防ぐ独立の動解析

前節と同じ元の連続膜入力を使う。全関節の運動を筋腱荷重から解き、評価時に PIP と DIP をそれぞれ骨から測定する。角度を指令する機能はない。ソルバは FEBio の外部で動作し、既存の微小荷重を含む3本の荷重曲線と軟部組織の立体要素を引き継ぐ。必要な追加依存は Eigen 3、[IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) 1.6.2、R5 に含まれる LP64 PARDISO。

```bash
export EIGEN_DIR=${EIGEN_DIR:-/usr/include/eigen3}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_DYNAMIC=FALSE
export FINGERSIM_CONTACT_KERNEL="$out/safe.so"
c++ -std=c++17 -O3 -march=native -DNDEBUG -DEIGEN_NO_DEBUG -fPIC -shared \
  -I"$EIGEN_DIR" tools/sheath/kernel.cpp -o "$FINGERSIM_CONTACT_KERNEL" \
  -L"$lib" -lnumcore -lfecore -liomp5
python -u tools/sheath/barrier.py "$out/base" --dt-ms 2 --stop-ms 210 --hold-ms 90
python -u tools/sheath/barrier.py "$out/fine" --dt-ms .375 --stop-ms 180 --hold-ms 90 \
  --predict-guard .75 --max-iter 90
python -u tools/sheath/barrier.py "$out/half-gap" --dt-ms .375 --stop-ms 180 --hold-ms 90 \
  --predict-guard .75 --search-guard .8 --escape --max-iter 90 --distance .0075
python -u tools/sheath/barrier.py "$out/volume" --dt-ms .375 --stop-ms 180 --hold-ms 90 \
  --predict-guard .75 --search-guard .8 --escape --max-iter 120 --min-ms .000244140625 --bulk 5 --threads 1
python -u tools/sheath/barrier.py "$out/quad1" --dt-ms 1 --stop-ms 210 --hold-ms 90 \
  --predict-guard .75 --search-guard .8 --escape --max-iter 100 --min-ms .0001220703125 --envelope .0075 --envelope-k .01
python -u tools/sheath/barrier.py "$out/quad2" --dt-ms 1 --stop-ms 210 --hold-ms 90 \
  --predict-guard .75 --search-guard .8 --escape --max-iter 100 --min-ms .0001220703125 --envelope .0075 --envelope-k .01 --envelope-divide
```

1. `barrier.py` は [立体の組み立てと質量・支持条件](../penetration/implicit.py) を使用。基節骨固定、PIP・DIP の2回転と伸筋把持部の並進、軟組織の全自由節点が未知量。各ステップで弾性エネルギー、集中質量を使った後退オイラー法の慣性、受動角粘性、外力の仕事、接触と体積の障壁を合わせた増分ポテンシャルを解く。修正方向の符号や曲率に応じて探索を変更することがある。残差の判定には元の勾配を使う。
2. [IPC 法](https://ipc-sim.github.io/) を用い、全外表面は各四辺形を中心から四つに分割する。骨は三角形のまま。完全に共有する内部面を除き、点と面、辺と辺の接近に対する無摩擦の面積重み付き障壁を使う。力は接触面の補間写像の転置で立体節点に返す。探索途中と受理する保存点間の両方で連続衝突判定を実施。接触開始距離は数値設定で、実測の滑液膜厚を表さない。
3. [kernel.cpp](kernel.cpp) は元の8点材料積分に加え、要素角の体積比が 0.45 を下回るときだけ、体積比に対する対数障壁を加える。係数と発生エネルギーを記録する。この追加項は反転を避ける数値上の補正で、生体の破壊や圧縮特性の同定値ではない。
4. `--hold-ms` は元の132 ms時点の腱荷重を保持する時間。全試行で入力は時刻のみで決める。受理した増分だけを保存し、収束・要素角・経路の検査に失敗した場合には棄却して自動細分する。各時刻の `steps.jsonl` と連番の `.npy` に結果を保存する。
5. 最小刻みの制約で中断したときは、同じ出力先・物性・荷重・最大刻み・残差許容値を使い、`--resume --min-ms .000244140625 --max-iter 120 --predict-guard .75 --search-guard .8 --escape` を指定する。時刻・荷重・位置のリセットはない。後続の増分で下限をさらに細かくする場合も、再開した時刻・直前の増分番号・設定を `resume.jsonl` に保存する。幾何学的な衝突判定を外さず、収束後も区間の検査を行う。

### 検査と可視化

```bash
python -u tools/sheath/audit.py "$out/quad1" "$out/verified"
python tools/sheath/check_tangent.py "$out/quad1" "$out/verified/numerical.json" 3 30 50
c++ -std=c++17 -fPIC -shared -O3 -march=native -DNDEBUG -DEIGEN_NO_DEBUG \
  -I"$EIGEN_DIR" tools/sheath/bounds.cpp -o "$out/bounds.so"
python tools/sheath/clearance.py "$out/verified" "$out/bounds.so" "$out/verified/clearance.csv"
python tools/sheath/crossing.py "$out/quad1" "$out/bounds.so" "$out/verified/crossing.json"
python tools/sheath/surface_check.py "$out/verified" "$out/verified/refined.csv"
python tools/sheath/trajectory.py "$out/verified" "$out/verified/angles.svg"
python tools/sheath/replay.py "$out/verified" "$out/verified/motion.html"
node tools/penetration/render.cjs "$out/verified/motion.html" "$out/verified/motion.mp4"
```

- `audit.py` は元の入力、力の収支、骨からの両関節角、接触と体積を各増分で再検査し、CSV、NPZ、JSON を出力。独立に計算した Cauchy 応力と体積障壁の力を節点へ組み立て、残差を照合する。接触の再評価には求解時と同じ IPC Toolkit を使う。角度の合否は各関節の初回 80° と、同時に両方が 80° 以上になった最初の保存点で判断する。検査対象を限定する場合の `--limit` は先頭から検査する増分数で、結果の図や表にも対象範囲を記す。
- 保存点間で全節点の位置を線形に結んだ経路について、連続衝突判定に加えて全 HEX8 の体積写像の行列式を時空間の Bernstein 基底で評価する。空間の各変数は2次、時間は3次。係数だけで正を判定できない要素は再帰的に分割し、下界が正と確認できない場合は棄却する。連続体の厳密解についての保証は含まない。
- `clearance.py` と `bounds.cpp` は別の幾何検査で、鞘と屈筋腱の全外面を元の双一次面として扱う。各面の2変数ずつと共通の時刻を合わせた5変数に対し、2点の位置の差は各変数について一次になる。このため、パラメータ領域の32隅の差ベクトルを同じ軸へ射影した値がすべて正なら、面内・時刻間にも同じ下限が成立する。軸が決まらないときは領域を分割して再検査する。下限の探索は0.1 µm、0.01 µm、0の順で行い、丸めを考慮して 10⁻⁹ mm を引く。浮動小数点による数値検査であり、深さや回数の上限で分離できない組は未確認と記録する。試験に先立ち、始点と終点が離れていても途中で通過する平板を検出し、同時に動く曲面を分離できることを確認する。
- `surface_check.py` は検査用に双一次面を別の細かさで再分割し、両側の体積への入り込みを測定する。こちらは保存時刻での標本検査。`check_tangent.py` は指定した増分と材料の単体試験でエネルギー勾配と接線を検算する。
- HTML はオフラインで動作し、変位から求めた座標を 0.00001 mm 刻みの32ビット差分で埋め込む。画面用の丸めを含む誤差を全表示節点で照合。動画は同じ保存状態から生成し、姿勢を補間しない。動画生成には Chrome、Playwright Core、FFmpeg を使用し、必要なら環境変数 `PWCORE`、`FFMPEG` で指定する。
