# 別PCへの引き継ぎ　連続型腱鞘の非貫入屈曲

2026-12-29 JST、保存済みの曲面検査を終えて全求解を停止した。[最終レポート](ip-sheath-contact.md) ・ [各試行の停止時刻](measurements/ip-sheath-contact/stopped.csv) ・ [全1,506増分の記録](measurements/ip-sheath-contact/saved-intervals.csv)

**閲覧のみの場合**は、[動画と3Dビューア](ip-sheath-contact.md#動画と3dビューア)から `thin1` の主映像と `int1` の参考映像を開ける。以下の環境構築は計算を復元・再開するときに使う。

**80°の目標は未達。次の作業は `quad1` の67 ms と `quad2` の57 ms からの続行。** どちらも停止時点まで補助面による合力はゼロで、補助面の効果はまだ確認できていない。別の試行の姿勢をつなげないこと。試行を混ぜると後退差分に必要な速度も変わる。

## 1. 環境を作る

検査した環境は Ubuntu x86-64（Windows の WSL2）・Python 3.12・IPC Toolkit 1.6.2・Eigen 3・FEBio 4.13 接触修正版 R5 の PARDISO。Linux のファイルシステムに clone し、以下はリポジトリ直下から bash で実行する。別のチェックアウトで作業中なら、作業を上書きしない新しいディレクトリを選ぶ。

```bash
git clone --branch main https://github.com/craft-r-koike/finger-sim.git
cd finger-sim
uv sync --frozen --python 3.12 --extra fem --extra ipc
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
export FEBIO_CONTACT_ROOT="$HOME/.local/opt/fingersim/febio-4.13-contact-r5"
export EIGEN_DIR=/usr/include/eigen3
```

必要なものは Git、uv、C++17 のコンパイラ、Eigen ヘッダと R5 のインストール一式。`CXX`、`EIGEN_DIR`、`FEBIO_CONTACT_ROOT` で既存の配置を指定できる。Eigen は `Eigen/Dense` を含むディレクトリを指定する。標準版の FEBio は R5 独自の接触出力に非対応。カーネルや共有ライブラリは Git に含めていない。

R5 がない場合は [ビルドスクリプト](../../tools/build-febio-linux.sh) を使う。curl、tar、patch、cmake、g++、make、python3 と pip が必要で、FEBio ソースと MKL などの取得を伴う。既存の R5 を指定した場合、このブロックは不要。

```bash
install_root="$HOME/.local/opt/fingersim/sheath-r5-build"
BUILD_JOBS=2 bash tools/build-febio-linux.sh "$install_root" --contact
export FEBIO_CONTACT_ROOT="$install_root/solver"
```

専用ビルド先は新規ディレクトリを指定する。ビルド後、別のシェルでは仮想環境と `env.sh` を読み直す。

```bash
mkdir -p reports/fem
bash tools/sheath/build.sh reports/fem/sheath-bin
source reports/fem/sheath-bin/env.sh
```

## 2. 状態の復元と再開

停止状態の復元テストだけなら次の2行。新たな増分は求解しない。別PCでは出力先を新しく作成する。初期入力と各ファイルの SHA-256、時刻と自由度、骨から再計測した両関節角、終端の残差と最後の区間の交差を検査する。

```bash
python tools/sheath/resume.py quad1 reports/fem/check-quad1
python tools/sheath/resume.py quad2 reports/fem/check-quad2
```

| 対象 | 収録した履歴 | 最終時刻 | PIP | DIP | 再開予定の最初の刻み |
|---|---|---:|---:|---:|---:|
| `quad1` | 初期＋67増分すべて | 67.000 ms | 16.451° | 25.557° | 1 ms |
| `quad2` | 初期＋57増分すべて | 57.000 ms | 11.470° | 18.345° | 1 ms |
| `thin1` | 直近3状態＋全434増分の記録 | 123.219 ms | 47.474° | 67.147° | 0.142544 ms |
| `bulk5` | 直近3状態＋全277増分の記録 | 97.115 ms | 32.349° | 48.211° | 0.375 ms |

**実際に次の増分を求解するとき**は `--solve` を付ける。以下は初期化からやり直さず、それぞれ保存済みの設定で続行する。出力先は復元テストと別にする。

```bash
python -u tools/sheath/resume.py quad1 reports/fem/run-quad1 --solve
python -u tools/sheath/resume.py quad2 reports/fem/run-quad2 --solve
```

- 停止したのは `quad1` の68 ms、`quad2` の58 msを解いている途中。未収束の試行値は保存状態に採用していない。補助面の作用が始まる時刻と、その付近の反力・反復回数から調べる。予定終了はどちらも210 ms。荷重を延長した区間では FDP 1.28 N、FDS 合計0.33 N、EDC 0.1425 N を使う。
- `thin1` は接触開始距離7.5 µm、`bulk5` は要素角の体積障壁係数を10倍にした対照。どちらも両対角線の補助面を含まない。終端の状態から先に進めるが、同じA5の交差が起きるおそれがある。`int1` と `fine1` は実際に交差したので再開対象外。
- `thin1` と `bulk5` で停止前を含めた全履歴の再検査も行う場合、元PCの `reports/fem/sheath-contact-20261229/all-states-20261229.zip` を別途コピーし、展開先を `--history` に指定する。未圧縮の個別変位はGit対象外。全履歴 ZIP は約435 MiB、SHA-256 は `87bad0394eae33af23bb67e015d166cdc7953d98e7ab1de80041d39eb2124a7f`。このZIPは `quad1`、`quad2` の復元・全履歴検査には不要。
- 別PCでの実行、補助面が有効になった後の収束、80°到達、接触力の実測照合は未確認。CPUやライブラリの差で接触開始後の反復経路は変わり得る。履歴に途中の自動再試行は含まない。

## 3. 確認する順番

1. [共通原則](../../AGENTS.md)を守り、入力は筋腱荷重のみ。PIP と DIP を別々に骨から復元する。別の試行で交差のあった131〜133 msは特に注意する。時刻も角度も解の評価にだけ使う。
2. `steps.jsonl` と連番の `.npy` を両方保存する。増分の棄却、刻み短縮、収束不能は別に記録する。補助面は接触の数値近似であり、**元の双一次曲面に対する独立の検査も必要**。現在は全区間の曲面検査を後処理として実施する。自動的な曲面検査からの再求解は未実装。
3. 以下で保存までの軌跡を検査する。実行を中断した場合も、収束済みの最後までで判断する。配列の先頭から検査するので、履歴が欠けた出力先は使わない。棄却例には `crossing.py` で交点の有無を確認する。

```bash
run=reports/fem/run-quad1
checked=reports/fem/verified-quad1
python tools/sheath/audit.py "$run" "$checked"
python tools/sheath/clearance.py "$checked" "$SHEATH_BOUNDS" "$checked/clearance.csv"
python tools/sheath/crossing.py "$run" "$SHEATH_BOUNDS" "$checked/crossing.json"
python tools/sheath/trajectory.py "$checked" "$checked/angles.svg"
python tools/sheath/replay.py "$checked" "$checked/motion.html"
```

4. 全区間の離隔が正、全軟部要素で体積写像が正、接触の作用反作用誤差が 10⁻⁶ N 以下、節点力と回転の残差が 10⁻⁵ N および 10⁻⁵ N·mm 以下、軸方向の収支誤差が 10⁻⁴ N 未満であることを確認する。両関節が同じ保存時刻に80°以上になることが必要で、76°への緩和は使わない。数値的に離隔と体積が正でも局所圧縮が過大な可能性があるため、最小体積比と体積障壁のエネルギーも確認する。

[詳しい解法・FEBio A〜Gの再現](../../tools/sheath/README.md) ・ [保存済みの試行一覧](measurements/ip-sheath-contact/stopped.csv)
