# M2　PIP の往復解析と残る検証

## 今後の関節運動と直近の結果

**今後のすべてのシミュレーションでは関節角を受動運動から求める。** [開発指針](../../AGENTS.md)に従い、屈曲・伸展ともに筋や腱を駆動する。角度や連動比は求解後に計測する。下記の指定角度試験は過去の数値検証の記録として扱う。

**2026-12-28　[掌側板と側副靱帯の改訂](ip-rom.md)** を `fingersim fem ip-rom` の既定とした。厚さ方向 2 層の立体モデルで、総指伸筋の共通腱を引く力を 195〜600 ms に 2.85 N で保持した。中央索と両側索への張力分配は共通腱の変形から、各関節角は骨の運動から求めた。

| 関節 | 最大屈曲 | 初めて −10° 以下 | 最大伸展と終了角 |
| --- | ---: | ---: | ---: |
| PIP | 81.10°（168 ms） | 450 ms | −10.22°（600 ms） |
| DIP | 89.12°（165 ms） | 492 ms | −10.12°（600 ms） |

[同一荷重での比較](measurements/ip-palmar/comparison.svg)では、PIP の支持組織だけを改訂すると 435 ms の PIP は −23.31° から −9.71° に変わった。さらに DIP の掌側板を改訂すると 600 ms の DIP は −17.52° から −10.12° に変わった。最終条件では全 207 保存状態で骨干渉と要素反転がなく、最後の 30 ms の角度変動幅は両関節とも 0.002° 未満だった。

[動画](measurements/ip-palmar/ip-palmar.mp4)・[3D ビューア](measurements/ip-palmar/motion.html)・[検査記録](measurements/ip-palmar/summary.json)・[改訂前の単一入力試験](ip-rom-edc.md)

今回の FEM 関連テストは 1,733 件合格、14 件スキップ。全体の回帰確認で失敗した 1 件は深い JSON のエラー文の検査で、変更前の `ead231b` でも同じ失敗を確認した。

次の検証課題は固定回転軸、分岐部と側索の案内、組織の材料係数、過伸展時の骨間隔と抵抗の校正。[旧試験](ip-rom-split.md) では中央索と側索に別々に荷重を与えていた。既存の個別荷重バッチの再検査には `ead231b` のコードを用いる。

旧試験の回帰確認では、WSL Ubuntu の全 98 テストモジュールを分割実行し、3,846 件合格、19 件スキップ、3 件失敗となった。中央索付着部の内部再平衡（`test_fem_pip_rim_depth.py`）、深い JSON のエラー判定（`test_params_scenario.py`）、高速回転時のエネルギー収支（`test_substeps.py`）の失敗は、変更前の `334dcf3` でも個別に再現した。Windows の `uv lock --check` と Ruff は通過し、物理検証の quick は 20 件合格、失敗 0 件、参考情報 3 件だった。

## これまでの実装と試験

**2026-12-28　[DIP の掌側板・側副靱帯と斜支靱帯](ip-restraints.md)**。二関節の既定はすべてあり。浅指屈筋腱だけを緩める比較は `pip-drive --orl-test`。旧二関節モデルは `--dip --dip-supports none` で再現し、設定のない既存バッチも旧構成で照合する。

**2026-12-28　[PIP と DIP の自由運動](pip-dip.md)**。`pip-drive --dip` は同じ OpenHands の末節骨を使い、終止腱と FDP を P3 に結合する。検査は `--compare` の 4 条件、別の荷重 CSV と時間刻みの半減で実施した。PIP 単独の試験は従来どおり。M2 の精度課題や M3 全体の完了判定とは分けて扱う。

**2026-12-28　[掌側板と側副靱帯](pip-restraints.md)**。`pip-drive` の既定は掌側板と左右の側副靱帯を含む。過伸展を比較するには `--extension-test`。追加前の自由運動を再現するには `--supports none`。保存済みの旧バッチは明示設定がなくても追加前の構成で読む。

**2026-12-28　[自由運動の実装と結果](pip-drive.md)**。開発の優先事項は腱張力による運動の成立。接触修正版 R5 の `fingersim fem pip-drive` で、PIP の回転を自由にした掌側・背側の連成、伸筋の荷重対照と無荷重を確認した。以下の局所面圧や付着部の精度課題は保留。角度指定試験の判定を変更していない。

[2026-12-28 の中断時点と再開手順](m2-checkpoint.md)に、集計済みの範囲、伸展 73° で面圧 P95 を担う面の交代、中央索の支持層に残る分割依存、未完了の対照試験をまとめた。

2026-12-28（日本時間）。[初回の P01・P02](pip.md) と [局所面圧・中央索の再検証](pip-refinement.md) を分けて確認する。**右示指の指定角度の往復、掌側の腱間滑走と A3 の伸び、背側の側索位置は観察可能。M2 の全項目合格は保留。** [判定基準](verification.md)は変更していない。既存 UI は引き続き MuJoCo。FEBio の結果は独立して保存し、オフラインで再生する。

## 今回の再検証から再開する

1. [局所面圧と中央索の付着部](pip-refinement.md)に改善前後の条件、[方法](pip-methods.md)に厚さ・刻み・面圧の順位、[再現手順](pip-reproduce.md)に入力と一次出力の検査を記録した。`reports/fem/m2b/index.html` は再検証用の閲覧画面。面圧とその差の内訳を往復で確認できる。中央索では同じ姿勢の支持方法、停止縁の近傍と領域平均を分けて確認する。ローカルの `reports/` は Git 管理外。
2. **掌側。** [4 組織の立体照合](pip-coupled.md)を参照。接触面積、法線荷重、順位を担う面の交代、格子の集計範囲を区別する。角度刻みだけを細かくしても、[厚さと接触係数の依存](pip-methods.md#角度刻みを細かくすると厚さの差は小さくなるか)は残る。集計区画をそろえた診断値や別側の P95 で合否を置き換えない。
3. **背側。** 付着縁の全厚固定では引張が集中する。面支持または弾性層で腱の側の集中が下がっても、[支持層の自由壁](pip-enthesis.md)の体積比、接触、せん断応力と力の釣り合いを検査する。[停止を解除した試験](pip-dorsal.md)では釣り合いの分岐と未完了の往復を区別する。局所の解を全体の合格には算入しない。

## 初回 120 試行の入口

1. [試験記録](measurements/README.md)の `pip-trials.csv` で、各入力の終了・棄却・未完了を区別する。各照合の最大差は `pip-differences.csv` を使う。未完了ケースの最終収束点は診断用で、比較系列には混ぜない。
2. [再現手順](running.md#pip) に従い、`uv sync --frozen --extra fem` 後に `fingersim fem pip-study` を使う。15° の `small`、90° の代表試験 `cycle`、滑走方向の `slip`、全条件 `full` を指定できる。実行済みバッチは `--collect-only --out` で一次出力から新しく集計する。未収束があるため、求解が終了しただけで合格とはしない。
3. `reports/fem/m2/` はこの作業フォルダの Git 管理外。動画は `pip-gliding.mp4`、軽量版は `examples/slip/pip.html`、全試験の入力と一次出力は `pip-full-120/`、最終集計は `results/pip.html` と `results/p02.json`。閲覧用は `PIP-M2.zip`、再実行用は `PIP-M2-inputs.zip` に分けた。個別の探索用入力、旧集計も含む。中間の HTML や旧来の A3 の節点番号平均を引用しない。
4. `uv run --frozen --extra fem pytest tests/test_fem_pip.py tests/test_fem_pip_material.py tests/test_fem_pip_registration.py tests/test_fem_pip_regions.py` で PIP の検査を再現できる。実ソルバを使う往復試験は `FEBIO4_CONTACT` を設定して実行する。これらは実装の検査であり、P02 の数値基準の合格件数とは別に扱う。

## 初回の出力の照合

Mac で全体の回帰試験は 2,374 件合格、Windows 専用の 1 件が対象外。Starlette のテストクライアントに関する非推奨警告が 1 件あった。このうち PIP の 114 件は全て合格した。ソルバが必要な試験は Linux で標準版と接触修正版 R5 を使い分けた。MuJoCo の `fingersim validate` は合格 21、失敗 0、情報表示 3。既存の F09 の 12 条件も検算を通過した。

全試験版の HTML は、単独合格 71 件と診断用の棄却 7 件を 3D で表示する。さらに 23 件が数値だけで照合できる。未完了の 19 件は検証表で確認できる。Chrome でネット接続を無効にして全 78 条件を順に選択し、荷重保持後、折返し、復帰の計 234 姿勢を表示した。PC 幅とスマートフォン幅で、WebGL と Canvas による表示を確認した。

閲覧用 ZIP 内の HTML を展開・復号し、8,554 姿勢と参照配置の全組織の座標を XPLT の変位から再計算した。表示データの丸めによる差は座標成分 0.001 mm 以下、A3 表面ひずみ 0.005 パーセントポイント以下。FDP の表裏の接触力を厚み方向へ投影した値も、両面接触のカウントも照合した。表示用の丸めは P02 の比較には関与しない。

## 初回に残った課題と前提

- 掌側では、同じ張力と支持位置での平均伸びや滑走と、面圧、内部応力、トルク、断面の力とモーメントを量ごとに判断する。面内中対細で A3 の法線荷重の総和の差は 0.97% だが、区画別の差の絶対値の和はピーク比で 35.74%。接触面積の積分、FDP の断面曲率と A3 の分割を切り分ける。ひずみは材料領域境界で要素を切る効果も [別表](measurements/pip-strain-window.csv) に残した。P02 の元の値を保持する。
- 中央索の停止解除では、基準厚さで側索と基節骨、標本平均の厚さで三角靱帯と中節骨、横支靱帯と側索の接触を検査する。全付着の細分割では中央索停止縁への変形集中を調べる。角度を戻す、組織を削除する、別の自由端拘束を足すなどで終了させても、元の試験の合格とはしない。三角靱帯と横支靱帯の片側解除では切断端の初期後退 1.5 mm を仮定している。
- 骨は OpenHands の平均形状、FDS の停止寸法は別の解剖標本に基づく。掌側板の移動、中央索の停止範囲、材料定数、試験用把持部などは仮定。測定値との照合には同一標本の姿勢・荷重・標点・付着域が必要。DIP と終止腱は M3 の範囲。

## 実装の入口

| 対象 | 読む箇所 |
|---|---|
| コマンドと実験計画 | [cli.py](../../src/fingersim/fem/cli.py) ・ [pip/study.py](../../src/fingersim/fem/pip/study.py) |
| 骨と停止域、入力、支持記録 | [geometry.py](../../src/fingersim/fem/pip/geometry.py) ・ [model.py](../../src/fingersim/fem/pip/model.py) ・ [registration.py](../../src/fingersim/fem/pip/registration.py) |
| 入力の付着位置、領域平均と接触分布の補足検算 | [check-pip-attachments.py](../../tools/check-pip-attachments.py) ・ [check-pip-regions.py](../../tools/check-pip-regions.py) |
| 求解と結果検査 | [jobs.py](../../src/fingersim/fem/jobs.py) ・ [worker.py](../../src/fingersim/fem/worker.py) ・ [xplt.py](../../src/fingersim/fem/xplt.py) |
| 断面と釣り合い、接触と採否、形状検査 | [mechanics.py](../../src/fingersim/fem/pip/mechanics.py) ・ [metrics.py](../../src/fingersim/fem/pip/metrics.py) ・ [surfaces.py](../../src/fingersim/fem/pip/surfaces.py) |
| 滑走の再構成、面圧、標本実験との照合 | [sliding.py](../../src/fingersim/fem/pip/sliding.py) ・ [pressure.py](../../src/fingersim/fem/pip/pressure.py) ・ [excursion.py](../../src/fingersim/fem/pip/excursion.py) |
| 立体の応力・ひずみエネルギーの検算 | [constitutive.py](../../src/fingersim/fem/pip/constitutive.py) ・ [解析解との照合](../../tests/test_fem_pip_material.py) |
| 収束と再生 | [comparison.py](../../src/fingersim/fem/pip/comparison.py) ・ [viewer.py](../../src/fingersim/fem/pip/viewer.py) ・ [画面](../../src/fingersim/fem/pip/viewer/) |
| 回帰試験 | [PIP](../../tests/test_fem_pip.py) ・ [接触](../../tests/test_fem_contact.py) ・ [材料](../../tests/test_fem.py) |

## M2 着手前の接触試験の保存版

この引継ぎメモと同じ版に FEBio の実装、テスト、[検証記録](measurements/README.md)、[専用パッチ](../../tools/febio-4.13-contact.patch)が含まれる。比較に使った実装前の版は `b872c3fba6e04e8210d7cc88a12dbc04acbaf319`。同じ作業フォルダの編集は一度に 1 スレッドとし、既存の変更、試験結果と基準値を保持する。

- **新しいクローン**では `uv sync --frozen --extra fem` で依存関係を準備し、`uv run --frozen --extra fem fingersim fem --help` で CLI を確認する。求解する場合は[導入手順](running.md)に従って FEBio を用意する。
- **以前の Windows の作業フォルダにある保存版を使う場合**は元の `finger-sim` フォルダを使う。一次出力、再生用 HTML、ZIP、接続先を含む確認スクリプトは Git 管理外の `reports/` にある。以下はリポジトリ直下の PowerShell 7 で実行でき、FEBio の再求解は不要。

```powershell
git status --short --branch
pwsh -NoProfile -File .\reports\fem\handoff\verify.ps1
# 任意で外部 PC の照合と、保存済みの一次出力からの比較を追加する
pwsh -NoProfile -File .\reports\fem\handoff\verify.ps1 -Remote -Compare
```

`-Compare` はシェルと立体の比較結果を新しい JSON に書き、前回の結果との一致を確認する。**荷重伝達 PASS、局所分布 FAIL が保存済みの結果**。直接 `fem converge` を実行すると終了コードは 1 になる。スクリプトは判定を変えず、同じ結果が再現したかを返す。

## 基準結果と避けたい取り違え

- Windows の WSL Ubuntu に標準 FEBio 4.13.0 と接触修正版 R5 を分離して導入済み。接触試験は `--solver wsl-contact`、MKL PARDISO、4 スレッド。外部 PC の接続先と指定ディレクトリは手元の `verify.ps1` 冒頭の `$target` と `$project`。外部の新規ファイルは指定ディレクトリ内に置き、`solver-contact/run` を使う。既存の `finger-contact/` と `contact-r1/` は保存する。
- [F09 の基準](contact.md)は浅側腱の同一 Q4EAS の上下面、深側腱だけに 0.65 N、両面の摩擦係数 0.08、96 ms。CLI の既定主面は腱鞘。推奨条件には `--pulley-primary tendon --level 4 --variant pull --dt 0.0005 --steps 192` を明示する。全立体の比較には `--solid-layers 8` を追加する。[再計算手順](running.md)に従い、新規出力先を使う。
- 2,000 要素シェルで同時両面接触は最大 117 節点、腱鞘の伸びは 0.07121 mm（1.1665%）、持ち上がりは 0.24168 mm。累積滑走は腱間 0.91892 mm、腱鞘側 0.09436 mm。[節点 1007](measurements/node-1007.csv)と[全時系列](measurements/verified-sliding.csv)を参照。
- 16,000 要素の全立体と 0.5 / 0.25 ms の両方で荷重伝達 13 項目が合格。腱鞘側の面圧指標の曲線差は 55.73 / 56.07% で分布は不合格。主面選択、減衰ゼロ、立体の層数による失敗例がある。[比較記録](measurements/convergence.csv)を参照。正則化動摩擦を使用しており、厳密な静止摩擦・自己接触・人体での妥当性は未検証。
- `reports/fem/contact/` の `index.html` が概要、`resolution/precision.html` の 2 番目が推奨条件、`tendon-sheath.html` が 31 条件の対照。`finger-contact.zip` は M2 着手前の保存版。別フォルダに展開した場合は `START-HERE.md` に従う。今回の引継ぎメモは保存版の作成後に追加した。

## 変更後の回帰確認

```powershell
$env:FEBIO4 = 'wsl'
$env:FEBIO4_CONTACT = 'wsl-contact'
uv lock --check
uv run --frozen --extra fem ruff check .
uv run --frozen --extra fem pytest --tb=short
uv run --frozen --extra fem fingersim validate --quick --json "reports/fem/quick-$([guid]::NewGuid()).json"
```

M2 着手前の全体試験は Windows 2,260 件合格、Linux 2,257 件合格・2 件失敗・1 件スキップ。Linux の失敗は深い JSON の拒否理由と MuJoCo の高速回転で、変更前にも同じ結果を確認済み。FEBio 関連は Linux 133 件合格。試験条件は緩めず、新たな失敗と分けて報告する。
