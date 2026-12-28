# PIP の伸展に伴う DIP の伸展と斜支靱帯

右示指の [二関節モデル](pip-dip.md) に、DIP の掌側板と橈側・尺側の側副靱帯、左右の斜支靱帯（ORL）を加えた。中節骨（P2）と末節骨（P3）はそれぞれ屈伸方向に自由に回転する。入力は深指屈筋腱（FDP）、浅指屈筋腱（FDS）、伸筋の近位引張力のみ。PIP と DIP の角度は骨の節点変位から独立に復元する。

## 計算結果

通常の屈伸では、**PIP の最大屈曲が 129 ms、DIP の最大屈曲が 141 ms** となった。以後、両方の屈曲角が減少した。同じ腱荷重と減衰で ORL だけを外すと、240 ms の DIP には 2.12° 多く屈曲が残った。ORL は屈曲中にも力を伝えるので、終了角だけで伸展中の寄与を判断せず、下記の FDS 対照試験を実施した。

| 通常の屈伸 | PIP 最大 | PIP 終了時 | DIP 最大 | DIP 終了時 | DIP 最大からの伸展 |
|---|---:|---:|---:|---:|---:|
| [追加組織あり](measurements/ip-restraints/full.csv) | 17.26° | 5.08° | 18.16° | 13.35° | 4.80° |
| [斜支靱帯だけなし](measurements/ip-restraints/local.csv) | 17.58° | 5.52° | 19.03° | 15.47° | 3.56° |
| [追加前のモデル](measurements/pip-dip/compare.csv) | 17.58° | 5.58° | 19.22° | 15.76° | 3.46° |

通常の屈伸で PIP が 10° を通るときの DIP 角を、前後の保存時刻から線形補間した。追加組織ありでは、屈曲中の約 81 ms に **9.75°**、伸展中の約 196 ms に **15.89°**。同じ PIP 角でも異なる姿勢をとった。10° は求解後の比較点としてのみ用いた。

通常の試験では終了時にも FDP に 0.108 N の荷重が残る。[FDP を 0 N まで緩める別試験](measurements/ip-restraints/release.csv) では、DIP が 8.95° から 2.26° まで伸び、PIP は 16.67° の屈曲から 4.26° の過伸展に至った。終了時刻は 330 ms。FDS と伸筋の荷重も異なるため、この試験と通常試験の差を ORL だけの効果と解釈しない。

### PIP を曲げる FDS だけを緩める

切替から終了までの 96 ms で、すべての組織を入れた試験の PIP は **12.85°**、DIP は **1.74°** 伸展した。一方、FDS を保ってもわずかに姿勢が変わる。そこで、同じ構成で FDS を保った場合の終了角から、緩めた場合の終了角を引いた。

| [4 条件の時系列](measurements/ip-restraints/coupling.csv) | PIP 144 ms | PIP 240 ms | DIP 144 ms | DIP 240 ms |
|---|---:|---:|---:|---:|
| ORL あり、FDS を緩める | 15.26° | 2.41° | 10.19° | 8.45° |
| ORL あり、FDS を保つ | 15.26° | 13.94° | 10.19° | 9.86° |
| ORL なし、FDS を緩める | 15.73° | 3.06° | 10.62° | 9.58° |
| ORL なし、FDS を保つ | 15.73° | 15.04° | 10.62° | 10.67° |

丸め前の値から計算した FDS 緩和の効果は、ORL ありで DIP **1.405°**、なしで **1.097°**。その差は **0.308°** だった。両方の側索と終止腱は全条件にある。ORL を外しても連動が残り、ORL を加えるとこの荷重条件での伸展が増えた。これは ORL と他の組織の相互作用を含む差である。

ORL ありで FDS を緩めると、左右の ORL が側索を近位へ引く合力は切替時 0.0176 N から終了時 0.0560 N に増えた。FDS を保った場合は 0.0170 N。終止腱が DIP に返すモーメントは、切替時 −0.229 N·mm、緩和時の終了時 −0.639 N·mm、保持時の終了時 −0.241 N·mm だった。負が伸展方向を示す。

保持対照との終了時の差を見ると、ORL の両端間距離は橈側で 0.175 mm、尺側で 0.126 mm 大きく、両側合計の断面張力は 0.0542 N 大きかった。終止腱の断面張力も保持時の 0.0675 N から緩和時の 0.1930 N に増えた。これは側索への縫合を通じて荷重が伝達される経路と整合する。

### 時間刻みと共通入力の照合

基準は 3 ms、各試行 2 スレッド。共通入力の最後までの角度差は最大 0.000000019° 未満だった。切替後の FDS への力だけが異なり、組織構成の間でも同一の荷重を使った。[入出力ハッシュと検査値](measurements/ip-restraints/checks.csv) の `protocol_pass` は、個別試行に加えて対照条件も含めた判定を表す。

時間刻みを 6 ms にした [2 スレッドの対照](measurements/ip-restraints/sensitivity.csv) は **比較不合格**。各試行が正常終了し、各組織の有無ごとに 144 ms までの時刻と荷重も一致したが、37.5〜38.625 ms 付近から角度に差が生じた。最大差は ORL ありで 0.00668°、なしで 0.00188°。いずれも 0.001° 未満の条件を満たさない。効果の差 0.307° は診断用として記載し、合格した試験には含めない。

この 4 入力の XML がバイト単位で同じことを確認し、各試行を [1 スレッドで再計算](measurements/ip-restraints/serial.csv) した。144 ms まで両対照ペアで全節点の変位が一致し、比較も合格した。FDS 緩和による DIP 伸展の増分は ORL ありで 1.405°、なしで 1.061°、その差は 0.344°。二つの合格条件では ORL を加えると伸展が約 0.3° 増えた。時間刻みとスレッド数の両方が異なり、自動細分も生じた。数値の収束や不一致の原因は確定していない。

基準、通常の屈伸、伸筋単独、無荷重、FDP 除荷、上記の刻みとスレッド数の対照を合わせ、18 試行・1,086 姿勢のログと一次出力を照合した。単独の力学検査は全試行で通過し、対照間で不合格だった 4 試行も検査記録に残した。DIP 軸の最大離隔は 0.0000033 mm 未満、付着点の最大誤差は 0.00000053 mm 未満、骨間の最小間隔は約 0.287 mm、最小体積比は 0.651 以上だった。

### 掌側板と側副靱帯の働き

[伸筋の荷重履歴](fixtures/dip-supports.csv)を使い、FDP と FDS の入力を 0 N にしたまま伸筋だけを引き、87 ms に除荷した。ORL はどちらにも含めた。96 ms までの DIP の最大過伸展は、[掌側板と側副靱帯なし](measurements/ip-restraints/extension-orl.csv)で 1.537°、[両方あり](measurements/ip-restraints/extension-all.csv)で 1.499° だった。差は 0.038° と小さい。最大過伸展時の屈曲方向のモーメントは掌側板が +0.0098 N·mm、橈側が +0.0031 N·mm、尺側が +0.0031 N·mm で、いずれも過伸展を抑える向きだった。

## 何を比較するか

FDS は中節骨で止まるため DIP に直接付着しない。PIP を曲げる FDS の張力だけを緩めたとき、DIP をまたぐ二つの腱の近位荷重が同じでも指先が伸びるかを調べる。斜支靱帯を外しても、側索と終止腱は残っている。そこで、斜支靱帯を付けた場合と外した場合のそれぞれで、FDS を緩める試験とそのまま保つ試験を比較する。

| 時刻 | FDP | FDS 各束 | 伸筋側合計 |
|---|---:|---:|---:|
| 0 ms | 0 N | 0 N | 0 N |
| 48〜84 ms | 0.42 N | 0.32 N | 0.0816 N |
| 126〜144 ms | 0.063 N | 0.32 N | 0.68 N |
| 168〜240 ms、FDS を緩める | 0.063 N | 0.0192 N | 0.68 N |
| 168〜240 ms、FDS を保つ | 0.063 N | 0.32 N | 0.68 N |

最初の立ち上げは時間の 4 乗、二つの切替区間では両端で勾配が 0 の三次式で荷重を標本化し、FEBio で標本間の荷重を線形補間する。自動細分を含む全時刻を保存する。金色の線は同一入力から分かれる 144 ms を表す。FDS を保つ場合も骨や腱の位置を固定しない。

## 実行と再生

[接触修正版 R5 と PARDISO の導入](running.md)後、Windows では WSL Ubuntu、Linux では `--solver febio4-contact` を使う。出力先は各試行で新しい名前にする。

```powershell
uv sync --frozen --extra fem
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/orl-demo --orl-test --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/orl-step --orl-test --steps 40 --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/orl-step-serial --orl-test --steps 40 --solver wsl-contact --threads 1
```

`analysis/drive.html` で「FDS 切替」と「終了時」を選ぶ。同じ時刻で上部のボタンを切り替えると、斜支靱帯を付けた場合と外した場合を比較できる。再生画面でのチェックの切替は表示にだけ影響する。荷重、両関節の角度、斜支靱帯の張力、各条件の DIP 角度、PIP・DIP の軌跡、末節骨へのモーメントが同期する。

`--orl-test` は二関節モデルを選び、DIP の局所支持を全条件で保つ。既定は 80 増分、荷重の折れ点が時刻格子上にあるよう 40 の倍数で指定する。任意の荷重では、通常の `--dip` と `--profile` を使える。`--supports` は従来どおり PIP の支持だけを変える。

| `--dip-supports` | DIP 掌側板 | DIP 側副靱帯 | 斜支靱帯 |
|---|---|---|---|
| `all`（二関節の既定） | あり | 左右 | 左右 |
| `local` | あり | 左右 | なし |
| `plate` | あり | なし | なし |
| `collaterals` | なし | 左右 | なし |
| `orl` | なし | なし | 左右 |
| `none`（二関節の初版） | なし | なし | なし |

通常の屈伸と、伸筋のみを引いて過伸展に対する支持を調べる試験の実行例。後者では両条件とも ORL を残す。

```powershell
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/normal-all --dip --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/normal-local --dip --dip-supports local --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/no-load --dip --fdp 0 --fds 0 --extensor 0 --steps 16 --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/free-fdp --dip --profile docs/fem/fixtures/dip-drive.csv --steps 110 --solver wsl-contact --threads 4
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/extension-all --dip --profile docs/fem/fixtures/dip-supports.csv --steps 32 --solver wsl-contact --threads 2
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/extension-orl --dip --dip-supports orl --profile docs/fem/fixtures/dip-supports.csv --steps 32 --solver wsl-contact --threads 2
```

## 組織の構成

[形状と付着の実装](../../src/fingersim/fem/pip/ip_restraints.py)は全て厚さ方向 2 層の HEX8。骨形状には [OpenHands の平均右示指](../../src/fingersim/fem/pip/data/README.md) を使った。DIP の掌側板と側副靱帯の配置は [指の MRI 解剖図](https://pmc.ncbi.nlm.nih.gov/articles/PMC10585074/) を参考にした。座標は PIP 軸を原点とし、遠位 +x、橈側 +y、背側 +z、長さは mm。骨以外の寸法、起始と停止、材料定数は試験用の仮定。

| 組織 | 力の経路 | 厚さ | 基質 E | 引張線維係数 ξ |
|---|---|---:|---:|---:|
| DIP 掌側板 | 中節骨側の近位縁の両翼を支持し、中央を自由にする。遠位縁は末節骨底の掌側に結合 | 0.26 mm | 0.40 MPa | 110 MPa |
| DIP 側副靱帯 | 中節骨頭の側面から末節骨底の同じ側の掌側寄りへ走る。両端を各骨に結合 | 0.32 mm | 0.35 MPa | 55 MPa |
| 斜支靱帯 | PIP 軸の掌側、腱鞘側の起始縁を基節骨（P1）で支持し、側索外縁の x = 12〜15 mm に全厚の共通節点で接続 | 0.50 mm | 4.0 MPa | 800 MPa |

斜支靱帯の走行は [Landsmeer 靱帯の解剖](https://pmc.ncbi.nlm.nih.gov/articles/PMC6785317/) と [ORL の解剖・力学研究](https://pubmed.ncbi.nlm.nih.gov/37747299/) を参考にした。A2 からの全長はモデル化せず、P1 側の支持を離れて自由になる縁を x = −0.60〜1.55 mm、|y| = 9.20〜9.80 mm、z = −3.15〜−2.95 mm に置いた。横支靱帯との重なりを避けるため、このモデルでは側方を回り込ませた。線維の層間交錯や個体差を再現したものではない。[ORL の寄与には複数の報告がある](https://pmc.ncbi.nlm.nih.gov/articles/PMC3977782/)。

基質は圧縮可能な neo-Hookean、線維は長手方向の引張で働く `fiber-exp-pow`。ORL の両端間距離が縮むと基質は曲げや圧縮でも力を伝える。張力や弛みの切替に関節角を使わない。側索の遠位端は終止腱につながり、ORL から末節骨への直接結合はない。掌側板と P2・P3・FDP、側副靱帯と P2・P3、ORL と P1・P2・横支靱帯の滑り接触を計算する。新しい関節ばね、駆動トルク、角度制限は加えていない。

## 検査と数値の読み方

- [二関節の検査](pip-dip.md) に加え、新しい組織と骨・隣接組織の間を調べる。初期に三角面の交差がなく、各保存時刻で表面の節点、辺中点、面中心から相手面への貫入が薄い方の厚さの 5% 以下であることを確認する。サンプル間の局所的な重なりや接触の応力精度は保証しない。
- `analysis/motion.csv` に左右別の断面張力、材料線の伸び、両端間距離、接合部で側索を引く力を出力する。`orl_tension_N` は初期 x = 6 mm での断面張力の和。`orl_band_pull_N` は ORL の遠位要素から再構成した側索への弾性節点力を、動いている中節骨長軸の近位方向に投影した合計。末節骨へのモーメントとして二重に加算しない。DIP 掌側板と側副靱帯が P3 に直接返す弾性モーメントは `dip_passive_moment_N_mm` に合計する。正が屈曲側。
- [対照試験の判定](../../src/fingersim/fem/pip/drive_study.py) は必須時刻を使う。各組織構成で 144 ms までの角度差が 0.001° 未満、以降は FDS だけが変わることを確認する。終了角の「保持 − 緩和」を FDS を緩めた効果とする。両構成の PIP で 1° 超、ORL ありの DIP で 0.25° 超、ORL ありとなしで DIP への効果の差が 0.1° 超であることを求める。
- ORL ありで切替以降の両関節の伸展、同時に伸びた区間の小さい方の角度変化の合計が各 1° 超であることも確認する。終了時に保持より左右の両端間距離、左右合計の断面張力と側索を引く力、終止腱による伸展モーメントが大きいことを求める。判定値は求解後の機能確認だけに用いる。

## 検証範囲と制約

- 前処理で PIP の半角移動や回転を処方しない。生成済みの入力では、骨の外力・回転指定がなく、負荷が腱の近位端にしか作用しないことを [二関節のテスト](../../tests/test_fem_pip_dip.py) で検査する。[支持組織のテスト](../../tests/test_fem_ip_restraints.py) は、ORL 切離の前後で他の組織の基準形状と荷重が一致すること、共有節点、材料、付着、時系列の再判定を含む。
- [無荷重](measurements/ip-restraints/unloaded.csv) の 240 ms で両関節のずれは 0.000001° 未満。FDS 対照試験の 340 姿勢について HTML の座標を再構成し、一次出力の変位と照合した。座標成分の差は P3 で 0.000007 mm 未満、軟部組織の両面で表示の丸め幅 0.001 mm 以内。
- 初期検討で横支靱帯と ORL の縁の重なりを検出した。側索との接続位置を保ち、腱鞘側の支持を離れる位置と経路を調整した。初期検討用の試行は表に含めていない。通常の屈伸の ORL なし条件では、DIP 橈側側副靱帯と P2 の局所的な重なりが 0.0152 mm に達した。厚み 0.32 mm に対する許容値 0.016 mm に近い。
- すべて試験荷重に対する動的な応答で、最終時刻は静止平衡を意味しない。関節の重力負荷、側方動揺、個別の皮膚・腱鞘の支持、靱帯のばらつきは検証していない。DIP の側副靱帯は各側一枚とし、掌側板に付く副側副靱帯を分離していない。ヒトの伸展量、可動域の上限、局所圧力や病態を推定するための同定は行っていない。
