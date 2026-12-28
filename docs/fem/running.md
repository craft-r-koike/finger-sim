# FEBio 材料・接触試験の実行手順

**[総指伸筋の単一入力による広域屈伸と全組織の再生](ip-rom.md)** には `uv run --frozen --extra fem fingersim fem ip-rom reports/fem/ip-palmar --solver wsl-contact --threads 4` を使う。総指伸筋の最大荷重は `--extensor`、共通腱の基質ヤング率は `--hood-e`。中央索と側索の荷重は求解後に測る。PIP の支持組織は `--pip-profile`、DIP の掌側板は `--dip-plate` で新旧の条件を比較する。今後の関節運動は[共通方針](../../AGENTS.md)に従って腱駆動から求める。P01・P02 の指定角度試験の手順は従来の数値検証の再現用である。

[斜支靱帯と DIP の支持組織](ip-restraints.md) を含む二関節モデルでは、`--orl-test` で浅指屈筋腱を緩めた効果を比較する。`--dip-supports` は DIP の支持と斜支靱帯、従来の `--supports` は PIP の支持を選ぶ。

**[PIP・DIP 二関節の自由運動](pip-dip.md)** には接触修正版 R5 と `--extra fem` を使う。骨の離隔と腱の表面検査に libigl が必要。Windows の実行例は `uv run --frozen --extra fem fingersim fem pip-drive reports/fem/ip-demo --dip --compare --solver wsl-contact --threads 4`。

[M2 の右示指 PIP](#pip) と、M0・M1 の合成試験片を扱う。[PIP の結果](pip.md)・[接触修正版の検証結果](contact.md)・[標準版の初回測定](results.md)。既存の MuJoCo サーバを起動する必要はない。

## 1. 環境

今回の開発 PC には WSL の Ubuntu に FEBio 4.13.0 と MKL PARDISO を導入した。Windows 側の Python から起動できる。WSL 内の実体は `~/.local/opt/fingersim/febio-4.13/bin/febio4`、起動用スクリプトは同ディレクトリの一つ上の `run` と、それを指す `~/.local/bin/febio4`。プロジェクトの仮想環境を再作成してもソルバは残る。

P01、`pip-study`、F07〜F09 と `--vreg` を指定した試験には **このプロジェクトの修正版**を使う。標準版を上書きせず、Windows の `--solver wsl-contact` で `~/.local/opt/fingersim/febio-4.13-contact-r5/run` を呼び出す。Linux では実行ファイル名 `febio4-contact` または起動スクリプトの絶対パスを指定する。`--solver` を省略すると、修正版の必要な試験は `FEBIO4_CONTACT`、PATH、Windows では上記の WSL の順に選ぶ。標準版では修正版専用の接触入力と出力項目を解釈できない。

- 実行先は `--solver`、環境変数 `FEBIO4`、PATH 上の `febio4` の順に解決する。Windows で見つからない場合は `--solver wsl` 相当。WSL では Ubuntu ディストリビューション、`python3`、上記の `run` を利用する。リポジトリと出力先はローカルドライブに置く。
- バッチ生成と解析結果の検査には通常の開発環境を使える。HDF5 出力を使うときは `uv sync --frozen --extra fem`。従来の MuJoCo ユーザーは FEBio や h5py を導入しなくてもよい。
- CLI は Windows 上で検証した。Linux のソルバワーカーは標準ライブラリだけで動く。Ubuntu 22.04 の計算機と WSL では同じ Linux x86-64 バイナリを使用した。Windows ネイティブ版と FEBio Studio の GUI は検証していない。

### 別環境で同じ版をビルドする場合

[公式のビルド手順](https://github.com/febiosoftware/FEBio/blob/v4.13/BUILD.md)に沿った[再構築スクリプト](../../tools/build-febio-linux.sh)を同梱した。Linux x86-64 の bash、Python 3 と pip、CMake、GNU C/C++ コンパイラ、make、curl、tar、sha256sum が必要。新しい空きパスを指定する。ソースアーカイブの照合、Intel のライブラリの専用ディレクトリへの導入、Release ビルド、`-info` 照合を行う。既存のソルバは書き換えない。実測では同じ構成を個別のコマンドで構築した。

```bash
BUILD_JOBS=4 bash tools/build-febio-linux.sh "$HOME/febio-build-4.13"
export FEBIO4="$HOME/febio-build-4.13/solver/run"
"$FEBIO4" -info </dev/null

# 専用修正版は patch コマンドも必要。上と別の新しいパスを指定する
BUILD_JOBS=4 bash tools/build-febio-linux.sh "$HOME/febio-build-contact" --contact
export FEBIO4_CONTACT="$HOME/febio-build-contact/solver/run"
"$FEBIO4_CONTACT" -info </dev/null
(cd "$HOME/febio-build-contact/solver" && sha256sum --check SHA256SUMS)
```

別 PC で作った `solver/` を WSL から使う場合は、ライブラリを含むディレクトリ全体を上記の WSL インストール先に配置する。バージョンだけでなく PARDISO の選択、OS の互換性、ライブラリの読み込み、同じ入力での M0 も検査する。今回のソースは [v4.13](https://github.com/febiosoftware/FEBio/releases/tag/v4.13)、入力 XML は 4.0、非圧縮 XPLT は 0x35。ビルドで MKL 2025.3.0 と Intel OpenMP 2025.3.0 を使用した。

## 2. 解析する

リポジトリ直下から実行する。既存の試行を上書きしないので、再試行には新しい出力名を使う。

### 腱張力から PIP の角度を求める

現在は掌側板と両側の側副靱帯を含む。[過伸展試験](pip-restraints.md)は `--extension-test`、支持組織を省いた旧条件は `--supports none` で指定できる。

[自由運動の入力と再生](pip-drive.md)を参照。下の例は接触修正版 R5 を使い、屈筋と伸筋を同じ骨に取り付けた 3 条件を解く。Linux では `--solver febio4-contact` を指定する。

```powershell
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/drive --compare --solver wsl-contact
```

<a id="pip"></a>

### 右示指の PIP 関節（M2）

以下は初回の試験。局所面圧、中央索の支持と断面での照合を追加した[再検証](pip-refinement.md)は、[追加試験の再現手順](pip-reproduce.md)および[局所立体の対照](pip-controls.md)を参照。ソルバの版と集計対象が異なるため、出力先を分ける。

初めに `uv sync --frozen --extra fem` を実行する。PIP の接触面の独立検査には libigl、`--fields` には h5py が必要。求解する PC だけに FEBio 4.13.0 接触修正版 R5 と PARDISO を用意する。`pip.html` の閲覧には Python、FEBio、ネット接続は不要。

```sh
# 0→15→0° の掌側・背側。入力作成と求解を分ける例
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-small --suite small --prepare-only
uv run --frozen --extra fem fingersim fem solve reports/fem/pip-small --threads 2
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-small --collect-only --fields

# 0→90→0° の代表 9 条件。準備・求解・集計を通して実行
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-cycle --suite cycle --threads 2 --fields

# 滑走の向きを追う掌側 4 条件。1 N・0.5 N と、接触係数 2 倍の立体・シェル
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-slip --suite slip --threads 2 --fields

# P01 の全付着、独立の解除、初期配置の対照、P02 の細分・接触条件と立体照合
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-full --suite full --threads 4 --timeout 57600

# 求解済みの入力と一次出力を読み直し、新しい出力先に集計
uv run --frozen --extra fem fingersim fem pip-study reports/fem/pip-full --collect-only --out reports/fem/rechecked-pip

# 入力の骨上の停止縁と変位指定を、生成器を使わず照合。求解前でも実行可能
uv run --frozen --extra fem python tools/check-pip-attachments.py reports/fem/pip-full --out reports/fem/pip-attachments.csv

# 全条件の集計後に、掌側で領域平均のひずみと区画ごとの接触荷重・面積を照合
uv run --frozen --extra fem python tools/check-pip-regions.py reports/fem/pip-full --out reports/fem/pip-strain-window.csv --contact-out reports/fem/pip-contact-regions.csv
```

最後の二つは補足検査で、それぞれ新しいファイルを指定する。領域平均の検算は `volar`・`volar_medium`・`volar_fine` の入力、`worker.json`、`raw/solve.xplt`、`results/series.csv` と `results/checks.json` を使う。区画ごとの照合にはさらに `volar_four`・`volar_eight` が必要。入力だけの保存版からは計算できない。

既定の集計先はバッチ内の `analysis/`。再集計時の `--suite` は不要で、作成時の `pip-input.json` を使う。全試験は数十 GB 規模の保存領域と長時間の求解を要する。既定の制限は一つの条件につき `pip-study` で 57,600 秒、`run P01` と P01 の `solve` で 14,400 秒。`--fields` は内部の全層を調べたい試験に付ける。別 PC に渡す場合は、生成済みのフォルダ構成と各入力を保ち、下記のワーカーで計算した `worker.json` と `raw/` を対応する場所へ戻す。

**終了コード 1 のときも検査表を確認する。** `small` は各試行、`cycle` と `slip` は各試行と含まれる照合、`full` は M2 全項目を検査する。今回の `cycle` では全 9 試行が単独合格し、立体照合に基準外の量があったため 1 になった。終了コード 2 は入力・環境のエラー。比較条件やしきい値は [PIP の計測方法](pip.md) と [P02](verification.md#2-pip-の最初の実験) を参照。

| 出力 | 内容 |
|---|---|
| `pip.html` | 代表条件の 3D、横断面と縦断面、材料点、接触、A3 の表面ひずみ、角度別の計測と照合結果。全試験では細分解などを「数値のみ」として破線で照合できる |
| `trials.csv`・`contacts.csv` | 全条件の採否、求解時間と最大 RSS、未完了時の最終収束姿勢と初めて貫入が上限を超えた区間、接触組の開始区間・最大荷重・貫入 |
| `bone-clearance.csv` | `full` で 0〜90° を 0.25° 刻みで調べた P1・P2 の三角面間の最短距離と最近点、角度標本の間での下限 |
| `angles.csv`・`traces.csv` | 必須角度での計測値と、基準・荷重対照・符号付き滑走の全指定角度での計測値。後者は `cycle`、`slip`、`full` で出力。近位 16、8、0 mm に置いた標点の移動、接触ごとの摩擦散逸と仕事収支を含む |
| `responses.csv` | 単独合格した掌側で荷重や物性などを一つだけ変更したときの差。第 2 条件から第 1 条件を引く。各試験のピークの差と、同じ角度・運動方向で差が最大になる点を区別 |
| `excursion.csv` | 示指の標本実験との比較。近位端の荷重加重平均移動、角度に対する傾き、15〜60° での移動量の差。90° 往復のうち 1° ごとの保存状態があり、単独検査に合格した掌側が対象 |
| `a3-layers.csv` | 単独合格した掌側の全指定角度で、A3 の外側から腱側へ層ごとに集計した周方向の応力と伸び率。シェルでは全厚平均のみ |
| `constitutive.csv` | 単独合格した HEX8 の必須保存角度で、変位から独立に再計算した応力と要素ひずみエネルギーの最大差。立体の合格例がある場合に出力 |
| `slip-check.csv` | `slip` と `full` で、滑走の積分出力と材料点の変位からの再構成を照合。距離と符号付き x 成分を別々に記録 |
| `p95-faces.csv` | `full` で単独合格した掌側 4 層・8 層の対について、面圧 P95 の最大差が出た姿勢の主面ごとの荷重・接触面積・圧力。高圧側からの面積積算でも再検算 |
| `differences.csv`・`p02.json` | 数値条件を一つ変えた組ごとの最大差・角度・判定、各比較点の符号付き差（ベクトルは差のノルム）、三段階の収束、別計算の掌背側を重ねた隙間。全試験では `repeats` に滑走 x 成分の出力有無だけが異なる再計算の全共通系列を記録。`differences.csv` は比較可能な組がある場合に出力 |
| 各試行の `input/registration.json` | 骨の版、座標軸、支持部、付着位置、材料、接触面、初期の最小標本間隔 |
| 各試行の `results/` | `series.csv` と `checks.json`。荷重立上げと自動細分を含む。準静的な `load_parameter` は時間ではない。任意の `fields.h5` に生の場、`mesh/*/reference_layers_mm`、`mandatory_state`、`angle_deg`、`series/`、`derived/` を保存。A3 の `circumferential_strain` は外・内、FDP の `inward_contact_N` は浅指側・A3 側の順 |

#### 条件を個別に変更する

```sh
uv run --frozen --extra fem fingersim fem run P01 --variant flexors --increment 1 --dynamic --mu 0.04 --solid-layers 2 --load 1 --threads 2 --out reports/fem/pip-volar
uv run --frozen --extra fem fingersim fem run P01 --variant flexors --increment 1 --dynamic --mu 0.04 --solid-layers 4 --load 1 --threads 2 --out reports/fem/pip-volar-4
uv run --frozen --extra fem fingersim fem view reports/fem/pip-volar --reference reports/fem/pip-volar-4 --out reports/fem/pip-volar.html
uv run --frozen --extra fem fingersim fem converge reports/fem/pip-volar reports/fem/pip-volar-4 --out reports/fem/pip-layers.json
```

背側は `--variant intact`（既定）、`central-release`、`triangle-release`、`transverse-release`。掌側は `--variant flexors`。シェルが既定で、全軟部組織を立体にするには `--solid-layers 2`、`4`、`8` を指定する。`--level` は軟部の面内、`--bone-level` は骨の接触三角形を独立に細分する。最大角は `--angle 15` または `90`、最大角度増分は `--increment 2`、`1`、`0.5`。正の `--mu` には `--dynamic` が必要。掌側の `--load` は FDP、`--fds-load` は左右各束の荷重。`--plate-travel` は 90° での掌側板の仮定移動量、`--attachment-shift` は停止域の移動量で、いずれも mm。掌側の `--traction area` は近位端の面積を用いて配分し、`--sheath-scale` は A3 の基質と線維を同じ倍率で変える。

掌側で `--slip-x` を付けると、接触点での相対接線移動の x 成分も記録する。FDP が相手に対して遠位へ動くと正。背側の `--central-grid nested` は基準の中央索の幅方向の各辺を二分する。`uniform` は等間隔、`cosine` は縁の要素が細くなる旧方式で `--level 1` または `2` 用。接触条件は `--penalty-scale` と `--reverse` で変更できる。

背側の `--extensor-profile surface`（既定）は中央索の停止縁を中節骨表面から直接作る。`fitted` と `qian` は停止部の同じ骨断面を二次式で近似する。前者は中央索と側索の厚さ 0.62、0.50 mm を維持し、後者は[解剖標本の平均](https://pmc.ncbi.nlm.nih.gov/articles/PMC5034858/)に合わせてともに 1.20 mm とする。厚さの比較では `fitted` と `qian` で荷重、角度、要素と接触設定を揃える。利用した寸法と基質・線維の係数の扱いは[骨と組織の登録](pip.md#骨と組織の登録)を参照。

収束しなかった試験は `failed`。最後に収束した時刻が XPLT とログで一致するときだけ、最終姿勢の角度、貫入、体積比の最小値とその要素を記録する。不合格のまま完走した試験は `rejected` とし、数値は診断用に残す。両方とも対照実験の効果を集計する `responses.csv` から外す。

### 腱同士と腱鞘の連成

```powershell
# 深側だけを 0.65 N で引き、浅側と腱鞘には支持条件だけを与える
uv run --frozen --extra fem fingersim fem run F09 --level 1 --variant pull --threads 4 --fields --out reports/fem/pull
uv run --frozen --extra fem fingersim fem view reports/fem/pull --out reports/fem/pull.html

# 荷重、接触経路、剛性、摩擦の 12 条件。全試験・条件間の検査に合格すると study.html を生成
uv run --frozen --extra fem fingersim fem study reports/fem/study --threads 4 --fields

# 同じバッチの再検査と画面の再生成。計算はやり直さない
uv run --frozen --extra fem fingersim fem study reports/fem/study --collect-only --out reports/fem/study-v2.html

# 31 種類の再生条件に、厚さ 8 層の全立体参照解を 3 メッシュ追加
uv run --frozen --extra fem fingersim fem study reports/fem/extended --extended --threads 4 --fields

# 接触試験 F07〜F09 の 9 条件 × 3 段階
uv run --frozen --extra fem fingersim fem run contact --level all --threads 4 --fields --out reports/fem/bilateral
uv run --frozen --extra fem fingersim fem converge reports/fem/bilateral --out reports/fem/refinement.json
```

HTML は Edge または Chrome でローカルファイルとして開く。通信、外部スクリプト、サーバは不要。「表裏の力」は同一の浅側の腱または中央の膜を表示する。節点をクリックし、時間スライダー、グラフ、左右キーで時刻を変更する。節点図にフォーカス中は矢印キーで節点を選択する。「立体」ではドラッグで回転、ホイールで拡大できる。WebGL がない場合は断面図に切り替わる。荷重ボタンは計算済みの条件を切り替える。破線は同一メッシュ、同一周期・刻み、同じペナルティ倍率での基準条件。CSV は表示中の試行の全増分を保存する。

「表裏の力」を開いて CSV を保存すると、選択した節点番号 `selected_node`、両面接触の判定 `selected_bilateral`、上面 `selected_front_Fx_N`、下面 `selected_back_Fx_N` など両面の x・y・z 成分が加わる。画面の単位は mN、CSV は N。F09 では上面が腱鞘から、下面が深側の腱から浅側の腱に作用する接触力である。判定値 1 は図中の丸印に対応する。立体解の破線を表示しても、選択節点の列は画面上のシェルの値を示す。

「応力と伸び」は材料点をたどるため、配置を初期の平面座標に固定する。腱は軸応力、腱鞘は幅方向の伸び率で色付けする。色の範囲は組織ごとに異なり、同じ面内分割の試行間で共通。要素の選択はクリック・矢印キー、組織の切替は PageUp / PageDown。CSV 保存には選択要素の全時刻の軸応力と伸び率も含む。「引張と応答」では、深側の腱の平均軸応力と腱鞘の全幅の伸び率を同時刻で結んだ曲線をクリックできる。上部の比較メニューには、同じ条件で少なくとも 3 段階のデータを読み込んだ変数だけが現れる。

`study --extended` の `study.json` は 34 条件すべての計算・検算を `checks`、要素の異なる解が許容差内に収まるかを `comparisons` に記録する。単独試行と対照関係がすべて合格すれば `study.html` と `study.csv` を出力する。参照解との比較で許容差を超えた項目があれば `reference_ok=false` かつ総合判定も不合格で終了コード 1 になる。分布や滑走の差を再生画面で調べられる。初回の動作確認には 1 試行の `run F09 --variant pull` を推奨する。

| 引数 | 意味 |
|---|---|
| `F07` | 同じ膜への両面圧縮 `squeeze` と、圧縮後に上下の板を一緒に動かす `offset` |
| `F08` | 同じ膜の両面を逆向きに往復滑走させる `opposed`、摩擦係数ゼロの `free` |
| `F09` | `pull`、`unloaded`、`no-pair`、`no-sheath`、`frictionless`。二つの接触組は常に有効 |
| `--level` | F09 は 0 / 1 / 2 / 3 / 4 がそれぞれ 180 / 320 / 720 / 1,280 / 2,000 要素。`all` は 0〜2。3・4 は F09 の個別指定のみ |
| `--pull` | 深側の腱端に加える合計力の最大値。既定 0.65 N。無負荷は `--variant unloaded` |
| `--tendon-mu` と `--sheath-mu` | 腱間と腱・腱鞘間の摩擦係数。各 0.08。`frictionless` では両者とも 0 |
| `--pulley-primary sheath / tendon` | 腱鞘と浅側の腱の間で接触を積分する面。既定は腱鞘下面。感度試験では浅側腱上面から投影できる。腱間の組は固定 |
| `--sheath-scale` | 腱鞘の基質の E と線維の ksi に共通の倍率。既定 1 |
| `--steps`、`--dt`、`--cycles` | F07〜F09 は既定 96 増分、1 ms。F09 は 1〜8 周期を初期化せず連続計算。合計 4,000 増分以下 |
| `--damping` | F09 の質量比例減衰。既定 240 s⁻¹。実測から同定した値ではない |
| `--vreg` | 滑走の正則化速度。F07/08 は 0.05 mm/s、F09 は 0.12 mm/s。省略しても F07〜F09 では正則化が有効 |
| `--penalty-scale`、`--max-augmentations` | F09 の自動ペナルティ倍率は既定 2。拡張反復上限は F08 と F09 が 240、他は 25。上限に達しても許容差超過なら不合格 |
| `--solid-layers 2 / 4 / 8` | F09 の三組織を同じ初期形状の HEX8 で解く検算用。上下面は別の節点である。再生時は `--reference` に指定 |
| `--sheath-layers 2 / 4 / 8` | F09 で腱鞘だけを HEX8 に変更し、浅側の腱への両面接触は維持。両方の立体指定は併用不可 |

時間離散化を比べるときは同じ物理時間を保つ。例えば 96 ms は `--steps 96 --dt 0.001`、`--steps 192 --dt 0.0005`、`--steps 384 --dt 0.00025` で比較する。別々に保存し、`fem converge <1つ目> <2つ目> <3つ目> --out <新規.json>` を実行する。F09 の `pull` のみを対象とし、同じソルバ構成、スレッド数、一致する保存時刻が必要。荷重伝達と局所分布のどちらかが不合格なら 1 を返す。JSON の `transfer_ok` と `distribution_ok` を個別に確認する。

### 立体参照解との比較

上の `reports/fem/pull` と同じ中メッシュ、4 スレッドで実行する。三組織の全立体解を用意し、シェルの結果に重ねる。厚さ方向の細分化と、シェル対立体の差は別々に検査する。

```powershell
foreach ($n in 2, 4, 8) {
    uv run --frozen --extra fem fingersim fem run F09 --level 1 --variant pull --threads 4 --solid-layers $n --fields --out "reports/fem/hex$n"
}
uv run --frozen --extra fem fingersim fem run F09 --level 1 --variant pull --threads 4 --sheath-layers 8 --fields --out reports/fem/mixed
uv run --frozen --extra fem fingersim fem converge reports/fem/hex2 reports/fem/hex4 reports/fem/hex8 --out reports/fem/through.json
uv run --frozen --extra fem fingersim fem converge reports/fem/pull reports/fem/hex8 --out reports/fem/shell-vs-hex.json
uv run --frozen --extra fem fingersim fem converge reports/fem/mixed reports/fem/hex8 --out reports/fem/mixed-vs-hex.json
uv run --frozen --extra fem fingersim fem view reports/fem/pull reports/fem/mixed --reference reports/fem/hex8 --out reports/fem/check.html
```

各計算の物理検査と、異なる要素の近似差は別の判定である。両者の計算が個別に合格していれば、差が許容値を超えた場合も「立体 8 層を破線で重ねる」で検討できる。再生する形状・要素分布は選択中の試験片。破線を有効にして CSV を保存すると `hex8_` が付いた参照曲線も出力する。

### 2,000 要素のシェルで滑走距離を検討する

面内 2,000 要素での 0.65 N、96 ms の検算例。全立体では 16,000 要素となる。外部 PC での標準試験より時間とメモリを要する。シェルと立体で同じ荷重、物性、時間刻み、ソルバ、スレッド数を使う。

```powershell
$caseArgs = @("F09","--level","4","--variant","pull","--threads","4","--timeout","7200","--fields")
uv run --frozen --extra fem fingersim fem run @caseArgs --out reports/fem/plate-2000
uv run --frozen --extra fem fingersim fem run @caseArgs --solid-layers 8 --out reports/fem/volume-16000
uv run --frozen --extra fem fingersim fem run @caseArgs --sheath-layers 8 --out reports/fem/band-7600
uv run --frozen --extra fem fingersim fem view reports/fem/plate-2000 reports/fem/band-7600 --reference reports/fem/volume-16000 --out reports/fem/fine-check.html
uv run --frozen --extra fem fingersim fem converge reports/fem/plate-2000 reports/fem/volume-16000 --out reports/fem/fine-check.json
```

面内分割の異なるバッチも一画面に入れる場合は、`view` の引数に各シェルのバッチを並べ、対応する全立体の `--reference` を繰り返す。すべての試行に参照解がある画面は、最初から破線を重ねて表示する。今回の精細モデルは荷重伝達の照合に合格し、圧力・面積の分布は許容差を超えたため、最後の `converge` の終了コードは 1 となる。

### 接触面の選び方と収束失敗を調べる

前項と同じ `$caseArgs` で主面だけを入れ替えて比較する。積分面によって行列の組立は変わる。出力する力・符号付き滑りは腱鞘側を基準にそろえ、面積と圧力は実際の積分面で評価する。

```powershell
uv run --frozen --extra fem fingersim fem run @caseArgs --pulley-primary tendon --out reports/fem/from-tendon
uv run --frozen --extra fem fingersim fem converge reports/fem/plate-2000 reports/fem/from-tendon --out reports/fem/primary.json
uv run --frozen --extra fem fingersim fem run @caseArgs --pulley-primary tendon --dt 0.0005 --steps 192 --out reports/fem/from-tendon-192
uv run --frozen --extra fem fingersim fem run @caseArgs --pulley-primary tendon --dt 0.00025 --steps 384 --out reports/fem/from-tendon-384
uv run --frozen --extra fem fingersim fem converge reports/fem/from-tendon reports/fem/from-tendon-192 reports/fem/from-tendon-384 --out reports/fem/tendon-time.json
uv run --frozen --extra fem fingersim fem run @caseArgs --pulley-primary tendon --dt 0.0005 --steps 192 --solid-layers 8 --out reports/fem/from-tendon-hex8
uv run --frozen --extra fem fingersim fem view reports/fem/from-tendon-192 --reference reports/fem/from-tendon-hex8 --out reports/fem/tendon-check.html
uv run --frozen --extra fem fingersim fem converge reports/fem/from-tendon-192 reports/fem/from-tendon-hex8 --out reports/fem/tendon-check.json
uv run --frozen --extra fem fingersim fem run @caseArgs --pulley-primary tendon --dt 0.00025 --steps 384 --solid-layers 8 --out reports/fem/from-tendon-hex8-384
uv run --frozen --extra fem fingersim fem converge reports/fem/from-tendon-384 reports/fem/from-tendon-hex8-384 --out reports/fem/tendon-check-384.json
uv run --frozen --extra fem fingersim fem converge reports/fem/from-tendon-hex8 reports/fem/from-tendon-hex8-384 --out reports/fem/tendon-hex8-time.json
uv run --frozen --extra fem fingersim fem run @caseArgs --dt 0.0005 --steps 192 --out reports/fem/edge-test
uv run --frozen --extra fem python tools/trace-fem-edges.py reports/fem/edge-test --out reports/fem/edges.csv
```

最後の 2 コマンドは、今回 0.5 ms 刻みで生じた不合格の再現と調査用である。[診断スクリプト](../../tools/trace-fem-edges.py)は単独の F09、全シェル、腱鞘主面、接触反復だけが許容外の記録を対象にする。許容値を超えた正のめり込みの位置を双一次曲面と法線から復元する。元の入力、解と合否は変更しない。

### 材料の回帰試験と速度の参考測定

```powershell
# 入力だけを作り、確認した後で実行
uv run --frozen --extra fem fingersim fem prepare F01 --variant shell-extension --level 0 --out reports/fem/example
uv run --frozen --extra fem fingersim fem solve reports/fem/example --solver wsl --fields

# M0・M1 の計 75 条件
uv run --frozen --extra fem fingersim fem run all --vreg 0.05 --out reports/fem/full --threads 1 --fields

# 保存したログと XPLT を再検査。ソルバの再起動は不要
uv run --frozen --extra fem fingersim fem inspect reports/fem/full --fields

# 二つの合格済みバッチを比較
uv run --frozen --extra fem fingersim fem compare reports/fem/local-v1 reports/fem/remote-v1 --out reports/fem/diff.json
```

| 指定 | 内容 |
|---|---|
| `M0` または `F01` | シェルとソリッド、圧縮・無負荷・引張・横向き線維・基質だけの 10 条件 × 3 |
| `M1` | F02 曲げ、F03 慣性、F04 片面接触、F05 摩擦、F06 圧縮の 15 条件 × 3 |
| `--level 0 / 1 / 2 / all` | 面内 10×2、20×4、40×8。ソリッドの厚さ方向は 2、4、8 層。省略時は all |
| `probes` | 保持増分のない引張と、同じ節点向きの下面接触。`--solver wsl` の標準版と `--solver wsl-contact` の修正版を比較 |
| `speed` | `press` 押し込み、`glide` 一方向、`reverse` 折り返し、`sliding` 余弦波の往復。刻みは秒。物理時間は刻み × 増分数 |
| `--threads`, `--timeout` | 1 試行あたりの OpenMP/MKL スレッド数とソルバの制限秒数。`run` は通常 1 スレッド、`study` は 4。F09 を含むと 3,600 秒、他は 180 秒 |
| `--fields` | 生の XPLT と検査用 CSV に加え、HDF5 を保存する |

```powershell
# 適用限界の再現。終了コード 1 も結果として残す
uv run --frozen fingersim fem run probes --level 0 --out reports/fem/check-limits
uv run --frozen fingersim fem run speed --variant glide --steps 96 --dt 0.001 --out reports/fem/glide

# 長時間の実時間性試験。既存のバッチを再集計するときは --collect-only を付ける
uv run --frozen fingersim fem benchmark reports/fem/bench --out reports/fem/bench.csv
uv run --frozen fingersim fem benchmark reports/fem/stability --vreg 0.05 --goal stability --out reports/fem/stability.csv
```

終了コードは 0 が要求した検査の合格、1 が求解失敗・判定不合格・比較不一致、2 が入力または実行環境のエラー。ベンチマークの `--goal stability` は 87 試行の求解と検算がすべて成功すれば 0。実時間比も出力する。既定の `--goal realtime` は全試行で起動込み実時間比 1 以上も要求する。M0・M1 の全 75 条件については `report.json` の `full_m0_m1` と `ok` を確認する。F07〜F09 は `contact` として独立に実行する。

## 3. 出力の読み方

- バッチ直下の `batch.json` は試行一覧、`execution.json` は逐次実行時間、`report.json` は全体と試行間の判定。試行ごとの `case.json` と `input/model.feb` に条件・入力ハッシュを保存する。
- `raw/console.txt`、`raw/solve.log`、`raw/solve.xplt` は一次出力。`worker.json` に実行ファイル、出力ハッシュ、終了コード、プロセス秒数、Linux でのピーク RSS、`launch.json` に起動・ファイル受け渡し込みの秒数を記録する。
- `results/checks.json` は各検査の誤差と許容値、`results/series.csv` は成立増分ごとの横持ち時系列。F01 では `equilibrium_sample=1` が保持値、F03 の `steady_sample=1` が評価区間。準静的な `load_parameter` は秒を表さない。
- `results/fields.h5` には `/mesh/<部品名>` の座標・要素 ID・結合、`/surfaces/<面番号>`、`/fields/<変数名>/<番号>` を保存する。0 は全節点、1 以上は要素領域または接触面の番号。配列は増分、項目、成分の順。N、mm、s、t、MPa を維持し、`contact gap` は FEBio の生の符号（正がめり込み）で保存する。テンソルは xx, yy, zz, xy, yz, xz。外挿された表裏応力と要素平均を区別する。
- F09 では `/derived/<部品名>/axial_cauchy_MPa` と `material_line_strain` に要素ごとの軸応力と材料線の工学ひずみを保存する。配列軸はシェルが時刻・行・列、HEX8 が時刻・層・行・列。立体の厚さ方向の第 0 層は下面側。表示のために厚み平均しても、HDF5 には各層の値が残る。
- CLI は CSV や HDF5 を再入力せず、入力ハッシュ、一次ファイルのハッシュ、終了ログ、全増分、節点・要素・面の対応、数値の有限性を再検査する。`failed` や `rejected` は最終の材料評価から除く。中断された試行は別の出力先で再実行する。

## 4. 別 PC のワーカーを使う場合

実測の転送は SSH と SFTP/SCP で行った。常駐 API を立てず、同じ入力デッキを使う。異なる OS で三角関数を含む履歴を生成すると、浮動小数点の末尾だけでもハッシュが異なることがある。入力を作った側で最後の `inspect` を行う。

1. 手元で `prepare` したディレクトリと [worker.py](../../src/fingersim/fem/worker.py) を配置する。転送先は専用の新規ディレクトリにする。
2. 実行先で `TMPDIR` を作業領域内の既存の一時用ディレクトリに設定する。試行ごとに `python3 worker.py <試行ディレクトリ> <solver/run の絶対パス> 1 180` を起動する。実行する入力は自身で生成・確認したものに限る。
3. `worker.json` と `raw/` を対応する手元の試行へ戻す。起動にかかった秒数を含むベンチマークには、ワーカー呼び出し前後を計測した `launch.json` も必要。通常の `inspect` では任意。
4. `inspect` と `compare` で照合する。`fem compare <手元> <外部> --history --out <新規.json>` は一次出力を再検査し、時刻ごとの各観測量と、非接触による未定義区間も比較する。比較の絶対許容値は各出力単位で 1e-7、相対許容値は 1e-4。これは同一入力の再計算用で、生体の妥当性基準とは別に使う。

### 一括転送用の入力を作る場合

手元で `uv run --frozen fingersim fem study reports/fem/remote-input --prepare-only` を実行する。拡張試験には `--extended` も指定する。生成したディレクトリ全体と `src/fingersim/fem/worker.py` を計算機の新規作業ディレクトリへ転送する。計算機にはソルバと Python 3.10 以降があればよい。Python の外部パッケージは使わない。

```bash
# 計算機側の専用プロジェクトディレクトリから。solver-contact は修正版へのリンク
mkdir -p tmp
TMPDIR="$PWD/tmp" python3 worker.py --batch remote-input "$PWD/solver-contact/run" 4 3600
```

`--batch` は `study-input.json` または通常の `batch.json` を読み、入力のハッシュと既存の出力を全件確認してから順番に計算する。個々のソルバの終了コードと所要時間を保存する。途中で求解が失敗した場合も残りの条件を処理し、最後に 1 を返す。実行済みのディレクトリを再利用しない。

結果ディレクトリを手元の別名のディレクトリへ戻し、`uv run --frozen --extra fem fingersim fem study reports/fem/remote-result --collect-only --fields` で検算する。拡張試験はここでも `--extended` を指定する。通常のバッチは `fem inspect` を使う。ソルバの終了コードと、計算された値の合否は別に扱う。
