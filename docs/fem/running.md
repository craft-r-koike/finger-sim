# FEBio 材料・接触試験の実行手順

M0・M1 の材料試験と、同一シェルへの両面接触、動摩擦、二本の腱と腱鞘の連成を扱う。試験片は合成形状である。[接触修正版の検証結果](contact.md)・[標準版の初回測定](results.md)。既存の MuJoCo サーバを起動する必要はない。

## 1. 環境

今回の開発 PC には WSL の Ubuntu に FEBio 4.13.0 と MKL PARDISO を導入した。Windows 側の Python から起動できる。WSL 内の実体は `~/.local/opt/fingersim/febio-4.13/bin/febio4`、起動用スクリプトは同ディレクトリの一つ上の `run` と、それを指す `~/.local/bin/febio4`。プロジェクトの仮想環境を再作成してもソルバは残る。

F07〜F09 と `--vreg` を指定した試験には **このプロジェクトの修正版**を使う。標準版を上書きせず、Windows の `--solver wsl-contact` で `~/.local/opt/fingersim/febio-4.13-contact-r5/run` を呼び出す。Linux では実行ファイル名 `febio4-contact` または起動スクリプトの絶対パスを指定する。`--solver` を省略すると、修正版の必要な試験は `FEBIO4_CONTACT`、PATH、Windows では上記の WSL の順に選ぶ。標準版では修正版専用の接触入力と出力項目を解釈できない。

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
