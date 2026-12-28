# PIP 再検証の再現手順

[対象と結果](pip-refinement.md)・[力学モデルと検査](pip-methods.md)・[外縁、停止部と付着解除の検査](pip-controls.md)・[通常の PIP 実行](running.md#pip)。以下の例はリポジトリのルートで Bash を使う。求解だけ Linux x86-64 の別の計算機に移す場合、入力を生成した側で集計する。入力フォルダは計算専用の新しいパスにする。過去の入力と求解済みの出力を別の試行に流用しない。

## 準備

```bash
uv sync --frozen --extra fem
py="$PWD/.venv/bin/python"
runner="$PWD/src/fingersim/fem/worker.py"
run="$PWD/reports/fem/check-pip"
mkdir -p "$run"
```

局所面圧・支持層の追加パラメータを読める FEBio 4.13.0 を構築する。ビルド用の作業先は空白を含まない絶対パスで、新しく作る。入力と結果を検査する計算機にも C++17 のコンパイラーが必要。再積分と主面内の法線貫入の検査は、このプロジェクトに含まれるソースから小さな共有ライブラリを一時ディレクトリに構築する。

```bash
bash tools/build-febio-linux.sh "$run/build" --pip
solver="$run/build/solver/run"
"$solver" -info
```

`--pip` の共通部分 `--section` は R5、主面積分、格子点、区間積分の差分と検査用ハッシュを順に適用する。各変更は入力のフラグで選択する。初回の R5 のみの比較は別の新規ディレクトリで `--contact` を使う。既存の R5 実行ファイルは追加フラグを認識しない。[ソルバの構築](../../tools/build-febio-linux.sh)と[計算機を分ける手順](running.md)を参照。ログの宣言、入力、登録情報、実行ファイルとライブラリの記録、一次出力の SHA-256 も確認する。

追加差分は次の 2 系統。単独の系統だけ調べるには、構築時の `--pip` を各列の該当するオプションで置き換える。右に行くほど左側の差分をすべて含む。`--pip` は両系統を含む。実際の計算記録には歴代の専用ビルドのハッシュも残している。

| 共通 | 1 | 2 | 3 |
|---|---|---|---|
| `--section` | `--paired` 両向きの積分 | `--variation` 移動境界の微分 | `--precision` 変位の丸め残差の保存 |
| `--section` | `--compression` 支持層の体積項 | `--distortion` 支持層の等容項 | |

この 2 系統は、対応する入力パラメータを指定しない限り対照条件の式を使う。[シェルの積分則と閉曲面の対照](#シェルの積分則と閉曲面の内外を切り分ける)は R5 から分岐した専用ビルドを使う。ソルバを替えて再計算すると、自動刻み、出力の最下位桁、失敗する増分が変わる可能性がある。

## 全体の実験

| 試験群 | 件数 | 主な対照 |
|---|---:|---|
| `insertion` | 62 | 要素形式、停止縁での拘束、厚み分割、面内分割 |
| `pressure` | 67 | 固定積分点、法線係数、主面形状、元のモデルとの対比 |
| `refinement` | 129 | 上の 2 群を合わせたもの |
| `sections` | 53 | 区間積分とその分割・荷重・角度刻み・係数の感度 |
| `support` | 65 | 縁、面、弾性層の支持、層数、弾性率 |
| `profiles` | 19 | FDS の縁、FDP と A3 の分割、同一の法線剛性 |
| `thickness` | 20 | 等間隔 2・4・8・16 層の立体 |
| `grids` | 12 | 面内細分の共通節点で初期位置を保持する対照 |
| `grading` | 18 | 等間隔と表面近くを細分した 4・8・16 層 |
| `edges` | 9 | FDS 自由縁の分割・形状と接触係数の組み合わせ |
| `mounts` | 8 | 自動刻みが入るときの骨と付着部の規定変位の補間 |
| `directions` | 4 | 主面を交換した場合の公称剛性の対照 |
| `fitting` | 15 | 骨面に対する支持底面の適合精度 |
| `enthesis` | 54 | 弾性率分布、中央索側と骨側の材料、組織と支持層の層数 |
| `widths` | 10 | FDP 幅方向、基準の両面の保持と解析形状 |
| `paired` | 10 | 掌側の軟部接触で両面から積分する対照 |
| `recess` | 29 | 停止縁の近位壁の形状 |
| `variation` | 12 | 残差を保ち、面内と移動境界の線形化を変える |
| `compression` | 30 | 支持層の体積圧縮と壁形状 |
| `volar_layers` | 5 | 掌側全組織 2〜32 層 |
| `lengths` | 10 | FDP の長手方向と幅方向の分割 |
| `distortion` | 30 | 支持層の等容項と圧縮項 |
| `precision` | 4 | 両面積分で同じ力学条件の変位に丸め残差の出力を追加 |
| `volar_grading` | 8 | 掌側の等間隔・非等間隔をそれぞれ 4→8→16→32 層で比較 |
| `dorsal_layers` | 20 | 背側の 3 支持条件、面での支持 2 条件は非等間隔も含め各 4→8→16→32 層 |
| `attachment_controls` | 12 | 全付着と 3 種類の付着解除で補正した接触を使い、2・4・8 層の立体で荷重移動を調べる |
| `fds_margin` | 5 | FDS 接触側の外縁を細分し、停止位置を CT 表面に登録した立体 |
| `precision_controls` | 10 | 厚さ・接触係数の対照と変位の丸め残差の保存 |
| `paired_layers` | 5 | 掌側の両面積分、厚さ 2・4・8・16・32 層 |
| `paired_margin` | 5 | 両面積分と FDS 停止点の骨面への再登録、幅の外縁 1・2・4・8・16 |
| `footprint_layers` | 15 | 背側の固定・面支持・弾性支持の 5 通りを 16→32→64 層で比較 |
| `fdp_length` | 3 | FDP の長手方向だけ 4→8→16 倍、幅と線維方向は固定 |
| `paired_steps` | 15 | 両面積分で、厚さ 2・4・8・16・32 層と角度刻み 2°・1°・0.5° を組み合わせる |
| `section_components` | 12 | FDP の基準面と厚さベクトルを独立に変更し、幅 80・160・320 列で比較 |

試験群の登録数には過去の対照、重複と未完了を含む。下の構築例は全計画で、重複を除くと 469 試行。同一の入力は一度だけ解き、試験群ごとに比較する。段階別には `--paired-steps` が 463、`--fdp-length` が 453、`--footprint-layers` が 452、`--paired-margin` が 447、`--paired-layers` が 443、`--precision-controls` が 441、`--fds-margin` が 437、`--attachment-controls` が 433、`--dorsal-layers` が 424、`--volar-grading` が 419、`--precision` が 418、`--distortion` が 416、`--lengths` が `volar_layers` を含む 396、`--compression` 388、`--variation` 368、`--recess` 358、`--paired` 336、`--widths` 328、`--enthesis` 324、`--fitting` 275、`--directions` 265。表の途中までの試験群を用意するときは `--mounts` で 264、`--edges` で 259、`--graded` で 255、`--extended` で 246、オプションなしで 235 試行になる。

```bash
all="$run/union"
result="$run/results"
"$py" tools/prepare-pip-refinement.py "$all" --section-components
python3 "$runner" --batch "$all" "$solver" 2 86400
"$py" tools/prepare-pip-refinement.py "$all" --collect --out "$result"
```

各群の集計がそろった後、[入力を重複させない集計表](../../tools/export-pip-refinement.py)を作る。群別の入力名、ハッシュ、比較の組、P95 の許容値と最大差の位置、三段階の判定を検査する。試験群を個別に指定したとき、含まれなかった群は `manifest.json` の `absent` に残る。

```bash
"$py" tools/export-pip-refinement.py "$result"/*/ --out "$run/evidence"
```

集計の `motion.csv` は `pressure.csv` と同じ条件 ID を使う。滑走・変形・張力などの最大差の姿勢では、両条件での値と差（B − A）を残す。`second_minus_first_at_*_p95_peak` は、各接触対の面圧差が最大の姿勢における、その行の量の変化。接触対や値がない場合は空欄とする。各量の許容値は `limit`。圧力自体は `pressure.csv` を参照する。ソルバが自動で追加した姿勢や途中で止まった試行は、この表の比較に含めない。単独検査で棄却した入力を含む行には `inputs_accepted=False` が付く。試験群での診断扱いは `pairs.csv` の `diagnostic_suites` で確認する。

求解の引数末尾はスレッド数と試行ごとの上限秒数。例は逐次実行になる。分割して実行する場合は、ワーカーを `--batch` なしで各試行フォルダに対して呼ぶ。対応するフォルダに `worker.json` と `raw/` を保持し、一次出力を変更しない。すべての試行でワーカーの処理が終わった後に集計する。増分が収束しないときでも `worker.json` の記録があれば、最後に保存できた状態と終了理由を確認できる。終了コードが 1 でも、試験群の単独不合格や比較不合格によるものか、予期しないエラーなのかを必ず確認する。

単独の試験群は `fingersim fem pip-study` でも実行できる。統合済みの求解から一群だけ切り出す場合、次の例は入力と一次出力のハッシュを調べ、同じファイルシステムではハードリンクで再利用する。集計済みの表を読み戻さず、毎回 XPLT とログを開く。

```bash
"$py" tools/prepare-pip-refinement.py "$all" --separate refinement --out "$run/group"
.venv/bin/fingersim fem pip-study "$run/group" --collect-only --out "$run/group-results"
```

各群の `trials.csv`・`differences.csv`・`p02.json`・`pip.html` に加え、`normal-bounds.csv` で全保存状態における法線貫入の上下限、`work-components.csv` で仕事収支の内訳を確認する。各試験群の成功を M2 全体の合格とはみなさない。

指定した解の全表面と接触面ごとの荷重を出す場合は、次のように試行名または ID を渡す。一次出力が揃った試行だけを選べる。

```bash
"$py" tools/prepare-pip-refinement.py "$all" --view dorsal_four_fine dorsal_eight_fine \
    dorsal_two_medium dorsal_two_fine --out "$run/dorsal.html"
```

「局所面圧を透視」を選び、接触相手を指定して「照合との差が最大の姿勢」に移動する。「同じ区画で面圧・荷重・接触面積を比べる」では、等しい材料区画で荷重と接触面積を別々に集計する。この区画の値は診断用で、各面を使った P95 の判定は変わらない。

`pip.html` はブラウザーで直接開ける。「局所面圧を透視」で接触の組を選び、比較対象に同じ面内分割の立体を指定する。「照合との差が最大の姿勢」で共通角度における最大絶対差へ移動する。「P95 の面を追う」は順位を担う面を姿勢ごとに選び直す。同じ材料区画を追跡するには面番号を固定する。力は mN、現在の接触面積は mm²、圧力は MPa。色は各面の積分荷重を接触面積で割った値であり、接触している要素を塗る。要素内の接触範囲や点別の圧力は下記の比較画面で確認する。異なる主面の対応や離隔時の圧力を推定しない。

### 全体の面圧と立体の結果を一緒に読む

同じ試行を重複なしで一覧にし、接触対ごとに屈曲・伸展の差をグラフで開く。以下は、両面積分の厚さ系列と 64 層までの背側の例。作成済みの群を追加するには `--study` を繰り返す。タイトルの後に群のフォルダを渡す。追加の図や立体は `--guide` に区分・見出し・説明・参照先の順に渡す。参照先は出力 HTML の親ディレクトリ以下に置く。

```bash
"$py" tools/render-pip-index.py \
    --study "掌側・厚さの分割" "$result/paired_layers" \
    --study "背側・厚さと支持" "$result/footprint_layers" \
    --series "$all" --out "$run/index.html"
```

- `--series` は試行 ID のディレクトリ群を含む親を指定する。別々に求解している場合は繰り返し指定できる。入力と XPLT の署名、指定姿勢の順序、P95 の符号付き差・最大差の姿勢での荷重と面積・片側接触数を比較記録と照合する。自動的に挿入された途中の姿勢、予荷重途中の試行や棄却値は曲線に足さない。指定を省略すると面圧差だけを表示する。
- `面圧差が最大の姿勢` で接触対ごとの最大絶対差へ戻る。線上をたどるか、スライダーにフォーカスして左右キーを使う。`面圧 P95`、`法線荷重`、`接触面積` を切り替えても姿勢は保つ。法線荷重と接触面積は主面全体の合計。両者の比は平均面圧で、判定に用いる面圧 P95 とは異なる。
- `面圧差の内訳` は両条件で P95、荷重、面積が正の姿勢で表示する。$p=(F/A)q$ と置き、対数差 $\Delta\ln F,-\Delta\ln A,\Delta\ln q$ それぞれに $\Delta p/\Delta\ln p$ を掛けて MPa に戻す。P95 が等しければ倍率はその P95。合計は後の試行から前を引いた差に一致する。「分布」は順位を担う面の交代も含む。荷重と面積を独立に加えて解き直した結果とは区別する。`選択した接触対を CSV で保存` は非接触を含む指定姿勢全体を出力し、未定義の内訳を空欄にする。この機能には `--series` が必要。
- `--tables-only` を加えると各群への移動先が比較表になり、立体用の `pip.html` を同梱せずに読める。曲線・単独検査・合否はどちらでも同一。試験群や図へのリンクも使う場合はフォルダの相対位置を保つ。

### 同じ姿勢の滑走と力を面圧に照らす

`--series` を付けた一覧の面圧グラフの下で、掌側なら両枝と FDP の滑走、FDP と A3 の滑走、A3 の伸び、FDP の断面張力、保持トルクを選べる。背側なら中央索の張力と線維ひずみ、両側索の張力と背掌座標、保持トルク。姿勢は上の面圧表示と連動する。面圧差および選択項目の差が最大の姿勢に移るボタンがある。`差と許容値` は絶対差、項目行の数値は B − A の符号付き差。右端は往復の比較で、位置は mm、他の項目は曲線差の百分率。許容値は項目ごとの相対・絶対許容値から選ぶ。全項目でその曲線差を一律 5% と比較することはしない。

元の試行の `series.csv` と `p02.json` を使い、両条件に共通する指定姿勢の屈曲・伸展と順序を検査する。非接触のため面圧を比較できない姿勢も含めて値がそろうこと、滑走が 0 から始まり逆行しないことを確認する。判定に使った[項目ごとの基準](../../src/fingersim/fem/pip/comparison.py)で、全姿勢の符号付き差、最大値と姿勢、基準値、許容値、合否が一致しない場合は出力を止める。CSV には各姿勢・項目を 1 行ずつ、P95 とともに保存する。線維ひずみは CSV で無次元、グラフで百分率。片方だけ接触している姿勢では、非接触側の P95 を空欄にする。

### 付着縁での変形と評価位置を同じ画面で見る

中央索の立体については、`--insertion` に、2 試行の領域表とその比較表の計 3 ファイルを渡す。全体計算で単独検査を通り、固定方法・荷重・材料を保った一因子の組であることを検査する。表と試行の ID、XPLT の署名、姿勢・増分、軸応力、せん断応力、体積比、ひずみエネルギー密度の極値を照合し、予荷重を終えた屈曲 0° から復路までを表示する。

下の `pip_source_path` 関数を定義し、前節の `footprint_layers` を集計してから、次を実行する。全厚固定、直接の面支持、弾性支持の等間隔分割と、両面支持条件で表層を細分した計 5 系列。各 16→32→64 層と、64 層で厚さ方向の配置だけを変更した比較を加えて 12 組。ここでは背側のみの一覧を作る。

```bash
dir="$run/insertion"
mkdir "$dir"
insert=()
pip_insertion_pair() {
    local u="$1" v="$2" axis="$3" path="$dir/$1-$2.csv"
    "$py" tools/check-pip-localization.py \
        "$(pip_source_path footprint_layers "$u")" "$(pip_source_path footprint_layers "$v")" \
        --fields "$dir/$u.csv" "$dir/$v.csv" --axis "$axis" --out "$path" || return 1
    insert+=(--insertion "$dir/$u.csv" "$dir/$v.csv" "$path")
}
for stem in dorsal_section4 dorsal_{footprint,bond}_section4{,_graded}; do
    for n in sixteen thirty_two sixty_four; do
        key="${stem}_$n"
        "$py" tools/check-pip-concentration.py "$(pip_source_path footprint_layers "$key")" \
            --fields --out "$dir/$key.csv" || exit 1
    done
    pip_insertion_pair "${stem}_thirty_two" "${stem}_sixty_four" solid_layers || exit 1
    pip_insertion_pair "${stem}_sixteen" "${stem}_thirty_two" solid_layers || exit 1
done
for stem in dorsal_{footprint,bond}_section4; do
    pip_insertion_pair "${stem}_sixty_four" "${stem}_graded_sixty_four" layer_spacing || exit 1
done
"$py" tools/render-pip-index.py --study "背側・厚さと支持" "$result/footprint_layers" \
    --series "$all" "${insert[@]}" --out "$run/central-index.html"
```

「差が最大の姿勢」は往復の中で A と B の差の絶対値が最大となる姿勢に移動する。「折り返し」は最大屈曲時。表の「変形 A・B の評価点」は B の全評価点で A の変位勾配から応力を求め、極値を探し直した結果を示す。「B の極値点・変形 A」は B の解で極値を取った 1 点だけを A で調べる。CSV にはこの 2 種の照合と両方の領域平均軸応力が入る。これらの検査で P02 の判定は変更しない。

### 閲覧用 ZIP を作る

```bash
"$py" tools/pack-pip-index.py "$run/index.html" --out "$run/PIP-M2.zip"
```

[梱包ツール](../../tools/pack-pip-index.py)は一覧の相対リンクと各ページが使うローカルのファイルをたどり、作成後に ZIP から全ファイルを読み直して SHA-256 を照合する。`--tables-only` を付けた一覧も同様に梱包できる。展開したディレクトリの `index.html` から読む。入力や XPLT 一式を保管する用途には向かない。

## 局所の再現試験

以下の関数で公開名を入力の ID に戻す。例の親は `dorsal_fine`（停止した当初の細分割シェル）と `dorsal_two_fine`（細分割 2 層立体）。停止角度や履歴が変わった場合、その場で求解した親から再び局所入力を作る。局所試験は親のハッシュと照合される。

```bash
pip_source_path() {
    "$py" - "$all" "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
root, suite, name = sys.argv[1:]
print(Path(root) / json.loads((Path(root) / "pip-groups.json").read_text())[suite]["cases"][name])
PY
}
shell=$(pip_source_path refinement dorsal_fine)
solid=$(pip_source_path refinement dorsal_two_fine)
cut=tools/check-pip-insertion.py
for mode in observed rigid global
do
    model="$run/replay-$mode"
    "$py" "$cut" "$shell" "$model" --replay "$mode"
    python3 "$runner" --batch "$model" "$solver" 1 28800
    "$py" "$cut" "$shell" "$model" --replay "$mode" --collect "$model.csv"
    "$py" "$cut" "$shell" "$model" --replay "$mode" --energy-path "$model-energy.csv"
done
"$py" "$cut" "$solid" "$run/short"
python3 "$runner" --batch "$run/short" "$solver" 1 28800
"$py" "$cut" "$solid" "$run/short" --collect "$run/short.csv"
"$py" "$cut" "$solid" "$run/short" --energy-path "$run/short-energy.csv"
```

上の求解後、停止直前までの 3 種類の両端変位と、立体から取った 30° までの両端変位で、補間するひずみ成分を独立に変える。内部節点は NumPy と SciPy で解き、2 条件の節点位置・反力は FEBio の一次出力と照合する。

```bash
for mode in observed rigid global
do
    "$py" tools/check-pip-projection.py "$shell" "$run/replay-$mode" --source "$mode" \
        --out "$run/projection-$mode.csv"
done
"$py" tools/check-pip-projection.py "$solid" "$run/short" --source short --out "$run/projection-short.csv" || {
    [ "$?" = 1 ] && test -s "$run/projection-short.csv" || exit 2
}
```

短い試験は 17° に不一致があり終了コード 1。次に保存状態の近傍で力を釣り合わせ、剛性の符号を検査する。元の 17° の不安定解は除外しない。この解を含む 2 回の検査も終了コード 1 となる。各 CSV の不一致箇所を必ず確認する。

```bash
for mode in observed rigid global
do
    "$py" tools/check-pip-stability.py "$shell" "$run/replay-$mode" --source "$mode" \
        --out "$run/stability-$mode"
done
"$py" tools/check-pip-stability.py "$solid" "$run/short" --source short --out "$run/stability-short" || {
    [ "$?" = 1 ] && test -s "$run/stability-short/approach.csv" || exit 2
}
"$py" tools/check-pip-branch.py "$solid" "$run/branch"
python3 "$runner" --batch "$run/branch" "$solver" 1 28800
"$py" tools/check-pip-branch.py "$solid" "$run/branch" --original "$run/short" --collect "$run/branch.csv" || {
    [ "$?" = 1 ] && test -s "$run/branch.csv" || exit 2
}
```

`--cycle --cells 32`、`64`、`96` を入力生成と集計の両方に付けると 90° 往復になる。32 列の EAS と ANS は途中で止まるため、集計時は `--failures "$run/cut32-failures.json"` も指定する。正常な試行だけを CSV、未完了を別の JSON に書き、未完了があれば終了コード 1 になる。往復できなかった試行には欠測した角度を補わない。

局所で支持条件を変える試験は `tools/check-pip-layer.py`。入力生成と集計に同じ `--suite` を指定する。全体の弾性層付き試行との境界条件の違いは[方法](pip-methods.md#固定条件と付着面の形)を参照。

```bash
for suite in fixed elastic modulus bond length mesh
do
    model="$run/layer-$suite"
    "$py" tools/check-pip-layer.py "$solid" "$model" --suite "$suite"
    python3 "$runner" --batch "$model" "$solver" 1 28800
    "$py" tools/check-pip-layer.py "$solid" "$model" --suite "$suite" --collect "$model.csv"
done
```

親の支持を維持する場合、支持の異なる全体解を個別に指定する。列数は最細分割に換算した長手方向の分割数で、32 列なら粗い親では 8 列を使う。次の例では各親につき 3 か所の切断面と腱の厚み 3 分割を組み合わせる。

```bash
for name in dorsal_footprint_section4_two{,_medium} dorsal_bond_section4_two{,_medium}
do
    parent=$(pip_source_path support "$name")
    model="$run/matched-$name"
    "$py" tools/check-pip-layer.py "$parent" "$model" --matched 32 64 96
    python3 "$runner" --batch "$model" "$solver" 1 28800
    "$py" tools/check-pip-layer.py "$parent" "$model" --matched 32 64 96 --collect "$model.csv"
done
"$py" tools/summarize-pip-refinement.py --matched "$run"/matched-*.csv --out "$run/cut-checks"
```

### シェルの積分則と閉曲面の内外を切り分ける

背側のシェルに限る対照実験。ここでは R5 の積分則を XML 読み込み側で G4 と G16 に分ける。要素内の材料積分は同じ。`--contact16` では [FEModelBuilder の四角形面の既定値](../../tools/febio-4.13-contact16.patch)だけが変わる。`--contact-points` は使わない。ビルド先のパスの違いを残さないよう、G4 の実行環境を新しい場所に複製し、G16 の読み込みライブラリとその差分・検査用ハッシュだけを入れる。

```bash
pair="$run/shell-rule"
mkdir "$pair"
bash tools/build-febio-linux.sh "$pair/src4" --contact
bash tools/build-febio-linux.sh "$pair/src16" --contact16
pip_copy_rule() {
    local a="$1" b="$2" out="$3"
    test ! -e "$out" && cp -R "$a/solver" "$out" || return 1
    cp "$b/solver/lib/libfebioxml.so" "$out/lib/" || return 1
    cp "$b"/solver/febio-4.13-contact16.{patch,sha256} "$out/" || return 1
    (cd "$out" && sha256sum bin/febio4 lib/*.so > SHA256SUMS)
}
pip_copy_rule "$pair/src4" "$pair/src16" "$pair/g16" || exit 1
pip_shell_trial() {
    local folder="$1" binary="$2"
    shift 2
    .venv/bin/fingersim fem prepare P01 --level 2 --out "$folder" "$@" || return 1
    python3 "$runner" "$folder"/P01-* "$binary" 2 27000
}
pip_shell_trial "$pair/p4" "$pair/src4/solver/run" || exit 1
pip_shell_trial "$pair/p16" "$pair/g16/run" || exit 1
p4=("$pair"/p4/P01-*)
p16=("$pair"/p16/P01-*)
for n in 4 16
do
    left="$p4" right="$p16"
    if [[ $n == 16 ]]; then left="$p16" right="$p4"; fi
    model="$pair/local$n"
    "$py" tools/check-pip-insertion.py "$left" "$model" --replay observed --common-with "$right"
    python3 "$runner" --batch "$model" "$solver" 1 28800
done
"$py" tools/check-pip-shell-loading.py "$p4" "$p16" \
    --replays "$pair/local4" "$pair/local16" --out "$pair/diagnostic"
```

親が負のヤコビアンを記録して停止した場合に限り、共通の載荷列を診断に使う。入力、実行環境、平衡ログ、XPLT の記録時刻を照合し、不一致があった時刻以降は切り出さない。遠位 32 列に共通区間で接触荷重があれば再現試験を拒否する。`loading.csv` は両方の全記録、`projection.csv` は正の射影があった積分点、`rule.csv` は最終姿勢の荷重面での積分則照合、`replay.csv` は共通区間での対照。`projection.csv` の `actual_rule` が偽の場合は変形を固定して積分則を入れ替えた結果で、`face_load_N` は元の面の荷重を表す。

### 基節骨との接触を残して中央索を切り出す

両端に与える変位を 2、4、8、16 層の全体モデルから取り、その間の層数を変えて再求解する。各親と同じ分割の局所モデルは自動で作られる。全体の親は `thickness` の弾性支持。切断位置を変えるには `--spans short middle long` を作成時と収集時の両方に付ける。

```bash
window=tools/check-pip-window.py
for label in two four eight sixteen
do
    parent=$(pip_source_path thickness "dorsal_bond_section4_$label")
    case "$label" in
        two) grid=(4) ;;
        four) grid=(2 8 16) ;;
        eight) grid=(2 4 16) ;;
        sixteen) grid=(4 8) ;;
    esac
    model="$run/window-$label"
    "$py" "$window" "$parent" "$model" --layers "${grid[@]}"
    python3 "$runner" --batch "$model" "$solver" 1 28800
    "$py" "$window" "$parent" "$model" --layers "${grid[@]}" \
        --collect "$model.csv" --faces "$model.json"
done
"$py" tools/summarize-pip-window.py "$run"/window-*.csv --faces "$run"/window-*.json --out "$run/contact-checks"
```

`window-replay.csv` で同じ分割での親との一致、`window-differences.csv` と `window-trends.csv` で同じ端面変位に対する層数の差を確認する。`window-split.csv` の aa、ab、ba、bb で一文字目が両端の変位を与えた全体モデル、二文字目が接触域の局所モデルの層数。`at_peak` は親どうしの面圧差が最大の姿勢を示す。`--faces` で接触荷重と面積の明細を保存した場合、両方の親の運動を再現できた組を `window.json` に書き込む。

### ペナルティ倍率と端面運動の交差試験

厚さは 2 層のまま、局所での倍率だけを変更する。親の条件での再現試験も含まれる。単独検査を通過した全体モデルだけを親に使う。

```bash
for label in dorsal_section4_two dorsal_section4_soft dorsal_section4_stiff \
             dorsal_footprint_section4_two dorsal_footprint_section4_stiff
do
    parent=$(pip_source_path sections "$label")
    case "$label" in
        dorsal_section4_two) scale=(0.5 2 4 8) ;;
        dorsal_section4_soft) scale=(1 2) ;;
        dorsal_section4_stiff) scale=(1 0.5) ;;
        dorsal_footprint_section4_two) scale=(2 4 8) ;;
        dorsal_footprint_section4_stiff) scale=(1) ;;
    esac
    model="$run/penalty-$label"
    "$py" "$window" "$parent" "$model" --penalties "${scale[@]}"
    python3 "$runner" --batch "$model" "$solver" 1 28800
    "$py" "$window" "$parent" "$model" --penalties "${scale[@]}" \
        --collect "$model.csv" --faces "$model.json"
done
"$py" tools/summarize-pip-window.py "$run"/penalty-*.csv --axis penalty \
    --faces "$run"/penalty-*.json --out "$run/penalty-checks"
```

`accepted` は局所の単独検査、`reproduced` は親と同じ条件での再現性を示す。単独検査の棄却があれば、計算できた診断表を保存して終了コードを 1 とする。数値の読めない一次出力や親と無関係な入力は集計しない。

両試験の `window-load.csv` には、同一の端面運動で局所の条件だけを替えた全組合せの法線荷重、接触面積、面番号、P95 と[差の内訳](pip-methods.md#接触域全体を使った別の内訳)を保存する。非接触は圧力を空欄とし、内訳を計算しない。`*_log_slope` は各量の対数差を倍率または層数の対数差で割った 2 条件間の値で、収束次数の推定には使わない。表示画面の「基節骨との接触」→「両端の運動を揃えた試験」で比較条件を指定できる。

### 骨の三角形を細分する対照

中央索の面付着から得た両端運動を使う。三角形の平面内での分割と、同じ頂点数・接続での三次補間を両方解く。区間積分を組み込んだ FEBio を使う。補間量 0.5 を調べるときは、同じ分割の平面対照も残す。

```bash
label=dorsal_footprint_section4_two
parent=$(pip_source_path sections "$label")
ref="$run/penalty-$label"
for parts in 2 4 8
do
    for pn in 0 1
    do
        model="$run/bone-$parts-$pn"
        flags=(--parts "$parts" --pn "$pn")
        "$py" tools/check-pip-bone.py "$parent" "$model" "${flags[@]}"
        python3 "$runner" --batch "$model" "$solver" 1 54000
        "$py" tools/check-pip-bone.py "$parent" "$model" "${flags[@]}" --collect "$model.csv"
    done
done
"$py" tools/summarize-pip-bone.py "$ref.csv" "$run"/bone-*-*.csv --out "$run/bone-checks"
for model in "$ref" "$run"/bone-*-*/
do
    model=${model%/}
    [[ -f "$model.csv" ]] || continue
    "$py" tools/check-pip-contact-site.py "$parent" "$model" "$model.csv" \
        --plots f66 f77 f90 e66 --out "$run/site-${model##*/}"
done
"$py" tools/render-pip-sites.py "$run"/site-*/ --out "$run/sites.html"
```

### 幅、長手と厚さを単独で変える

下記の独立計算は Python と C++17 で行う。入力の親と端面履歴は直前の試験と共通。3 桁は順に厚さ方向、幅方向、長手方向の細分倍率で、111 が元の格子。基準の材料軸と法線剛性を継承する。比較する試験は新しいディレクトリに置く。診断用に 0.5 倍を含めているので、単独検査の棄却を返す場合がある。終了コードに加え、全姿勢の出力と検査記録の有無を確認する。

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for grid in 111 112 121 122 114 141 124 142 144 118 181 211 212 221 222 244 411 422
do
    out="$run/strip-$grid"
    "$py" tools/check-pip-strip.py "$parent" "$out" \
        --depth "${grid:0:1}" --width "${grid:1:1}" --length "${grid:2:1}" \
        --penalties 1 2 4 8 0.5 || {
            test -s "$out/audit.json" && test -s "$out/strip.csv" || exit 1
            echo "単独検査で棄却を含む $grid" >&2
        }
done
"$py" tools/summarize-pip-strip.py "$ref.csv" "$run"/strip-??? --out "$run/strip-checks"
```

三次補間の例では出力名を変え、全条件に同じ `--parts 4 --pn 1` などを加える。少数姿勢の試運転では `--poses f66 f90 e66` を付ける。その結果は全往復の集計には使えない。下記は[同じ時刻での仕事照合](pip-methods.md#自動細分で変わる端面仕事を分ける)を含む。

```bash
for parts in 2 4 8
do
    target="$run/pn$parts"
    for grid in 111 112 121 122
    do
        out="$target-$grid"
        "$py" tools/check-pip-strip.py "$parent" "$out" --parts "$parts" --pn 1 \
            --width "${grid:1:1}" --length "${grid:2:1}" --penalties 1 2 4 8 0.5 || {
                test -s "$out/audit.json" && test -s "$out/strip.csv" || exit 1
                echo "棄却例を含む $out" >&2
            }
    done
    controls=(--bone-controls "$run/bone-$parts-0.csv" "$run/bone-$parts-1.csv"
              --replay-work "$run/bone-$parts-1")
    "$py" tools/summarize-pip-strip.py "$ref.csv" "$target"-??? --parent "$parent" \
        "${controls[@]}" --out "$target-checks"
    "$py" tools/render-pip-strip.py data "$parent" "$ref.csv" --penalty "$target"-??? \
        "${controls[@]}" --out "$target.json"
done
```

元の誤差と合否は `strip-control.csv` の `original_max_abs` と `original_ok`、時刻による影響は `strip-work.csv`、独立に解き直した追加時刻は `strip-added.csv` で確認する。4 分割の 8 倍では `--replay-work` と `--parent` を外すと、全点の FEBio と指定点の独立計算で積算点が一致せず、仕事の照合で停止する。

### 圧縮応力を含めた接触の検査

上記の `"$parent"` と `"$run/strip-111"` を使う。[接触則と結果](pip-contact-patch.md#表面の圧縮応力と貫入を一緒に使うとどうなるか)の 41 往復と 4 件の部分試験。係数、主面の格子、厚さ、積分次数を一つずつ比較する。最後の集計では応力項がない対照を従来のペナルティ法と照合する。

```bash
trace="$run/trace"
pilot="$run/trace-pilot"
mkdir -p "$trace" "$pilot"
trace_case() {
    local dest="$1"
    shift
    "$py" tools/check-pip-trace.py "$parent" "$dest" "$@" || return 1
}
for grid in 111 211 411 112 114 118 121 141 181 122 222 144
do
    shape=(--depth "${grid:0:1}" --width "${grid:1:1}" --length "${grid:2:1}")
    trace_case "$trace/$grid-base" "${shape[@]}" || exit 1
    trace_case "$trace/$grid-soft" "${shape[@]}" --penalty 0.5 || exit 1
    trace_case "$trace/$grid-hard" "${shape[@]}" --penalty 2 || exit 1
done
trace_case "$trace/111-zero" --scale 0 || exit 1
for n in 2 8
do
    trace_case "$trace/111-o$n" --order "$n" || exit 1
    trace_case "$trace/111-s$n" --segments "$n" || exit 1
done
poses=(--poses f25 f27 f45 f66 f75 f77 f90 e66)
trace_case "$pilot/base" "${poses[@]}" || exit 1
trace_case "$pilot/fine" --order 8 --segments 16 "${poses[@]}" || exit 1
trace_case "$pilot/prune" --no-prune "${poses[@]}" || exit 1
trace_case "$pilot/zero" --scale 0 "${poses[@]}" || exit 1
"$py" tools/summarize-pip-trace.py "$parent" "$pilot"/* "$trace"/* \
    --baseline "$run/strip-111" --out "$run/trace-checks"
```

`trace-steps.csv` は全保存点、`trace-trials.csv` は個別検査、`trace-differences.csv` と `trace-trends.csv` は比較と三段階判定。全区間の解の検査と収束は別々に読む。部分試験の `snapshots_only` は往復の採用数には含めない。

### 圧力も未知数にする

```bash
for grid in 111 112 114 118 121 122 124 141 142 144 181 211 222 244
do
    out="$run/mixed-$grid"
    "$py" tools/check-pip-weighted.py "$parent" "$out" \
        --depth "${grid:0:1}" --width "${grid:1:1}" --length "${grid:2:1}" || {
            test -s "$out/reactions.npy" && test -s "$out/weighted.csv" || exit 1
            echo "局所の検査で棄却 $grid" >&2
        }
done
for c in 100 400
do
    "$py" tools/check-pip-weighted.py "$parent" "$run/mixed-112-c$c" --length 2 --constant "$c"
done
for q in 2 8
do
    "$py" tools/check-pip-weighted.py "$parent" "$run/mixed-112-q$q" --length 2 --order "$q"
done
"$py" tools/summarize-pip-weighted.py "$ref.csv" "$run"/mixed-* --out "$run/weighted-checks"
"$py" tools/render-pip-strip.py data "$parent" "$ref.csv" --penalty "$run"/strip-??? \
    --weighted "$run"/mixed-* --out "$run/strip-view.json"
"$py" tools/render-pip-strip.py html "$run/strip-view.json" --out "$run/strip.html"
```

`--constant` の既定は 200 MPa/mm、積分は各区間 4 点。`--full-pivot` は線形化した方程式を解くときの列内ピボット選択の対照。節点と積分の記録は各姿勢の `state-*.npz` に残る。重み付き相補条件、正の圧力を持つ領域の面積・荷重、離隔側の荷重、面内の最大貫入を区別する。圧力の正負や未収束を切り捨てて数表を作らない。表示用に単精度にするのは色と指示位置の面積・荷重のみ。

### 積分点で正部を取る

切り出した格子ごとに乗数の質量行列をそのまま使う方法と行和で対角化する方法を実行する。条件名で上書きしない。初期値は親の各指定姿勢の変位と乗数ゼロ。c の単位は MPa/mm。

```bash
mkdir "$run/projected"
for type in consistent lumped
do
    mode=()
    if [[ $type = lumped ]]; then mode=(--lumped); fi
    for option in 111-200-4 122-200-4 144-200-4 222-200-4 \
                  111-200-2 111-200-8 122-200-2 122-200-8 \
                  111-25-4 111-50-4 111-100-4 111-400-4 111-800-4 111-1600-4 111-3200-4
    do
        IFS=- read -r grid c order <<<"$option"
        dest="$run/projected/$type-$option"
        "$py" tools/check-pip-projected.py "$parent" "$dest" "${mode[@]}" \
            --depth "${grid:0:1}" --width "${grid:1:1}" --length "${grid:2:1}" \
            --constant "$c" --order "$order" || {
                test -s "$dest/projected.csv" && test -s "$dest/audit.json" || exit 1
                echo "未収束または局所の検査で棄却 $dest" >&2
            }
    done
done
"$py" tools/summarize-pip-projected.py "$ref.csv" "$run"/projected/* --out "$run/projected-checks"
```

全姿勢を解けない条件は `projected-failures.csv` に姿勢ごとの失敗理由を出して異常終了する。解けた条件だけで検査した数表は残る。局所の収束が成立しても接触条件や分割が適切かどうかは別に調べる。後段の表示では、全指定姿勢を解けたディレクトリを `tools/render-pip-strip.py data` の `--projected` に与える。基準と混合法を合わせるときは `--penalty`、`--weighted` を併用する。

### 自由縁の細分と形状対照

同じ `parent` から[外縁の抜き出し試験](pip-contact-patch.md#外縁の角か内側の格子か)を組み立てる。以下は Bash 用。元の 2 層の厚みと長手の分割は固定する。出力先が既にある試験は上書きしない。

```bash
rim="$run/rim"
mkdir "$rim"
principal=()
rim_case() {
    local target="$rim/$1"
    shift
    "$py" tools/check-pip-rim.py "$parent" "$target" --poses f25 f66 "$@" || return 1
    principal+=("$target")
}
for n in 1 2 4 8 16 32 64
do
    rim_case "p$n" --rim "$n" || exit 1
done
rim_case co128 --rim 128 --method penalty weighted --from-coarse "$rim/p64" || exit 1
for n in 2 4 8 16
do
    rim_case "b$n" --rim "$n" --center "$n" || exit 1
done
for i in 0 1 2 3
do
    if (( i < 2 )); then lift=(--lift 0.0775); else lift=(--lift 0.020); fi
    if (( i % 2 )); then lift+=(--uniform); fi
    warm=(--method penalty weighted --warm-start)
    for n in 2 4 8
    do
        rim_case "a$i-$n" --rim "$n" --center "$n" "${lift[@]}" "${warm[@]}" || exit 1
    done
    for n in 4 8 16
    do
        prev="$rim/s$i-$n"
        if (( i == 3 && n == 16 )); then
            rim_case u3-16 --rim 16 "${lift[@]}" --method weighted || exit 1
            rim_case u3-16k --rim 16 "${lift[@]}" --method penalty || exit 1
            prev="$rim/u3-16"
        else
            rim_case "s$i-$n" --rim "$n" "${lift[@]}" "${warm[@]}" || exit 1
        fi
    done
    rim_case "c$i-32" --rim 32 "${lift[@]}" --method penalty weighted --from-coarse "$prev" || exit 1
done
"$py" tools/render-pip-rim.py "$parent" "${principal[@]}" --out "$run/rim.html"
"$py" tools/summarize-pip-rim.py "$parent" "${principal[@]}" --out "$run/rim-checks"
```

初期値の影響は別ディレクトリで元の 4、8、16、32 分割を `--method penalty weighted --warm-start` でも計算し、集計時に追加して `--repeat-controls` を付ける。完全に一致するペナルティ法の再試行だけが一方にまとめられる。混合法の P95 の最大絶対差は 9.21 × 10⁻¹¹ MPa 未満だった。元の 16 分割について `--method weighted --constant 100` と 400、`--order 2` と 8、`--parts 4` をそれぞれ単独で試す。これらの対照は集計に加えることができる。

混合接触の初回探索で停止した条件もある。元形状の 128 分割、肩を 0.0775 mm 移した 4 分割は親の変位から開始すると未収束。元形状 64 分割、同じ肩の 32 分割、全幅を 0.020 mm 移した 16 分割はペナルティ解から開始すると未収束だった。最後の条件は c = 100 でも停止した。元形状の 64 分割は 32 分割からの補間でも停止した。上記手順はこれらを含めて収束した初期値を示す。停止時の圧力を集計したり、反復回数や残差の許容値を変えたりしていない。

## 面圧、仕事と付着部を独立に調べる

### 主面の向きと剛性

通常向きと主面入替、通常の自動係数と全接触に同じ方式で公称係数を与える場合を照合する。FDS と中節骨はどの試行でも FDS が主面。主面入替を指定した試行では、向きが変わった接触対だけを対象にしても自動係数は使わない。二番目の例では **四つ全ての接触対で** 比較する両試行の公称係数が一致する。

```bash
a=$(pip_source_path directions volar_section4_two)
b=$(pip_source_path directions volar_section4_reverse)
c=$(pip_source_path directions volar_section4_nominal_two)
d=$(pip_source_path directions volar_section4_nominal_reverse)
"$py" tools/check-pip-direction.py "$a" "$b" --orders 4 8 --out "$run/side-base"
"$py" tools/check-pip-direction.py "$c" "$d" --orders 4 8 --out "$run/side-fixed"
"$py" tools/check-pip-direction.py "$a" "$c" --orders 4 8 --out "$run/side-forward"
"$py" tools/check-pip-direction.py "$b" "$d" --orders 4 8 --out "$run/side-reverse"
```

`direction-values.csv` に交換した 8 条件を保存する。各姿勢の `direction-effects.csv` で配置・投影・区画の寄与と保存値からの再構成誤差を区別する。`--steps f41 e85` で指定した姿勢だけ調べることもできる。

停止縁の比較は層数だけ異なる立体の組を用いる。表層の分割を細かくした同層数の立体を比較する場合は、等間隔、表層細分の順に指定し、位置・順位面・変形の比較でそれぞれ `--axis layer_spacing` を使う。

`tools/check-pip-patch.py` で理論値との照合用の試験を作る。オプションなし、`--section`、`--sliding`、`--saddle` の 4 種類に別フォルダを指定する。入力をワーカーで実行してから、同じオプションと `--collect` に新しい CSV の出力先を与える。

```bash
a=$(pip_source_path sections volar_section4_four)
b=$(pip_source_path sections volar_section4_eight)
c=$(pip_source_path refinement volar_four)
d=$(pip_source_path support dorsal_bond_section4_four)
e=$(pip_source_path support dorsal_bond_section4_eight)
f=$(pip_source_path sections dorsal_section4_two)
g=$(pip_source_path sections dorsal_section4_stiff)
"$py" tools/check-pip-quadrature.py "$a" --sections --out "$run/section4.csv"
"$py" tools/check-pip-quadrature.py "$b" --sections --out "$run/section8.csv"
"$py" tools/check-pip-quadrature.py "$c" --rules 0,native,4,16,64,89,233,625,1597,4096,16384 --out "$run/fixed4.csv"
"$py" tools/check-pip-quadrature.py "$c" --subdivision --out "$run/grouping4.csv"
"$py" tools/check-pip-rank.py "$a" "$b" --all-steps --out "$run/rank.csv"
"$py" tools/check-pip-thickness.py "$a" "$b" --all-steps --out "$run/motion.csv"
"$py" tools/check-pip-scale.py "$(pip_source_path grids volar_section4_two)" \
    "$(pip_source_path grids volar_section4_medium)" "$run/scale.csv"
"$py" tools/check-pip-concentration.py "$shell" --out "$run/stopped.csv"
"$py" tools/check-pip-concentration.py "$d" --fields --out "$run/support4.csv"
"$py" tools/check-pip-concentration.py "$e" --fields --out "$run/support8.csv"
"$py" tools/check-pip-localization.py "$d" "$e" --fields "$run"/support{4,8}.csv --out "$run/localization.csv"
"$py" tools/check-pip-rank.py "$f" "$g" --axis penalty --all-steps --out "$run/rank-penalty.csv"
"$py" tools/check-pip-thickness.py "$f" "$g" --axis penalty --all-steps --out "$run/motion-penalty.csv"
"$py" tools/check-pip-equilibrium.py "$d" --out "$run/weak-support.csv"
"$py" tools/check-pip-equilibrium.py "$a" --out "$run/weak-flexors.csv"
"$py" tools/check-pip-quadrature.py "$a" "$b" --steps e41 --pairs fds_radial_fdp \
    --margins 4096,16384,65536,262144,1048576 --out "$run/margins.csv"
"$py" tools/summarize-pip-refinement.py --replays "$run"/replay-{observed,rigid,global}.csv \
    --energy "$run"/*-energy.csv --rank "$run"/rank{,-penalty}.csv --sections "$run"/section{4,8}.csv \
    --equilibrium "$run"/weak-*.csv --margins "$run/margins.csv" \
    --motion "$run"/motion{,-penalty}.csv --localization "$run/localization.csv" --scale "$run/scale.csv" --out "$run/checks"
```

再積分の対象は、通常向きで完走した HEX8 の主面。上表のいずれの診断でも P95 の判定値は求解時の面積と荷重を使う。支持反力・内部応力の検査は、同一材料領域で行う。

## 原因の比較画面

一次出力から表示用データを抽出し、外部通信を使わない HTML にする。上の例で作った `group` に初回と同じ 4、8 層の試行が含まれる。

```bash
render=tools/render-pip-diagnostics.py
"$py" "$render" extract "$run/group" "$solid" "$run/short" "$run/base.json"
"$py" "$render" contact "$a" "$b" "$run/contact.json"
for mode in observed rigid global
do
    "$py" "$render" local "$mode" "$shell" "$run/replay-$mode" "$run/view-$mode.json"
done
for name in dorsal_footprint_section4_four dorsal_bond_section4_four dorsal_bond_section4_eight
do
    "$py" "$render" support "$(pip_source_path support "$name")" "$run/view-$name.json"
done
"$py" "$render" render "$run/base.json" "$run/diagnostics.html" \
    --additional "$run/contact.json" --local-trials "$run"/view-{observed,rigid,global}.json \
    --supports "$run"/view-dorsal*.json --energy "$run"/*-energy.csv --rank "$run"/rank{,-penalty}.csv \
    --window "$run/contact-checks/window.json" "$run/penalty-checks/window.json" --projection "$run"/projection-*.csv \
    --stability "$run"/stability-{observed,rigid,global,short} --branch "$run/branch.csv" \
    --margins "$run/margins.csv" \
    --motion "$run"/motion{,-penalty}.csv --localization "$run/localization.csv" --differences "$result"/*/differences.csv --trials "$result"/*/trials.csv
```

比較画面で「同じ形状で再積分」を選んだときも、ソルバの変位は変えていない。「骨への付着」の応力は、骨の表示座標を丸める前の変位から材料則で求めている。

## 両面積分の幾何と保存精度

[両側の検算](../../tools/check-pip-paired.py)では、3 方向の平行移動を加えた平面の変位を復元してから、接触荷重・仕事の検算に進む。XPLT の単精度変位に、もう一つの単精度ベクトルとして保存した丸め残差を倍精度で足す。通常の P02 の記録はそのまま残す。最初の試作版で x と y の残差が消えたため、実行ファイルの表示とソースの照合だけでは不十分だった。

```bash
planes="$run/two-pass-planes"
paired=tools/check-pip-paired.py
"$py" "$paired" --prepare --tangent full --precision "$planes"
python3 "$runner" --batch "$planes" "$solver" 1 120
"$py" "$paired" --coupons --tangent full --precision "$planes" --out "$run/planes.csv"
for test in order2 two
do
    before=$(pip_source_path precision "volar_variation_$test")
    after=$(pip_source_path precision "volar_precision_$test")
    "$py" tools/check-pip-reciprocity.py "$before" "$after" --out "$run/precision-$test.csv"
    "$py" "$paired" "$after" --orders 2 4 8 --out "$run/pairs-$test.csv"
    "$py" "$paired" "$after" --orders 2 4 8 --rounded --out "$run/rounded-$test.csv"
done
"$py" tools/render-pip-pair-map.py "$after" --out "$run/pair-map"
```

再積分で求解時と同じ次数の出力が一致しない行があれば終了コード 1。差を隠さず原因を調べる。別の次数は積分精度の診断。二方向の区画を単純に混ぜたり、左右で違う接触を対応付けたりしない。

上の `precision` の 4 条件に続き、厚みと接触係数を変えた `precision_controls` の 10 条件を照合する。`--rounded` は補正を意図的に捨てる陰性対照になる。終了コード 1 でも、全行を含む表が生成されたか、入力の検査や途中の処理で止まったかを区別する。

```bash
for test in two four eight soft stiff; do
    before=$(pip_source_path precision_controls "volar_variation_$test")
    after=$(pip_source_path precision_controls "volar_precision_$test")
    "$py" tools/check-pip-reciprocity.py "$before" "$after" --out "$run/output-$test.csv" || exit 1
    "$py" "$paired" "$after" --orders 4 8 --out "$run/compensated-$test.csv" || exit 1
    table="$run/raw-displacement-$test.csv"
    "$py" "$paired" "$after" --orders 4 --rounded --out "$table" || \
        { test -s "$table" && test "$(wc -l < "$table")" -eq 1436; } || exit 1
done
```

両面積分の保存変位の検査では、全投影点を同時に保持せず、各面の荷重と面積を加算する `--stream` も使える。C++17 対応のコンパイラを `CXX` で指定する（既定 `c++`）。積分次数は求解時の値を含める。角度刻みの比較では同じ分割で屈曲・伸展の共通指定姿勢を比較し、片方だけの中間角を補間して差を縮めない。

```bash
trial=$(pip_source_path paired_steps volar_precision_four_half_degree)
"$py" tools/check-pip-paired.py "$trial" --stream --orders 4 8 --out "$run/half-four.csv"
```

[厚さと刻みの検査](pip-methods.md#角度刻みを細かくすると厚さの差は小さくなるか)では、`paired_steps` を含む `export-pip-refinement.py` の集計で `resolution.csv` に両者の差を出す。隣り合う 2 通りずつの厚さと刻みを組み合わせた 4 試行が全て単独検査を通ったときだけ、4 試行で接触している姿勢の差を検算する。`coarse_mesh` と `fine_mesh` は粗い刻みと細かい刻みそれぞれの厚さの差。`fine_at_common` は細かい刻みの結果を共通の接触姿勢だけで調べたもの。`interaction` は刻みを細かくしたときに厚さの差が最も変化した姿勢と、その変化量。符号は全て細かい側から粗い側を引く。主判定は元の曲線の全指定姿勢を使う。

```bash
two=$(pip_source_path paired_steps volar_precision_two_half_degree)
four=$(pip_source_path paired_steps volar_precision_four_half_degree)
"$py" tools/check-pip-paired-rank.py "$two" "$four" \
    --poses f86.5 e85 e88 --out "$run/layers-half"
for part in two four; do
    a=$(pip_source_path paired_steps "volar_precision_$part")
    b=$(pip_source_path paired_steps "volar_precision_${part}_half_degree")
    "$py" tools/check-pip-paired-rank.py "$a" "$b" --axis increment \
        --poses f86 e85 e88 --out "$run/step-half-$part" || exit 1
done
```

`--poses` は各接触対の最大差の姿勢に加えて再積分する姿勢。全姿勢の元の面積・荷重・順位は常に残す。`--axis increment` は粗い側で解いた屈曲・伸展の全指定角が、細かい側にも同じ時刻・荷重で存在することを確認する。保存値の補間はしない。

FDS の外縁を細分した系列では、子面の面積と法線荷重を元の面に戻してから順位を取り直し、細分したままの P95 との差を調べる。停止点を再登録した初期座標と親子関係が一致することも検査する。格子が共通でないため、このモードでは変形の交換や再積分を行わず、`--orders` や `--all-poses` は指定しない。P02 の判定は再集計の前の値を使う。

```bash
left=$(pip_source_path paired_margin volar_precision_two)
for n in 2 4 8 16; do
    right=$(pip_source_path paired_margin "volar_precision_fds_margin_x$n")
    "$py" tools/check-pip-paired-rank.py "$left" "$right" \
        --axis fds_edge_factor --out "$run/paired-margin-$n" || exit 1
    left=$right
done
```

両面積分の厚さによる差は主面での判定を保ち、投影方向ごとにも分ける。下の例は再計算を終えた組から実行できる。

```bash
for trial in two-four four-eight eight-sixteen sixteen-thirty_two; do
    left=$(pip_source_path paired_layers "volar_precision_${trial%-*}")
    right=$(pip_source_path paired_layers "volar_precision_${trial#*-}")
    "$py" tools/check-pip-paired-rank.py "$left" "$right" \
        --orders 4 8 --out "$run/paired-layers-$trial"
done
```

`curves.csv` の `primary` で指定した面での曲線差を検算する。`secondary` は相手側の面での診断。`poses.csv` は全姿勢での各面の変化、`projections.csv` は最大差となった姿勢で同じ面に届く両投影を記録する。添字 00 と 11 が二つの求解結果、10 は主面だけ、01 は相手面だけを後の試行の形状に交換した場合。接触域の履歴を含む仕事や摩擦力は元の求解を使う。

公称と 2 倍の法線係数の比較。添字は主面、相手面、係数の順。`000` と `111` が平衡解。変形を保った係数変更で接触面積、離隔が変わらず、P95 が係数と同じ比で変わるかも調べる。`defined` は全頂点で圧力の存在する変更順序数、`within` はそのうち貫入も許容内の順序数。3 項の平均は 8 通りのいずれかで非接触なら出力しない。

```bash
nominal=$(pip_source_path precision_controls volar_precision_two)
higher=$(pip_source_path precision_controls volar_precision_stiff)
"$py" tools/check-pip-paired-rank.py "$nominal" "$higher" --axis penalty \
    --orders 4 8 --all-poses --view --out "$run/paired-stiffness"
```

同じ条件で `--all-poses --view` を指定すると、接触していない姿勢も含めて、屈曲・伸展の全姿勢を両側から再積分する。`projections.csv` は 1,267 組について区間 4 点と 8 点の計 2,534 行。`contributions.csv` は各姿勢での面・圧力と係数・変形の寄与、`summary.csv` は比較可能な数と許容幅を超えた数を分けて記録する。`index.html` は両面の立体とこの内訳を表示する。

[連成計算](../../tools/check-pip-coupled.py)での照合も、完全接線と丸め残差の出力がある両面積分の試行を親にする。厚さ 2、4、8 層それぞれの要素で材料軸を再計算する。`--scale` は接触の係数倍率。半分の係数を使う場合は貫入の超過を検出するため、単独検査が通った例のみに使える `--target` には指定しない。

```bash
v="$run/paired-coupled"
mkdir "$v"
driver=("$py" tools/check-pip-coupled.py "$nominal")
"${driver[@]}" "$v/two" --anchor all
for i in four eight; do
    if [ "$i" = four ]; then f=2; else f=4; fi
    "${driver[@]}" "$v/$i" --anchor all --a3 "$f" 1 1 --fdp "$f" 1 1 \
        --fds "$f" 1 1 --layer-axis grid || exit 1
done
"$py" tools/check-pip-loop.py "$nominal" "$v/two" "$v/four" "$v/eight" \
    --target two "$nominal" --target four "$(pip_source_path paired_layers volar_precision_four)" \
    --target eight "$(pip_source_path paired_layers volar_precision_eight)" --out "$v/layers"
"${driver[@]}" "$v/higher" --anchor all --scale 2
"${driver[@]}" "$v/lower" --anchor all --scale 0.5
"$py" tools/check-pip-loop.py "$nominal" "$v/two" "$v/lower" "$v/higher" \
    --target two "$nominal" --target higher "$higher" --out "$v/stiffness"
```

`loop-trials.csv` に単独検査、`loop-target.csv` に指定した立体との対応、`loop-curves.csv` に項目別の比較、`loop-trends.csv` に三段階の成否がある。コマンドの正常終了は細分への収束を意味しない。


[接触対ごとに法線係数を変える対照](../../tools/check-pip-contact-scale.py)は、4 組のうち一部だけを 2 倍にした 14 試行を追加する。両端の `two` と `higher` も同じ境界で無負荷から計算済みのものを使う。

```bash
pairs=(fdp_a3 fds_radial_fdp fds_ulnar_fdp fds_p2)
selected=("$v/two")
for mask in {1..14}; do
    changed=()
    for bit in 0 1 2 3; do
        if (( mask & (1 << bit) )); then changed+=("${pairs[bit]}"); fi
    done
    "${driver[@]}" "$v/pair-$mask" --anchor all --double-contact "${changed[@]}" || exit 1
    selected+=("$v/pair-$mask")
done
"$py" tools/check-pip-contact-scale.py "$nominal" "${selected[@]}" "$v/higher" \
    --out "$v/contact-effects"
"$py" tools/check-pip-contact-scale.py "$nominal" "${selected[@]}" "$v/higher" \
    --revisit "$v/contact-effects" --out "$v/contact-presence"
```

`cases.csv` の 16 試行を単独検査し、`curves.csv` には両端と 1 対だけ係数を変えた組の比較をすべて残す。`effects.csv` の順序平均は、全部の解で値が定義できる姿勢に限る。元の比較には接触の有無の食い違いも含める。

法線係数をさらに増やす試験。4 倍以上は原因を調べるための追加計算であり、0.5・1・2 倍の判定に置き換えない。

```bash
sweep=("$v/two" "$v/higher")
for k in 4 8 16 32; do
    "${driver[@]}" "$v/mult-$k" --anchor all --scale "$k" --carry-shift 30 || exit 1
    sweep+=("$v/mult-$k")
done
"$py" tools/check-pip-loop.py "$nominal" "${sweep[@]}" --pressure-scale --out "$v/scale"
"$py" tools/check-pip-offset.py "$nominal" "${sweep[@]}" --verified "$v/scale" \
    --sizes 1 2 4 8 --out "$v/matched-load"
"$py" tools/check-pip-contact-edges.py "$nominal" "${sweep[@]}" --verified "$v/scale" \
    --all-peaks --out "$v/edge-distance"
"$py" tools/render-pip-pressure-scale.py "$nominal" "${sweep[@]}" --verified "$v/scale" \
    --factorial "$v/contact-effects" --out "$v/pressure-map"
```

[倍率ごとの図](../../tools/render-pip-pressure-scale.py)は公称と 2 倍で最大差の出た姿勢を固定する。圧力図の色は接触部分の平均。P95 を担う面ごとに積分位置を両向きから復元し、各点の分担荷重と面積の和を照合する。主面の配置図は材料座標の順序を示し、長さや接触痕の面積をそこから測定しない。実際の面積は図の数値と `fixed-poses.csv` に示した。

`--carry-shift 30` は状態番号 30 以後、直前の境界運動から求めた変位補正を初期値に加える。前の時刻の変位は摩擦、慣性に使うものと変えず、平衡条件と反復上限も同じ。`loop-scale.csv` は係数を倍にする前後の全指定姿勢、`loop-scale-peaks.csv` は各対の最大差。`offset.csv` はそのときの投影を使い、貫入から一様に差し引く長さを決め直した診断。区間 4 点では元の結果を照合し、8 点では積分範囲の分割を段階的に増やす。出力には固定した積分点だけでの近似も残す。

両面積分で材料軸を固定する対照。A3、FDP、FDS 両枝の順に 1、2、4 のビットを割り当て、対象だけ厚さを倍にする。すべて 2 層から 4 層に替えた条件は `part-7`。上の `four` は子要素で材料軸を求めた別条件。

```bash
parts=("$v/two")
for mask in 1 2 3 4 5 6 7; do
    "${driver[@]}" "$v/part-$mask" --anchor all --layer-axis parent \
        --a3 "$((1+(mask&1)))" 1 1 --fdp "$((1+((mask>>1)&1)))" 1 1 \
        --fds "$((1+((mask>>2)&1)))" 1 1 || exit 1
    parts+=("$v/part-$mask")
done
"$py" tools/check-pip-loop.py "$nominal" "${parts[@]}" \
    --interaction thickness --out "$v/parts"
"${driver[@]}" "$v/parent-eight" --anchor all --layer-axis parent \
    --a3 4 1 1 --fdp 4 1 1 --fds 4 1 1
"$py" tools/check-pip-loop.py "$nominal" "$v/two" "$v/part-7" "$v/parent-eight" \
    --out "$v/layers-parent"
```

## 掌側の連成と境界条件

[連成解](../../tools/check-pip-coupled.py)では A3 と FDP を独立に細分する。倍率の順は厚さ、周または幅、長手。既存の FEBio 出力は規定境界と Newton 反復の開始点に使う。全履歴では、摩擦の前時刻の位置、慣性に必要な速度と加速度はそれぞれの解から更新する。実験のたびに新しい出力先を用意する。

```bash
volar=$(pip_source_path sections volar_section4_two)
series="$run/volar"
mkdir -p "$series"
coupled=tools/check-pip-coupled.py
for boundary in ends traction all
do
    "$py" "$coupled" "$volar" "$series/$boundary" --anchor "$boundary"
    "$py" "$coupled" "$volar" "$series/$boundary-aw2" --anchor "$boundary" --a3 1 2 1
    "$py" "$coupled" "$volar" "$series/$boundary-fw2" --anchor "$boundary" --fdp 1 2 1
done
"$py" tools/summarize-pip-coupled.py "$volar" "$series"/* --out "$run/coupled-check"
"$py" tools/check-pip-loop.py "$volar" "$series"/all* --out "$run/volar-check"
```

- `ends` は FDP の両端と左右の FDS の動きを与える。`traction` は FDP の近位面に与える境界を元の分布荷重と横方向の変位に戻す。`all` は左右の FDS の内部も解き、近位端にそれぞれ規定荷重を与え、中節骨との接触も解く。全条件で A3 の両端と、解く腱の遠位端は規定変位である。
- `--poses f80 f90 e57` 等で指定した姿勢だけを解くときは、各姿勢で直前の状態を親から取る。この出力を全履歴の仕事や曲線差の検査には使わない。
- [再検算](../../tools/summarize-pip-coupled.py)は入力・変位・出力のハッシュを照合し、変位から各時刻の運動、接触荷重、面積と仕事を再構成する。[4 組織の照合](../../tools/check-pip-loop.py)では `all` の往復のみ受け付け、`loop-curves.csv` に既存の立体の判定関数で計算した差と許容を残す。同じ親のもとでの一軸の細分は、必要な全体系の収束検査の一部である。


## 中央索と付着層の近位縁

[付着縁の検査結果](pip-enthesis.md#付着開始辺での折り返しを検出する)の再現例。全体試験のうち `support` の `dorsal_bond_section4_two` を使う。開始姿勢から求解した親が必要。局所の姿勢だけを指定するときも、親のハッシュ・切断面の運動・中節骨形状を照合する。

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mount_case=$(pip_source_path support dorsal_bond_section4_two)
edge="$run/rim-attachment"
"$py" tools/check-pip-junction.py "$mount_case" "$edge/parents" \
    --cells 96 --tendon 4 --support 4 --modulus 6
parent="$edge/parents/t4-b4-E6-c96-s4-uniform"

# 交差を検出した自由解は出力後に非ゼロで終了する。
# 出力した棄却解も保存し、接触を追加する際の初期値として検査して使う。
for n in 6 8
do
    src="$edge/free/x$n"
    "$py" tools/check-pip-bond-refinement.py "$parent" --out "$src" \
        --recess 0.25 --grade bone --rule gauss4 --profile proximal \
        --compression 2 --distortion 0.25 --width 1 --length 2 \
        --tip "$n" --tip-depth 2 --wall-depth 2 --tip-path 3 4 5 \
        --p2-order 4 --order 8 --poses f90 || test -s "$src/source.json" || exit 1
done
"$py" tools/summarize-pip-bond-refinement.py "$edge"/free/* \
    --parents "$parent" --out "$edge/free-check"

solve_rim_contact() {
    local n=$1 density=$2 label=$3
    shift 3
    local out="$edge/contact/$label"
    "$py" tools/check-pip-fold.py "$parent" "$edge/free/x$n" "$out" \
        --mode edges --density "$density" --layers 16 --columns "$((n + 2))" \
        --audit 8 "$@" || test -s "$out/source.json" || exit 1
}
solve_rim_contact 6 4 base4
solve_rim_contact 6 8 base8
solve_rim_contact 6 4 end32 --edge-density 32
solve_rim_contact 6 4 shared4 --shared-edge
solve_rim_contact 6 8 shared8 --shared-edge
solve_rim_contact 8 4 fine4 --shared-edge
"$py" tools/summarize-pip-fold.py "$edge"/contact/* --parents "$parent" \
    --bases "$edge"/free/* --out "$edge/contact-check"
"$py" tools/check-pip-rim-field.py "$parent" --local "$edge"/free/* \
    --verified "$edge/free-check" --wall "$edge"/contact/* \
    --wall-verified "$edge/contact-check" --out "$edge/material"
"$py" tools/check-pip-attachment-gradient.py --local "$edge"/free/* \
    --verified "$edge/free-check" --wall "$edge"/contact/* --bases "$edge"/free/* \
    --wall-verified "$edge/contact-check" --all-rim --out "$edge/gradients"
```

- `--tip-path` は粗い格子の釣り合い解を細かい格子の反復初期値にだけ使う。先に解いた粗い格子に合わせる拘束は付けない。`--poses f90` を外して往復を検査する場合は `--tip-path` も外す。増分内の検査は `tools/check-pip-fold-motion.py` を併用する。
- `--edge-density` は幅の両端の厚さ辺でのみ点を追加する。`--shared-edge` は最初の横断辺と、そこに接続していない壁の厚さ辺との共通垂線を追加する。面の積分則や接触力の強さを調整するスイッチではない。
- `free-check/bond-trials.csv` と `contact-check/fold-trials.csv` の `accepted` と `violations` を必ず確認する。自由解の 2 件、接触の `base4`、`base8`、`end32` は今回の棄却例。未完了、検査不能または棄却した解で P02 を通さない。熱的・粘性・損傷の効果はこの試験には含まない。
- `material/tip-summary.csv` は全要素の検査、`tip-fields.npz` は全材料点での場、`tip-profile.csv` は断面ごとの極値、`tip-pairs.csv` は検査を通った二解の同一点での差を含む。`max_abs` は同じ点で引いてから大きさの最大を取る。`difference` はそれぞれの場で断面の極値を先に取り、その差を取る。表どうしは `source`（試行情報の SHA-256）をキーにする。
- 近位壁に追加した層を元の放物線に沿わせる試験では、自由解の作成時に `--resample-wall` を足す。親の初期形状を線形補間する組とは初期体積が変わるため別の出力先を使い、材料点比較は各形状の中だけで行う。

- 腱側 1/4 の形を接線が連続になるように与える場合は、別の組で `--tangent-wall` を使う。折れ線、放物線、腱に接する曲線の親の座標を共通に保てる T4・S4 で比較する。両オプションを一度に指定しない。

### 付着縁の表示と微小変形の検査

上の検査で `shared4` と `fine4` の合格を確認してから、同じ親と骨形状で実行する。

```bash
"$py" tools/render-pip-gradient.py "$edge/gradients" --out "$edge/view"
for scope in support rim tendon
do
    "$py" tools/check-pip-rim-stability.py "$parent" --scope "$scope" \
        --bases "$edge/free/x6" "$edge/free/x8" \
        --contact "$edge/contact/shared4" "$edge/contact/fine4" \
        --out "$edge/mode-$scope"
done
```

`stability.csv` の `min_ratio` は二次変分の比の最小値、`below` と `above` は記載の下限と上限でシフトした剛性の負の対角数。`modes.npz` には `source` をキーに、最大節点移動を 1 とした方向を保存する。符号は任意。`support` は支持層の内部節点配列、`rim` と `tendon` は `positions.npy` と同じ全節点順で拘束節点をゼロとしている。

三つの可動域を同じ計算で照合するには次を実行する。異なる状態や接触条件から作ったモードを混ぜない。

```bash
"$py" tools/check-pip-rim-modes.py "$parent" \
    --bases "$edge/free/x6" "$edge/free/x8" \
    --contact "$edge/contact/shared4" "$edge/contact/fine4" \
    --modes "$edge"/mode-{support,rim,tendon} --out "$edge/assurance.csv"
```

### 中節骨の圧力を決める面を追う

共通の局所試験片で、腱幅の端 2 列を細分する倍率を `w`、それ以外の 10 列を `i`、中節骨に接する 2 区間の分割数を `s` とする。0 は `i` では幅全体を同率、`s` では元の 1 区間ずつのまま。自由壁の候補は付着直前の親 1 区間。壁を外したままの解と、壁を入れて再平衡した解を分けて検査する。

```bash
plate="$edge/width"
measure_tip_contact() {
    local w=$1 i=$2 s=$3
    local label="w$1-i$2-s$3" nc=$((5 + (s == 0 ? 1 : s)))
    local src="$plate/free/$label" dst="$plate/contact/$label"
    "$py" tools/check-pip-bond-refinement.py "$parent" --out "$src" \
        --recess 0.25 --grade bone --rule gauss4 --profile proximal \
        --compression 2 --distortion 0.25 --width "$w" --interior "$i" \
        --length 2 --tip 4 --tip-depth 2 --wall-depth 2 --contact-split "$s" \
        --p2-order 4 --order 8 --poses f90 || test -s "$src/source.json" || return 1
    "$py" tools/check-pip-fold.py "$parent" "$src" "$dst" \
        --mode edges --shared-edge --density 4 --layers 16 --columns "$nc" \
        --audit 8 || test -s "$dst/source.json" || return 1
}
for s in 0 2 4 8 16
do
    measure_tip_contact 1 0 "$s" || exit 1
    measure_tip_contact 4 1 "$s" || exit 1
done
for w in 2 8 16 32
do
    measure_tip_contact "$w" 1 0 || exit 1
done
measure_tip_contact 8 1 8 || exit 1
measure_tip_contact 8 1 16 || exit 1
measure_tip_contact 2 0 0 || exit 1
for w in 4 8
do
    measure_tip_contact "$w" 2 0 || exit 1
done
"$py" tools/summarize-pip-bond-refinement.py "$plate"/free/* \
    --parents "$parent" --out "$plate/check"
"$py" tools/summarize-pip-fold.py "$plate"/contact/* --parents "$parent" \
    --bases "$plate"/free/* --out "$plate/checked"
"$py" tools/check-pip-rim-field.py "$parent" --local "$plate"/free/* \
    --verified "$plate/check" --wall "$plate"/contact/* \
    --wall-verified "$plate/checked" --p2 --out "$plate/maps"
"$py" tools/render-pip-rim-pressure.py "$plate/maps" --out "$plate/view"
```

拡大図では付着開始辺より近位の中央索と中節骨の直接接触を扱う。元の面番号を再現したうえで、四辺形の材料座標から細分前に相当する範囲を求め直す。積分点を面に集計して面積・荷重・P95 およびその面が保存した値と一致するかを確認する。比較は姿勢と材料条件の一致した一方向の細分に限る。`tip-pressure-map.csv` は元の面・三角形番号と両面の 3 次元座標、`tip-pressure-paths.csv` は交換した 8 条件、`tip-pressure-pairs.csv` は圧力差の内訳。`tip-summary.csv` には棄却した解も残す。

### 自由壁の向きと重なりを比較する

親は同じ `t4-b4-E6-c96-s4-uniform`。近位側の n = 5、長手 4 回と、遠位側の n = 6、長手 4 回の例を示す。付着開始辺の接触条件を替える対照では同じ自由解を再利用する。初期形状が違う系列は別々に集計する。

```bash
lip_case() {
    local dir=$1 n=$2 t=$3
    shift 3
    local root="$edge/lip/$dir-n$n-x$t" nc=$((t + 2)) nl=$((12 + 2 * n))
    local src="$root/free" dst="$root/wall"
    "$py" tools/check-pip-bond-refinement.py "$parent" --out "$src" \
        --recess 0.25 --grade bone --rule gauss4 --profile proximal \
        --compression 2 --distortion 0.25 --width 1 --length 2 --tip "$t" \
        --tip-depth "$n" --wall-depth 2 --p2-order 4 --order 8 --poses f90 \
        "--$dir-lip" "$@" || test -s "$src/source.json" || return 1
    "$py" tools/summarize-pip-bond-refinement.py "$src" --parents "$parent" \
        --out "$root/free-check" || return 1
    "$py" tools/check-pip-fold.py "$parent" "$src" "$dst" \
        --mode edges --density 4 --layers "$nl" --columns "$nc" --audit 8 \
        --shared-edge --side-edges --fan-ridges --transverse --continuous-rim \
        ${closing_flag:-} || test -s "$dst/source.json" || return 1
    "$py" tools/summarize-pip-fold.py "$dst" --parents "$parent" \
        --bases "$src" --out "$root/wall-check" || return 1
    "$py" tools/check-pip-rim-field.py "$parent" --local "$src" \
        --verified "$root/free-check" --wall "$dst" \
        --wall-verified "$root/wall-check" --out "$root/material" || return 1
    "$py" tools/check-pip-attachment-gradient.py --wall "$dst" --bases "$src" \
        --wall-verified "$root/wall-check" --all-rim --out "$root/gradients"
}
closing_flag='' lip_case proximal 5 4
closing_flag='--closing-only' lip_case distal 6 4 --parabolic-seed
```

- `--proximal-lip` と `--distal-lip` は付着開始辺に近い 1/4 だけで放物線から追加の移動を与える。`--parabolic-seed` はその移動を反復の開始時だけ外す。初期の基準配置・材料や切断面の運動は保つ。二つの初期値の J と位置の差を `responses.csv` に記録する。
- `--side-edges` は幅端の辺、`--fan-ridges` は四辺形を分割した稜線、`--transverse` は壁の横辺と双一次面、`--continuous-rim` は共有辺内部の開きの極小を解く。最後の条件は角度そのものの最小化とは異なる。三重積の極小で接触を判別し、角度の極値は別計算で記録する。`--closing-only` は 180° で面が滑らかにつながる側に角度の拘束を課さない。
- `contacts.csv` の `facet` が −2、−3、−33 の行では乗数を点に働く力に加えない。偶力は `fold-history.csv`、上界による全域検査は `fold-trials.csv`、辺の極値は `tip-summary.csv` に記録する。体積比の下限が非正の棄却例では変形後の外角を決めず、`loaded_opening_undefined` に理由を出力する。

### 初期形状、解く変位、評価位置を分ける

次の例は上の `lip_case` と同じシェルで実行する。実行名を分け、同じ初期形状と材料の間だけで応力場を交差評価する。

```bash
lip_group() {
    local series=$1 dir=$2
    shift 2
    local t edge="$edge/$series" root
    local -a b=() w=() v=()
    for t in 4 5 6; do
        lip_case "$dir" 6 "$t" "$@" || return 1
        root="$edge/lip/$dir-n6-x$t"
        b+=("$root/free")
        w+=("$root/wall")
        v+=("$root/wall-check")
    done
    "$py" tools/check-pip-rim-peak.py "$parent" --bases "${b[@]}" \
        --wall "${w[@]}" --verified "${v[@]}" --out "$edge/peak"
}
full_wall='--closing-only --tendon-edges'
closing_flag="$full_wall --predictor" lip_group near proximal
closing_flag="$full_wall --track-active --early-edges" lip_group far distal --parabolic-seed
closing_flag="$full_wall --predictor --track-active --early-edges" \
    lip_group blend proximal --matrix-depth 0.25 --fiber-depth 0.25
```

- `--shape-depth 4` は壁の形を深さ 4 で止めてから中間に節点を置く。深さだけを増やすには `--tip-depth` に相当する第 2 引数を 4、5、6 とし、長手の第 3 引数を 4 のままにする。深さ 4 自体では `--shape-depth` 省略と同じ写像になる。
- `--tip-path 5` は自由解の初期値に長手 5 の再平衡解を使う。`--parabolic-seed` も指定した場合は最初の格子でのみ放物線の初期値を使う。`--matrix-depth` と `--fiber-depth` は別々に指定でき、指定しないときの遷移層の厚みは 0。厚みは基準の支持層に対する割合で、両者を指定する場合は同じ割合を用いる。
- `--tendon-edges` は腱の辺と壁の間の候補も調べる。`--track-active` は反復中に圧縮されていた拘束から検討を始め、追加・除荷の両方を許す。`--early-edges` は辺を追加する前の予備計算の残差が開始時の 0.001 倍以下になれば、全ての拘束を含む段階へ移る。`--predictor` は相補性問題で接触点の候補が循環した場合、または切替の試行で体積比や伸びが許容範囲を外れた場合に、探索方向を求める接線の対角に項を加える。元の力で釣り合いを取り、全段階の合計反復上限 32、残差 10⁻⁹ N、離隔・活動点の誤差 10⁻¹⁰ mm、独立の面検査 10⁻⁶ mm を保つ。
- `check-pip-fold.py --seed-from <既存の片側解のディレクトリ>` は、同じ親、初期形状、材料、姿勢で長手だけを粗くした解の節点位置を内挿する。付着層と腱の接合面、切断端と硬い骨側を照合する。従前の反力を使わず、最初から全ての辺を含むため、`--early-edges` は指定しない。初期値の出典と位置は新しい結果の `seed/` に写し、再検査でも照合する。例えば遠位側、深さ 6、形状 4、長手 6 は自由解に `--shape-depth 4 --tip-path 5 --parabolic-seed` を指定し、片側解に同じ形状の長手 5 の解を与えて `--track-active --predictor` を使う。
- `peak-fields.csv` は片方の格子の全積分点で両方の変形場を評価した結果。`peak-split.csv` は粗→細と細→粗の両方を使う。異なる形状や異なる接触条件での結果を同じ系列に入れると停止する。

## 掌側の面圧と材料の測定

上の `volar`、`series` と `coupled` を使う。`all` と `all-fw2` が同じ親で計算済みの例。FDP を幅方向に細分した場合、子の長手辺から線維の軸を作る FEBio と、親の線維軸を継承する方法とを別々に計算する。

```bash
probe="$run/volar-probe"
mkdir -p "$probe"
"$py" "$coupled" "$volar" "$probe/grid" --anchor all --fdp 1 2 1 --fdp-axis grid
"$py" "$coupled" "$volar" "$probe/long" --anchor all --fdp 1 1 2
"$py" "$coupled" "$volar" "$probe/side" --anchor all --fds 1 1 2
"$py" "$coupled" "$volar" "$probe/depth" --anchor all --fdp 2 1 1
grid=$(pip_source_path widths volar_section4_facets_x2)
long=$(pip_source_path lengths volar_section4_two_longitudinal_x2)
"$py" tools/check-pip-loop.py "$volar" "$series/all" "$series/all-fw2" \
    "$probe"/{grid,long,side,depth} --target grid "$grid" --target long "$long" \
    --out "$probe/check"
pairs=(--pair "$series/all" "$series/all-fw2" --pair "$series/all-fw2" "$probe/grid")
for name in long side depth
do
    pairs+=(--pair "$series/all" "$probe/$name")
done
"$py" tools/check-pip-coupled-pressure.py "$volar" "${pairs[@]}" \
    --verified "$probe/check/loop-trials.csv" --out "$probe/pressure.csv"
"$py" tools/render-pip-coupled-pressure.py --checks "$probe/check" \
    --fields "$probe/pressure.csv" --out "$probe/view"
"$py" tools/check-pip-coupled-material.py "$volar" \
    --pair "$series/all" "$probe/side" --pair "$series/all" "$probe/depth" \
    --checks "$probe/check" --out "$probe/material.csv"
```

- `loop-target.csv` は同じ節点と材料軸を使う別の立体解析との照合。`loop-curves.csv` は全往復の判定。補助的な面圧の内訳と材料点の交換は元の判定を変更しない。表示は `view/index.html` を開く。
- A3 は `--a3`、FDS 両枝は `--fds`、FDP は `--fdp`。3 個の整数は順に厚さ、周または幅、長手の細分倍率。親の接触面の係数を子面に継承する。厚さを増やしたときに、親の係数まで新しい表層の厚さから求め直す条件とは分ける。

### FDP の断面を 4 条件で比較する

`section_components` 群を通常どおり集計すると `section-geometry.csv` に初期寸法、`section-contrasts.csv` に同じ分割での 6 組 × 53 項目、`section-history.csv` に 181 姿勢での内訳、`section-peaks.csv` に元の両面と解析形状の P95 差が最大になる同一姿勢での比較が入る。後の 3 表は 4 形状とも単独検査を通った幅だけで作る。比較は形状感度で、`p02.json` では同一の断面生成法の幅分割だけを比べる。

`case0` から `case3` は順に `facets`、`analytic_profile`、`analytic_offset`、`analytic`。`profile` と `offset` は[変更順序の平均](pip-methods.md#fdp-の基準面と厚さ方向を分ける)、`term1` と `term2` は個別の変化、`term3` は交互作用。`available` は値を計算できた条件数で、欠測は空欄。法線荷重・接触面積も面圧差を選んだ姿勢で記録する。

### FDP 幅方向の変形を面ごとに解放する

```bash
for mask in 0 1 2 3 4 5 6
do
    "$py" "$coupled" "$volar" "$probe/release$mask" --anchor all \
        --fdp 1 2 1 --release "$mask"
done
"$py" tools/check-pip-coupled-release.py "$volar" "$series/all" "$series/all-fw2" \
    "$probe"/release[0-6] --out "$probe/effects"
"$py" tools/render-pip-release.py "$probe/effects" --out "$probe/view"
```

`--release` は中点を独立に解く面の指定。A3 側が 1、内部が 2、FDS 側が 4 で、複数のときは和を使う。全解放 7 は同じ分割の `all-fw2`。拘束を加えた対照を通常の分割収束として比較しない。専用の検査では 9 本の変位履歴を読み直して計算を再現し、未接触や検査で棄却した解を使って効果を作らない。


FDP の幅と長手の両方を変えた 9 条件。幅を増やすときは線維方向も子要素で取り直し、格子を合わせた立体と照合する。未使用の出力先で実行する。

```bash
wl="$probe/width-length"
mkdir "$wl"
trials=()
targets=()
for w in 1 2 4; do
    for l in 1 2 4; do
        name="w${w}l$l"
        fiber=()
        key=volar_section4_two
        if ((w > 1)); then
            fiber=(--fdp-axis grid)
            key="volar_section4_facets_x$w"
        fi
        "$py" "$coupled" "$volar" "$wl/$name" --anchor all --fdp 1 "$w" "$l" \
            "${fiber[@]}" || exit 1
        trials+=("$wl/$name")
        if ((l > 1)); then
            dest=$(pip_source_path lengths "${key}_longitudinal_x$l") || exit 1
            targets+=(--target "$name" "$dest")
        fi
    done
done
"$py" tools/check-pip-loop.py "$volar" "${trials[@]}" "${targets[@]}" --out "$wl/check"
```

`loop-target.csv` は両実装で P95 を決めた面番号に加え、互いが選んだ番号での圧力 `on_other_face_MPa` と面積順位の両端までの面積を記録する。面が開いているときはその圧力を空欄とする。立体実装どうしの照合と、長手だけの変化を集めた `loop-trends.csv` の収束判定を区別する。


FDP 長手方向の最終段階を加えて、4→8→16 の傾向を同じ入力の立体と照合する。次の例では上の `w1l4` と同じ条件を新しく作る。

```bash
linear="$run/fdp-long"
mkdir "$linear"
trials=()
targets=()
for l in 4 8 16; do
    "$py" "$coupled" "$volar" "$linear/long$l" --anchor all --fdp 1 1 "$l" || exit 1
    trials+=("$linear/long$l")
    dest=$(pip_source_path fdp_length "volar_section4_two_longitudinal_x$l") || exit 1
    targets+=(--target "long$l" "$dest")
done
"$py" tools/check-pip-loop.py "$volar" "${trials[@]}" "${targets[@]}" --out "$linear/check"
```

### 両面積分で FDP と A3 の断面形状を調べる

上の `driver` と `v` を使う。まずは FDP の幅を 2 倍にし、直線と三次の補間を比較する。

```bash
for shape in none fdp; do
    "${driver[@]}" "$v/f2-$shape" --anchor all --fdp 1 2 1 --curved "$shape" || exit 1
done
"$py" tools/check-pip-loop.py "$nominal" "$v/two" "$v/f2-none" "$v/f2-fdp" \
    --out "$v/f2-checked" || exit 1
"$py" tools/check-pip-coupled-pressure.py "$nominal" --pair "$v/f2-none" "$v/f2-fdp" \
    --verified "$v/f2-checked/loop-trials.csv" --section-peaks --out "$v/f2-peaks.csv"
```

FDP の幅分割を変えるときは `--fdp 1 4 1`、`--fdp 1 8 1` などを指定する。A3 の周方向だけを変える場合は `--a3 1 2 1` と `--curved none` または `--curved a3` を使う。係数感度は各条件で `--scale 2` を追加した独立の往復も解き、元と同じ格子・補間の試行と一緒に `check-pip-loop.py` で照合する。

`--section-peaks` の 4 桁の添字は、主面の元の節点、相手面の元の節点、補間、追加節点の変形の順。0 と 1 はそれぞれ左と右の変形。`within` は貫入上界を全段階で守った交換順序の数。`limited_` の列はその順序のみの集計で、接頭辞のない 4 項には全 24 順序の形式的な平均と範囲を残す。途中の組合せに非接触があれば寄与を補完しない。

### 面圧と A3・FDP の表面応力を同じ接触点で照合する

上の `paired_layers`、`v`、`sweep` と断面の往復計算を使う。次の例は全体の計算と連成の計算をそれぞれ別の出力から検査する。各系列の内部と、比較画面への取り込み時に、A3 の指定面の初期座標と節点の順を照合する。

```bash
layers=()
for n in two four eight sixteen thirty_two; do
    layers+=("$(pip_source_path paired_layers "volar_precision_$n")")
done
stress=("$py" tools/check-pip-surface-stress.py --all-faces --point fdp_a3 e73)
area=(--point fds_radial_fdp f35 --point fds_ulnar_fdp f35 --point fds_p2 f0)
"${stress[@]}" "${layers[@]}" "${area[@]}" --out "$v/stress-layers" || exit 1
"${stress[@]}" "${sweep[@]}" "${area[@]}" --parent "$nominal" --verified "$v/scale" \
    --out "$v/stress-scales" || exit 1

stress+=(--fixed-face 169 242)
"${stress[@]}" --out "$v/fixed-layers" "${layers[@]}" || exit 1
"${stress[@]}" --out "$v/fixed-scales" --parent "$nominal" --verified "$v/scale" "${sweep[@]}" || exit 1
trace=(--surface-solves "$v" --surface "$v/fixed-layers" --surface "$v/fixed-scales")
for n in 2 4; do
    "${stress[@]}" --parent "$nominal" --verified "$v/f$n-checked" --out "$v/fixed-f$n" \
        "$v/f$n-none" "$v/f$n-fdp" || exit 1
    trace+=(--surface "$v/fixed-f$n")
done
"$py" tools/render-pip-index.py --study "両面積分での層数" "$result/paired_layers" \
    "${trace[@]}" --out "$run/pressure-stress.html"
```

`--point` の引数は接触名と姿勢名。複数指定できる。`--fixed-face` は一つの接触対に限定する。番号は 1 始まりで、指定面に接触がなければ面積と荷重が 0、平均面圧と応力は空欄になる。`surface.csv` の `rank` は元の P95 面、`fixed` は材料面、`integrated_face` は再積分で順位を取り直した面である。初期状態と姿勢を揃えるため、画面では伸展 73° の検査、各面で 4 点と 8 点の両方、往復を完了した試行を要する。図に使用した数値と試行の署名は CSV で取り出せる。`--single-step` では直前の状態を全体の親から受け継ぎ、指定した各増分だけを再度解いた別の試行を照合できる。画面の往復試行には加えない。

面積と摩擦の検査では上の `stress`（固定面を含む）に `--transfer` を加える。軟組織の両面を使う接触に限る。

```bash
"${stress[@]}" --transfer --out "$v/transfer-layers" "${layers[@]}" || exit 1
"${stress[@]}" --transfer --out "$v/transfer-scales" --parent "$nominal" --verified "$v/scale" "${sweep[@]}"
```

`mapped_primary_` と `mapped_secondary_` に続く `tilt_N`、`friction_N`、`area_effect_N` は、面の傾き・摩擦・応力の積分面積による力の差への符号付き寄与。`mismatch_L1_N` は各点で補正した後の絶対差の積分。`change_L1_N` は補正量の絶対値の積分で、補正前後の絶対差の変化の上界になる。比較にはいずれも `active_area_mm2` で割る。ここでの `mapped_..._area_mm2` は投影ごとの面積の総和で、相手面の接触部分の和集合とは限らない。

### 断面の補間と係数を一つずつ変更する

上の直線・三次の各解と同じ分割のまま係数を 2 倍にする。入力を並べる順は直線・公称、三次・公称、直線・2 倍、三次・2 倍。交互作用の集計は全往復の単独検査と一軸の比較に追加される診断。出力 `loop-endpoints.csv` は両方を変えた対角同士、`loop-interaction.csv` は姿勢ごとの 4 値である。

```bash
for shape in none fdp; do
    "${driver[@]}" "$v/f2-$shape-k2" --anchor all --fdp 1 2 1 --curved "$shape" --scale 2 || exit 1
done
cases=("$v/f2-none" "$v/f2-fdp" "$v/f2-none-k2" "$v/f2-fdp-k2")
out="$v/f2-interaction"
"$py" tools/check-pip-loop.py "$nominal" "${cases[@]}" \
    --interaction fdp-section --out "$out" || exit 1
"$py" tools/check-pip-coupled-pressure.py "$nominal" \
    --pair "${cases[0]}" "${cases[1]}" --pair "${cases[2]}" "${cases[3]}" \
    --verified "$out/loop-trials.csv" --contacts fdp_a3 --section-peaks \
    --section-poses e65 f88 f81 --out "$out/positions.csv" || exit 1
for pair in 01 23 02 13; do
    left=${pair:0:1}
    right=${pair:1:1}
    "$py" tools/check-pip-coupled-rank.py "$nominal" "$out" \
        "${cases[left]}" "${cases[right]}" --out "$out/rank-$pair" || exit 1
done
```

`--section-poses` は全姿勢から求めた最大差に指定姿勢を追加する。屈曲を f、伸展を e とする。各端点で全ての主面の荷重・面積と P95 を求解時の値と照合する。共通接触のない指定姿勢はエラー。係数だけを変えた場合は主面と相手面の順、初期座標、線維軸を照合する。片方の断面が既に三次の場合も同じ組織だけを切り替える。

A3 の周方向だけを変える対照では、`--fdp 1 2 1` を `--a3 1 2 1`、`--curved fdp` を `--curved a3`、`--interaction fdp-section` を `--interaction a3-section` に替え、直線と三次を公称・2 倍でそれぞれ解く。結果は空の別フォルダに保存し、上の `cases` を同じ順序の 4 試行に置き換える。A3 の対照で再積分した姿勢は `--section-poses e75 f63 f88`。

### 浅指屈筋腱を長手方向に 64 倍まで分ける

こちらは片側積分の親 `volar` を使う。両枝を同倍率で細分した上で全 4 組織を連成させる。

```bash
longdir="$run/fds-long"
mkdir "$longdir"
for n in 16 32 64; do
    "$py" tools/check-pip-coupled.py "$volar" "$longdir/fds$n" --anchor all --fds 1 1 "$n" || exit 1
done
"$py" tools/check-pip-loop.py "$volar" "$longdir"/fds{16,32,64} --out "$longdir/checked" || exit 1
"$py" tools/check-pip-coupled-rank.py "$volar" "$longdir/checked" "$longdir"/fds{16,32,64} --out "$longdir/rank"
```

### 断面の分割と新設点の運動を分ける

両面積分の `driver` と `nominal` は上と同じ。FDP 幅と A3 周方向の両方を元の 2 倍に分ける。以下では両方の補間方法を独立に替え、動きだけを制限した場合と全点を解く場合を同じ材料・接触条件で照合する。新設点を含む前回の解に親の変位増分を足す `--carry-shift 1` は初期値だけに用いる。

```bash
group="$run/fdp-a3-sections"
mkdir "$group"
inputs=()
for tie in none both; do
    extra=()
    if [[ $tie != none ]]; then extra=(--tie-sections "$tie"); fi
    for shape in none fdp a3 both; do
        trial="$group/$tie-$shape"
        "${driver[@]}" "$trial" --anchor all --fdp 1 2 1 --a3 1 2 1 \
            --curved "$shape" "${extra[@]}" --carry-shift 1 || exit 1
        inputs+=("$trial")
    done
done
"$py" tools/check-pip-loop.py "$nominal" "${inputs[@]}" \
    --interaction both-sections-tied --out "$group/comparison"
```

`--interaction both-sections` は同じ運動条件の中の 4 組。全 8 組を法線係数 2 倍でも作る場合は、別の出力先に `--scale 2` で解き直す。制限の有無をそろえて両倍率の 4 組ずつを渡すときは `--interaction both-sections-penalty` を使う。

追加点の変位を組織ごとに制限する検査では、上の `for tie in none both` を `for tie in none fdp a3 both` とする。係数を固定して、`--interaction both-sections-ties` に形状 4 種と運動の制限 4 種を全て組み合わせた 16 試行を渡す。形状を一つに固定した 4 試行なら `--interaction both-ties`。拘束力を元の節点にも戻した仕事と反力を検査する。

### 同じ直前の運動を使った分割方向の検査

[方向ごとの単独増分の診断](pip-coupled.md#直前まで同じ運動で分割する方向だけを替える)には、上の `nominal` と `driver` を使う。一次出力を残す親ディレクトリを共通にする。以下は接触の基準係数で 13 試行を作る例。

```bash
pip_probe_one() {
    local trial="$v/inc-f$1x$2x$3-a$4-k$5"
    "${driver[@]}" "$trial" --anchor all --fdp "$1" "$2" "$3" \
        --a3 "$4" 1 1 --scale "$5" --poses f88 e85 e73 || return 1
    group+=("$trial")
}
pip_probe_faces() {
    "$py" tools/check-pip-surface-stress.py "${group[@]}" --parent "$nominal" \
        --single-step --transfer --all-faces --point fdp_a3 f88 --point fdp_a3 e85 \
        --point fdp_a3 e73 --fixed-face 169 242 686 --out "$v/$1"
}
pip_probe_axes() {
    local n
    group=()
    pip_probe_one 1 1 1 1 "$1" || return 1
    for n in 2 4 8; do
        pip_probe_one "$n" 1 1 1 "$1" || return 1
        pip_probe_one 1 "$n" 1 1 "$1" || return 1
        pip_probe_one 1 1 "$n" 1 "$1" || return 1
        pip_probe_one 1 1 1 "$n" "$1" || return 1
    done
    pip_probe_faces "inc-faces-$1"
}
pip_probe_axes 1 || exit 1
"$py" tools/check-pip-increment-effects.py "$v/inc-faces-1" --coupled "$v" \
    --out "$v/inc-summary" || exit 1
```

`increments.csv` は 39 増分の面圧・材料応力と面全体での絶対差、`effects.csv` は 1→2、2→4、4→8、1→8 倍の同一姿勢内での内訳。順位の交代前後を同じ面番号で両方追える場合だけ、全域の荷重・面積、相対圧、交代の内訳を付ける。比較先の往復も `$v` の直下に保存し、`--loop` に `check-pip-loop.py` での検査先を渡すと、同じ分割・条件の履歴から `history.csv` に「往復 − 単独増分」を出す。基準のほか、`--a3 2 1 1`、`--fdp 2 1 1`、`--fdp 1 2 1`、`--fdp 1 4 1` を個別に使い、全て `--anchor all`、`--poses` なしで解いた試行を使う。親が異なる片側積分の試行は含めない。

### 変更する順を替えて、面圧の差を全方向に分ける

直前の 3 関数と `inc-faces-1` をそのまま使う。各係数について、4 方向を独立に 1・2 倍にした 16 通りのうち、基準と 1 方向だけ 2 倍の 5 通りは `pip_probe_axes` で既に解いている。他の 11 通りを次で補う。親の直前までの変位と速度は公称で共通。係数を変更するときも、変更は解き直す増分だけに入れる。

```bash
pip_probe_combinations() {
    local t w l a
    group=()
    for t in 1 2; do
        for w in 1 2; do
            for l in 1 2; do
                for a in 1 2; do
                    if ((t+w+l+a >= 6)); then
                        pip_probe_one "$t" "$w" "$l" "$a" "$1" || return 1
                    fi
                done
            done
        done
    done
    pip_probe_faces "inc-cross-$1"
}
pip_probe_axes 2 || exit 1
pip_probe_combinations 1 || exit 1
pip_probe_combinations 2 || exit 1
"$py" tools/check-pip-increment-effects.py "$v"/inc-{faces,cross}-{1,2} \
    --coupled "$v" --joint --view --out "$v/inc-compare" || exit 1
```

`paths.csv` に 24 通りの順序（法線係数を固定）、120 通りの順序（係数の変更を含む）での寄与の平均、最大と最小を保存する。順序は、同じ姿勢でどの因子から条件を替えて差を取るかを表す。各条件は同じ親の直前の運動から独立に解く。方向・係数・姿勢のどれかが抜けた状態や重複した組は棄却する。`--view` による `index.html` は試行同士の差と往復試行からの差を区別する。`--loop` 省略時は独立に解いた往復との表を省く。

[順位面が交代した 1 件](pip-coupled.md#分割する順序によらず同じ方向に働く要因)と、元の順位面上での面圧差が最も大きい 1 件について、同じ番号の面の値を直接比べるには次を追加する。

```bash
"$py" tools/check-pip-surface-stress.py \
    "$v/inc-f2x1x1-a2-k2" "$v/inc-f2x2x1-a2-k2" --parent "$nominal" \
    --single-step --point fdp_a3 e85 --all-faces --fixed-face 86 251 744 \
    --out "$v/inc-rank"
```

`surface.csv` の `zone=fixed` で、`face` が比較する面、`order` が区間ごとの点数、`pressure_MPa` がその面の荷重を接触面積で割った値。`integrated_face` はその点数で順位を取り直した面の番号。
