# PIP の外縁、停止部と付着解除を再検査する

[準備と全体入力](pip-reproduce.md)で作った Bash の `py`、`run`、`all`、`pip_source_path` を使う。全試験を再計算する必要はない。以下の親の計算が終わった時点で、その親を使う節を実行できる。節ごとに新しい出力先を使い、過去の解への書き込みは避ける。検査で棄却となるケースもある。既存の出力があることだけで採用を決めず、ソルバの終了理由、検査表と比較結果を確認する。

## 中央索と基節骨の順位面

[全体モデルの 16・32 層の比較](pip-refinement.md#32-層で再び現れた基節骨側の面圧差)で、面番号、接触面積、同じ面を追った圧力を照合する。切り出しの両端・層分割・法線剛性を独立に選び、全 8 通りの釣り合いを同じ初期条件の規則で解く。姿勢は屈曲なら `f`、伸展なら `e` の後に角度を書く。面の交代が起きた姿勢で 16 層と 32 層の P95 の中点を面積差の診断に使う。接触圧力を判定する分位は元の 95% のまま。

```bash
for suffix in "" "_graded"; do
    stem="dorsal_footprint_section4$suffix"
    a=$(pip_source_path dorsal_layers "${stem}_sixteen")
    b=$(pip_source_path dorsal_layers "${stem}_thirty_two")
    p="$run/rank-$stem"
    "$py" tools/check-pip-rank.py "$a" "$b" --all-steps --out "$p.csv"
    "$py" tools/check-pip-rank-margin.py "$a" "$b" --reproject --out "$p-margin"
    local_probe=("$py" tools/check-pip-rank-transfer.py "$a" "$b")
    "${local_probe[@]}" --poses f62 --out "$p-base" || exit 1
    for q in 2 8; do
        "${local_probe[@]}" --poses f62 --order "$q" --out "$p-o$q" || exit 1
    done
    for span in short long; do
        "${local_probe[@]}" --poses f62 --span "$span" --out "$p-$span" || exit 1
    done
    "${local_probe[@]}" --poses f60 f64 --out "$p-near"
done
```

`parents.csv` は全体での測定値、`states.csv` は局所の独立した解の値。後者の `mask` は両端、層分割、法線剛性が 32 層由来ならそれぞれ 1、2、4 を加算した値。再積分列は保存変形を固定した診断値。全 6 順序で交換したときの平均・範囲と全体との差を `effects.csv` に保存する。

[64 層まで追う場合](pip-refinement.md#全体モデルを-64-層まで解き直す)は `footprint_layers` を用意し、同じ姿勢・同じ面積順位の境界と、最大差を選び直す比較を両方取る。前者では `--next` を指定し、16・32 層で選んだ姿勢と圧力境界を固定する。中間の 32 層で面番号、面積、P95 と高圧側の面積が再現されることを確認し、`rank-continuation.csv` に 32・64 層の値と基準となる 16 層の値を保存する。後者は 32・64 層の全姿勢を使う。

```bash
for suffix in "" "_graded"; do
    stem="dorsal_footprint_section4$suffix"
    a=$(pip_source_path footprint_layers "${stem}_sixteen")
    b=$(pip_source_path footprint_layers "${stem}_thirty_two")
    c=$(pip_source_path footprint_layers "${stem}_sixty_four")
    p="$run/rank-$stem-64"
    "$py" tools/check-pip-rank-margin.py "$a" "$b" --next "$c" --reproject --out "$p-margin"
    "$py" tools/check-pip-rank.py "$b" "$c" --all-steps --out "$p.csv"
done
```

次に、両端と接触剛性を細かい方の解に固定して線維方向を変える。四つの線維方向のうち、要素の辺を使う条件は元の `mask=5,7` と照合してから重複を除く。32・64 層では 16 層の軸を継承する場合も検査する。前後の姿勢は端面などの 8 条件だけを再検査する。

```bash
sites=()
for suffix in "" "_graded"; do
    stem="dorsal_footprint_section4$suffix"
    a=$(pip_source_path dorsal_layers "${stem}_sixteen")
    b=$(pip_source_path dorsal_layers "${stem}_thirty_two")
    p="$run/rank-$stem"
    "$py" tools/check-pip-rank-fibers.py "$a" "$b" --transfer "$p-base" \
        --refine 2 --out "$p-fibers" || exit 1
    "$py" tools/check-pip-rank-sites.py "$a" "$b" --transfer "$p-base" \
        --fibers "$p-fibers" --pose f62 --out "$p-f62" || exit 1
    sites+=("$p-f62")
    for pose in f60 f64; do
        "$py" tools/check-pip-rank-sites.py "$a" "$b" --transfer "$p-near" \
            --pose "$pose" --out "$p-$pose" || exit 1
        sites+=("$p-$pose")
    done
done
"$py" tools/render-pip-rank-sites.py "${sites[@]}" --out "$run/rank-sites"
```

`check.csv` は平衡・貫入・投影の照合結果。`geometry.json` と `contacts.json` に両骨、変形後の中央索の上下面と面ごとの接触点を残す。描画前に CT 形状、面番号、面積、荷重、順位、集計値とファイルのハッシュを検査する。画面の展開図は材料座標の格子を表示し、骨面上の位置は立体図で確認する。

## 浅指屈筋腱の外縁

親は `sections` の `volar_section4_two`。CT 骨面に新しい停止点も登録する比較先は `fds_margin` の `volar_section4_fds_margin_x2` など。いずれも区間積分を実装した FEBio で解く。両縁の三次分割は `edge3`、外縁に二倍刻みで節点を置く場合は `dyadic`、そのうえで停止位置を CT に再登録し線維軸と自動接触係数も更新する場合は `registered` を指定する。[比較の解釈](pip-coupled.md#接触側の縁を重点的に細分する)も参照。

```bash
volar=$(pip_source_path sections volar_section4_two)
margin="$run/margin"
mkdir -p "$margin"
coupled=tools/check-pip-coupled.py
"$py" "$coupled" "$volar" "$margin/control" --anchor all

margin_series() {
    local kind=$1 top=$2 n dst
    shift 2
    local -a sources=() targets=() paths=()
    for n in "$@"; do
        dst="$margin/$kind-$n"
        "$py" "$coupled" "$volar" "$dst" --anchor all --fds 1 "$n" 1 \
            --fds-spacing "$kind" || return 1
        sources+=("$dst")
        if [[ "$kind" == registered ]]; then
            targets+=(--target "$kind-$n" "$(pip_source_path fds_margin "volar_section4_fds_margin_x$n")")
        fi
    done
    paths=("${sources[@]}")
    if [[ "$kind" == edge3 ]]; then paths=("$margin/control" "${sources[@]}"); fi
    "$py" tools/check-pip-loop.py "$volar" "$margin/control" "${sources[@]}" \
        "${targets[@]}" --out "$margin/check-$kind" || return 1
    "$py" tools/check-pip-partition.py "$volar" --series "${paths[@]}" \
        --verified "$margin/check-$kind/loop-trials.csv" --top "$top" --order 4 \
        --out "$margin/$kind.csv" --curves "$margin/$kind-curves.csv"
}

margin_series edge3 4096 2 4 8 16
margin_series dyadic 2048 2 4 8 16
margin_series registered 2048 2 4 8 16
"$py" tools/render-pip-partition.py --series "$margin"/{edge3,dyadic,registered}.csv \
    --checks "$margin"/check-{edge3,dyadic,registered} --out "$margin/view"
```


同じ幅倍率で停止部の登録だけを変更した試験を比べる。面積と法線荷重の再積分では、元の面ごとに順位を計算する。
```bash
registration_cases=()
for n in 2 4 8 16; do
    registration_cases+=(--pair "$margin/dyadic-$n" "$margin/registered-$n")
done
"$py" tools/check-pip-registration-pressure.py "$volar" "${registration_cases[@]}" \
    --verified "$margin"/check-{dyadic,registered}/loop-trials.csv \
    --out "$margin/registration"
"$py" tools/check-pip-registration-contact.py "$volar" "$margin" "$margin/registration" \
    --levels 16 --angles 15 16 17 --scales 2 4 8 --out "$margin/registration-check"
```

`registration/steps.csv` は元と再登録後の P95 と各順序の寄与、`registration/states.csv` は交換した 16 通りの値。4 桁の列 `order` は停止点、その他の主面、その他の相手面、法線係数の順で、1 は再登録側を使う。`registration-check/ranks.csv` では接触した面の変化を、`sampling.csv` では面内の再分割と積分規則への感度を調べる。いずれも[原因の診断](pip-coupled.md#停止点をct面に置き直す効果を同じ分割数で比べる)に用いる。

- 2・4・8 に絞る場合、集計の最小の `top` は三次分割で 512、二倍刻みで 1,024。等間隔の細分は 1 倍の対照を含める。二倍刻みは元の 1 倍を 3 段階比較に入れない。節点の配置が違う。
- `loop-trials.csv` で単独検査と実装間の対応、`loop-target.csv` で節点差や主面ごとの荷重と面積、`loop-curves.csv` で曲線の差、`loop-trends.csv` で三段階の判定を確認する。単独検査と実装間の照合だけを通った場合にも、個々の細分方向が不合格の可能性がある。
- 圧力を分けた `*-curves.csv` は原因の診断で、主面を集計し直した値は正式な判定には使わない。異なる剛性係数と材料方向を一つの格子差にまとめる場合、親の材料軸の一致を前提とする交差評価は使えない。
- A3 の周方向だけを変えるときは `--a3 1 "$n" 1`、長手だけのときは `--a3 1 1 "$n"` を使う。FDP の幅と長手を同時に細分して立体同士を照合するときは、例えば `--fdp 1 2 4 --fdp-axis grid` と `lengths` の `volar_section4_facets_x2_longitudinal_x4` が対応する。

## 立体の内外判定の再検査

通常の集計で `results/checks.json` を生成した試行について、巻き数による照合で疑似法線から符号が変わった全標本を検算する。例は非等間隔 32 層。`--out` は新しい出力先を指定する。

```bash
graded32=$(pip_source_path volar_grading volar_section4_graded_thirty_two)
"$py" tools/check-pip-winding.py "$graded32" --out "$run/winding-graded32"
graded64=$(pip_source_path footprint_layers dorsal_bond_section4_graded_sixty_four)
"$py" tools/check-pip-winding.py "$graded64" --out "$run/winding-back64"
```

元の登録・入力・XPLT を照合し、`checks.json` と同じ順に標本を再構成する。全三角形の立体角和と各三角形の面内・辺・頂点への距離を独立に求め、保存した疑似法線による距離、交差数、巻き数と比較する。`diagnostic.json` にハッシュと誤差の最大値、符号の相違があれば `points.csv` に各標本の位置、最近点、姿勢、符号、交差数を記録する。`projected_mm` は疑似法線への射影で、距離の大きさは `signed_mm` の絶対値を使う。[検算内容](pip-methods.md#掌側を薄く分割したときの内外判定)を参照。

## 中央索と支持層の接触

[局所立体の切り出し](pip-reproduce.md#中央索と付着層の近位縁)で作成した `parent`（`t4-b4-E6-c96-s4-uniform`）を使用する。屈曲 90°。壁の向きごとに初期形状を決め、深さ 6、長手 4・5・6 を使う。次の例では壁の反力を加える前の試行も出力を残し、検査を通す。重なりによる棄却が見つかった場合は、自由解での釣り合いを再検査して接触の初期値にだけ利用する。

```bash
tip="$run/attachment-series"
mkdir -p "$tip"
wall_base() {
    local trial=$1 side=$2 t=$3
    shift 3
    local s="$tip/$trial-x$t"
    "$py" tools/check-pip-bond-refinement.py "$parent" --out "$s" \
        --recess 0.25 --grade bone --rule gauss4 --profile proximal \
        --compression 2 --distortion 0.25 --width 1 --length 2 --tip "$t" \
        --tip-depth 6 --wall-depth 2 --p2-order 4 --order 8 --poses f90 \
        "--$side-lip" "$@" || test -s "$s/source.json" || return 1
    "$py" tools/summarize-pip-bond-refinement.py "$s" --parents "$parent" --out "$s-check"
}
wall_solve() {
    local trial=$1 t=$2 tag=$3
    shift 3
    local s="$tip/$trial-x$t" dest="$tip/$trial-x$t-$tag"
    "$py" tools/check-pip-fold.py "$parent" "$s" "$dest" \
        --mode edges --layers 24 --columns "$((t+2))" --density 4 --audit 8 \
        --shared-edge --side-edges --fan-ridges --transverse --continuous-rim \
        --closing-only --tendon-edges --track-active "$@" || return 1
    "$py" tools/summarize-pip-fold.py "$dest" --parents "$parent" --bases "$s" \
        --out "$dest-check" || return 1
    "$py" tools/check-pip-attachment-gradient.py --wall "$dest" --bases "$s" \
        --wall-verified "$dest-check" --all-rim --out "$dest-gradients"
}

for side in proximal distal; do
    for t in 4 5 6; do
        bases=()
        walls=()
        checks=()
        for mode in plain matrix fiber both; do
            trial=$side-$mode
            opts=()
            if [[ "$side" == distal ]]; then opts+=(--parabolic-seed); fi
            if [[ "$mode" == matrix || "$mode" == both ]]; then opts+=(--matrix-depth 0.25); fi
            if [[ "$mode" == fiber  || "$mode" == both ]]; then opts+=(--fiber-depth 0.25); fi
            wall_base "$trial" "$side" "$t" "${opts[@]}" || exit 1
            if [[ "$side" == distal && "$t" == 6 ]]; then
                seed=5
                if [[ "$mode" == plain ]]; then seed=4; fi
                wall_solve "$trial" "$t" interp --predictor \
                    --seed-from "$tip/$trial-x$seed-early" || exit 1
                tag=interp
            else
                wall_solve "$trial" "$t" early --early-edges --predictor || exit 1
                tag=early
            fi
            bases+=("$tip/$trial-x$t")
            walls+=("$tip/$trial-x$t-$tag")
            checks+=("$tip/$trial-x$t-$tag-check")
        done
        "$py" tools/check-pip-transition.py "$parent" --bases "${bases[@]}" \
            --wall "${walls[@]}" --verified "${checks[@]}" --out "$tip/split-$side-$t" || exit 1
    done
done
```

`transition-split.csv` の `peak_stations_MPa` は、両端で最大を与えた位置をそれぞれ固定した評価も含む。組合せごとに最大を取り直す `peak_MPa` とは内訳が違う。体積平均とエネルギーの比較では、最大の位置の項を使わない。

```bash
wall_solve distal-plain 6 early --predictor --early-edges
wall_solve distal-matrix 6 early --predictor --early-edges
wall_solve distal-plain 6 plain --early-edges
reaction_pair() {
    local stem="$tip/distal-$1-x6"
    "$py" tools/check-pip-contact-basis.py "$parent" "$stem" --wall "$stem-$2" "$stem-$3" \
        --verified "$stem-$2-check" "$stem-$3-check" --out "$tip/basis-$1-$2-$3"
}
reaction_pair plain early interp
reaction_pair matrix early interp
reaction_pair plain plain early
```

`diagnostic.json` は二つの解の乗数を交換した結果、数値階数、節点力が変わる成分、同じ辺上で接触位置が重なったときの接線力を記録する。`active.csv` は候補番号と 8 節点ごとの比較。`--free-stations` は摩擦のない壁の辺に沿う接線力を検出し、固定標本の乗数を予測の 1 回だけ解放する。`--verbose` で解放した番号と活動点を追跡できる。

腱側の厚み分割だけを変える場合は `wall_base` の末尾に `--tendon-depth 4` または `--tendon-depth 8` を追加する。省略時は `--tip-depth` と同じ。長手と支持層を固定したうえで、同じ接触設定で求解し、`tools/check-pip-rim-peak.py` に格子と検査記録を組にして渡す。

### 積分点と要素全体の比較

固定標本を解放する予測と、中央索の厚み分割の対照には、上の関数をそのまま用いる。中央索 16 層には既存の `distal-plain` を使う。長手 6 では、同じ格子で初期値が違うと結果が変わったため、長手の粗い解から始めた系列にそろえる。

```bash
wall_solve distal-plain 6 free --early-edges --free-stations --verbose
reaction_pair plain free early
for n in 4 8; do
    trial=distal-thin$n
    for t in 4 5 6; do
        wall_base "$trial" distal "$t" --parabolic-seed --tendon-depth "$n" || exit 1
        if [[ $t == 6 ]]; then
            wall_solve "$trial" 6 interp --predictor --seed-from "$tip/$trial-x5-early" || exit 1
        else
            wall_solve "$trial" "$t" early --predictor --early-edges || exit 1
        fi
    done
done
wall_solve distal-thin4 6 early --predictor --early-edges
reaction_pair thin4 early interp
for t in 4 5 6; do
    tag=early
    if [[ $t == 6 ]]; then tag=interp; fi
    bases=()
    walls=()
    checks=()
    for trial in distal-thin4 distal-plain distal-thin8; do
        s="$tip/$trial-x$t"
        bases+=("$s")
        walls+=("$s-$tag")
        checks+=("$s-$tag-check")
    done
    "$py" tools/check-pip-rim-peak.py "$parent" --bases "${bases[@]}" --wall "${walls[@]}" \
        --verified "${checks[@]}" --out "$tip/central-depth-$t" || exit 1
done
```

[積分次数の対照](pip-enthesis.md#積分点の最大値と要素内の最大値は同じ方向に変わるか)は遠位向きの自由壁、移行なし、長手 6 の `early` を基準にする。最初のコマンドは変位固定での再積分、次のループは反力を含めた再平衡、最後は各ファイルからの照合である。順番に実行すれば、高次の変形勾配と接線を複数の試行で同時に保存する必要がない。

```bash
s="$tip/distal-plain-x6"
src=("$parent" "$s" "$s-early" "$s-early-check")
"$py" tools/check-pip-rim-integration.py "${src[@]}" --gauss 3 4 5 6 --out "$tip/force"
solutions=()
for q in 25 26 27 28 34 36 44 46 48; do
    trial="$tip/rule-$q"
    "$py" tools/check-pip-fold-quadrature.py "${src[@]}" --central "${q:0:1}" \
        --support "${q:1:1}" --out "$trial" || exit 1
    solutions+=("$trial")
done
"$py" tools/check-pip-fold-quadrature.py "${src[@]}" --central 2 --support 5 \
    --replay "$tip/rule-25" --out "$tip/replay-25"
"$py" tools/check-pip-shear-envelope.py "${src[@]}" --equilibria "${solutions[@]}" \
    --out "$tip/envelope"
```

`bounds.csv` の `element` は 1 始まり。`layer`、`row`、`col` は 0 始まり。要素内の座標は 0 から 1 で長手、幅、深さの順。前の解を保存したファイル群と出力先を分ける。再生した 2・5 点の例では配列、表と診断記録が元の出力とバイト単位で一致した。

### 体積積分の区画だけを細分する

[同じ要素の中での比較](pip-enthesis.md#同じ要素の積分区間を部分的に分ける)では、各方向の積分次数に加えて `--ratio` を指定する。細分は支持層に限る。値を大きくするほど区画中の行列式の変動に対する制限が厳しくなる。区画を決める種は元の平衡点で共通とし、途中の求解結果は受け渡さない。

```bash
subcells() {
    local stem="$tip/$1" mode=$2 label=$3 q trial
    shift 3
    local -a src=("$parent" "$stem" "$stem-$mode" "$stem-$mode-check")
    local -a solutions=()
    for q in "$@"; do
        trial="$tip/$label-$q"
        "$py" tools/check-pip-fold-quadrature.py "${src[@]}" \
            --central "${q:0:1}" --support "${q:1:1}" --ratio "0.${q:2:2}" \
            --out "$trial" || return 1
        solutions+=("$trial")
    done
    "$py" tools/check-pip-shear-envelope.py "${src[@]}" --equilibria "${solutions[@]}" \
        --out "$tip/$label-envelope"
}
subcells distal-plain-x6 early cells-2 2410 2420 2430 2440 2450 2460
subcells distal-plain-x6 early cells-4 4440 4450 4460 4540 4640
s="$tip/distal-plain-x6"
"$py" tools/check-pip-fold-quadrature.py "$parent" "$s" "$s-early" "$s-early-check" \
    --central 2 --support 4 --ratio 0.40 --replay "$tip/cells-2-2440" --out "$tip/replay-cells"
```

`diagnostic.json` の `partition` に区画数、分けた要素数、要素当たりの最大区画数と分割のハッシュを残す。照合時には同じ種から分割を作り直す。`responses.csv` の `integrated_` で始まる列は区画内の新しい積分点で評価した量。`bounds.csv` の `support_max_shear_MPa` はその積分点での最大、`fixed_max_shear_MPa` は同じ解を分割前の点で読んだ最大。`envelope_lower_MPa` と `envelope_upper_MPa` は支持層全体での下限と上限である。

### 材料の切替と積分区画を分ける

長手 6 で各条件の元の平衡点から別々に積分区画を作る場合は、次を実行する。[付着縁にある接触点の移動](pip-enthesis.md#端点への接触の移動と反復の停滞)を詳しく記録する場合は `tools/check-pip-fold-quadrature.py` に `--verbose` を付ける。転移前後の活動点を `edge` の行で確認できる。

```bash
subcells distal-matrix-x6 interp matrix-6 2440 2460
subcells distal-fiber-x6  interp fiber-6 2440 2460
subcells distal-both-x6   interp both-6 2440 2460 2430
```

[積分区画を全材料で共通にする試験](pip-enthesis.md#材料の異なる4組で積分区画と評価位置をそろえる)では、4 条件のうちどれかで行列式の変動が大きい区画を分け、全てを同じ積分則で解き直す。長手 6 は移行なしを長手 4 から、他の 3 条件を長手 5 から補間した元の解にそろえる。以下は bash で実行する。

```bash
for t in 4 5 6; do
    inputs=()
    mode=early
    if [[ "$t" == 6 ]]; then mode=interp; fi
    for mat in plain matrix fiber both; do
        src="$tip/distal-$mat-x$t"
        inputs+=(--case "$src" "$src-$mode" "$src-$mode-check")
    done
    for q in 2440 2460 4440; do
        sample="$tip/shared-$t-$q"
        "$py" tools/check-pip-rim-materials.py "$parent" "${inputs[@]}" \
            --central "${q:0:1}" --support "${q:1:1}" --ratio "0.${q:2:2}" --out "$sample" || exit 1
        "$py" tools/check-pip-rim-fibers.py "$parent" "$sample" "${inputs[@]}" \
            --out "$sample-fibers" || exit 1
    done
done
```

再生には、同じ条件の `check-pip-rim-materials.py` で `--replay "$sample"` を指定して出力先を変える。格子・材料軸・接触条件と全ての初期値のハッシュを確認し、同じ初期値から分割を再生する。各サブフォルダの圧縮反力と節点位置を読み込み、支持層の内力を改めて積分する。

- 4 行の `bounds.csv` は各材料で釣り合ったときの検査と最大応力範囲。64 行の `witnesses.csv` は変形場・材料・評価点の組合せ。5 行の `effects.csv` は材料の両成分、変形場と位置の寄与を全 24 順序で平均した結果。`_min_MPa` と `_max_MPa` の列は順序による範囲であり、信頼区間ではない。
- 線維の検査では `stations.csv` で移行する線維の軸と支持要素の長手軸を区別する。`effects.csv` は変形場を体積と等容変形に分け、他の 2 項を線維と位置とした場合の寄与。`tension.csv` は移行域の積分点で求めた伸びと引張エネルギーで、最大値を含む要素の全域の保証には使わない。

### 付着縁の材料・姿勢・厚さを別々に変える

[付着縁での角度による変化](pip-enthesis.md#付着開始線を越えた接触と角度による変化)の再計算。上の `shared-6-2440` を使う。`inputs` は上の材料 4 種、長手 6 の `interp` の組。最初に材料別の結果を集め、等容変形に対する追加抵抗だけを変える。

```bash
sample="$tip/shared-6-2440"
inputs=()
for mat in plain matrix fiber both; do
    src="$tip/distal-$mat-x6"
    inputs+=(--case "$src" "$src-interp" "$src-interp-check")
done
local_pip=("$parent" "$sample" "${inputs[@]}")
shape_args=()
for mat in plain matrix fiber both; do
    for k in 0.0625 1; do
        dest="$tip/shape-$mat-$k"
        "$py" tools/check-pip-rim-shape.py "${local_pip[@]}" --material "$mat" \
            --distortion "$k" --out "$dest" || exit 1
        shape_args+=(--shape "$dest")
    done
done
for t in 6 5 4; do
    for q in 2440 2460 4440; do
        base="$tip/shared-$t-$q"
        shape_args+=(--study "$base" "$base-fibers")
    done
done
"$py" tools/render-pip-rim-stress.py "${shape_args[@]}" --out "$tip/shape-view"
```

下の `turn` は折り返しの平衡点から始める局所試験。姿勢 60 が 90°。57 は屈曲側、63 は伸展側の 85° に対応する。角度の向きと、計算した順番を区別する。`--predict-at` は指定した姿勢に移るときの初期値を複数の予測段階で決める。予測段階の更新も姿勢の反復上限に含まれる。材料名 `both` は基質と引張線維の両方を移行した条件。

```bash
paths=()
for end in 57 63; do
    for mat in plain both; do
        path="$tip/turn-$mat-$end"
        opts=(--material "$mat" --begin turn --end "$end" --bonded-columns 2)
        if [[ "$mat" == both ]]; then
            opts+=(--tangent-screen --predict-at "$end" 2)
        fi
        "$py" tools/check-pip-rim-path.py "${local_pip[@]}" "${opts[@]}" --out "$path" || exit 1
        "$py" tools/check-pip-rim-jump.py "${local_pip[@]}" --history "$path" \
            --order 4 8 16 --out "$path-jump" || exit 1
        paths+=("$path-jump")
        "$py" tools/check-pip-rim-coverage.py "${local_pip[@]}" --history "$path" \
            --sweep --out "$path-coverage" || exit 1
    done
done
"$py" tools/render-pip-rim-path.py "${paths[@]}" --out "$tip/path-view"
```

- `--bonded-columns 2` と `--tangent-screen` をともに外すと、旧条件の近位自由面だけを探索する。`check-pip-rim-coverage.py` はその解についても接着側の 2 列を追加検査する。線形に補間したときの重なりの下限が許容を超えた場合と、上限が確定しなかった場合を区別する。
- `--begin zero --end 108` は無負荷からの試行。移行なしで両側を探索し、さらに `--ridge-wall` を追加すると、腱下面の三角面の稜と支持層の双一次面の内部接触も調べる。`--replay` は同じ条件の先行解の各姿勢を検算し直して、続きだけを解く。`--before-ridges` を併用した場合に限り、稜の追加前の両側探索を読み直し、新候補の反力をゼロから検査する。棄却した姿勢は引き継がない。
- 折り返しの 4 姿勢が持つ位置を保ち、間の姿勢を個別に解くには下の `--step` で区間の終点を選ぶ。`intervals.csv` の `leaf=True` の行が最終的な区間。全区間の判定は `diagnostic.json` の `covered` を参照する。仕事の値はこの短い区間の検算で、全往復の結果に加算していない。

```bash
for mat in plain both; do
    path="$tip/turn-$mat-57"
    for end in 59 58 57; do
        "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$path" \
            --step "$end" --out "$path-step-$end"
    done
done
```

無負荷から両方向の 85° まで進めた結果と、90° から始めた結果を突き合わせる。計算中の出力を読むときも、入力から当該保存点までの記録の連鎖と予測法を照合する。反力交換の試験は平衡点が少なくとも片方で接触している姿勢を指定する。

```bash
cycle="$tip/history-both"
"$py" tools/check-pip-rim-path.py "${local_pip[@]}" --material both --begin zero --end 63 \
    --bonded-columns 2 --tangent-screen --predict-at 63 2 --out "$cycle"
for end in 57 63; do
    "$py" tools/check-pip-rim-reaction.py "${local_pip[@]}" --history "$tip/turn-both-$end" \
        --comparison "$cycle" --out "$cycle-exchange-$end"
done
```

無負荷から全往復を解き、重なりが許容を超えた区間だけを二等分する。下の 59～62 は元の姿勢の番号。異なる履歴では `intervals.csv` で該当区間の終点を確認する。欠落・重複・別履歴の挿入は `check-pip-rim-cycle.py` が拒否する。中間の解は解き直し、保存済みの姿勢は置き換えない。

```bash
full="$tip/full-both"
"$py" tools/check-pip-rim-path.py "${local_pip[@]}" --material both --begin zero --end 108 \
    --bonded-columns 2 --tangent-screen --predict-at 63 2 --out "$full"
"$py" tools/check-pip-rim-jump.py "${local_pip[@]}" --history "$full" \
    --order 4 8 16 --out "$full-jump"
"$py" tools/check-pip-rim-coverage.py "${local_pip[@]}" --history "$full" \
    --sweep --out "$full-coverage"
segments=()
for j in 59 60 61 62; do
    "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$full" \
        --step "$j" --out "$full-seg-$j" || exit 1
    segments+=("$full-seg-$j")
done
"$py" tools/check-pip-rim-cycle.py "${local_pip[@]}" --history "$full" \
    --coverage "$full-coverage" --segments "${segments[@]}" --out "$full-adaptive"
"$py" tools/render-pip-rim-path.py "$full-jump" --coverage "$full-coverage" \
    --cycle "$full-adaptive" --out "$full-view"
```

材料移行なしで稜と壁の接触を両側に加えた往復も同じ順に作る。途中の境界条件と予測方法は保存した姿勢ごとに検査する。初回 23 区間目と 98 区間目は中点だけ左端と右端にそれぞれ寄せて予測し、その先には両端の平均を使った。下の指定は、先行試行からその中点だけを検算して読み直す手順を一回で再現する。再計算途中の状態を使う場合は、`--midpoint-seed` を外して `--replay` で同じ区間のフォルダを渡す。別の区間や任意の位置を使えないようにする。

```bash
plain="$tip/full-plain"
"$py" tools/check-pip-rim-path.py "${local_pip[@]}" --material plain --begin zero --end 108 \
    --bonded-columns 2 --ridge-wall --predict-at 59 secant --out "$plain"
"$py" tools/check-pip-rim-jump.py "${local_pip[@]}" --history "$plain" \
    --order 4 8 16 --out "$plain-jump"
"$py" tools/check-pip-rim-coverage.py "${local_pip[@]}" --history "$plain" \
    --sweep --implicit-bound --out "$plain-coverage"
extra=()
for j in 23 24 45 57 58 59 60 61 62 63 64 76 97 98; do
    opts=(--implicit-bound --seed blend)
    case "$j" in
        23) opts+=(--max-depth 7 --midpoint-seed left) ;;
        24) opts=(--seed left) ;;
        98) opts+=(--max-depth 7 --midpoint-seed right) ;;
    esac
    "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$plain" \
        --step "$j" "${opts[@]}" --out "$plain-seg-$j" || exit 1
    extra+=("$plain-seg-$j")
done
"$py" tools/check-pip-rim-cycle.py "${local_pip[@]}" --history "$plain" \
    --coverage "$plain-coverage" --segments "${extra[@]}" --out "$plain-adaptive"
"$py" tools/render-pip-rim-path.py "$full-jump" "$plain-jump" \
    --coverage "$full-coverage" --cycle "$full-adaptive" \
    --coverage "$plain-coverage" --cycle "$plain-adaptive" --out "$tip/cycles-view"
```

`--implicit-bound` は双一次面の陰関数と投影領域を同じパラメータ区画で囲う。いずれも 10⁻⁶ mm の許容値を維持する。`check-pip-rim-cycle.py` に `--common-wall` と新しい出力先を指定すると、二つの履歴で接着側の投影による候補削減を止め、両側の稜と壁の接触、厚さ辺を挟む両側の支持、有限面の分離を同じ条件で調べる。元の反力配列を節点番号と接触種類で対応させ、追加候補には反力ゼロを仮定する。元の平衡が成立しなければ停止する。

次は支持層の 2 層だけを厚さ方向に分ける。`--boundary` は骨側を 0 とする内部の境界番号。積分を細分した粗い解と、節点も追加した細かい解を同じ積分位置で検査する。`--equilibrium` は結果の集計時に両方の力と隙間を再計算する。局所の最大値を与えた物質座標と、どの要素側からその位置を測ったかを記録する。

```bash
depth_study() {
    local mat=$1 step=$2 layer=$3 k prefix dst previous=
    local -a refined=()
    prefix="$tip/turn-$mat-57"
    for k in 2 4 8; do
        dst="$prefix-at$step-z$layer-x$k"
        if ! "$py" tools/check-pip-rim-depth.py "${local_pip[@]}" --history "$prefix" \
            --step "$step" --boundary "$layer" --factor "$k" --out "$dst"; then
            test -n "$previous" || return 1
            dst="$dst-continued"
            "$py" tools/check-pip-rim-depth.py "${local_pip[@]}" --history "$prefix" \
                --step "$step" --boundary "$layer" --factor "$k" --out "$dst" \
                --seed-depth "$previous" || return 1
        fi
        previous=$dst
        refined+=("$dst")
    done
    "$py" tools/check-pip-rim-layers.py "${local_pip[@]}" --history "$prefix" \
        --series "${refined[@]}" --equilibrium --out "$prefix-at$step-z$layer"
}
depth_study plain 57 23
depth_study plain 60 23
depth_study both  57 23
depth_study both  57 16
depth_study both  58 16
depth_study both  60 14

prefix="$tip/turn-both-57"
dst="$prefix-at58-z16-x2"
"$py" tools/check-pip-rim-contour.py "${local_pip[@]}" --history "$prefix" \
    --depth "$dst" --out "$dst-curve"
```

`check-pip-rim-contour.py` で新しい壁面の節点を初期曲線上に取り直す。親の支持点、中央索全体、壁から離れた列に変更があれば拒否する。再平衡を行い、再標本化前後の基準座標、現在の座標、最大点を入れ替える。位置や形状を混ぜた値は効果の分解のみに使う。`summary.csv` と `stations.csv` に最大点での内訳と全組合せがある。

`--seed-depth` には同じ履歴・姿勢・材料・分割箇所・積分設定で、両側または片側が一段粗い検証済みの試行を指定する。その平衡点の反力・残差・端面と骨の位置を検算する。新しい格子には変形を内挿し、接触候補を作り直して反力はゼロから求める。体積積分区画は元の粗い解から同じ手順で作り、予測に使った中間分割からも各積分点の一致を確認する。以前の反復を継続する機能とは別で、上限は各新規格子につき 32 回。直接の方法が失敗した出力は保持する。下の例は 87° の 2 等分と 4 等分のみを取り出す。`--equilibrium` による検算の完了が表示の前提。`--contour` には対応する補正試行だけを指定する。

```bash
pair="$prefix-at58-z16"
"$py" tools/check-pip-rim-layers.py "${local_pip[@]}" --history "$prefix" \
    --series "$pair-x2" "$pair-x4-continued" --equilibrium --out "$pair-checked"
"$py" tools/render-pip-rim-layers.py "$pair-checked" \
    --contour "$pair-x2-curve" --out "$tip/thickness-view"
```

### 片側の細分と反復中に現れる負の離隔

`--side bone` は指定境界のすぐ骨側を k 分割、その反対側を k/2 分割する。`--side tendon` は逆で、標準の `--side both` は両側とも k 分割する。片側だけを増やす場合も、両方を k 分割したときの体積積分をそのまま使う。元の 2 層の内側で自由度を変えても、比較する材料域と積分点は変えない。例えば 2・2 分割の平衡点から 4・2 または 2・4 に進み、通った側から 4・4 に進む。4・2 と 2・4 のように、どちらかの分割が粗くなる初期値は使えない。

```bash
pair="$prefix-at60-z14"
for side in bone tendon; do
    dst="$pair-x4-$side"
    "$py" tools/check-pip-rim-depth.py "${local_pip[@]}" --history "$prefix" \
        --step 60 --boundary 14 --factor 4 --side "$side" --seed-depth "$pair-x2" \
        --predict-separation --out "$dst" --verbose
done
"$py" tools/check-pip-rim-depth.py "${local_pip[@]}" --history "$prefix" \
    --step 60 --boundary 14 --factor 4 --seed-depth "$pair-x2" \
    --predict-separation --out "$pair-x4-predict" --verbose
```

反復中に限り、`--predict-separation` は辺接触の候補で負の離隔が出たとき、中央索側と壁側の四辺形の凸包が離れているかを調べる。両面を構成する全 8 頂点を軸に射影し、軸の長さを含めて全 16 対の射影差が同じ向きに 10⁻¹⁰ mm を超える場合だけ予測の候補から外す。倍精度の入力を有理数として再計算する。共有辺の角度条件や点の条件はそのまま。予測解を得たら、必ず除外前の全候補に戻して力、離隔、反力の符号、接触条件と滑走の拘束を検査する。`check-pip-rim-contour.py` でも同じ指定が可能。どちらも反復上限は変わらない。

収束しなかったときは `fine-rejected.json` などに失敗した段階、入力のハッシュ、各反復の力と接触の残差を残す。分離した候補のうち見かけの貫入が最大の例は、両面の節点番号、座標、軸と分離量の下限も記録する。`phase` が `original` のときは全候補での再検査で棄却された。検証済みの試行を読む `--equilibrium` で最終解の全候補を再構成し、この分離例があればその射影も検算する。棄却した記録は収束曲線には入らない。

### 最大点を追い、積分点の間にある圧縮域を測る

[厚さ分割と圧縮域](pip-enthesis.md#厚さ分割をさらに進めたときの圧縮域)の 90° の例。前節の `local_pip` と `prefix="$tip/turn-both-57"` を使う。以下は出力先を変えて、指定した初期値からの試行を一つずつ作る。反復中に初期の力が大きい場合も、上限は 32 回。`--energy-predictor initial` は最初から全ポテンシャルの減少を利用する。判定時はその近似を外し、元の全候補と力で検算する。

```bash
dir="$tip/depth90"
mkdir "$dir"
depth=("$py" tools/check-pip-rim-depth.py "${local_pip[@]}" --history "$prefix"
       --step 60 --boundary 14)
solve_opts=(--predict-separation --energy-predictor initial)
"${depth[@]}" --factor 2 --out "$dir/d2"
for k in 4 8; do
    "${depth[@]}" --factor "$k" --out "$dir/d$k" --seed-depth "$dir/d$((k/2))" \
        "${solve_opts[@]}" || exit 1
done
for k in 2 4; do
    "${depth[@]}" --factor "$k" --plan-factor 8 --out "$dir/q$k" \
        --seed-depth "$dir/d$k" "${solve_opts[@]}" || exit 1
done
series=("$dir/q2" "$dir/q4" "$dir/d8")
"$py" tools/check-pip-rim-layers.py "${local_pip[@]}" --history "$prefix" \
    --series "${series[@]}" --equilibrium --levels --same-plan --out "$dir/levels"
"$py" tools/check-pip-rim-extent.py "${local_pip[@]}" --history "$prefix" \
    --series "${series[@]}" --out "$dir/extent"
"$py" tools/render-pip-rim-extent.py --compare "$dir/levels" "$dir/extent" \
    --out "$dir/volume-view"
```

- `--plan-factor` は体積積分を作るための分割数。自由度が同じ格子で積分だけを細分した場合に限り、`--seed-depth` で初期変位と初期反力の両方を移せる。解いた後に積分点を増やして応力を調べる処理とは異なる。
- `--levels` で、最大点をどの格子で見つけたか、どの格子の応力を測ったかを分けて `levels.csv` に保存する。`--same-plan` を指定すると積分区画の一致も要求する。各格子に独自の積分則を与える場合は指定を外し、`--series` に `d2 d4 d8` のディレクトリを渡す。
- 体積の評価は要素単位の初期体積・現在体積の上下界と、実際の積分点の単純和を区別する。`--rtol` は各体積の全要素合計の区間幅が上界に占める割合（既定 0.01）。合否に使う許容値は変えない。表示では `--compare` ごとに 1 組の `levels` と対応する 1 個以上の `extent` を指定する。個別のファイルの書き換え、姿勢・分割位置・格子の取り違えを検出する。

### 材料特性、長手の分割、自由壁の頂点

材料の例は等容変形に対する追加抵抗を変更する。ほかに `--parameter fiber_depth --value 0` または `--parameter compression --value 4` で線維の移行域や圧縮に対する指数だけを変更できる。失敗した試行は別の入力に使わない。

```bash
"$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix" \
    --depth "$dir/d4" --parameter distortion --value 1 \
    "${solve_opts[@]}" --out "$dir/d4-stiff"
for n in 2 4; do
    "$py" tools/check-pip-rim-columns.py "${local_pip[@]}" --history "$prefix" \
        --depth "$dir/q2" --columns "$n" --grid 4 \
        "${solve_opts[@]}" --out "$dir/q2-columns-$n"
done
```

`--columns` は接着側の長手最初の 1 要素を何等分するか、`--grid` は体積積分をそろえるための最細格子。支持層とその上の中央索を一緒に細分し、断面、骨面と外部の格子を保つ。`input.json` には、変位を移した直後の積分、力とエネルギーの照合を残す。`control` は節点を増やさず同じ体積積分を使った解、`split` は新しい格子での平衡解である。

接触の予測で分離した候補を外しても、予測後の全件検査で負の距離が残れば棄却する。稜と辺の法線をさらに検査する例を示す。比較用の元の方式を再現する場合は `--finite-ridges` を外し、新しい出力先を使う。

```bash
for base in q4 d8; do
    for n in 2 4; do
        "$py" tools/check-pip-rim-columns.py "${local_pip[@]}" --history "$prefix" \
            --depth "$dir/$base" --columns "$n" --grid 4 --finite-ridges \
            "${solve_opts[@]}" --out "$dir/$base-ridges-$n"
    done
done
```

`--finite-ridges` だけを使うとき、有限面を検査する規則は中央索の表面の中心から隅に向かう稜と、支持層自由壁の厚さ辺だけに使う。距離が負のとき、法線が稜の法線錐から外れ、さらに両四辺形の全頂点が平面を挟んで離れていることを確認する。両方とも保存した座標で符号と下限を有理数により照合する。最終状態でそれらの候補の反力がゼロか、他の候補に変更がないかを確認する。`split/diagnostic.json` の `ridge_check` に全件数、規則を適用する前後の最小距離、候補ごとの頂点と分離方向を残す。

上記の稜の検査に、腱の横辺と壁の厚さ辺を加えるときは `--finite-edges` を使う。さらに、隣接面も調べた[長手方向の比較](pip-enthesis.md#付着開始線から長手方向に-1-列だけを分ける)では次のように指定する。壁の稜が横辺に当たる場合、隣の面まで含む法線方向と分離軸の両方を検算する。指定は包含関係にあり、`--shared-normals` には先の 2 項目を含む。

```bash
for base in q2 q4 d8; do
    for n in 2 4; do
        "$py" tools/check-pip-rim-columns.py "${local_pip[@]}" --history "$prefix" \
            --depth "$dir/$base" --columns "$n" --grid 4 --shared-normals \
            "${solve_opts[@]}" --out "$dir/$base-neighbor-$n" || exit 1
    done
done
```

材料の試行では `check-pip-rim-law.py` の `--finite-contact` で上記を有効にし、さらに横辺と双一次面の内部極小を検査する。`--bonded-fan` は幅の並びを反転させた側の三角面の稜と厚さ辺の接触を補う。次の 2 条件は順に別の出力先で試し、結果の `changed-rejected.json`、`changed-rejected/responses.csv` と成功時の `changed` を分ける。

```bash
for base in d2 d4 d8; do
    for variant in finite fan; do
        opts=(--finite-contact)
        if [[ $variant == fan ]]; then opts+=(--bonded-fan); fi
        "$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix" \
            --depth "$dir/$base" --parameter compression --value 1 "${opts[@]}" \
            "${solve_opts[@]}" --out "$dir/$base-c1-$variant" || echo "棄却・要確認 $base $variant"
    done
done
```

85° で、自由壁の追加節点を元の形状関数から採り直したときの検査。下の `--depth` は形状を採り直す前の格子。`--rejected` は再平衡後の幾何検査で体積比だけが不合格のときに限って使用できる。ほかの理由で停止した場合はそこで終了する。新しい格子の初期値には検証済みの形状を保った平衡解を使い、棄却した変形と反力は使わない。

```bash
corner=("${local_pip[@]}" --history "$prefix" --depth "$prefix-at57-z23-x8")
if "$py" tools/check-pip-rim-contour.py "${corner[@]}" "${solve_opts[@]}" \
    --out "$dir/bad-wall"; then
    echo "反転を再現しなかったため記録を確認する" >&2
    exit 1
fi
vertex=("$py" tools/check-pip-rim-vertex.py "${corner[@]}" --rejected "$dir/bad-wall")
"${vertex[@]}" --inversion --out "$dir/inverted" || exit 1
levels=()
for n in 1 2 3 4 6 8 10; do
    "${vertex[@]}" --level "$n" "${solve_opts[@]}" --out "$dir/v$n" || exit 1
    levels+=("$dir/v$n")
done
"${vertex[@]}" --compare "${levels[@]}" --out "$dir/compare-vertex" || exit 1
```

`--inversion` は頂点に集まるすべての要素で、保存された座標を有理数とみなして体積比を再計算する。J が負になる領域は変形前の体積で表す。負の J に対する応力と現在体積は評価しない。`--level` は頂点を含む積分区画を再帰的に割る回数で、節点位置と材料は増減しない。`stations.csv` には複数の方向から見た同じ頂点での値がある。分割数を変えたときの応力の差も必ず調べる。

`--compare` は採り直し前と後の各試行で、節点座標と反力を読み戻して再検算する。`transfer.csv` の `base_force_change_N` と `last_force_change_N` は、それぞれ最初の積分配置と最細分した積分配置に交換したときの自由節点の内力差。`motions.csv` では、反転した位置で J を構成する 3 辺を交換して、採り直し後の解と比べる。局所軸 r、s、t は支持層の長手、幅、厚さに対応する。

### 圧縮の体積項と積分区画を別々に変える

[要素内だけで起きた反転](pip-enthesis.md#圧縮抵抗を弱めたときに見逃す二種類の異常)を再検査する。先に作った `d2`、`d4`、`d8` と同じ材料、積分、接触、予測条件を指定する。各条件で両方の平衡解が検査を通った試行と、材料変更後に体積比だけで棄却した試行が対象。別の理由で反復が止まった場合は、`--verify-edge` では検査できない。

```bash
for n in 2 4 8; do
    law=("$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix"
         --depth "$dir/d$n" --finite-contact --bonded-fan "${solve_opts[@]}")
    c1=("${law[@]}" --parameter compression --value 1)
    "${c1[@]}" --verify-edge "$dir/d$n-c1-fan" --out "$dir/check-$n" || exit 1
    for k in 1 2 3; do
        name="$dir/rim-$n-$k"
        edge=("${c1[@]}" --edge-depth 0.625 --edge-levels "$k")
        "${edge[@]}" --out "$name" || echo "棄却理由を確認 $name"
        "${edge[@]}" --verify-edge "$name" --out "$name-check" || exit 1
    done
done
```

`--verify-edge` は、支持層の最小体積比が幅方向の辺上にあるときの検査。隅、積分点、要素全体を照合し、その辺に制限した行列式の比を有理数で評価する。反転したときは、体積比の符号が負の領域の基準体積と該当要素を独立に調べる。上の 8 等分の `edge-depth` を `0.609375` のみ、次に `0.609375 0.625` の両方に替え、出力先を分けて同じ検査を行う。分割するのは積分領域であり、形状関数や自由度は変えない。

下は厚さ座標 0.5625 から 0.6875 の全境界を両側から細分する手順。基準材と変更材の両方で正の体積比と平衡を確認できたときだけ、変形後の形に応じて積分区画を作り直す。

```bash
for n in 2 4 8; do
    depths=()
    for ((j=0; j<=2*n; j++)); do
        depths+=("$("$py" -c "print(0.5625 + 0.0625 * $j / $n)")")
    done
    band=("$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix"
          --depth "$dir/d$n" --finite-contact --bonded-fan "${solve_opts[@]}"
          --parameter compression --value 1 --edge-depth "${depths[@]}" --edge-levels 1)
    before="$dir/band-$n"
    "${band[@]}" --out "$before" || exit 1
    "${band[@]}" --verify-edge "$before" --out "$before-check" || exit 1
    "${band[@]}" --adapt "$before" 0.4 --out "$before-r4" || exit 1
done
```

`--adapt` は前回の入力・出力と両平衡解の署名を照合し、残差、体積比、全候補の接触を再検算する。最初の基準形状、元の配置と前回の両配置で行列式の Bernstein 係数の最小値が最大値の指定比率以上になるまで、変動が最大の方向を二分する。作り直した共通区画で両者をそれぞれの前回の平衡点から再計算する。再分割を続ける場合は最初の `--adapt` を残し、次の試行の引数に `--adapt "$before-r4" 0.55` を追加する。

`summary.csv` の `control_adapt_` と `changed_adapt_` で始まる列を見る。末尾が `start_N` の列は前回の位置と接触反力を固定した残差、`force_delta_N` は小区画の頂点に補間して第一 Piola 応力から別に求めた自由節点の内力差。両者の差には前回の平衡残差が含まれる。再平衡後の移動と最大値の差を `shift_from_previous_mm`、`peak_change_MPa` に残す。

材料変更の予測だけを等比の 4 段階に分けるには、例えば `"${law[@]}" --parameter compression --value 4 --ramp-parts 4 --out "$dir/d$n-c4-ramp"` とする。中間の係数、反復数、残差と体積比は `predict.json` に保存する。予測の各平衡にも 32 回の上限を適用し、終点の材料と検査は通常の試行と同じに保つ。予測を経た試行は直接切り替えた試行と区別する。

## 停止を解除した背側の検査

[現象と再検査の結果](pip-dorsal.md)を参照。ここでは `attachment_controls` で準備した入力のみを新しいディレクトリへコピーし、Linux 側で同じ 2 スレッド、同じコンパイラー、同じライブラリの FEBio を使う。通常試験は `--section` で実行する。`--trace` は同じ差分に停止時の記録を追加した診断用。試行によって線形ソルバの残差と停止理由がわずかに変わることがある。ビルド間で本体や `libfebiomech.so` 以外のライブラリのハッシュも変わった場合、照合は棄却される。

```bash
bash tools/build-febio-linux.sh "$run/section" --section
bash tools/build-febio-linux.sh "$run/trace" --trace
dorsal="$run/central-release"
mkdir "$dorsal"
repeat_release() {
    local src=$1 dir=$2 build=$3
    shift 3
    mkdir "$dir" || return 1
    cp -R "$src/input" "$src/case.json" "$dir" || return 1
    python3 "$runner" "$dir" "$run/$build/solver/run" 2 54000 "$@" || return 1
    test -e "$dir/worker.json"
}
for n in two four eight; do
    src=$(pip_source_path attachment_controls "central_free_section4_$n")
    parent="$dorsal/$n"
    repeat_release "$src" "$parent" section
    for j in 1 2; do
        repeat_release "$src" "$parent-log-$j" section --log-inversions
        if [[ $n != two ]]; then
            repeat_release "$src" "$parent-stop-$j" trace --log-inversions
            "$py" tools/check-pip-stop.py "$parent" "$parent-stop-$j" \
                --out "$parent-trace-$j"
        fi
    done
    "$py" tools/check-pip-inversions.py "$parent" "$parent-log-1" \
        --replicate "$parent-log-2" --diagnose-counts --out "$parent-inversions"
done
"$py" tools/check-pip-seam.py "$dorsal"/{two,four,eight} --out "$dorsal/seam"
```

ソルバ停止時も元のログと最後の収束姿勢を保持する。通常の反転照合は `--diagnose-counts` を外して実行する。これを付けた出力は報告数の差も残す診断専用で、本判定には使わない。停止に至った反復の応力が非数になる場合の詳細は `check-pip-stop.py` が扱う。途中で反転した要素を探索中に棄却する比較では、別の新規入力を用意する。

```bash
"$py" - "$dorsal/line" <<'PY'
from dataclasses import replace
from pathlib import Path
import sys
from fingersim.fem import jobs
from fingersim.fem.pip.refinement import attachment_controls

cases = attachment_controls()
jobs.prepare(Path(sys.argv[1]), [
    replace(cases["central_free_section4_" + n], ls_check_jacobians=True)
    for n in ("two", "four", "eight")
])
PY
for src in "$dorsal"/line/*/case.json; do
    src=${src%/case.json}
    parent="$dorsal/line-${src##*/}"
    repeat_release "$src" "$parent" section
    for j in 1 2; do
        repeat_release "$src" "$parent-stop-$j" trace --log-inversions
        "$py" tools/check-pip-stop.py "$parent" "$parent-stop-$j" \
            --out "$parent-trace-$j"
    done
done
```

### 組織同士の接触と折り返し

元の 2 層の入力・材料・境界から立体を組み立て直す。以下では IPC Toolkit のバイナリが必要となる。作業ディレクトリは引き続きリポジトリのルート。`--start` と `--end` は角度でなく元の保存点番号。診断区間と途中で停止した履歴は集計が正常に完了しても不合格の終了コードを返すので、ログと `checks.json` を残して調べる。

```bash
uv sync --frozen --extra fem --extra ipc
released="$dorsal/two"
resolve_release() {
    local folder="$dorsal/$1"
    shift
    local -a detail=()
    if ! "$py" tools/check-pip-dorsal.py "$released" "$folder" --distance .01 "$@"; then
        test -s "$folder/steps.csv" && test ! -e "$folder/complete.json" || return 1
        detail=(--prefix)
    fi
    "$py" tools/summarize-pip-dorsal.py "$released" "$folder" \
        "${detail[@]}" --out "$folder-check" || test -s "$folder-check/checks.json"
}
resolve_release partial --start 39 --end 44 --substeps 4
resolve_release A --substeps 4
resolve_release B --substeps 1 --trust 1e12
resolve_release B-limited --substeps 1
bone=(--bone-distance .03 --substeps 2 --improved)
resolve_release obstacle "${bone[@]}"
resolve_release potential "${bone[@]}" --potential
resolve_release reflected "${bone[@]}" --potential --reflect
```

`--trust` で指定するのは、一回の Newton 方向で試す節点変位の上限（mm）。各試行には衝突検査、残差などによる探索と同じ反復上限が掛かる。B の 1e12 は、この上限を設ける前の計算に対応する。把持端とともに動く表示用の 3 節点は力や材料の比較から除く。

途中で停止した A、B を使い、変位を制御して角度の折り返しを追う。停止位置が変わった場合、下の区間内に三つの解がそろうとは限らない。二つの刻みで極値を調べ、初めの刻みで角度を固定し直した解に微小変位を与える。

```bash
follow_turn() {
    local k=$1 angle=$2 span=$3 step=$4 half=$5
    local path="$dorsal/$k"
    "$py" tools/check-pip-turn.py "$released" "$path" --at "$angle" \
        --length "$span" --step "$step" --out "$path-turn" || return 1
    "$py" tools/check-pip-turn.py "$released" "$path" --at "$angle" \
        --length "$span" --step "$half" --out "$path-fine" || return 1
    "$py" tools/check-pip-turn-load.py "$released" "$path" "$path-turn" \
        --finite --out "$path-load"
}
follow_turn A 38.6 .212 .004 .002
follow_turn B 40.75 .672 .012 .006
"$py" tools/render-pip-turn.py "$released" \
    --pair "$dorsal"/{A,A-turn,A-load} --pair "$dorsal"/{B,B-turn,B-load} \
    --out "$dorsal/view"
```

### 厚さ 3 段階と材料 2 条件を同じ積分点で比較する

上の平衡解を使う。元の対照と変更後の解で同じ点を使い、厚さ格子をまたいだ比較でも同じ点になるようにする。各分割で異なるのは、形状関数と解く節点の数である。

```bash
aligned=("$py" tools/check-pip-rim-aligned.py "${local_pip[@]}" --history "$prefix")
common=()
stiff=()
for n in 2 4 8; do
    before="$dir/band-$n"
    common+=(--level "$dir/d$n" "$before" "$before-r4")
    name="$dir/d$n-stiff-fan"
    "$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix" \
        --depth "$dir/d$n" --finite-contact --bonded-fan "${solve_opts[@]}" \
        --parameter distortion --value 1 --out "$name" || exit 1
    stiff+=(--level "$dir/d$n" "$name")
done
"${aligned[@]}" "${common[@]}" --ratio 0.4 --out "$dir/common-c1" || exit 1
"${aligned[@]}" "${common[@]}" --ratio 0.4 --verify "$dir/common-c1" \
    --out "$dir/common-c1-check" || exit 1
"${aligned[@]}" "${stiff[@]}" --ratio 0.4 --out "$dir/common-b1" || exit 1
```

`--level` の先頭は必ず厚さを変えた試行。次に材料変更試験と、あれば再分割した順にその出力先を指定する。厚さの格子だけが異なる対照・変更後の 6 変形を最細格子へ移す。区画内の行列式の変動を全配置で調べ、親へ戻して座標と重み、材料、変形勾配を確認する。`--verify` 指定時は保存した各解から全候補の接触、釣り合いと体積比を検査し、`maxima.csv` と `comparison.csv` を再作成してハッシュも比較する。

`maxima.csv` では最大位置を定めた格子 `site_factor` と評価する格子 `factor` を区別する。`motions.csv` の 3 桁は共通節点、追加節点、測定位置の順で、変更前 0、変更後 1。中間配置で J が非正ならその配置の応力と 6 順序平均の寄与は空欄になる。仮想配置に限った異常と平衡解自体の異常は別に扱う。


比を 0.55 にして比較を繰り返す場合は、各 `band` 配列を作るループ内の比 0.4 の計算に続けて次を実行する。ループの前に `densified=()` を用意する。

```bash
    "${band[@]}" --adapt "$before" 0.4 --adapt "$before-r4" 0.55 \
        --out "$before-r55" || exit 1
    densified+=(--level "$dir/d$n" "$before" "$before-r4" "$before-r55")
```

`aligned` 配列を作成した後で `"${aligned[@]}" "${densified[@]}" --ratio 0.55 --out "$dir/common-c1-r55"` を実行する。検算は同じ入力で `--verify "$dir/common-c1-r55"` と別の出力先を指定する。

### 自由壁とその奥を別々に解放する

`common-b1` は等容項の係数が 0.25 と 1 の 2 条件、厚さ方向 2、4、8 等分の 6 平衡を含む。上の共通積分の検算と同じ入力から始める。分割を増やした位置にある節点を線形補間に拘束する。新しく増えた節点のうち、自由壁だけを解放する場合は `wall`、自由壁を元のまま、残りだけを解放する場合は `interior` を指定する。壁の接触は、解放時にだけ細分後の節点と辺を使用する。

```bash
release=("$py" tools/check-pip-rim-release.py "${local_pip[@]}" --history "$prefix"
         "${stiff[@]}" --ratio 0.4 --verify "$dir/common-b1")
wall_checks=()
for material in control changed; do
    for n in 2 4; do
        trial="$dir/release-$material-$n-wall"
        "${release[@]}" --roles "$material" --first "$n" --modes wall --out "$trial" || exit 1
        wall_checks+=("$trial")
    done
done
"${release[@]}" --modes wall --collect "${wall_checks[@]}" --out "$dir/check-wall" || exit 1
```

`balance.csv` に追加点を全て拘束した状態での内力・骨接触・エネルギーの同一性、`fields.csv` に各点の接触反力を加える前の内力、`states.csv` に各平衡での応力、体積比、変位と拘束力を残す。拘束付与後の内力を直接積分した値と比較する際は、従属点の力を親に戻す前と後で別々に検算する。解放前の親側の反力にも荷重とモーメントの検査を適用する。全拘束・自由壁のみ・内部のみ・全解放がそろった組み合わせだけが `effects.csv` の対象となる。個別出力の `--repeat` と複数の `--collect` はいずれも署名を照合し、保存した座標と反力から内力、接触、応力の検査をやり直す。

`--modes interior` では次のいずれか一つを選んで初期値を変更できる。無指定では元の解を厚さ方向に線形補間する。予測中に止まった試行も区別して保存し、集計には用いない。

- `--interior-start` は共有点の位置と壁の接触を固定し、追加した内部節点の内力だけを釣り合わせる。
- `--unload-parts 4` は線形補間を保つのに必要だった力を初期位置で求め、その力を 4 回に分けて除く。
- `--release-stiffness 32 8 2 0.5 0.125 0.03` は、内部節点が両親の線形補間からずれたベクトルを $d$ として、予測中だけエネルギー $k d^T d/2$ を加える。係数 $k$ は N/mm。両親への力を含めて内力と接線を組み立てる。追加力の合力とモーメントも調べる。

各予測では体積比の下限を確認する。最後の平衡では予測用の力を全て取り除き、元の 32 反復上限と同じ力、接触、幾何の検査を適用する。予測の履歴と残差は `predict.json`、不合格の反復は `*-rejected.json` に分ける。


`--predict-from` で同じ条件から始めた別の試行の出力先を指定すると、`--release-stiffness` の列のうち最初から同じ係数で平衡に達した段階を再利用する。前の試行の予測段階の終点まで係数が一致する必要がある。入力、署名、反復数、位置と反力の対応を照合し、各段階で元の釣り合い、片側拘束、体積比、力・モーメントの検査をやり直す。収束しなかった段階の途中からは再開しない。

内部だけを解放する 4 試行では次の初期値の指定を使った。上の `wall_checks` と `release` をそのまま利用する。`--fine-damping-from` はその段階以降の対角補正の候補を増やす。`--arc-steps` は 2 平衡を結ぶ単位ベクトルに投影した距離（mm）。補間ばねの係数は 0.1 mm²/N を掛けて距離に換算する。

```bash
arc=(0.00016 0.000232 0.0003364 0.00048778 0.0007072809999999999
     0.001 0.001 0.001 0.001 0.001 0.0005 0.000725 0.00029 0.0004205 0.0003048625
     0.000442050625 0.00064097340625 0.0009294114390624999 0.001 0.001 0.0008 0.001
     0.001 0.001 0.001 0.001 0.001 0.0004 0.00058 0.000464 0.0006728 0.00097556
     0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.001 0.0005)
interior_checks=()
for material in control changed; do
    for n in 2 4; do
        trial="$dir/release-$material-$n-interior"
        opt=()
        case "$material-$n" in
            control-2)
                opt=(--release-stiffness 32 8 2 0.5 0.125 0.03 0.025 0.02 0.0175
                     --fine-damping-from 7 --arc-steps "${arc[@]}") ;;
            control-4)
                opt=(--release-stiffness 32 8 2 0.5 0.125 0.03 0.015 0.0075
                     0.00375 0.001875 0.000625 0.0002 0.00005 --fine-damping-from 1) ;;
        esac
        "${release[@]}" --roles "$material" --first "$n" --modes interior \
            "${opt[@]}" --out "$trial" || exit 1
        interior_checks+=("$trial")
    done
done
"${release[@]}" --collect "${wall_checks[@]}" "${interior_checks[@]}" \
    --out "$dir/check-release" || exit 1
```

`--collect` は出力の署名と役割を確認し、弧長予測では途中の k、各平衡、接触、補間力と投影距離を再検査する。`arc_work.csv` は弧長法に移る直前から補助ばねを外すまでの区間ごとに、ひずみエネルギーと骨の接触ポテンシャルの変化、補助ばねの節点力による仕事、自由壁の反力の仕事を並べる。有限増分の検算では、$Q=\|d\|^2/2$ として、台形則で評価した節点力の仕事と $-\bar{k}\,\Delta Q$ の差が $-\Delta k\,\|\Delta d\|^2/4$ に一致することも確認する。

### 付着縁の微小変形と接線の内訳

同じ平衡状態のまま微小変位だけを変える。上の `common-b1` の 6 解に対して次を実行する。

```bash
modes=("${local_pip[@]}" --history "$prefix" "${stiff[@]}" --ratio 0.4 --verify "$dir/common-b1")
for scope in support tendon; do
    "$py" tools/check-pip-rim-flexibility.py "${modes[@]}" --scope "$scope" \
        --out "$dir/modes-$scope" || exit 1
    "$py" tools/check-pip-rim-curvature.py "${modes[@]}" --directions "$dir/modes-$scope" \
        --rank-one --out "$dir/curvature-$scope" || exit 1
done
```

- `support` は腱と骨との界面を保ち支持層の内部だけを動かす。`tendon` は初期または現在の配置で中節骨と接触する面と、固定した境界を除く中央索節点を含む。`rim` はそのうち付着開始辺の前後 1 区画未満で可動域を制限する対照。
- `modes.csv` は、現配置での接線剛性を同じ微小変位に対する初期剛性で割った最小比、接触勾配との直交、力の差分との照合値、動きが最大の位置を含む。接触反力が正の全拘束の一次変化をゼロとする。壁と内部を解放するときは、追加点に課す**増分**の線形補間だけを解除し、平衡位置や反力を再調整しない。既に釣り合っている位置は、線形補間を課して解いた位置と一般に違う。
- `curvature.csv` では最大節点変位のノルムを 1 とした方向ごとに、[独立に構成した二次変分](../../src/fingersim/fem/pip/rim_curvature.py)を N/mm で集計する。`material_ratio`、`geometric_ratio`、`contact_ratio` の和が最小比。`regions.csv` は腱、支持層の自由壁に接する 1 列、それ以外の体積項で、接触拘束の曲率を含めない。自由壁から最初の 1 列の境界は長手細分で変わり得る。


#### 体積比の二階変化の検算

`--rank-one` を付けると、`rank-one.csv` に各方向・組織別の下限と合計を記録する。変形勾配を $F$、微小変化を $D$、$a=\mathrm{tr}(F^{-1}D)$、$J=\det F$、$c=J^{-2/3}$、$I=c\lVert F\rVert^2$ と置く。ノルムは Frobenius ノルム。混合後の基質のせん断弾性率を $m$、等容の追加項の係数を $B$（支持層の重み付きせん断弾性率と b の積）、体積エネルギーの $\log J$ での一階・二階微分を $p,K$ とする。基質と体積項はいずれも移行域の重みを適用してから合計する。

$$
\begin{aligned}
\chi&=(p-m-B(I-3)I/3)/J,\\
I'&=2c(F:D-a\lVert F\rVert^2/3),\\
Q&=c(2\lVert D-2aF/3\rVert^2+2\lVert F\rVert^2a^2/9),\\
\delta^2 W&=m\lVert D\rVert^2+(m+K-p)a^2
+\tfrac B2\bigl((I')^2+(I-3)Q\bigr)
+\delta^2 W_{\mathrm{fiber}}+\chi\,\delta^2J .
\end{aligned}
$$

引張線維項は非負。平方完成で $Q\ge 2c\lVert D\rVert^2/5$、また $a^2\le\lVert F^{-1}\rVert^2\lVert D\rVert^2$。一方向の変化での下限に $L=m+B(I-3)c/5+\min(0,m+K-p)\lVert F^{-1}\rVert^2$ を用いる。これは十分条件のため、負になった場合でも強楕円性を失ったとは即断しない。

体積積分の $\delta^2J$ は各要素で外向き面積ベクトルを用いた $\int_{\partial\Omega}\delta x\cdot\delta(n\,da)$ と照合する。面の 2×2 点でこの積分を正確に求められる。隣り合う面で符号が逆になること、$\chi$ の要素平均を掛けたときに残る差と、要素内で平均からずれる項の和が体積積分に一致することを検査する。`longitudinal`、`width`、`depth` は長手・幅・厚さ方向、`low` と `high` は両端、`jumps` は隣接要素間の差、`within` は要素内の残りを表す。

### 端の節点・辺と付着部の壁の接触を照合する

[端に残る重なり](pip-enthesis.md#端の一点と辺の途中の接触を分ける)を調べる。上の屈曲 90° の `dir`、`prefix`、`local_pip`、`d2`、`d4` を使う。材料は圧縮の指数だけを変更する。

```bash
rim_material_test() {
    local n=$1 name=$2
    shift 2
    "$py" tools/check-pip-rim-law.py "${local_pip[@]}" --history "$prefix" \
        --depth "$dir/d$n" --parameter compression --value 4 \
        --finite-contact --bonded-fan --predict-separation --energy-predictor initial \
        --ramp-parts 6 --width-predictor --out "$dir/$name" "$@"
}
vertex_check=("$py" tools/check-pip-rim-vertices.py "${local_pip[@]}" --history "$prefix")
for n in 2 4; do
    rim_material_test "$n" "old-$n" || test -s "$dir/old-$n/changed-rejected.json" || exit 1
done
rim_material_test 2 point-2 --tendon-vertices || exit 1
"${vertex_check[@]}" --depth "$dir/d2" --original "$dir/old-2" --revised "$dir/point-2" \
    --out "$dir/compare-2" || exit 1
rim_material_test 4 point-4 --tendon-vertices || test -s "$dir/point-4/changed-rejected.json" || exit 1
```

`--tendon-vertices` で自由側の中央索の節点を近位壁の双一次面と三角面に投影する。`--lateral-edges` を併用すると、幅端の長手の辺と壁の厚さ方向の辺の間の共通垂線も検査する。共有節点で交わる組は含めない。候補を増やすたびに、自由側と接着側を別々に照合して既存の反力を移す。`--width-predictor` は候補が切り替わるときにだけ予測方向の求め方を変える。最終解を評価する接触条件は変更しない。

`--ramp-from` に同一の入力と候補で保存済みの予測を指定できる。各段階について入力と状態の署名、同じ材料係数、節点位置、反力と残差、体積比を再検査する。異なる候補で得た予測を流用しない。棄却された入力の再検査では、古い条件で材料を分割積分し、独立計算したエネルギー、支持部の節点力、最小体積比を照合する。比較用の値を得るときだけ、未分割の標本で体積比とエネルギーを採り直す。元の残差は分割積分のままにする。

`check-pip-rim-vertices.py` の `--history` だけを残して、厚さ格子と新旧試行の指定をすべて省くと、解き直さずに各保存姿勢で両方の接触候補を検査する。負の離隔を反力ゼロの組についても記録する。既存の採否を変更する処理は行わない。

### 付着縁の 4 通りの材料で端部と姿勢間をそろえる

[中央索の近位壁の端の検査](pip-enthesis.md#同じ端部の接触条件で-4-通りの材料を比べる)では上の `local_pip` を使用する。無負荷から解いた各材料について、壁の有限な範囲と外縁を含めて再検査する。接触候補が増えて元の平衡が成立しなくなる場合は、その保存姿勢の変位を初期値にし、元と追加の反復を合わせて 32 回の上限を適用する。拡張前と後の反力・変位の対応を保つため `--extend-contacts` では完了した前の履歴が必要となる。

```bash
wall="$tip/four-edges"
mkdir "$wall"
raw=()
for mat in plain matrix fiber both; do
    base=(--ridge-wall)
    guess=()
    case "$mat" in
        plain) guess=(--predict-at 59 secant) ;;
        fiber)
            base+=(--finite-wall)
            for j in 31 32 33 34 35 36 37 38 47 50 51 52 53; do
                guess+=(--predict-at "$j" secant)
            done
            guess+=(--predict-at 49 secant-switch --predict-at 71 secant-switch) ;;
        both) base=(--tangent-screen); guess=(--predict-at 63 2) ;;
    esac
    history="$wall/$mat"
    start=("$py" tools/check-pip-rim-path.py "${local_pip[@]}" --material "$mat"
           --begin zero --end 108 --bonded-columns 2 "${guess[@]}")
    "${start[@]}" "${base[@]}" --out "$history-base" || exit 1
    "${start[@]}" --ridge-wall --finite-wall --outer-edges --extend-contacts \
        --replay "$history-base" --out "$history" || exit 1
    raw+=("$history")
    "$py" tools/check-pip-rim-jump.py "${local_pip[@]}" --history "$history" \
        --order 4 8 16 --out "$history-jump" || exit 1
    "$py" tools/check-pip-rim-coverage.py "${local_pip[@]}" --history "$history" \
        --sweep --implicit-bound --out "$history-coverage" || exit 1
done
"$py" tools/check-pip-rim-cycle.py "${local_pip[@]}" --exchange "${raw[@]}" \
    --out "$wall/exchange"
```

`--exchange` の引数は移行なし、基質、線維、両方の順。この比較は 4 履歴に共通する 109 姿勢で行う。姿勢間の検査の成否は `intervals.csv` と、次の区間ごとの照合で別に確認する。追加候補の反力が 0 でも有限面の条件を全て判定し直す。

```bash
views=()
extra=()
for mat in plain matrix fiber both; do
    history="$wall/$mat"
    opt=(--seed blend --midpoint-at 23 left --midpoint-at 98 right)
    case "$mat" in
        plain) steps=(23 24 45 57 58 59 60 61 62 63 64 76 97 98) ;;
        fiber) steps=(23 24 56 57 58 59 60 61 62 63 64 65 97 98) ;;
        matrix|both) steps=(59 60 61 62); opt=(--seed left) ;;
    esac
    if [[ $mat == fiber ]]; then
        "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$history" \
            --out "$history-between" --steps 24 56 57 58 59 60 61 62 63 64 65 97 \
            --seed blend --max-depth 7 --implicit-bound || exit 1
        for j in 23 98; do
            "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$history" \
                --out "$history-between/step-$(printf '%03d' "$j")" --step "$j" \
                --seed blend --midpoint-seed blend --max-depth 7 --implicit-bound --switch-stalls || exit 1
        done
    else
        "$py" tools/check-pip-rim-interval.py "${local_pip[@]}" --history "$history" \
            --out "$history-between" --steps "${steps[@]}" "${opt[@]}" --max-depth 7 --implicit-bound || exit 1
    fi
    seg=()
    for j in "${steps[@]}"; do
        seg+=("$history-between/step-$(printf '%03d' "$j")")
    done
    "$py" tools/check-pip-rim-cycle.py "${local_pip[@]}" --history "$history" \
        --coverage "$history-coverage" --segments "${seg[@]}" --common-wall --out "$history-cycle" || exit 1
    views+=("$history-jump")
    extra+=(--coverage "$history-coverage" --cycle "$history-cycle")
done
"$py" tools/render-pip-rim-path.py "${views[@]}" "${extra[@]}" --exchange "$wall/exchange" --out "$wall/view"
```

`--steps` の各番号は元の区間の終点。個別にやり直す場合は別の出力先と `--step` を使い、その区間だけ `--segments` の該当位置を入れ替える。中点だけの予測法 `--midpoint-at 23 left` は 23 番で終わる区間を個別に解くときの `--midpoint-seed left` に当たる。`--seed` はそれ以外の追加姿勢にも適用する。

線維だけ移行した 19–21° の往復では、通常の予測で接触候補の交代が止まらなかった。`--switch-stalls` では直線探索で増分が小さくなったときに稜の接触候補を再選択する。32 反復の上限、力と相補性の許容値、平衡後の幾何検査は変えない。`--min-depth 2 --march left` は左端から 4 等分位置の平衡を順番に予測する別の診断に使った。中点の判定を通らなかった試行も、成功した履歴との混合はしない。
