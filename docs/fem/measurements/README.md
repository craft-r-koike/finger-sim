# 試験記録の読み方

[PIP の検証](../pip.md) · [試験片の検証結果と採用範囲](../contact.md) · [再計算手順](../running.md) · [判定条件](../verification.md)

右示指 PIP の指定角度試験と合成試験片の数値解析結果を収録した。測定機器や生体から取得した信号は含まない。N、mm、s、MPa を用い、表中の伸び率は無次元で記録する。% 表示には 100 を掛ける。質量の列は単位を列名に含む。

## 右示指 PIP・DIP 自由運動

[広域屈伸試験](../ip-rom.md)の [保存状態別の履歴](ip-rom/motion.csv) と [検査要約](ip-rom/summary.json) は、厚さ方向 2 層、軟組織 20 領域での計算結果。角度は骨の変位から復元し、屈曲を正、過伸展を負とする。滑走距離は接触中の累積値。[動画](ip-rom/solid-rom.mp4) と [3D ビューア](ip-rom/motion.html) は同じ 167 状態を使う。個別の検算は [部位別の判定](ip-rom/checks.json) と [体積写像の下界](ip-rom/volume-bounds.json) に収録した。

[DIP の支持と斜支靱帯](../ip-restraints.md)の [FDS だけを緩める比較](ip-restraints/coupling.csv)、通常屈伸の [全組織](ip-restraints/full.csv)・[斜支靱帯なし](ip-restraints/local.csv)、伸筋単独での [全組織](ip-restraints/extension-all.csv)・[DIP 局所支持なし](ip-restraints/extension-orl.csv) を収録した。各試行の `dip_supports` は追加の支持組織の構成。`orl_tension_N` は左右合計の斜支靱帯の断面張力、`orl_band_pull_N` は側索に伝える近位方向の力。

[18 試行の検査記録](ip-restraints/checks.csv) は入出力のハッシュ、スレッド数、接触・幾何・残差の集計を含む。6 ms 刻みの [2 スレッド試験](ip-restraints/sensitivity.csv) は対照間の共通入力区間のずれで不合格。同じ入力の [1 スレッド試験](ip-restraints/serial.csv) と区別する。

[二関節モデル](../pip-dip.md)の [荷重対照](pip-dip/compare.csv)・[深指屈筋腱を緩める荷重履歴](pip-dip/release.csv)・[時間刻み半減](pip-dip/refined.csv) は全保存時刻を収録した。`angle_deg` と `pip_angle_deg` は PIP 角、`dip_angle_deg` は中節骨に対する末節骨の屈伸角。両方とも屈曲正。

## M2　右示指 PIP

[掌側板・側副靱帯の検証](../pip-restraints.md)の [組織の有無](pip-restraints/extension.csv)、[荷重・線維剛性の対照](pip-restraints/stiffness.csv)、[独立した接触縁の検査](pip-restraints/surface-overlap.csv)を分けて収録した。角度は屈曲正。支持部の弾性モーメントは N·mm。組織がない場合は該当する力と伸長比の列を空欄にした。

[腱張力による自由運動](../pip-drive.md)の [pip-drive-motion.csv](pip-drive-motion.csv) は、接触修正版 R5 で解いた荷重切替・伸筋低荷重・無荷重の全保存状態。角度は中節骨の節点変位から復元した。下記の角度指定試験とは別集計。

[再検証の記録と集計範囲](../m2-checkpoint.md)を参照。以下の 3 ディレクトリは初回の表と分けて扱う。

- [refinement](refinement/manifest.json) は 28 系列の試行名、重複を除いた試行、比較、面圧、運動、条件別の集計を含む。ハッシュは CSV のバイト列に対する SHA-256。
- [pressure-path](pressure-path/summary.csv) は伸展 73° での係数試験。各点、接触対、区間、細分段階、傾きの 5 表を再検算した。
- [attachment](attachment/comparison.csv) は中央索付着層の共通積分での比較と、別の自由壁試験の [体積の上下限](attachment/extent.csv) を収める。

| ファイル | 内容 |
|---|---|
| [pip-trials.csv](pip-trials.csv) | 1 条件 1 行。試験名、入力 SHA-256、求解条件、合否、最大値、時間・メモリ、停止時の最終収束状態 |
| [pip-bone-clearance.csv](pip-bone-clearance.csv) | 指定した一軸回転での骨面間の最短距離、最近点の座標と三角形、隣接する角度の中間までの距離の下限 |
| [pip-attachments.csv](pip-attachments.csv) | FEBio 入力に直接指定した支持点の独立検算。各停止縁の位置・幅、初期隙間、各組織の拘束点数と指定変位の最大差 |
| [pip-angles.csv](pip-angles.csv) | 必須保存角度での軸力、トルク、側索位置、接触、滑走、A3 の伸び・ひずみなど。屈曲と伸展を分け、折返しを一度だけ収録 |
| [pip-traces.csv](pip-traces.csv) | 基準試験、荷重対照と符号付き滑走の全指定角度。`*_slip_mm` は累積距離、`*_slip_x_mm` は基節骨長軸への投影の累積。いずれも荷重保持後の 0° を起点とする |
| [pip-contacts.csv](pip-contacts.csv) | 接触組別の開始区間、最大荷重、面積・面圧、法線貫入と作用反作用の残差 |
| [pip-responses.csv](pip-responses.csv) | 単独合格した掌側の条件のうち、荷重・材料等を一つ変えた組の応答差。符号は `second − first` |
| [pip-excursion.csv](pip-excursion.csv) | 掌側近位端での荷重加重平均移動と角度の関係。示指の標本実験での一次近似の傾きと、文献の三次近似から求めた 15〜60° での移動量との比較 |
| [pip-a3-layers.csv](pip-a3-layers.csv) | 単独合格した掌側の全指定角度での A3 周方向の応力・伸び率。層内の各要素を初期体積で加重平均 |
| [pip-constitutive.csv](pip-constitutive.csv) | 単独合格した全立体の各組織で、変位から再計算した Cauchy 応力 6 成分と要素ひずみエネルギーの最大差、該当角度・要素番号 |
| [pip-strain-window.csv](pip-strain-window.csv) | 掌側 2 層立体の領域平均ひずみの補足検算。面内 3 分割 × 3 腱束 × 181 姿勢。P02 の元の値と、境界をまたぐ要素の一部だけを積分した値 |
| [pip-contact-regions.csv](pip-contact-regions.csv) | 共通の材料区画で法線荷重と接触面積を検算。面内と厚さの各 2 組 × 3 接触組 × 181 姿勢。全体の総和と区画別の差の絶対値の和 |
| [pip-slip-check.csv](pip-slip-check.csv) | 接触積分から得た滑走と、接触荷重・変位から再構成した滑走。左右の FDS と A3 に対する FDP の移動 |
| [pip-differences.csv](pip-differences.csv) | 数値条件を一つ変えたときの最大差、許容差、該当角度、接触状態の違い、観測量別と組全体の判定 |
| [pip-p95-faces.csv](pip-p95-faces.csv) | 掌側の立体 4 層と 8 層で面圧 P95 の差が最大の姿勢。三つの軟部接触それぞれについて、どちらかで接触する全主面を対応付けた |

`pip-trials.csv` の `process_s` はソルバプロセスの経過秒、`worker_s` はワーカー内の準備・回収も含む秒。どちらにも PC 間の転送や再検査は含まない。`solve_s`、`linear_s`、`io_s` は正常終了ログの求解、線形ソルバ、入出力の時間。`process_rtf` は物理秒数 / プロセスの経過秒。`peak_equations` は線形方程式数の最大値、`raw_bytes` は一次出力の合計バイト数。`retries` はログに記録された時間刻みの再試行回数。入力、登録情報、XPLT、ソルバ、修正パッチの各 SHA-256 を別々に残している。

各 CSV の `name` または `first`・`second` を `pip-trials.csv` の `name` に対応させる。欠測や対象外は空欄、接触のない時点の面圧などは `nan` になる場合がある。`completed` は試行単独の検査を通過、`rejected` は完走したが基準外、`failed` は未完了。`last_minimum_layer_row_column` は最後の収束姿勢で体積比が最小の要素を、対応する組織内の層・行・列の順で示す（0 始まり）。次の反復で異常を起こした要素は特定していない。

途中終了した試行の `first_excess_pair` は、読み取れた収束姿勢のうち幾何検査の貫入許容値を最初に超えた組。`first_excess_previous_deg` と `first_excess_angle_deg` は直前と超過時の角度。`first_excess_mm` と `first_excess_limit_mm` は超過時の貫入と許容値。`last_*` は最後の収束点なので、組織も角度も異なることがある。超過が記録されていなくても、収束に失敗した増分の形状は分からない。

`pip-bone-clearance.csv` の `vertex_gap_mm` は両方向の頂点から相手面までの符号付き距離の最小値。`triangle_gap_mm` は辺どうしも含む三角形間距離。`lower_bound_mm` は中節骨が最寄りの保存角度から動く距離の上限 `rotation_bound_mm` を引いた値。`p1_triangle` と `p2_triangle` は同梱の骨データの面の添字（0 始まり）。座標はその角度での基節骨固定系。

`pip-attachments.csv` は求解前の入力に対する[独立検査](../running.md#pip)で作成した。`attached` は `target` に記載した支持が有効かどうか。`P2` は中節骨、`distal_grip` は試験用把持部、`volar_plate` は掌側板を近似した支持。`driven_points` はシェル表裏を別に数え、立体は内層も含む。`states` は指定した曲線の点数で、未完了時も終点まで指定してある。`max_motion_error_mm` は実際の入力変位と回転角から計算した変位の最大差。`edge_chords_mm` は登録した近位縁の 7 点を結ぶ折れ線長。`gap_min_mm`、`gap_max_mm` は停止縁の骨側節点の初期隙間。`min_director_mm` は停止縁で表裏を結ぶベクトルの長さの最小値。

`inputs_accepted` が偽の照合は診断用。`diagnostic_only` は三段階の細分や立体の層数のうち、最終比較に用いない組。`ok` は個別の数値差、`pair_pass` は両入力の採否を含む組全体の判定。全曲線の差は再集計後の `p02.json` で `pairs[].points` と `pairs[].curves[量名].errors` を同じ添字で参照する。`points` は [枝番号, 角度] で、枝番号は 0 が屈曲、1 が伸展。`trials.csv` の `a3_extension_mm_peak_phase` は 1 が屈曲、2 が伸展。

`pip-p95-faces.csv` の `face_id` は `model.feb` の接触名に `a` を付けた Surface 内の 1 始まりの番号。`x0_mm, y0_mm, z0_mm` は無荷重時の四隅の平均座標。`mean_MPa` はその面の法線荷重を接触面積で割った値、`peak_MPa` はその面の積分点における最大値。`cumulative_area_fraction` は面平均圧力の高い順に接触面積を足した比率で、5% を初めて超えた行に `p95_face=True` を付けた。接触面積が 0 なら面圧は空欄。

`*_excursion_mm` は荷重保持後の 0° から測った近位端の変位で、近位方向が正。`pip-excursion.csv` は FDS の 2 束の平均と合計荷重を使用。傾きの差は計算値を[Franko らの表 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3124620/)の示指の平均で割って 1 を引いた値。15〜60° での差は計算値から同論文の表 2 の近似曲線の積分値を引いた値。荷重条件が異なるので P02 の採否には使用しない。

`pip-traces.csv` の `*_travel_p16_mm`、`*_travel_p8_mm`、`*_travel_p0_mm` は無荷重時に軸から近位 16、8、0 mm の位置にあった材料点の移動量。荷重保持後の 0° を原点とし、近位方向を正にとる。`fdp_minus_fds_p*_mm` は FDP から FDS 二束の平均を引いた値。接触点の移動を追う `*_slip_x_mm` では遠位を正にとる。

`pip-angles.csv` と `pip-traces.csv` で `*_friction_N_mm` は接触相手別の摩擦散逸、`friction_loss_N_mm` はその合計。外力仕事とともに無荷重時からの累積値で、一往復分を求めるには最初の荷重保持後 0° を引く。`energy_residual_N_mm` は外力仕事から運動・ひずみエネルギーの変化と摩擦散逸を引いた値。`inertial_work_defect_N_mm` は慣性の仕事と運動エネルギー変化の差で、前者の残差に含まれるため再度引かない。

`pip-a3-layers.csv` の `layer_from_outside` は掌側が 1、FDP に面する層が最大。シェルでは空欄。各行の `reference_volume_fraction` を重みにして同じ条件・枝・角度で合計すると、全厚平均に戻る。`circumferential_strain` は要素中央の材料線の伸び率で、`pip-angles.csv` の `a3_strain` は中央面の周長の変化率。曲げを含むので両者は一般に一致しない。

`pip-constitutive.csv` の `gauss_points` は要素数 × 8 点 × 保存姿勢数。`relative_*` は組織内の最大絶対差を同じ組織内のソルバ出力の絶対値の最大で割った比率。最大差と最大値の位置は異なり得る。`*_element_id` は `model.feb` にある要素番号。`max_total_energy_difference_N_mm` は各姿勢で組織全体のエネルギーを合計してから差をとり、その絶対値が最大となった値。要素ごとの絶対差を足した値とは区別する。

`pip-strain-window.csv` の `center_volume_mm3` は厚さ中央で中心が評価域内にある要素の体積和、`cut_volume_mm3` は無荷重時の x 座標が −3〜3 mm の部分の体積和（幅・厚さとも 16 点積分）。`center_strain` は元の P02 の領域平均。境界をまたぐ要素について体積の重みだけを変えた列が `cut_strain_*`、さらに要素内の材料線の伸び率も積分した列が `integrated_strain_*`。末尾の数値は幅・厚さ各方向の積分点数。いずれのひずみも無荷重時に対する無次元量で、正は伸び、負は縮み。

`pip-contact-regions.csv` の `first_*` と `second_*` は比較する各試行での面全体の和。`sum_abs_diff_*` は対応する区画ごとの差の絶対値の和。単位は法線荷重が N、接触面積が mm²。`max_corner_shift_mm` は無荷重時に対応する主面上の区画の角の位置の最大差。A3 は上面を比較する。FDS は上面の分割を基準に区画を対応させ、接触する下面で比較する。

## M0・M1　試験片の記録

| ファイル | 内容 |
|---|---|
| [contact.csv](contact.csv) | F07・F08・F09 の 9 条件 × 面内 3 分割。各試行の合否と主要な力学量 |
| [study.csv](study.csv) | F09 中メッシュの荷重、支持間の隙間、剛性、摩擦の対照 12 条件 |
| [contact-extended.csv](contact-extended.csv) | 再生用 31 条件と全立体の参照 3 条件。各行の判定と、要素の異なる解を照合した判定は別に扱う |
| [pull-series.csv](pull-series.csv) ・ [fine-series.csv](fine-series.csv) | 0.65 N の全シェル解。面内 320 と 2,000 要素。各 97 状態で、初期状態を含む |
| [verified-sliding.csv](verified-sliding.csv) ・ [verified-sliding-solid.csv](verified-sliding-solid.csv) | 浅側腱を主面とする 2,000 要素のシェルと 16,000 要素の全立体 8 層。0.65 N、0.5 ms 刻みで検算を通過した各 193 状態。同じ行で同時刻を比較できる |
| [node-1007.csv](node-1007.csv) | 上記シェルの中央にある浅側腱の節点 1007。再生画面から書き出した 193 状態の表裏の接触力と、腱の引張・腱鞘の伸びに関する列を抜粋 |
| [volume-controls.csv](volume-controls.csv) | 同じ面内分割と荷重の 12 条件を全立体 8 層でも実行し、全シェル解と対にした表 |
| [solid.csv](solid.csv) | 厚さ方向の分割、全立体、腱鞘だけ立体、比較用の精細シェル。要素反転等も記録 |
| [dynamic.csv](dynamic.csv) | 連続 3 周期、速度、正則化速度、減衰を変えた試行。減衰ゼロの不合格例を含む |
| [fine-timing.csv](fine-timing.csv) | 精細な全シェルと、腱鞘のみ立体にしたモデルで時間刻みを変えた追加試験 |
| [contact-residuals.csv](contact-residuals.csv) | 2,000 要素のシェルで接触の主面と時間刻みを変えた 6 試行。各増分の最終反復番号、残差と許容値。比が 1 以下かを確認 |
| [contact-edges.csv](contact-edges.csv) | 接触反復の不合格増分で、めり込みが許容値を超えた腱鞘面。浅側腱の左右の縁までの距離を初期の材料座標で推定した診断用データ |
| [projection.csv](projection.csv) | 腱鞘との接触で浅側腱上面を主面にした試験。主面の指定は `pulley_primary`、主面間の比較は `convergence.csv` の `primary` を参照 |
| [contact-parameters.csv](contact-parameters.csv) | ペナルティ倍率、時間刻み、積分点数などの調査。名称が `quad16` で始まる行は面の積分を 16 点に変更した実験用の別ビルド |
| [convergence.csv](convergence.csv) | 入力 2 件ずつの全時刻の差と、伝達量・局所分布の判定 |
| [cross-machine.csv](cross-machine.csv) | 手元・外部で使った同一入力のハッシュ、スレッド数、時系列の照合結果と求解秒数。F09 の基準条件は複数の検査に再利用している |
| [solver-builds.csv](solver-builds.csv) | 修正版、同じパッチからの再構築版、16 点の調査用ビルドの実行ファイルと各ライブラリの SHA-256 |
| [contact-speed-local.csv](contact-speed-local.csv) ・ [contact-speed-remote.csv](contact-speed-remote.csv) | 修正版の動的平板ベンチマーク。手元と外部で同じ 87 入力 |
| [materials.csv](materials.csv) ・ [local.csv](local.csv) ・ [remote.csv](remote.csv) | [修正前の初回報告](../results.md)に対応するファイル。修正版の成績には算入しない |

## 判定とデータの対応

- `completed` は入力と出力の照合、ソルバ終了、各試行の数値検査を通過した状態。`rejected` は結果が得られても検査を通過しなかった状態。`failed` は求解や読取等の失敗。失敗時の空欄は 0 を意味しない。
- `solid_layers` は三組織のすべてを立体化したときの厚さ方向の層数。`sheath_layers` は腱鞘だけを立体化したときの層数。両方 0 なら全シェル。`simultaneous_nodes` は同一のシェル節点、`simultaneous_columns` は全立体で表裏に対応する節点列を数える。
- `max_augmentations` は入力の反復上限。`max_contact_iterations` はログ上の最大番号。内部の 0 始まりの反復がログでは 1 から始まる。`unconverged_contact_steps` は最終の接触残差が許容値を超えた増分の数。`peak_equilibrium_norm_N` は各増分の最終平衡残差ノルムの最大値。
- `convergence.csv` の a と b は順に比較対象と参照側。例えば `4-8hex-96n-p2` は面内レベル 4、全立体 8 層、1 周期 96 増分、自動ペナルティ倍率 2 を表す。`band` は腱鞘だけ立体。`*_diff_pct` は同じ時刻における最大絶対差を b のピーク絶対値で割った百分率。接触圧の未定義区間は `*_unmatched_steps` で確認する。`*_max_abs_diff` は単位を保った差。
- 集計行は入力を変えても同じ試験 ID になり得る。照合には `input_sha256` を用いる。同じ入力が複数の実験に使われるので、別の表の行数を合計しない。XML、パッチ、ライブラリのハッシュは別々に記録している。補助ビルドの集計を結合する際にはライブラリも区別する。
