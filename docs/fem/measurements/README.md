# 試験記録の読み方

[検証結果と採用範囲](../contact.md) · [再計算手順](../running.md) · [判定条件](../verification.md)

ここにある数値は合成試験片の計算結果である。測定機器や生体から取得した信号は含まない。N、mm、s、MPa を用い、表中の伸び率は無次元で記録する。% 表示には 100 を掛ける。質量の列は単位を列名に含む。

## 目的ごとの記録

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
