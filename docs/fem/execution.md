# 有限要素解析の実行とデータの設計

[採用方針](README.md)に対する全体の設計仕様。M0・M1 は外部ソルバの同期実行、固定メッシュの検証、[接触動解析と単一 HTML での結果再生](contact.md)を実装した。M2 は [PIP の試験](pip.md)に限定し、登録済みの骨表面、支持と荷重、自動刻みを含む検算、角度別の立体照合と再生に対応する。**実装済み CLI と保存形式は[実行手順](running.md)を参照**。以下の汎用的な実験記述、API、ジョブ管理、画面、HDF5 の階層は将来の設計を含む。

## 1. プロセスと依存関係

現行の [SimSession](../../src/fingersim/sim/session.py) は 1 本の指を固定刻みで進め、[Engine](../../src/fingersim/sim/engine.py) の状態を一つのスレッドが所有する。FEBio は増分の棄却や再計算を行い、各出力の時刻と計算時間は一致しない。シミュレーションスレッドの外に独立したバッチ実行単位を置く。既存 `Engine.step()` の呼び出しの中から FEBio を起動しない。

| 将来の配置 | 責務と入出力 |
|---|---|
| `src/fingersim/fem/spec.py`, `mapping.py` | Pydantic で型、範囲、単位、組織 ID と依存関係を検査。現行条件からの転記内容と、未対応の指定を返す |
| `fem/geometry.py`, `materials.py` | 参照形状、線維、材料表、面の関係、付着・荷重の名前付き集合を構築。ソルバの要素番号と恒久 ID の対応を作る |
| `fem/febio/input.py` | 単位変換、部品間の参照解決、メッシュ検査、`.feb` と出力指定の生成。入力形式の差異をこの層に閉じる |
| `fem/jobs.py`, `fem/worker.py` | 一覧と状態遷移、独立プロセスの起動・停止、時間・メモリの記録。ワーカーは一回の試行につき 1 ソルバを所有する |
| `fem/febio/output.py`, `fem/metrics.py` | ログとバイナリの結果を読み、単位・符号・評価位置を揃える。反力、断面力、領域統計を生成 |
| `validation/fem/` | [数値試験と外部比較](verification.md)。既存 V01〜V24 には手を加えない |
| `server/fem.py`, `web/fem/` | ジョブ操作、検証結果、時刻指定の三次元閲覧。再生中の物理再計算は不要 |

最初は CLI から同期実行して失敗位置を追跡できるようにする。次に同じ処理を非同期ワーカーで実行する。重い結果変換用の依存は任意の `fem` グループに分け、FEBio 本体は外部の実行ファイルとする。既存 Docker イメージと `fingersim serve` は FEM 環境がなくても起動できる状態を維持する。

## 2. 入力の境界

現行 [Scenario](../../src/fingersim/model/scenario.py#L358) は `schema_version=1` で未知のキーを拒否する。別の実験記述 `FemStudy` を定義し、現行シナリオの不変の写しを任意の入力にする。既存 YAML に FEM 専用のキーを追記しない。

| `FemStudy` の項目 | 要件 |
|---|---|
| `schema_version`, `study_id`, `kind` | 版 1、利用者の実験名、`coupon / contact / pip / finger / submodel` |
| `geometry`, `materials` | ファイルの内容ハッシュと版、長さと質量の単位、左右、解剖学的な座標変換、出典、参照状態 |
| `tissues`, `attachments`, `interfaces` | 領域 ID、橈尺、状態、結合の両端、接触面と表裏、摩擦、除外理由。対応がない ID はエラー |
| `steps[]` | 制御対象、角度・力・変位の履歴、荷重方向、初期条件、重力、準静的な負荷率か動的な秒か、保存点。各区間の連続性を検査 |
| `numerics`, `observations` | 要素・積分、時間増分、非線形反復・接触の許容値、出力位置・単位、評価断面、比較対象、適用する検証基準の版 |
| `parent`, `provenance` | 元の実験と成立した増分、転記元・測定値の版、未較正項目。局所解析には元の境界履歴のハッシュが必須 |

実行先・スレッド数・メモリ上限・制限時間は計算機別の `ExecutionProfile` に置く。入力にコマンド文字列や任意の実行パスは指定させない。正規化した物理条件とメッシュ・材料の内容で `case_id`、ソルバと設定・出力要求・検証版を加えて `job_id` を採番する。再試行は異なる `attempt_id`。内容ハッシュは SHA-256、正規化は SI 変換後の有限値、ソートされたキー、順序を保つ履歴、UTF-8 の JSON 表現で固定し、正規化の版を含める。

### 現行モデルとの対応

- `tissues`、筋力の合計、角度、軸、重力は解釈を確認して転記する。1 本の側索は 2 領域に対応する。負荷分担が必要な場合は左右の合計を保存し、左右均等は明示した仮説として扱う。
- 初期角と保持角は別々に扱う。角度を与える軸の反力と、自由軸で予測する角度を区別する。現行の `tick` は対応するシミュレーション時刻に変換して履歴を採取する。RK4 の内部刻みや積分器の指定は継承しない。
- `slack_mm`、`stiffness_scale`、ドラム半径、レール、節点質量は自動変換しない。材料の無応力長、幅、厚み、線維特性への対応が未定なら未解決として返す。適用できない入力を黙って落とさない。
- [05](../../src/fingersim/scenarios/05_mallet_finger.yaml) は終止腱の 3 mm 延長で、切離とは別の試験。[06](../../src/fingersim/scenarios/06_boutonniere.yaml) は中央索と内側索の両方を含まない。付着の解除だけを調べる試験とも分ける。[07](../../src/fingersim/scenarios/07_coupling_test.yaml) は MCP・PIP を保持し DIP を自由にする条件。PIP を動かす履歴は別途指定する。

## 3. 実行単位と再計算

```text
reports/fem/<job_id>/<attempt_id>/
  manifest.json              実行条件、環境、各ファイルのハッシュと状態
  input/
    study.json               解決済みの条件と出典
    geometry.npz             節点、結合、集合、単位、参照方向。数値配列のみ
    ids.json                 組織、左右、面、断面、節点・要素番号の対応
    model.feb                自己完結した FEBio 入力
  raw/
    solve.log  solve.xplt    完全なログとソルバの一次出力
    restart.dmp              要求した場合だけ保存する再開用データ
  results/
    series.csv  fields.h5    単位付きの観測時系列と時刻ごとの場
    checks.json              各判定の実測値、基準、状態、失敗位置
  events.jsonl               キュー、実行、切断、再開、終了の履歴
```

実行ワーカーの基準呼び出しは `febio4 -i input/model.feb -o raw/solve.log -p raw/solve.xplt`。実行前に `febio4 -info` と実行ファイルのハッシュ、OS・CPU、線形ソルバ、スレッド数、生成器と読取器の版を記録する。**実行ファイルは 4.13、[入力 XML の形式](https://febiosoftware.github.io/febio-docs/user/chapter3/3.1-free-format-overview/)は 4.0**。ダンプと再開は [FEBio の CLI](https://febiosoftware.github.io/febio-docs/user/chapter2/2.3-the-command-line/) に従う。初期段階で再開の一致を検証するまでは最初から再計算する。

想定する操作は `fingersim fem prepare`（条件検査と生成）、`run`（選択したプロファイルで実行）、`inspect`（ログ・場・判定の検査）、`compare`（同じ観測量の比較）。初期の試験は既存の CLI と別のサブコマンド群に閉じる。

### 状態、失敗、再開

```text
submitted → preparing → queued → running → extracting → checking → completed
                 ↘ invalid           ↘ failed              ↘ rejected
queued / running → cancelling → cancelled
```

- `invalid` は形状・単位・対応関係の不備。`failed` は非収束やプロセス異常、最終増分未到達、必要な出力の欠落、抽出失敗。`rejected` は計算できたが物理・数値判定に不合格。終了コード 0 だけで成功にしない。
- `completed` はその実験の必須判定に合格した状態。生体との照合は `not_assessed / calibrated / independently_checked` と対象指標で別に持つ。較正用データに一致した試験には独立検証済みの表示を付けない。
- 失敗時は最後の収束増分、警告、失敗要素・面 ID、工程とログを残す。途中の結果は調査専用と表示する。出力は一時名で検査してから確定し、既存の試行を上書きしない。
- 通信断は実行失敗と切り分け、管理側の接続状態を `unknown` とする。再接続時に試行 ID で問い合わせてから再送を判断する。キャンセルは対象試行の所有プロセスだけに指示し、停止確認後に確定する。
- 再開は同じ入力、ビルド、実行プロファイル、対応する検証済みダンプの組み合わせに限定する。組織・メッシュ・材料を変更した場合は新規の釣り合わせから始める。保存済み結果の再生と、再計算後の誤差比較を分ける。現行 [RUN_FORMAT=2](../../src/fingersim/sim/recorder.py#L55) とそのビット一致検査は変更しない。

## 4. 結果の読み出しと画面

生の `.xplt` とログが一次資料になる。[XPLT 仕様](https://febiosoftware.github.io/febio-docs/user/chapterD/D.1-introduction/)に合わせた 4.13 用の読取器を切り離し、最初は試験片で使う変数だけを扱う。取得可能な変数は [4.13 の登録一覧](https://github.com/febiosoftware/FEBio/blob/v4.13/FEBioMech/FEBioMechModule.cpp#L795-L899) と[出力定義](https://febiosoftware.github.io/febio-docs/features/plotvars/)で照合する。変数名の存在だけで採用せず、対象要素、格納位置、成分順、座標系、精度を小さい既知解と FEBio Studio の表示で検証する。

| 必要な量 | 読み出す候補と照合方法 |
|---|---|
| 上面と下面の変位・厚み | `displacement`、`shell displacement`、`shell thickness`。上下の現在位置から再構成した厚みと比較 |
| 表裏別の応力・ひずみ | `shell top stress`、`shell bottom stress`、`shell top strain`、`shell bottom strain`。引張と純曲げで軸と符号を確認 |
| 接触 | `contact gap`、`contact pressure`、`contact traction`、`contact force`、`contact area`。面 ID 別に一方側だけを積分し、反対側と比較 |
| 関節と境界 | `rigid position`、`rigid rotation vector`、`rigid force`、`rigid torque`、節点反力・コネクタ出力。指定した軸まわりの保持モーメントと物体全体の反力を区別 |
| 内部の分布 | ソリッドの応力、変形勾配、線維伸び。出力が要素平均しか含まない場合、積分点値が必要な判定を保留し、専用ログまたは出力拡張を先に検証 |

`series.csv` は試行 ID、工程 ID、成立した増分番号、負荷率または秒、組織・断面 ID、量名、単位、値、欠測理由の縦持ち。未取得と 0 は区別する。比較では往路と復路を分け、同じ角度または時刻に揃える。別経路への飛びや接触開始点をまたぐ補間は禁止する。

`fields.h5` は後処理で一度書き出す。[HDF5 の分割格納](https://docs.h5py.org/en/stable/high/dataset.html)は保存増分ごとに読み出せる単位にする。

```text
/mesh/<part>/                   xyz0[N,3], connectivity[E,K], element_id[E], node_id[N]
/steps/<step>/                  increment[S], load_fraction[S] または time_s[S]
/steps/<step>/parts/<part>/     u_top[S,N,3], u_bottom[S,N,3], stress_top[S,E,6], ...
/steps/<step>/contact/<pair>/   face_id[H], pressure[S,H], gap[S,H], traction[S,H,3], ...
/checks/                        判定に使った観測量と集合への参照
```

形状が異なる要素は集合を分ける。テンソル成分順は `xx, yy, zz, xy, yz, xz`、せん断ひずみはテンソル成分とし、入力側の順序から変換する。配列に単位、参照・現在配置、元の変数名、評価位置、外挿・平均の有無、変換精度を付ける。可変な接触点集合は増分別の配列で持つ。可視化用の間引きは解析用の積分に使わない。

ブラウザには既存の 2D 操作画面と別に、結果の三次元再生画面を設ける。一次確認には FEBio Studio を使用する。Web 版は WebGL で参照メッシュを一度読み、選んだ増分・部位の変位とスカラー値だけを重ねる。骨の透過、橈尺の切り替え、表裏、断面、変形倍率、単位、未較正の表示を必須とする。条件間の比較は同じ色範囲に固定する。

将来のローカル API は現行 API と分け、基点を `/api/fem/v1/jobs` とする。POST は実行要求を受理し 202 と ID を返す。個別ジョブの GET は工程、最後の収束増分、試行 ID、判定を返す。基点に対して停止は `POST /{id}/cancel`、閲覧は `GET /{id}/series`、`GET /{id}/frames/{index}`。認可したローカル利用時だけ有効にし、サーバ側で登録した実験と実行先だけを指定できるようにする。既存の `/api/v1/stream` に全節点を送らない。

## 5. 別 PC を使う場合

**計算の分割単位は独立した一試行。** 1 台では OpenMP と MKL PARDISO を使える CPU ビルドを基準にする。[並列化の仕様](https://febiosoftware.github.io/febio-docs/user/chapter2/2.6-using-multiple-processors/)と [4.13 のビルド要件](https://github.com/febiosoftware/FEBio/blob/v4.13/BUILD.md)を参照。起動実績をログで確かめ、他の線形ソルバに切り替わった測定値を同じ系列に混ぜない。

- **手元**。2026-12-25 に確認した開発機は Core Ultra 7 255U、12 コア / 14 論理 CPU、物理メモリ約 15.4 GiB。最初は 1 試行、1〜4 スレッドで試験片と粗い PIP を測る。FEBio 実行ファイルは今回 PATH 上に見つからなかった。
- **別 PC の候補**。まず利用可能な x86-64 の Windows または Linux 機で同じビルド条件を確認する。64 GB 級は比較候補であり必要量の実測値ではない。GPU 数や GPU メモリだけで選定しない。ARM、別ビルド、GPU 対応ソルバは独立の検証対象。
- **接続**。初期は自己完結した入力一式を、許可されたホストへ [SSH](https://man.openbsd.org/ssh) と SFTP で転送する。既存の認証とホスト鍵検証を使う。資格情報は記録に含めない。現行の認証なしサーバを LAN に公開しない。臨床画像や識別情報を転送対象に含めず、利用可能な形状と材料データだけを扱う。
- **処理**。ローカル SQLite に試行と割当先を保存し、計算機ごとの単一ワーカーが専用ディレクトリの確定済み入力を取得する。ネットワーク越しに SQLite を共有しない。転送途中の入力は受け付けず、内容照合後に実行する。稼働中のリソース制限と同時実行枠は計算機の管理者が許した範囲とする。
- **回収**。検査結果と時系列を先に返し、場のデータは指定した部位・増分か全体を回収する。一次資料の保存先も記録し、転送が完了するまで削除しない。同一入力を再送しても稼働中の試行を二重起動しない。

### 容量と応答性能の判定

1. 同じ試験片と PIP の粗・中・細メッシュを使い、利用可能な 1、2、4、8 スレッドで各 3 回測る。各回の要素数・自由度、最大常駐メモリ、因数分解時間、反復数、刻みのやり直し、出力サイズ、転送を含む待ち時間を残す。中央値と最大値を比較する。
2. 同時試行数の上限は CPU 枠、メモリ枠、保存容量から個別に計算し最小を取る。メモリは暫定で他作業用の予約を引いた残量を、単独試行の最大実測値の 1.5 倍で割って切り捨てる。0 の場合はその PC への割当を止める。未測定の細密モデルでは単純な要素数比例を仮定しない。
3. 手元でメモリに収まらない場合、または転送込みの完了時間や一晩の完了条件数が改善する場合に別 PC を採用する。優先する並列化は負荷・材料・損傷条件の掃引。最初の性能報告には数値検証の合否も含める。
4. 準静解析は 1 往復の完了時間で比較する。動解析は物理秒数 / 壁時計秒数と入力から結果までの遅延を別に測る。実時間比が 1 以上でも、操作に追随する保証はない。対話中は MuJoCo、確定した材料結果は記録再生で提供する。将来の高速近似には学習・同定範囲外の警告と独立した誤差検証を要求する。
