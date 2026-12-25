# fingersim 接続設計書（バックエンド／インフラ）

指背腱膜シミュレータ fingersim の、バックエンドとインフラの接続設計をまとめる。
「ブラウザ ⇔ サーバ ⇔ シミュレーションスレッド ⇔ エンジン ⇔ 記録」の各境界で、何が・どの形で・どの保証つきで受け渡されるかを定める。

- 対象の版: fingersim 0.1.0、MuJoCo 4.2.0（`mujoco-core==4.2.0`）、プロトコル版 1（`PROTOCOL_VERSION`）、記録形式 2（`RUN_FORMAT`。形式 1 の記録も再生できる）。
- 本書は**実装されている姿**を書く。識別子・既定値・ステータスコードは 2026-12-24 18:28 時点のソースと突き合わせ、実際に動かして確かめた。メッセージ例は同じ時点のソースを `fastapi.testclient.TestClient` で動かして採取したもの（`…(N)` は「全 N 要素のうち残りを省略」の意味で、手で入れた）。例の中の数値とハッシュは、モデルやエンジンを変更すれば変わる。
- 接続層（`sim/session.py`, `sim/recorder.py`, `server/app.py`, `cli.py`）は同日 16 時から 18 時半にかけて書き換えられた（本書の旧版が「既知の不具合」に挙げていた項目の修正）。エンジン・モデル・画面（`sim/engine.py`, `sim/diagnostics.py`, `model/`, `web/app.js`）も同じ日に何度も更新されている。エンジンの細部（積分器の自動選択、コマンドの検証範囲、シーン・フレーム・イベントの項目）が本書と食い違ったら、ソースを正とする。
- 所要時間やステップ速度の数値は、ほかのジョブで負荷のかかった開発機（Windows 11）での**参考値**である。
- いまも残っている制限と、確かめていないことは 12.2 にまとめてある。本文中の「12 章」は、断りがなければその一覧を指す。
- 関連文書: 使い方は `README.md`、エンジンと技術の選定理由は `docs/engine-survey.md`、モデルの中身は `docs/model.md`、物理の検証は `docs/validation.md`。

## 1. 目的と設計方針

依頼は「フロントエンドはシンプルに。バックエンドとインフラの接続を設計し、ある程度信頼できるシミュレータとして機能させる」である。
これを次の 6 つの方針に落とした。

1. **物理の正はサーバ 1 か所**。物理は固定刻みでバックエンドだけが計算する。ブラウザは届いたフレームを描き、コマンドを送るだけで、物理の計算も補間も持たない。
2. **エンジンは純粋で決定論的**。`Engine` は I/O・時計・スレッドを持たない。状態を変える入口はコマンド（JSON にできる dict）だけで、ステップ境界でしか適用しない。結果は「シナリオ + コマンド列とその適用 tick」だけで決まる。
3. **スレッド境界を細く保つ**。`Engine` と `MjData` に触れるのはシミュレーションスレッドだけ。境界を越えるのは、コマンド（キュー）・最新フレーム・イベント・シーンの 4 種類に限る。
4. **負荷で物理を変えない**。壁時計に追いつけないときは刻み幅を変えずに「遅れて進み」、遅れを実時間比として報告する。遅いクライアントは古いフレームを飛ばすだけで、シミュレーションを待たせない。
5. **異常を隠さない**。発散したら直前の健全な状態に戻して止まる（MuJoCo の自動リセットは無効）。エネルギー収支・腱経路の不連続・張力チャタリングを常時計測し、フレームとイベントで画面と記録に流す。
6. **あとから確かめられる**。エンジンの版を完全一致で固定し、セッションごとに run ディレクトリへ環境・シナリオ・コマンド・状態ハッシュを残す。再生してビット単位の一致を照合できる。

3 から 6 の中心は実際に動かして確かめた（遅いクライアントが物理を待たせない、発散を配信しない、不正な入力でシミュレーションスレッドが止まらない、正常に閉じた記録は最後の tick まで照合できる）。残っている制限（`step` の直後に送った `pause` がコマ送りを打ち切る、切断していた間のイベントを画面が取り戻さない、Linux・Docker・CI では動かしていない、など）は 12 章に一覧がある。

採用しなかった案とその理由:

| 案 | 採用しなかった理由 |
|---|---|
| ブラウザ内で MuJoCo（WASM）を動かす | 結果がクライアントの環境に依存し、サーバ側で記録・再生できない。画面なし実行（`fingersim run`）と同じビルドのエンジンを通らない。公式の WASM バインディングもまだ作業中である（`docs/engine-survey.md` 6.3） |
| クライアント側の補間・予測 | クライアントに物理の知識が入り、表示と計算結果がずれる。60 Hz で最新フレームを描けば足りる |
| 負荷に応じた可変刻み・ステップの間引き | 負荷しだいで結果が変わり、再現できなくなる |
| クライアントごとのフレームキュー | 遅いクライアントがメモリを食い、古い状態を見せ続ける。「最新 1 枚」で足りる |
| 発散時の自動リセット（MuJoCo 既定） | 壊れた計算が「それらしく動き続ける」ように見えてしまう |
| バイナリフレーム（MessagePack など） | 全組織モデルで 1 フレーム約 7 kB（参考値）。JSON で足り、ブラウザ側にライブラリが要らない |

## 2. 全体構成

### 2.1 構成図

```mermaid
flowchart LR
    subgraph BR["ブラウザ（web/）"]
        UI["index.html, app.js, view.js, plots.js"]
    end
    subgraph PR["fingersim serve（1 プロセス）"]
        subgraph EV["イベントループ: uvicorn と FastAPI（server/app.py）"]
            REST["REST /api/v1"]
            WSS["WebSocket /api/v1/stream"]
            OPS["healthz, readyz, metrics"]
            STA["静的ファイル"]
        end
        Q[["コマンドキュー（上限 1000）"]]
        FR[("最新フレーム 1 枚とシーン")]
        EVQ[("イベントのリング（5000 件）")]
        subgraph TH["シミュレーションスレッド fingersim-sim（sim/session.py）"]
            LOOP["SimSession._loop"]
            ENG["Engine（sim/engine.py）"]
            MJ["MuJoCo 4.2.0（MjModel, MjData）"]
            REC["RunRecorder（sim/recorder.py）"]
        end
    end
    RUN[("run ディレクトリ")]
    UI -->|"HTTP"| REST
    UI <-->|"JSON テキスト"| WSS
    UI -->|"HTTP"| STA
    REST -->|"submit_async"| Q
    WSS -->|"submit_async"| Q
    Q -->|"ステップ境界で取り出す"| LOOP
    LOOP -->|"apply, step"| ENG
    ENG --> MJ
    LOOP -->|"_publish"| FR
    LOOP -->|"_push_events"| EVQ
    LOOP --> REC
    REC -->|"追記"| RUN
    FR -->|"view, latest, scene"| WSS
    FR --> REST
    EVQ -->|"events_since"| WSS
    EVQ --> REST
    FR --> OPS
```

プロセスは 1 つ、セッションは 1 つ、指は 1 本である。通信と物理を受け持つスレッドは次の 2 本。

- **メインスレッド**（uvicorn のイベントループ）: HTTP と WebSocket の入出力。エンドポイントはすべて `async def` で、物理には触れない。
- **`fingersim-sim`**（デーモンスレッド、`SimSession._run`）: エンジンの駆動、コマンドの適用、フレームとイベントの生成、記録。

このほかに、静的ファイルの読み出しに使われるワーカースレッドと、`--open` を付けたときにブラウザを開くタイマースレッドがある。どちらもセッションには触れない。

### 2.2 層と責務

依存は上から下への一方向（`cli` → `server` → `sim` → `model`）。

| 層 | モジュール | 責務 | してはいけないこと |
|---|---|---|---|
| model | `params.py`, `builder.py`, `tissues.py`, `scenario.py`, `build.py`, `kinematics.py`, `stability.py`, `text.py` | パラメータ・組織カタログ（`CATALOG`, `PRESETS`）・シナリオ（pydantic の `Scenario`）から `MjModel` を組み立てる（`build_model`）。積分器と刻み幅の選択（`stability.py` の安定性の判定を使う）もここで行う | 時間発展、I/O、状態の保持。組み立て順を操作の履歴に依存させること |
| sim | `engine.py` | `Engine`: コマンドの適用（`_cmd_*`）、ステップ、健全性の監視、シーンとフレームの生成（`scene()`, `snapshot()`） | I/O、時計の参照、スレッド、乱数 |
| sim | `diagnostics.py` | エネルギー台帳（`EnergyLedger`）、経路の不連続（`JumpDetector`）、チャタリング（`ChatterDetector`）、安定余裕（`stiffness_margin`）、発散の監視（`HealthMonitor`） | 状態の書き換え |
| sim | `recorder.py` | `RunRecorder`（run ディレクトリへの追記）と `replay()`（再実行と照合） | シミュレーションスレッド以外からの書き込み |
| sim | `session.py` | `SimSession`: エンジン 1 つを専用スレッドで実時間駆動する。壁時計を見るのはここだけ。シナリオの解決（`resolve_scenario`: 同梱 id か YAML のパス）もここにある | 物理の計算、HTTP の知識 |
| server | `app.py` | FastAPI アプリ: REST、WebSocket、監視、静的ファイル、アクセス制限 | 物理の計算。`Engine` や `MjData` を直接読むこと |
| web | `index.html`, `style.css`, `app.js`, `view.js`, `plots.js` | 描画と操作（Canvas 2D、外部ライブラリなし、ビルド工程なし） | 物理の計算、状態の保持（表示の視点とグラフの履歴を除く） |
| cli | `cli.py` | `fingersim serve / run / export-xml / replay / validate / catalog / studio` | — |

この向きに反する読み込みは無い。`model/` は `sim/` も `server/` も読み込まない（最悪の場合の固有値を求めるときに使う `tendon_jacobian` は `model/kinematics.py` にあり、`sim/` の側がそれを使う）。`cli.py` が `server/app.py`（FastAPI と uvicorn）を読み込むのは `serve` のときだけで、`fingersim run` / `export-xml` / `catalog` を実行しても FastAPI・Starlette・uvicorn は読み込まれない（`sys.modules` で確かめた）。

### 2.3 フロントエンド（薄いクライアント）

- 3 つの関節は軸が平行で、結節点は骨の長軸方向にしか滑らない。運動は矢状面に収まるので、Canvas 2D の側面図で過不足なく描ける。3D 描画ライブラリは使わない。
- 描くもの: 骨、腱・靱帯（サーバが送る線分列 `paths`。色は組織ごとの色、張力が大きいほど太い実線、たるんでいれば薄い破線）、結節点 H・B・T（レール端に達すると赤）、筋の張力の矢印、保持中の関節の赤い輪、関節角の時系列と PIP–DIP の位相図、診断値、イベントの履歴。経由点とドラムは切り替えで表示できる。
- クライアントが持つのは「最新のシーン 1 つ・最新のフレーム 1 枚」だけ。側面図とグラフには、`frame.epoch` と `scene.epoch` が一致するフレームしか使わない。
- 起動時に `GET /api/v1/meta` でカタログと同梱シナリオを取得する。状態の受信と操作は WebSocket 1 本で行う。そのほかに REST を使うのは次の 4 つだけである。
  - 同梱シナリオの読み込み: `GET /api/v1/scenarios/{id}` で取得し、`load_scenario` コマンドとして WebSocket で送る。
  - シナリオファイルの読み込み: ファイルの本文を `POST /api/v1/scenario` に送る。
  - 記録先と時系列の行数の表示: `GET /api/v1/status`（時系列の記録中は約 1 秒ごと）。
  - シナリオ（YAML）と MuJoCo モデル（MJCF）の保存: `GET /api/v1/scenario?format=yaml` と `GET /api/v1/model.xml` へのリンク。
- スライダは最新値だけを 40〜90 ms 間隔で送る（操作中に溜めない）。切断時は 0.6 秒から最大 19.2 秒まで間隔を倍にしながら再接続する。

## 3. スレッド境界とデータの流れ

### 3.1 境界を越える 4 つの口

| 口 | API（`SimSession`） | 向き | 入れ物 | あふれたとき | 保証 |
|---|---|---|---|---|---|
| コマンド | `submit_async(command)` → `Future` | 外 → シミュレーション | `queue.Queue`（`command_queue` = 1000 件） | `SessionBusy`（HTTP 503、WebSocket は `ok:false`） | 投入順に、ステップ境界でだけ適用。1 件ごとに結果かエラーが返る |
| 最新フレーム | `latest()`, `view()` | シミュレーション → 外 | JSON 文字列 1 つ（不変）と通し番号 | 上書き（古いフレームは捨てる） | 読み手は常に完結した 1 枚を得る。番号は単調に増える |
| イベント | `events_since(seq)` | シミュレーション → 外 | `deque`（`event_buffer` = 5000 件）、通し番号 `seq` | 古いものから捨てる | `seq` は 1 から連番。欠落は番号の飛びで分かる |
| シーン | `scene()`, `view()` | シミュレーション → 外 | JSON 文字列 1 つとエポック | 上書き | `view()` はシーンとフレームを同じロックの中で返すので、両者のエポックは必ず一致する |

- フレーム・シーン・イベントは 1 つの `threading.Lock` で守る。ロックの中で行うのは参照の差し替えとリストの複写だけで、JSON 化はロックの外で済ませてある。
- 補助的な読み出し口として `status()`（統計値）、`model_xml()`（MJCF 文字列）、`scenario()`（現在のシナリオ）がある。後の 2 つはエンジンが持つ不変オブジェクトへの参照を読むだけで、作り直しのたびに参照ごと差し替わる。
- `subscribe(callback)` は通知の口である。新しいフレームかイベントが出るたびに、シミュレーションスレッドが登録されたコールバックを呼ぶ。WebSocket の配信（`pump`）はこれで起きる（3.4）。コールバックは「知らせがある」という印を付けるだけで、データは上の 4 つの口から読む。
- `Engine` の生成と最初のフレームの生成は、スレッドを起動する前に呼び出し側で行う。`start()` より後は、シミュレーションスレッドだけがエンジンに触れる。

### 3.2 コマンドの往復

```mermaid
sequenceDiagram
    participant C as ブラウザ
    participant S as サーバ（イベントループ）
    participant Q as コマンドキュー
    participant L as シミュレーションスレッド
    participant E as Engine
    participant R as RunRecorder
    C->>S: cmd（id=1, set_muscle_force）
    S->>Q: submit_async で Future を得る
    Note over L: ループの先頭（ステップ境界）
    L->>Q: 取り出す（1 ループ最大 64 件）
    L->>E: apply(command)
    E-->>L: 結果、または CommandError
    L->>R: commands.jsonl に tick つきで追記
    L-->>S: Future に結果を設定
    S-->>C: ack（id=1, ok=true, result）
    L->>L: フレームを作り直して差し替える
```

- REST（`POST /api/v1/commands`）も同じキューを通る。違いは応答の形だけである。
- 応答待ちの上限は 15 秒（`COMMAND_TIMEOUT`）。超えると REST は 503、WebSocket は `ok:false` で、どちらも文言は `simulation unavailable: no answer within 15 s (the command was cancelled)` である。
- **受け付けたコマンドは、待つ側がいなくなっても適用する**。HTTP の要求や WebSocket の接続が先に切れても、キューに入ったコマンドは取り消さない（`asyncio.shield`）。100 個のコマンドを送って応答を 1 つも読まずに切断しても、100 個とも適用された。
- 取り消すのは、15 秒の待ちが切れたときだけである。そのときまだ適用が始まっていなければ、適用も記録もされない（503 になったコマンドが、あとから効くことはない）。すでに適用が始まっていたものは最後まで適用される。取り消し済みのコマンドはキューの席を塞がない（満杯のときは先に取り除いてから入れる）。
- WebSocket では受信した順にその場でキューへ入れるので、1 本の接続の中では「適用順 = 送信順」。応答は適用後に返る。切断の前にサーバへ届いていたメッセージは、切断を検知した後でも読み切ってキューへ入れる（待つのは `DRAIN_TIMEOUT` = 1 秒まで）。
- `step` は区切りである。n ステップを進め終えるまで、後ろのコマンドはキューで待つ（4 章、5.7）。
- コマンドを処理したループでは、周期を待たずにフレームを配信し直す。操作の結果はすぐ画面に出る。
- 記録の対象になるのはエンジンコマンドだけである（7.1）。セッション制御（5.7）は `commands.jsonl` に入らない。

### 3.3 張り付け → 作り直し → 新しいエポック

```mermaid
sequenceDiagram
    participant C as ブラウザ
    participant S as サーバ（イベントループ）
    participant L as シミュレーションスレッド
    participant E as Engine
    C->>S: cmd（id=5, attach, tissue=orl）
    S->>L: キュー経由
    L->>E: apply
    Note over E: build_model でカタログ順に組み立て直す
    Note over E: 状態を関節名で引き継ぎ、epoch を 1 進める
    Note over E: 新しい索の剛性を 0 から立ち上げ始める
    E-->>L: changed=true
    L->>L: イベントを回収する（rebuilt に seq が付く）
    L->>L: _publish（シーンとフレームを同時に差し替え）
    S-->>C: ack（id=5, ok=true）
    S-->>C: events（rebuilt）
    S-->>C: scene（新しい epoch）
    S-->>C: frame（新しい epoch）
    Note over C: frame.epoch と scene.epoch が一致するものだけ描く
    L-->>S: 物理時間 0.2 秒後に ramp_done
    S-->>C: events（ramp_done）
```

- 保証しているのは 1 つだけである。**あるエポックのフレームが、そのエポックのシーンより先に届くことはない**。`pump` は 1 回の周期の中で scene → events → frame の順に送り、シーンとフレームは `view()` で同時に読むからである。
- `rebuilt` イベントと新しい scene のどちらが先に届くかは決まっていない（上の図は `rebuilt` が先の場合。2 回の採取で合わせて 16 回の作り直しのうち、10 回は `rebuilt` が先、6 回は scene が先だった）。シミュレーションスレッドはコマンドの直後にまずイベントを公開し、そのあとでシーンとフレームを差し替える。その間に `pump` が起きると、古いエポックのまま `rebuilt` だけが送られる。差し替えの後に起きれば、scene → events → frame の順になる。`rebuilt` を受け取った時点で手元のシーンが新しいとは限らないので、シーンの新旧は `epoch` で判断すること。
- `ack` は別のタスクが送るので、scene / events / frame との前後は決まっていない。

### 3.4 遅いクライアント

```mermaid
sequenceDiagram
    participant L as シミュレーションスレッド
    participant F as 最新フレーム（1 枚）
    participant P as pump（接続ごとのタスク）
    participant C as 遅いクライアント
    L->>F: frame seq=100
    P->>F: view
    P->>C: frame seq=100 を送信（時間がかかる）
    L->>F: frame seq=101 で上書き
    L->>F: frame seq=102 で上書き
    L->>F: frame seq=103 で上書き
    C-->>P: 送信完了
    P->>F: view
    P->>C: frame seq=103 を送信（101 と 102 は送らない）
    Note over L,F: シミュレーションは pump を待たない
    Note over P,C: イベントは飛ばさず seq 順に全件送る
```

- `pump` は接続ごとに 1 つ動く。短い周期で見に行くのではなく、シミュレーションスレッドからの知らせ（`SimSession.subscribe`。新しいフレームかイベントが出た）を待って起きる。知らせが無くても `PUMP_IDLE` = 1 秒ごとに最新の状態を見る。送信が詰まって止まるのは、その接続の `pump` だけである。
- 実際のソケットで確かめた（読まないクライアントを 1 本つないだまま、別のクライアントで受信）。シミュレーションの tick は進み続け、別のクライアントは毎秒 61 枚（参考値）のフレームを受け取り続けた。
- 1 回の送信が `SEND_TIMEOUT` = 10 秒たっても終わらない接続は、サーバの側から切断する（読まないクライアントは、実測で接続の 10.6 秒後に切断された）。クライアントはつなぎ直せばよい。
- サーバ側に待ち行列はないが、OS と uvicorn の送信バッファには詰まる前のフレームが残る。読まなかったクライアントが 10 秒以内に読み始めると、まずその古いフレームが順に届き、そのあとで通し番号が飛ぶ。届いたフレームが最新とは限らないので、新しさは `frame.session.tick` で判断する。
- イベントループとシミュレーションスレッドは Python の GIL を共有するので、接続が増えれば計算時間は取り合う。その影響は実時間比と負荷に現れる。
- 読まないクライアントがつながったままでも、サーバは終了できる（8 章）。

## 4. 実時間ペーシング

物理時間は固定刻み `dt`（`Engine.timestep`）でしか進まない。`dt` はモデルを組み立てたときに決まり、次の作り直しまで変わらない。シナリオの `options.timestep`（既定 0.0002 秒）は指定値であり、`integrator: auto`（既定）では実際の刻みがそれより細かくなることがある（5.4）。同梱の `04_full_finger` では指定 0.2 ms に対して実際は 0.1 ms である。

壁時計との同期はアキュムレータ方式で行う。定数は `SessionConfig` にある。

| 名前 | 既定値 | 意味 | 外から変えられるか |
|---|---|---|---|
| `frame_hz` | 60.0 | フレーム配信の上限 [Hz] | `--frame-hz` / `FINGERSIM_FRAME_HZ`（0 より大きく 1000 以下） |
| `max_lag` | 0.05 | 壁時計に対して溜め込める物理時間の上限 [s] | 不可 |
| `slice_wall` | 0.008 | 1 ループで計算に使う壁時計の上限 [s]。コマンド応答の遅延の上限になる | 不可 |
| `chunk_sim` | 0.002 | 時計を確かめる間隔（物理時間）[s] | 不可 |
| `event_buffer` | 5000 | 保持するイベント数 | 不可 |
| `command_queue` | 1000 | 未処理コマンドの上限 | 不可 |
| `trajectory_hz` | 100.0 | 時系列記録の周期 [Hz]（物理時間基準） | 不可 |
| `checkpoint_interval` | 10000 | チェックポイントの間隔 [tick] | 不可 |
| `start_paused` | False | 一時停止の状態で始める | `--paused` / `FINGERSIM_START_PAUSED` |

`SimSession._loop` のアルゴリズム（擬似コード）:

```text
last ← now();  next_frame ← last
停止要求が来るまで繰り返す:
    wall_dt ← now() − last;  last ← now()
    if _pending_steps = 0:                                   # コマ送りの途中では、次のコマンドを取り出さない
        dirty ← コマンドを最大 64 件、受け付けた順に適用する  # ステップ境界はここだけ。step を適用したら、そこで取り出しをやめる
    dt ← engine.timestep

    if _pending_steps > 0:                                   # コマ送り（step n）。壁時計には合わせない
        chunk ← max(1, round(chunk_sim / dt));  deadline ← now() + slice_wall
        while _pending_steps > 0:
            n ← min(chunk, _pending_steps)
            done ← _advance(n);  _pending_steps ← _pending_steps − n
            if done < n: _pending_steps ← 0                  # 発散で止まった: 残りは捨てる
            elif now() ≥ deadline or 停止要求: break         # 1 スライスを使い切った（残りは次の周回で続ける）
        if _pending_steps > 0 and キューの先頭（取り消し済みを除く）が pause:
            _pending_steps ← 0                               # 残りを打ち切る（pause 自体は次の周回で適用する）
        _budget ← 0
        if _pending_steps = 0: dirty ← true                  # 進め終えた状態は、周期を待たずに配る
    elif not paused and not engine.halted:
        _budget ← _budget + wall_dt × speed                  # 壁時計を物理時間の「予算」に換える
        cap ← max_lag × max(speed, 1.0)
        if _budget > cap:                                    # 追いつけない分は捨てる（遅れて進む）
            stats.lag_dropped += _budget − cap;  stats.overruns += 1;  _budget ← cap
        chunk ← max(1, round(chunk_sim / dt))
        deadline ← now() + slice_wall
        while _budget ≥ dt:
            n ← min(chunk, floor(_budget / dt))
            done ← _advance(n)                               # engine.step、チェックポイント、イベント回収、時系列
            _budget ← _budget − done × dt
            if done < n or now() ≥ deadline: break           # 発散で止まった／1 スライスを使い切った
    else:
        _budget ← 0                                          # 一時停止中・停止中は借りを作らない

    if now() ≥ next_frame or dirty:
        _publish()                                           # シーン（変わったときだけ。5.4）とフレームを差し替え、配信側へ知らせる
        next_frame ← max(next_frame + 1 / frame_hz, now())
    0.5 秒ごとに realtime_factor, step_rate, load を更新する
    if _pending_steps = 0 and (paused or engine.halted or _budget < dt):   # 仕事がなければ待つ。コマンドが来ればすぐ起きる
        _wake.wait(min(next_frame − now(), 走行中は 0.002 / 一時停止中・停止中は 0.05))
```

`_advance(n)` は、チェックポイントの tick と時系列の格子点（7.1）で必ず区切って `engine.step` を呼ぶ。何ステップずつ進めたかによって、チェックポイントや時系列の行の tick が変わることはない。

この形から導かれる性質:

- **負荷は物理を変えない**。変わるのは「どこまで進めたか」だけで、同じコマンドを同じ tick に適用すれば結果は同じになる。
- **止まっていた分を一気に取り戻さない**。作り直し（参考値で 30〜40 ms）や OS の割り込みでループが止まっても、追いかける物理時間は `max_lag`（0.05 秒。`dt` が 0.1 ms なら 500 ステップ。速度倍率が 1 を超えるときはその倍率ぶん）まで。超えた分は `lag_dropped`（秒）と `overruns`（回数）に数える。
- **時計を見る間隔**は 1 チャンク（`chunk_sim` ÷ `dt` を丸めたステップ数。`dt` が 0.1 ms なら 20 ステップ）。チェックポイントの tick をまたぐときは、その tick でいったん止めてハッシュを取る（7.1）。
- **コマンドの待ち時間**は、走行中でおおむね `slice_wall`（8 ms）に 1 チャンクの計算とフレーム生成の時間を足した程度。待機中は `_wake` ですぐ起きる。参考値（投入から結果まで）は、自走中で 0.5〜10 ms（中央値 5 ms）、一時停止中で 0.2〜3 ms。
- **コマ送り（`step n`）は区切りである**。n ステップを進め終えるまで、後ろのコマンドはキューで待つ（`step 20000` の後ろに送ったコマンドは、ちょうど 20000 tick 後に適用された）。その間も 1 スライス（8 ms）ごとにループへ戻り、フレームの配信・停止要求・「キューの先頭の `pause`」を見るので、n が大きくても固まらない。100 万ステップのコマ送りの最中に測ると、フレームは 2 秒で 119 枚出て、`pause` は 2〜11 ms（中央値 5 ms、参考値）で応答し、`stop()` も待たずに戻った。
- **進行中のコマ送りを打ち切れるのは `pause` だけ**である。`step n` の応答は進め始める前に返るので、その応答を見てから（あるいは続けて）`pause` を送ると、残りのステップは捨てられる（5.7 の注意）。
- **報告する値**: `realtime_factor`（進んだ物理時間 ÷ 壁時計。自走で進んだ分だけを数える）、`step_rate`（ステップ／秒）、`load`（ステップ計算に使った壁時計の割合。コマンドの適用とフレーム生成の時間は含まない）。
- **一時停止・再開・コマ送り・速度**はセッションの制御で、物理のコマンドではない。エンジンには渡らず、再生の対象にもならない。速度は 0.01〜4 倍（画面の選択肢は 0.05〜1 倍）。
- 一時停止中もフレームは `frame_hz` で作り直して配信し続ける（物理の内容は同じで、通し番号だけ進む）。

## 5. 接続仕様

### 5.1 共通事項

- 1 つのポート（既定 `127.0.0.1:8000`）で、REST・WebSocket・監視・静的ファイルをすべて配信する。
- 本文は JSON（UTF-8）。WebSocket はテキストフレームだけを使う。バイナリフレームには `ok:false` の `ack` を返す（接続は閉じない。5.3）。
- 大きさの上限: REST の本文と WebSocket の 1 メッセージは 256 KiB（`MAX_MESSAGE_BYTES`。どちらも UTF-8 のバイト数）。REST は `Content-Length` が上限を超えていれば本文を読む前に 413 を返し、`Content-Length` が無い場合も読みながら数えて、超えた時点で 413 にする。`fingersim serve` は uvicorn にも `ws_max_size` = 1 MiB を設定する。
- プロトコル版は `hello.protocol` と `GET /api/v1/meta` の `protocol` で通知する（現在 1）。同梱の画面は 1 以外なら再読み込みを促す。
- サーバが出す JSON はすべて厳密な JSON である。非有限値（NaN、Infinity）は、フレーム・シーン・イベント・`ack`・REST の応答のどれでも `null` に置き換える（フレームとシーンに NaN / Infinity を注入して確かめた）。`/metrics` では `NaN` と書く（10.3）。
- 入力の文字列は UTF-8 にできるものだけを受け付ける。JSON の `\ud800` のような単独のサロゲートを含むコマンドは、適用する前に `command contains text that cannot be encoded as UTF-8 (unpaired surrogate)` で断る（REST は 400、WebSocket は `ok:false`）。シミュレーションは止まらない。
- クライアントが送った内容を、際限なく送り返さない。エラー文は 2,000 文字で切り（`ERROR_TEXT_MAX`、`_clip`）、シナリオの検証エラーには入力値を載せず、`ack` の `id` は数値か 128 文字以下の文字列だけを返す（それ以外は `null`）。

### 5.2 REST エンドポイント

| メソッド | パス | 用途 | ステータス |
|---|---|---|---|
| GET | `/healthz` | プロセスが生きているか。常に `{"status":"ok"}` | 200 |
| GET | `/readyz` | シミュレーションスレッドが動いていて、異常終了していないか | 200 / 503 |
| GET | `/metrics` | Prometheus のテキスト形式（10.3） | 200 |
| GET | `/api/v1/meta` | `protocol`, `versions`, `catalog`, `tissue_presets`, `scenarios`, `provenance`, `commands`, `frame_hz` | 200 |
| GET | `/api/v1/status` | セッションの状態（5.9 の例） | 200 |
| GET | `/api/v1/scene` | 現在のシーン（5.4） | 200 |
| GET | `/api/v1/state` | 最新フレーム（5.5） | 200 |
| GET | `/api/v1/events?since=N` | `seq` が N より大きいイベント。応答は `{"last": 最新の seq, "events": [...]}`。`since` の既定は 0 | 200 / 422（整数でない） |
| POST | `/api/v1/commands` | コマンドを 1 つ適用する（本文がコマンド）。応答は `{"ok": true, "result": {...}}` | 200 / 400 / 403 / 413 / 503 |
| GET | `/api/v1/scenario` | 現在のシナリオ（JSON）。`?format=yaml` で YAML（`scenario.yaml` として保存される） | 200 |
| POST | `/api/v1/scenario` | YAML または JSON のシナリオ本文を読み込む（内部では `load_scenario`）。応答は `{"ok": true, "name": ...}` | 200 / 400 / 403 / 413 / 503 |
| GET | `/api/v1/model.xml` | 現在の MuJoCo モデル（MJCF、`fingersim_model.xml`） | 200 |
| GET | `/api/v1/scenarios` | 同梱シナリオの一覧（`id`, `name`, `description`） | 200 |
| GET | `/api/v1/scenarios/{scenario_id}` | 同梱シナリオ 1 つ（JSON） | 200 / 404 |
| WS | `/api/v1/stream` | フレーム配信とコマンド受付（5.3） | — |
| GET | `/api/openapi.json` | FastAPI が生成する REST の API 記述（OpenAPI） | 200 |
| GET | `/` ほか | ブラウザ UI（`web/` の静的ファイル） | 200 / 404 |

対話的な API ドキュメントの画面（Swagger UI、ReDoc）は出していない。`/api/docs`、`/api/redoc`、`/docs`、`/redoc`、`/docs/oauth2-redirect` はどれも 404 である。これらの画面は CDN のスクリプトを読み込むので、9 章の Content-Security-Policy の下では動かない。

`POST /api/v1/scenario` は、本文がマッピング（YAML / JSON のオブジェクト）でなければ 400 を返す。空の本文・`null`・配列・ただの文字列は `invalid scenario: the document must be a mapping (YAML / JSON object)` で断り、動いているシナリオは変えない。空のマッピング `{}` は正しい入力で、全項目が既定値のシナリオ（`untitled`、組織なし）を読み込む。YAML として読めない本文（文法の誤り、同じキーの重複、タグと合わない値、シナリオで使わないタグ `!!set` / `!!binary` / `!!omap` / `!!pairs`）は `invalid scenario: not valid YAML: ...`、別名（`&a` / `*a`）や取り込み（`<<`）を書き出すと値が 1 万個を超える本文は `invalid scenario: the document is too large: more than 10000 values once its aliases are written out` で断る（どちらも 400）。値の数は、値を組み立てる前に数える。書かれている値そのものが 1 万個を超える本文は、1 万個を数えたところで読むのをやめる。値の数を増やして大きなメモリや時間を使わせることはできない（実測: 自分自身を含む配列 40 kB、取り込みで 800 万個に増える 38 kB の本文、値をびっしり並べた 256 KiB の本文を、どれも 0.1 秒未満、7 MB 未満で断る。`{` で始まり JSON として読む本文は、組み立ててから数えるので、入れ子の配列を並べた 256 KiB で約 12 MB を使う。256 KiB の本文を 55 通りの形で調べたうち、最も遅いものでも 0.05 秒だった）。行頭が `%` の行（YAML の指令）が 100 を超える本文は、読み始める前に `invalid scenario: not valid YAML: too many directives` で断る。libyaml は `%TAG` 指令を数の 2 乗の手間で調べるので、断っていなかったときは、256 KiB に収まる 2 万行の本文を読むのに 1.7 秒掛かり、その間はシミュレーションも応答もほぼ止まっていた（最終の独立検証での実測: その 1.7 秒に進んだのは 30〜40 ステップで、`/healthz` も読み終わるまで返らなかった。何もしていないときは同じ時間に約 6000 ステップ進む。いまは約 20 ms で断り、その間もステップは進む）。本文は別スレッドで読む。ただし Python が同時に動かすスレッドは 1 つで、libyaml は 1 回の呼び出しの間ほかのスレッドに譲らない。本文を読んでいる間は、シミュレーションも応答も待たされる（調べた形では最長 0.05 秒。libyaml の無い環境の純 Python の読み手では、深い入れ子を並べた 20 kB の本文で 3 秒を超える。`docs/model.md` の 9.3 節）。`{` で始まる本文は、まず JSON として読む（BMP の外の文字を `\ud842\udfb7` のように 2 つのエスケープで書いた JSON も読める。同じキーの重複は JSON でも断る）。数の欄に真偽値や数字の文字列を書いたシナリオも 400 になる（`muscle_forces.edc: Input should be a valid number`。`load_scenario` コマンドでも同じ）。

ステータスコードの意味（全エンドポイント共通）:

| コード | 条件 | 状態への影響 |
|---|---|---|
| 400 | JSON として読めない（`body must be JSON`。入れ子が極端に深い JSON もこれ）／コマンドやシナリオの内容が不正（`CommandError`, `ModelBuildError`。引数の名前の誤りは `bad arguments for <種別>: unknown argument X` / `missing argument X`、数でない値は `<引数> must be a number`）／コマンド処理中の想定外の例外（`internal error: ...`。`command_failed` イベントも出る）／`Content-Length` が数でない（`invalid Content-Length`）／Host ヘッダが許可リストにない（本文 `Invalid host header`） | 変更なし |
| 403 | GET・HEAD・OPTIONS 以外で、Origin ヘッダが同一オリジンでも許可ホストでもない（`{"error":"cross-origin request rejected"}`。9 章） | 変更なし |
| 404 | 同梱シナリオの id が一覧にない（`unknown scenario`）／存在しないパス | — |
| 405 | そのパスにないメソッド（例: `PUT /api/v1/commands`） | — |
| 413 | 本文が 256 KiB を超える（`command too large` / `scenario too large`） | 変更なし |
| 422 | クエリの型が違う（FastAPI の検証） | — |
| 503 | コマンドキューが満杯（`command queue is full`）／15 秒以内に適用されない（`simulation unavailable: no answer within 15 s (the command was cancelled)`）／シミュレーションスレッドが異常終了している（`simulation unavailable: simulation thread crashed: <例外の最終行>`）。`/readyz` では準備ができていないこと | 変更なし（満杯・異常終了・キューで待っていた場合） |

500 を返す入力は、いまは分かっていない。旧版で 500 になっていた入力（入れ子が 10 万段の JSON や YAML、UTF-8 にできない文字列）は、どれも 400 になることを確かめた。

15 秒以内に適用されなかったコマンドは、取り消されるか（キューに残っていた場合）、応答のあとで適用を終えるか（ちょうど適用の途中だった場合）のどちらかである（3.2）。どちらだったかは `commands.jsonl`、または `GET /api/v1/scenario` で確かめる。

エラー本文は `{"detail": "..."}`。例外は 4 つ: 403（上記の形）、Host 不一致の 400（平文）、422（`detail` が配列）、`/readyz` の 503（`{"status":"unavailable","crashed":"..."}`）。9 章の応答ヘッダは、これらの拒否応答を含むすべての HTTP 応答に付く。

### 5.3 WebSocket `/api/v1/stream`

接続の流れ: ハンドシェイクで Host と Origin を検査する（9 章）→ `hello` → `scene` → `frame` の順に送る → 以後は、シミュレーションスレッドから知らせが来るたびに「エポックが変わっていれば `scene`」「新しいイベントがあれば `events`」「通し番号が変わっていれば `frame`」を、この順で送る（コードの上では、接続の直後にイベントが起きれば最初の `scene` と `frame` の間に `events` が入り得る）。
イベントは**接続した時点より後**のものだけを送る。それ以前の分は `GET /api/v1/events?since=N` で取得する。
`scene` を送るのはエポックが変わったときだけである。エポックを変えない変更（筋力、外部トルクなど。6.1）でシナリオが変わっても、つながっている接続に `scene` は送り直さない。

接続を断る・閉じる場合:

| 条件 | ふるまい |
|---|---|
| Host ヘッダが許可リストにない | ハンドシェイクを HTTP 400 で断る |
| Origin が同一オリジンでも許可ホストでもない | 受理せずに閉じる（コード 1008。ブラウザなどのクライアントからはハンドシェイクが HTTP 403 で失敗したように見える） |
| 1 メッセージが 1 MiB を超える | uvicorn がコード 1009 で閉じる（`fingersim serve` で起動した場合） |
| クライアントが読まず、1 回の送信が 10 秒（`SEND_TIMEOUT`）たっても終わらない | サーバの側から切断する（3.4） |
| サーバの終了 | コード 1012 で閉じる |

サーバ → クライアント:

| `t` | フィールド | 内容 |
|---|---|---|
| `hello` | `protocol`, `frame_hz`, `versions.fingersim`, `versions.mujoco` | 接続の最初に 1 回 |
| `scene` | `epoch`, `scene` | 現在のモデルの静的情報（5.4）。接続時と、エポックが変わるたび |
| `frame` | `seq`, `frame` | 最新フレーム（5.5）。`seq` はフレームの通し番号（飛ぶことがある） |
| `events` | `events`（配列） | イベント（5.8）。`seq` 順、欠落なし（リングからあふれた場合を除く） |
| `ack` | `id`, `ok`, 成功なら `result`、失敗なら `error` | `cmd` への応答。`id` は要求のものをそのまま返す（数値・真偽値・`null`・128 文字以下の文字列。それ以外は `null` にする） |
| `pong` | `id` | `ping` への応答 |

クライアント → サーバ:

| `t` | フィールド | 内容 |
|---|---|---|
| `cmd` | `id`（任意の値）, `command`（コマンドのオブジェクト） | コマンドを 1 つ投入する。エンジンコマンド（5.6）とセッション制御（5.7）の両方を受け付ける |
| `ping` | `id` | 疎通確認 |

不正な入力に対する `ack`（いずれも `ok:false` で、接続は閉じない）: バイナリフレームは `message must be text (JSON)`、256 KiB 超は `message too large`、JSON として読めないか（入れ子が極端に深い場合を含む）オブジェクトでなければ `message must be a JSON object`（この 3 つは `id` が `null`）、`t` が未知なら `unknown message type`、`command` がないかオブジェクトでなければ `command must be an object with a string 'type' field`、応答待ちが 256 件に達していれば `too many pending commands`。

応答を届ける相手がもういない場合（送った直後に切断したクライアント）、`ack` は捨てる。コマンドそのものは適用される（3.2）。

採取した例（`id` 2 は範囲外の値、`id` 3 は数でない値、`id` 4 は 400 桁の整数、`id` 7 は引数の不足、`id` が `null` の `ack` はバイナリフレームを送ったときの応答）:

```json
{"t":"hello","protocol":1,"frame_hz":60.0,"versions":{"fingersim":"0.1.0","mujoco":"4.2.0"}}
{"t":"cmd","id":1,"command":{"type":"set_muscle_force","muscle":"edc","force":6.0}}
{"t":"ack","id":1,"ok":true,"result":{"muscle":"edc","force":6.0}}
{"t":"ack","id":2,"ok":false,"error":"force for edc must be within [0, 30.0] N"}
{"t":"ack","id":3,"ok":false,"error":"force must be a number"}
{"t":"ack","id":4,"ok":false,"error":"bad arguments for set_muscle_force: int too large to convert to float"}
{"t":"ack","id":7,"ok":false,"error":"bad arguments for kick: missing argument deg_s"}
{"t":"ack","id":null,"ok":false,"error":"message must be text (JSON)"}
{"t":"ping","id":21}
{"t":"pong","id":21}
{"t":"events","events":[{"seq":6,"tick":2020,"type":"ramp_done","step":2000,"time":0.1999999999999943,"strings":["orl"]}]}
```

### 5.4 シーン（エポックごとの静的情報）

`Engine.scene()` が作る。エポック・`model_hash`・シナリオのどれかが変わったときだけ作り直す。全組織モデルで約 11.9 kB（参考値）。

| フィールド | 内容 |
|---|---|
| `epoch` | モデルの世代番号 |
| `model_hash` | MuJoCo の版と、コンパイル済みモデルのバイナリ表現（`mj_saveModel`）から計算した SHA-256。同じなら同じモデル。保持角が目標に着いたときと立ち上げが終わったときに、エポックはそのままで変わることがある。そのときはシーンも作り直す（6.1 の注意） |
| `tissues` | 張り付けてある組織 id（カタログ順） |
| `integrator`, `integrator_reason` | 実際に使う積分器（`RK4` / `discrete` / `implicitfast` / `Euler`）と、その選択理由（日本語の文） |
| `timestep`, `timestep_requested` | 実際に使う刻み [s] と、シナリオで指定した刻み [s]。下の「積分器と刻みの自動選択」を参照 |
| `omega_max_worst` | 解剖学的な索がすべて張った最悪の場合の、減衰を除いた最高固有角振動数 [rad/s]（レール端の係留索は数えない） |
| `rate_max_worst` | 減衰とレール端の係留索まで含めた最悪の場合の、固有値の大きさの最大値 \|λ\| [1/s]。陽解法が安定かどうかはこちらで決まる |
| `warnings` | モデル構築時の警告（指定した積分器が安定限界を超える、など） |
| `scenario` | 現在のシナリオ（JSON）。筋力などエポックを変えない変更にも追従する（6.1 の注意を参照） |
| `bodies` | ボディ名の配列。添字がフレームの `body_pos` / `body_quat` の並びに対応する |
| `geoms[]` | `name`, `body`, `type`（`sphere` / `capsule` / `cylinder` / `box`）, `size`, `pos`, `quat`, `rgba`, `group` |
| `sites[]` | `name`, `body`, `pos` |
| `strings[]` | `name`, `tissue`, `kind`（`cable` / `muscle`）, `structural`, `id`, `rgba`, `stiffness`, `damping`, `rest_length_mm`, `fmax` |
| `joints` | `["mcp","pip","dip"]` |
| `nodes[]` | `name`, `bone`, `x0_mm`, `lo_mm`, `hi_mm`, `z_mm` |
| `muscles[]` | `name`, `fmax`, `tissue` |

積分器と刻みの自動選択（`model/build.py` の `build_model`）。接続する側にとって大事なのは、指定した刻みと実際の刻みが違うことがある、という点である。

- シナリオの `options.integrator` が `auto`（既定）のとき: 最悪の場合を線形化した系のどの固有値 λ についても、λ × dt を 1.2 倍（安全率）まで伸ばしても RK4 の安定領域に収まるようになるまで、指定の刻みを半分ずつ細かくして RK4 を使う。回数の上限は無い。1 µs まで細かくしても収まらないときだけ `discrete` を使い（刻みは指定値と 0.1 ms の小さいほう）、`warnings` に理由を入れる。既定のパラメータでは `discrete` にはならない（`docs/model.md` の 7.1 節）。
- `auto` のときは、実行中にも 1 ステップを 2 の冪の回数に分けて積分することがある（関節が速く回るステップ、張った索が速く伸びているステップ、エネルギーが湧いたあと）。分けても、ステップの数え方、時刻の進み方、`timestep`、コマンドを適用する境界は変わらない。接続の側に見えるのは、フレームの `diag.substeps`（直前のステップを分けた回数）と `diag.refine`（そのうち、湧いたエネルギーに反応して固定した倍率。1〜16）、`step_refined` イベントだけである。計算時間は分けた回数に比例して増える。
- 積分器を名指ししたとき: 刻みは指定値のまま使う。`RK4`・`Euler`・`implicitfast` で安定条件を外れていれば `warnings` に入れるだけで、止めはしない。
- 採取例（`04_full_finger`）: `"integrator":"RK4","timestep":0.0001,"timestep_requested":0.0002,"omega_max_worst":15377.573227830315,"rate_max_worst":22086.10922841077`、`integrator_reason` は「4 次ルンゲ・クッタ。最悪ケースの最大固有値 |λ|×dt = 2.21 で、安全率 1.2 を掛けても安定領域の内側（実軸上の限界は 2.785）。そのために刻みを指定の 0.2 ms から 0.1 ms に細かくした」。
- 実時間に必要なステップ数は実際の刻みで決まる（11.1）。`step n` の `n` も実際の刻みで数える。
- 基準の数値はソースを正とする（組み立て時は `model/build.py` の `AUTO_RK4_SAFETY`・`AUTO_MIN_TIMESTEP`・`AUTO_DISCRETE_MAX_TIMESTEP`、実行中は `sim/engine.py` の `AUTO_MAX_ROTATION`・`AUTO_TANGENT_RATIO`・`AUTO_REFINE_REL`）。接続の側が頼ってよいのは、`timestep` と `timestep_requested` の 2 つが別々に届く、という点である。

### 5.5 フレーム（動的な状態）

`Engine.snapshot()` に `SimSession` が `session` を足したもの。全組織モデルで約 7.5 kB（参考値）。

| フィールド | 内容 |
|---|---|
| `epoch`, `step`, `time` | モデルの世代、エンジンのステップ数、物理時刻 [s] |
| `joints.<関節>` | `deg`, `deg_s`, `torque_ext`（外部トルク [N m]）, `locked`, `lock_torque`（保持に要しているトルク [N m]）, `lock_deg`（いまの保持角）, `lock_goal_deg`（保持角の目標。移動中は `lock_deg` と違う）。後の 2 つは、保持していなければ `null` |
| `nodes.<結節点>` | `x_mm`（レール上の位置）, `at_stop`（レール端に達しているか） |
| `strings.<索>` | 索: `tension` [N], `length_mm`, `stretch_mm`, `taut`, `ramp`。筋: `tension`, `active`, `passive`, `target`, `length_mm`, `taut`, `ramp` |
| `muscles.<筋>` | 能動張力の現在値 [N] |
| `energy` | `energy`, `delta`, `work_actuator`, `work_damper`, `work_constraint`, `work_applied`, `residual`, `residual_rel`, `dissipated`, `created`, `created_rel`, `scale`, `since`, `check_paused`, `potential`, `kinetic`。`check_paused` が真の間（RK4 で、関節を 1 つ以上保持しているときの、保持角を動かしている刻みと、保持が変わった直後の 0.02 秒）は、保持の仕事を収支から逆算しているので、`residual` と `created` は増えない（エネルギーの検査が休んでいる。`docs/model.md` 7.8 節） |
| `diag` | `integrator`, `timestep`, `omega_max`, `substeps`, `refine`（5.4 の実行中の細分）, `omega_dt`, `explicit_limit`, `rate_max`, `rate_dt`, `rate_limit`, `stable`（減衰を含めた最速モード \|λ\|×dt と、いまの積分器で安定か。陰解法は `null`）, `path_jumps`, `chatter_events`, `unresolved_steps`, `chattering`, `halted`, `ramping`, `model_hash`（いまのモデルのハッシュ。シーンの値と違えば、シーンを取り直す合図） |
| `body_pos`, `body_quat` | ボディごとのワールド位置（3 個ずつ）と姿勢（w, x, y, z の 4 個ずつ）。描画用に小数 6 桁へ丸めてある |
| `paths.<索>` | 腱経路の線分列 `[x0, y0, z0, x1, y1, z1, ...]` [m]（描画用）。ドラム上の円弧を含む。レール端の係留索（`rein_*`）は含まない |
| `session` | `tick`, `paused`, `speed`, `realtime_factor`, `step_rate`, `load`, `recording` |

例（`04_full_finger` の初期状態。`strings` と `paths` は抜粋）:

```json
{"t":"frame","seq":2,"frame":{"epoch":0,"step":0,"time":0.0,
 "joints":{"mcp":{"deg":0.0,"deg_s":0.0,"torque_ext":0.0,"locked":false,"lock_torque":0.0,"lock_deg":null,"lock_goal_deg":null}, "pip":{…}, "dip":{…}},
 "nodes":{"H":{"x_mm":13.929768949836758,"at_stop":false}, "B":{…}, "T":{…}},
 "strings":{"central_slip":{"tension":3.5115525081619303,"length_mm":35.28822492815474,"stretch_mm":0.0702310501632386,"taut":true,"ramp":false},
            "edc":{"tension":4.294469850872185,"active":4.0,"passive":0.29446985087218436,"target":4.0,"length_mm":39.75635552513238,"taut":true,"ramp":false}, …(19)},
 "muscles":{"edc":4.0,"intrinsic":1.0,"fdp":1.0,"fds":0.5},
 "energy":{"energy":0.012764296768620294,"delta":0.0,"work_actuator":0.0,"work_damper":0.0,"work_constraint":0.0,"work_applied":0.0,
           "residual":0.0,"residual_rel":0.0,"dissipated":0.0,"created":0.0,"created_rel":0.0,"scale":0.012764296768620294,"since":0.0,"check_paused":false,
           "potential":0.012764296768620294,"kinetic":0.0},
 "diag":{"integrator":"RK4","timestep":0.0001,"omega_max":15134.516982360243,"substeps":1,"refine":1,"omega_dt":1.5134516982360244,
         "explicit_limit":2.78,"rate_max":17068.323001804085,"rate_dt":1.7068323001804087,"rate_limit":2.6,"stable":true,
         "path_jumps":0,"chatter_events":0,"unresolved_steps":0,"chattering":[],"halted":null,"ramping":[],
         "model_hash":"502c0d598993764fa988d04bcf7ff2682fd94d7f88c97540b2c7c25c6438ff89"},
 "body_pos":[0.0,0.0,0.0,-0.068,0.0,0.0, …(24)], "body_quat":[1.0,0.0,0.0,0.0, …(32)],
 "paths":{"volar_plate_mcp":[0.002394,0.0,-0.006578,0.001216,0.0,-0.006894, …(18)], …(13)},
 "session":{"tick":0,"paused":true,"speed":1.0,"realtime_factor":0.0,"step_rate":0.0,"load":0.0,"recording":false}}}
```

### 5.6 エンジンコマンド（物理を変える。記録・再生の対象）

形は `{"type": "<種別>", ...引数}`。不正なら `CommandError` になり、状態は変わらない。エラーの文面には、どの項目がなぜ不正かだけを入れ、送られてきた値そのものは入れない（項目が多いときは 20 件までで打ち切り、全体も 2,000 文字で切る）。引数の誤りも同じ扱いである。知らない引数は `bad arguments for <種別>: unknown argument X`、足りない引数は `missing argument X`、数であるべき欄に数でない値は `<引数> must be a number`、400 桁の整数のように浮動小数点数にできない値は `bad arguments for <種別>: int too large to convert to float` になる。一覧は `GET /api/v1/meta` の `commands.engine` でも得られる。

断ったコマンドも `commands.jsonl` に `ok:false` で残る（7.1）。エンジンに渡す前に、JSON として記録・配信できる形かも確かめる（UTF-8 にできない文字列を含むコマンドは、適用せずに断る）。

| `type` | 引数（範囲） | 効果 | モデルの作り直し |
|---|---|---|---|
| `attach` | `tissue`: カタログの組織 id | 組織を 1 つ張り付ける。剛性は 0 から 0.2 秒で立ち上げる。保持角を 360° より先の目標へ動かしている最中の関節には、その関節と一緒に巻き取られる組織を張り付けられない（`... is being driven ...` で拒否。`set_tissues` も同じ。いまの角度で保持し直せば張り付けられる） | する（すでに付いていれば何もしない） |
| `detach` | `tissue`: 組織 id | 組織を 1 つ取り外す | する（付いていなければ何もしない） |
| `set_tissues` | `tissues`: 組織 id の配列 | 組織の集合を置き換える。重複を除きカタログ順に並べ直す。増えた組織だけ立ち上げる | する（同じ集合なら何もしない） |
| `set_tissue_setting` | `tissue`、`slack_mm`（−10〜30、省略可）、`stiffness_scale`（0.001 以上 100 以下、省略可）。指定できる項目は組織ごとに決まっており（`GET /api/v1/meta` の `catalog[].tunable`）、それ以外は `... is not adjustable for <組織>` で拒否する。筋（`edc` など）には調整できる項目がない | 自然長の上乗せと剛性倍率を変える | 付いている組織ならする（立ち上げなし）。付いていなければシナリオだけ更新 |
| `set_muscle_force` | `muscle`: 張り付けてある筋（`edc` / `intrinsic` / `fdp` / `fds`）、`force`: 0〜`fmax` [N] | 能動張力の指令値。実際の張力は時定数 0.02 秒の 1 次遅れで追従する | しない |
| `lock_joint` | `joint`: `mcp` / `pip` / `dip`、`deg`（絶対値 1e6 以下。省略で現在角）、`rate_deg_s`（0.001 以上 3600 以下、既定 90） | 関節を保持する。`deg` を指定すると、保持したまま一定角速度で目標角まで動かす。`result` は `{"joint", "deg"（目標角）, "from_deg"（動かし始める角度）}`。関節と一緒に巻き取られる組織（その関節のドラムを通る索・筋、関節の弾性）が付いている関節では、`deg` は基準姿勢から ±360° 以内に限る（それより遠いと `... deg must be within one turn (±360°) of the reference pose` で拒否。索を何周も巻き取って張力が桁違いになるのを防ぐ。「いまの角度から」ではないので、小刻みに送っても 1 周を超えては巻き取れない）。いまの角度がすでにその外にあるときは、いまの角度と基準姿勢の間の目標も受け付ける。いまの角度での保持（`deg` の省略）は、何周回っていても受け付ける。組織の無い関節は何周でも動かせる。この制限はコマンドのもので、シナリオの `locked_joints_deg` には掛からない（読み込めて、索を巻き取る姿勢なら `overstretched` が出る） | 新しく保持するときだけする |
| `unlock_joint` | `joint` | 保持を解く | 保持中ならする |
| `set_joint_torque` | `joint`、`torque`: ±5 N m 以内（正 = 屈曲） | 外部トルクを与え続ける。シナリオには残らない | しない |
| `set_pose` | `pose_deg`: `{関節: 角度}`（各 ±1e6° 以内）、`zero_velocity`（既定 `true`） | 姿勢を与え、結節点を釣り合い位置へ移す。保持中の関節は指定できない | しない |
| `kick` | `joint`、`deg_s`: ±20000 以内 | 関節に角速度を加える。保持中の関節は不可 | しない |
| `set_options` | `integrator`（`auto` / `RK4` / `discrete` / `implicitfast` / `Euler`）、`timestep`（1e-6〜5e-3 秒）、`gravity`（3 成分、各 ±1000 m/s² 以内）。すべて省略可 | 計算の設定を変える。`result` には指定値（`integrator`, `timestep`, `gravity`）と、実際に使う値（`effective_integrator`, `effective_timestep`）が入る。例: `04_full_finger` に `auto` で 1 ms を指定すると、実際は RK4・0.0625 ms になる | 常にする |
| `reset` | なし | 時刻 0・シナリオの初期姿勢に戻す。組織・調整値・筋力の指令値・保持・設定は保つ。発散による停止を解く | する |
| `load_scenario` | `scenario`: シナリオのオブジェクト（知らないキーは拒否。オブジェクトでないものは拒否） | シナリオを丸ごと入れ替える。発散による停止を解く | する |

### 5.7 セッション制御コマンド（物理を変えない。再生の対象外）

| `type` | 引数 | 効果 |
|---|---|---|
| `pause` | なし | 進行を止める |
| `resume` | なし | 進行を再開する |
| `step` | `n`: 1〜1,000,000 の整数（既定 1） | 一時停止にしたうえで `n` ステップだけ進める。応答は進め始める前に返る。後ろに送ったコマンドは、`n` ステップを進め終えてから適用される（下の注意） |
| `set_speed` | `speed`: 0.01〜4 | 実時間に対する速度倍率 |
| `start_recording` | なし | 時系列（`trajectory.jsonl`）の記録を始める。記録が無効（`--no-record`）なら `recording is disabled (server started without a runs directory)` で断る。記録中にもう一度送っても何も変わらない |
| `stop_recording` | なし | 時系列の記録を止める（記録が無効でもエラーにはしない） |

応答の `result` はどれも `{"paused": bool, "speed": float}`。成功すると `control` イベントを 1 つ出す。範囲外の引数は `step: n must be an integer within [1, 1000000]`、`set_speed: speed must be within [0.01, 4]` で断る。断った制御コマンドも `commands.jsonl` に `ok:false` で残る。

`step` の順序の約束と注意:

- `step` は後続コマンドに対する区切りである。`[step 9000, set_muscle_force]` と続けて送ると、`set_muscle_force` は 9000 tick 後に適用される（`commands.jsonl` の `tick` が 9000 になる）。スクリプトで「n ステップ進めてから X」を書くには、この順に送ればよい。X の応答が、n ステップを進め終えた合図になる。
- 例外は `pause` だけである。コマ送りの途中でキューの先頭に来た `pause` は、残りのステップを打ち切る（画面の「一時停止」で長いコマ送りを止められるようにするため）。したがって **`step` のすぐ後ろに `pause` を送ってはいけない**。`[step 20000, pause, step 10]` と続けて送ると、3 回の試行で 90〜130 tick しか進まなかった（意図は 20010）。REST で `step 1000` を送り、その応答を受けてから `pause` を送った場合も、20 tick で打ち切られた。`step` は自分で一時停止の状態にするので、後ろに `pause` を足す必要はない。
- `pause` が打ち切れるのは、キューの先頭（取り消し済みのコマンドを除く）で待っているときだけである。`step` と `pause` の間に別のコマンドが待っていると、`pause` もそのコマンドの後ろで待つ。`[step 60000, set_muscle_force, pause]` と続けて送ると、60000 tick を進め終えるまで（6.5 秒、参考値）止まらなかった。間のコマンドが 15 秒の時間切れで取り消されれば、`pause` が先頭に来て打ち切る。
- コマ送りが終わったことを知るには、後ろに送ったコマンドの応答を待つか、`frame.session.tick`（または `GET /api/v1/status` の `tick`）が目標に達するのを待つ。`step` 自身の応答は、進め終えた合図ではない。
- `step` を続けて送ると、1 つずつ順に進める（`[step 300, kick, step 700, detach]` なら `kick` は 300 tick、`detach` は 1000 tick に適用される）。
- 発散して停止すると、残りのステップは捨てる。

### 5.8 イベント

共通フィールド: `seq`（セッションの通し番号）、`tick`（セッションがそのイベントを回収した時点の tick）、`type`。エンジン由来のイベントと `control` には `step`（エンジンのステップ数）と `time`（物理時刻）も付く。
`tick` は回収時点の値なので、発生時点より最大で 1 チャンク（`chunk_sim` ÷ `dt`。`dt` が 0.1 ms なら 20 ステップ）だけ後になる。コマ送りの最中も同じである。発生時点は `step` と `time` で読む（5.3 の `ramp_done` の例は `step 9000` の実行中に起きたもので、発生は `step` 2000、回収は `tick` 2020 である）。
コマンドが出したイベントは、そのコマンドの応答より先に、次のコマンドのイベントより前の `seq` で公開する。`[detach, pause]` と続けて送れば、`rebuilt` が先、`control`（pause）が後になる。

| `type` | 発生元 | 追加フィールド | 意味 |
|---|---|---|---|
| `built` | Engine | `relaxed`, `unwound_turns`, `epoch`, `model_hash`, `tissues`, `integrator`, `integrator_reason`, `timestep`, `timestep_requested`, `omega_max_worst`, `rate_max_worst`, `warnings` | 起動時の構築、`load_scenario` |
| `reset` | Engine | `built` と同じ | `reset` |
| `rebuilt` | Engine | `cause`（作り直しを起こしたコマンドの種別。例 `detach`）, `added`, `removed`, `unwound_turns`、および `epoch` 以下 `built` と同じ項目 | 作り直し（張り付け・取り外し・設定変更・保持の開始と解除） |
| `ramp_done` | Engine | `strings` | 剛性の立ち上げが終わった |
| `lock_reached` | Engine | `joint`, `deg` | 保持角が目標に達した |
| `node_stop` | Engine | `string` | 結節点がレール端に達した（係留索が張った）。1 回の接触につき 1 回だけ出す。係留索が物理時間で 0.25 秒たるみ続けるまでは、跳ね返りも同じ接触と数える |
| `node_overrun` | Engine | `node`, `end`（`lo` / `hi`）, `overrun_mm`, および `drum` か `via`（越えた相手の名前） | 端止めが負荷に負けて、結節点がレール端の先の限界（ドラムや経由点の内側）を越えた。モデルの適用範囲の外で、以後の結果は信頼できない。限界の内側へ戻るまで 1 回だけ出す |
| `overstretched` | Engine | `max_tension_N`, `string`, `phase`（`pose` / `run`） | 張力が桁違いに大きい。2 つの場面で出る。(1) `phase` が `pose`。構築・リセット・`set_pose` の直後: 与えた姿勢では、釣り合わせても 100 N を超える張力が残る。(2) `phase` が `run`。実行中: シミュレーションの時間で 0.0256 秒ごと（既定の刻み 0.1 ms では 256 ステップごと）の点検で、2 回続けて 200 N を超えた（知らせた値の 2 倍に達するまでは、知らせ直さない）。何周も回した関節に索を張り付けた場合などに当たる |
| `path_jump` | Engine | `tendon`, `size_mm`, `length_mm`。原因が結節点の行き過ぎだと分かるときは `node`, `overrun_mm`, `drum` か `via` も付く | 腱の経路が不連続に変わった（1 ステップの姿勢変化を細分して確かめたもの）。原因の欄が付いていれば、結節点が端止めの先の限界を越えたためで、モデルの適用範囲の外である。付いていなければ、モデルかエンジンの異常 |
| `tension_chatter` | Engine | `tendon` | 索の張り／たるみが高速に切り替わり続けている |
| `unresolved_step` | Engine | `deg_per_step` | 1 回の積分での関節回転が 0.2 rad を超え、経路の連続性を確認できない（`auto` は 0.05 rad 以下になるよう細分するので、積分器を名指ししたときに出る） |
| `step_refined` | Engine | `factor`, `timestep`, `created_mJ`, `relative` | `auto` が、湧いたエネルギーに反応して以後のすべてのステップを細かくした。`factor` は倍率（2〜16）、`timestep` は分けた後の 1 回の積分の刻み [s] |
| `energy_created` | Engine | `created_mJ`, `relative`, `integrator` | 数値誤差で力学的エネルギーが増えた（収支の規模の 1 % かつ 1e-5 J を超えたとき。作り直し・リセット・状態の書き換えまで 1 回だけ） |
| `halted` | Engine | `reason`, `warnings`, `at_time` | 発散を検出して停止した（8 章） |
| `events_dropped` | Engine | `count` | 回収までの間にエンジン内のイベントが 2000 件に達し、それ以降の `count` 件を捨てた。`halted` だけは満杯でも捨てない |
| `control` | Session | `action` | セッション制御コマンドを実行した |
| `command_failed` | Session | `command`（記録用の控え。7.1）, `error` | コマンドの処理中に、検証で拾えなかった例外が出た（`step` と `time` は付かない）。応答は `internal error: ...`。このコマンドだけを失敗させ、シミュレーションは続ける。これを起こす入力は、いまは分かっていない（旧版で起こしていた 400 桁の整数は、ふつうの拒否になった） |
| `crashed` | Session | `detail`（例外の最終行。300 文字まで） | シミュレーションスレッドが異常終了した（`step` と `time` は付かない） |

### 5.9 REST の応答例

一時停止して `step` で 20500 tick まで進め終え、1 秒あまり待ってから採取した。待機中なので `step_rate` は 0、`load` はほぼ 0 である（`realtime_factor` は自走分だけを数えるので、`step` で進めている最中も 0）。`commands_ok` と `commands_error` にはセッション制御も数える。`builds` は `built`・`rebuilt`・`reset` イベントの数で、起動直後は 1 である（この例は、起動時の構築 1 回と、取り外し・張り付けによる作り直し 2 回）。記録なし（`--no-record`）で起動した場合、`run_id` と `run_dir` は `null` になる。

```text
GET  /api/v1/status
  → 200 {"alive":true,"crashed":null,"paused":true,"speed":1.0,"tick":20500,"realtime_factor":0.0,"step_rate":0.0,
         "load":5.614900473957367e-05,"run_id":"20261224-184238-04-428a19","run_dir":"runs_cap7\\20261224-184238-04-428a19",
         "recording":false,"trajectory_rows":0,"queue":0,"commands_ok":4,"commands_error":1,"frames":219,"overruns":0,
         "builds":3,"events":5,"lag_dropped":0.0}
POST /api/v1/commands  {"type":"kick","joint":"mcp","deg_s":400}  → 200 {"ok":true,"result":{}}
POST /api/v1/commands  {"type":"kick","joint":"mcp","deg_s":1e9}  → 400 {"detail":"deg_s must be finite and within ±20000"}
POST /api/v1/commands  {"type":"lock_joint","joint":"pip","deg":500}
  → 400 {"detail":"joint pip carries tissue that winds with it; deg must be within one turn (±360°) of the reference pose"}
POST /api/v1/commands  （本文が JSON でない）                       → 400 {"detail":"body must be JSON"}
POST /api/v1/commands  （本文が 256 KiB 超）                        → 413 {"detail":"command too large"}
POST /api/v1/commands  （Origin: http://evil.example）              → 403 {"error":"cross-origin request rejected"}
POST /api/v1/scenario  （空の本文）
  → 400 {"detail":"invalid scenario: the document must be a mapping (YAML / JSON object)"}
POST /api/v1/scenario  muscle_forces: {biceps: 1}
  → 400 {"detail":"invalid scenario: muscle_forces: Value error, unknown muscle(s) in muscle_forces: biceps (known: edc, fdp, fds, intrinsic)"}
POST /api/v1/scenario  {}                                          → 200 {"ok":true,"name":"untitled"}
```

キューが満杯のとき、応答が 15 秒以内に得られないとき、シミュレーションスレッドが異常終了しているとき（例外を注入して採取。`/readyz` も同じ理由を返す）:

```text
POST /api/v1/commands  → 503 {"detail":"command queue is full"}
POST /api/v1/commands  → 503 {"detail":"simulation unavailable: no answer within 15 s (the command was cancelled)"}
POST /api/v1/commands  → 503 {"detail":"simulation unavailable: simulation thread crashed: RuntimeError: injected crash in step"}
GET  /readyz           → 503 {"status":"unavailable","crashed":"RuntimeError: injected crash in step"}
```

2 行目は、待ち時間の上限を 0.5 秒に縮めて採取した応答（`... within 0.5 s ...`）の秒数を、既定の 15 に書き直したものである。

## 6. 状態モデル

### 6.1 シナリオが唯一の出発点

- モデルは `Scenario`（`schema_version`, `name`, `description`, `preset`, `param_overrides`, `tissues`, `tissue_settings`, `muscle_forces`, `initial_pose_deg`, `initial_velocity_deg_s`, `locked_joints_deg`, `options`）だけで決まる。組織は常にカタログ順に並べて組み立てるので、張り付けた順番が違っても同じ集合なら同じモデル（同じ `model_hash`）になる。
- 構成を変えるコマンド（組織、調整値、筋力の指令値、保持、設定）は、エンジンが持つシナリオを書き換える。`GET /api/v1/scenario` はいつ呼んでも「いまの構成」を返し、それを読み込めば同じモデルを作れる。
- シナリオに書き戻されるのは構成だけである。その時点の姿勢・速度（動的な状態）は含まれない。
- シーンは、エポック・`model_hash`・シナリオのどれかが変わったら、次のフレームと一緒に作り直す。作り直しを伴わない変更（`set_muscle_force`、保持中の関節の目標角の変更、付いていない組織の調整値）も、`GET /api/v1/scene` と、新しくつないだ WebSocket の最初の `scene` には現れる（`set_muscle_force` で `edc` を 7.5 N にして確かめた）。ただし、すでにつながっている WebSocket に `scene` を送り直すのはエポックが変わったときだけなので、その接続が持っているシーンの `scenario` は古いままになる。最新の構成は `GET /api/v1/scenario` で読む。
- `model_hash` は、エポックが進まないまま変わることがある。保持角はモデルの一部なので、保持中の関節の目標角を変えると、目標に着いた時点（`lock_reached`）でエンジンはハッシュを計算し直す。剛性の立ち上げが終わったとき（`ramp_done`）も同じである。セッションはそのときシーンを作り直すので、`GET /api/v1/scene` の `model_hash` はいまのモデルと一致する。WebSocket では、シーンを押し出すのはエポックが変わったときだけである。その代わりに、フレームの `diag.model_hash` がいつも最新の値を運ぶ。

### 6.2 4 つの番号

| 名前 | 持ち主 | 進み方 | 0 に戻るとき | 用途 |
|---|---|---|---|---|
| `tick` | SimSession | 実行したステップごとに +1 | 戻らない（プロセスの再起動だけ） | コマンド記録・チェックポイント・再生の時刻基準 |
| `step` | Engine（`step_count`） | 実行したステップごとに +1 | `reset`, `load_scenario` | 現在のシナリオを開始してからのステップ数 |
| `time` | MuJoCo（`data.time`） | 1 ステップごとに + `dt` | `reset`, `load_scenario` | 物理時刻 [s]。`dt` を途中で変えると `step × dt` とは一致しない |
| `epoch` | Engine | 作り直し・`reset`・`load_scenario` ごとに +1 | 戻らない | シーンとフレームの対応づけ |

ほかに、フレームの通し番号（`frame` メッセージの `seq`）とイベントの通し番号（イベントの `seq`）がある。どちらもセッションの間は戻らない。

### 6.3 何が引き継がれるか

| 項目 | 作り直し（張り付けなど） | `reset` | `load_scenario` | プロセスの再起動 |
|---|---|---|---|---|
| シナリオ（構成） | 更新して保つ | 保つ | 入れ替える | 起動時のシナリオに戻る |
| 関節角・角速度 | 関節名で引き継ぐ（下の注） | シナリオの初期値 | 新シナリオの初期値 | 初期値 |
| 結節点の位置 | 引き継ぐ。新しくできた結節点は基準位置・速度 0 | 釣り合い位置を計算し直す | 同左 | 同左 |
| 能動張力 | 現在値を引き継ぐ（新しく張り付けた筋は 0 から）。指令値へ 1 次遅れで向かう | 指令値をすぐに設定 | 新シナリオの値 | 起動時の値 |
| 外部トルク（`set_joint_torque`） | 保つ | 0 | 0 | 0 |
| 保持の現在の目標角 | 保つ（移動の途中でも）。関節の角度を畳むときは、同じ周回数だけずらす | シナリオの保持角 | 新シナリオ | 起動時の値 |
| 立ち上げ中の剛性 | 続きから。増えた組織は 0 から始める | 取り消す（全剛性） | 同左 | — |
| `time`, `step` | 保つ | 0 | 0 | 0 |
| `tick`, `epoch`, 通し番号 | `epoch` だけ +1 | `epoch` だけ +1 | `epoch` だけ +1 | 最初から |
| エネルギー台帳 | 取り直す（`energy.since` が現在時刻になる） | 取り直す | 取り直す | — |
| `path_jumps`, `chatter_events`, `unresolved_steps` | 累積を保つ | 0 に戻す | 0 に戻す | 0 |
| 発散による停止（`halted`） | 止まったまま | 解ける | 解ける | — |
| 一時停止・速度・時系列の記録 | 保つ | 保つ | 保つ | 起動オプションに戻る |
| run ディレクトリ | 同じ | 同じ | 同じ | 新しく作る |

注（多回転の扱い）: 関節には可動域制限がなく、何周でも回る。周回数を「覚えている」要素は、ドラムに巻く索と関節ばねの 2 つである。保持は周回を覚えない。保持しているだけの関節は、作り直しのときに、角度・保持角・目標角をまとめて同じ周回数だけ畳む（`docs/model.md` 4.7 節、7.5 節）。

- 作り直しのとき: そうした要素がまだない関節の角度を主値（±180° の範囲）に畳む。畳まないと、新しい索が周回数ぶん巻き付いた状態で生まれてしまう。
- 姿勢を外から与えるとき（シナリオの初期姿勢、`set_pose`）: 索か関節ばねの付いた関節では、与えられた角度を主値に畳む。何周も巻き付けた姿勢は物理的に取り得ないためである。何も付いていない関節は与えられた値のまま。

畳んだ周回数は、`rebuilt`・`built`・`reset` イベントと `set_pose` の結果の `unwound_turns` に出る。

## 7. 記録と再現

### 7.1 run ディレクトリ

`fingersim serve` は、`--no-record` を付けない限り、セッションごとに `<runs-dir>/<run_id>/` を作る。`run_id` は「ローカル時刻（秒まで）- シナリオ名から作った短い名前 - シナリオの SHA-256 の先頭 6 桁」。短い名前は、シナリオ名を小文字にして英数字・`-`・`_` 以外を `-` に置き換え、両端の `-` を除いたもの（最大 32 文字。空になれば `run`）。`04 全組織（…）` なら `04` になる。同じ秒に同じシナリオで始めた記録には、末尾に `-2`, `-3`, … を付けて分ける。

run ディレクトリはセッションを作った時点（サーバの起動処理の中）でできる。記録を閉じるのは、シミュレーションスレッドが終わるときである。

```text
runs/20261224-183641-04-428a19/
    manifest.json      実行環境と版、コードの指紋、シナリオとモデルのハッシュ、エンジンの設定
    scenario.yaml      開始時のシナリオ
    model.xml          開始時の MuJoCo モデル（MJCF）。ほかの MuJoCo ツールでそのまま開ける
    commands.jsonl     コマンドと、適用した時点の tick
    events.jsonl       エンジンとセッションのイベント
    checkpoints.jsonl  10000 tick ごと、および記録を閉じる時点の積分状態の SHA-256
    trajectory.jsonl   関節角・張力などの時系列（start_recording を実行した場合だけ作られる）
```

| ファイル | 1 行の形（採取例） | 書き込み |
|---|---|---|
| `commands.jsonl` | `{"tick":0,"command":{"type":"set_muscle_force","muscle":"edc","force":6.0},"ok":true}` ／ 拒否されたものは `"ok":false,"error":"..."` | 1 件ごとに flush |
| `events.jsonl` | `{"tick":12500,"type":"control","action":"stop_recording","step":12500,"time":1.2499999999998828}`（`seq` は付かない。行の順番が `seq` の順） | 回収のたびに flush |
| `checkpoints.jsonl` | `{"tick":10000,"epoch":2,"step":10000,"time":0.9999999999999062,"sha256":"e4d318a0…","commands":4}` ／ 最後の行は `{"tick":20500,"epoch":9,"step":0,"time":0.0,"sha256":"60513c22…","commands":15,"final":true}` | 1 件ごとに flush |
| `trajectory.jsonl` | `{"tick":12500,"epoch":2,"time":1.2499999999998828,"deg":{…},"deg_s":{…},"node_mm":{…},"tension":{…},"muscle":{…},"energy_residual":…}` | 1 行ごとに flush（`status` の `trajectory_rows` とファイルの行数が一致する） |

`manifest.json` のフィールド: `format`（2）, `run_id`, `created_utc`, `environment`（`fingersim`, `mujoco`, `numpy`, `python`, `platform`, `machine`）, `code_sha256`（結果を決めるソースコード `model/*.py`・`sim/engine.py`・`sim/diagnostics.py` の SHA-256。改行コードの違いは無視する。読めなければ `unknown`）, `scenario_sha256`, `model_hash`, `checkpoint_interval`, `engine_config`（`EngineConfig` の全項目: `ramp_time`, `monitor`, `max_events`, `relax_nodes`）。

ファイルはどれも厳密な JSON（非有限値は `null`）で、UTF-8 で書く。

記録の規則:

- **コマンド**: エンジンコマンドは、成功したものを `ok:true`、`CommandError` で拒否されたもの（引数の誤りの `bad arguments ...` を含む）を `ok:false` で残す。成功したコマンドは受け取った内容をそのまま書く（`load_scenario` ならシナリオ全体）。セッション制御は成功すると `events.jsonl` に `control` として残るだけで、`commands.jsonl` には入らない（拒否された制御コマンドは `ok:false` で入る）。`internal error` になったコマンドは `commands.jsonl` には入らず、`events.jsonl` の `command_failed` に残る。
- **拒否したコマンドの控え**: 拒否したコマンドは、そのまま書けるならそのまま書く。書けないものは種別だけを残した目印に置き換える。20,000 文字を超えるものは `{"type":"<種別>","truncated":true}`、UTF-8 にできない文字列を含むものは `{"type":"<種別>","unencodable":true}`、JSON にできないものは `{"type":"<種別>","unserializable":true}` である。オブジェクトでない入力の種別は `<str>` や `<list>` のように型の名前で書く。非有限値は `null` にする。
- **記録できなかったとき**: 適用済みのコマンドを `commands.jsonl` に書けなかったら、シミュレーションスレッドを止める（異常終了の扱い。8 章）。黙って続けると、再生できない記録になるためである。拒否したコマンドの行は再生に使わないので、書けなくても計算は続ける（書き込みを失敗させて、両方を確かめた）。
- **チェックポイント**: tick が `checkpoint_interval`（10000）の倍数に達した直後、つまりその tick で適用されるコマンドより前に、必ず取る。ステップのまとまりをその tick で区切るので、負荷や配信周期に関係なく同じ tick で取れる。中身は「エポック（8 バイト）+ MuJoCo の `mjSTATE_INTEGRATION`（時刻・位置・速度・制御入力・外力・ウォームスタートなど、積分の再開に必要な状態一式）」の SHA-256。10000 tick は、刻み 0.1 ms なら物理時間 1 秒にあたる。各行の `commands` は、その時点までに適用済み（`ok:true`）のコマンドの数である。
- **最終チェックポイント**: 記録を正常に閉じるとき（サーバの終了）、最終状態のチェックポイントを `"final": true` を付けて書く。これは、それまでに適用した全コマンドより後の状態である。最後の周期チェックポイントがすでに同じ状態（同じ tick、同じコマンド数）を指していれば、行は足さず、その行の末尾に `"final":true` を足す。正常に閉じた記録の最後の行は必ず `final` で、10000 tick に満たない記録にもチェックポイントが 1 件ある。異常終了のときは、エンジンの状態を信用できないので書かない。
- **時系列**: 物理時間で 100 Hz（`trajectory_hz`）の格子に載せて書く。間隔は `1 / (trajectory_hz × dt)` を丸めた tick 数（`dt` が 0.1 ms なら 100 tick、0.2 ms なら 50 tick）で、`start_recording` を適用した tick を起点にする。ステップのまとまりを格子点で区切るので、自走でも `step n` でも同じ tick に行が出る（`step 9000`・`step 1000`・`step 2500` を続けた記録で、行は tick 0, 100, 200, …, 12500 の 126 行だった。刻み 0.2 ms のモデルを約 1 秒自走させた記録では、101 行がすべて 50 tick 間隔だった）。起点は、`reset` と `load_scenario` を適用したときにその tick へ取り直し、その時点の状態を 1 行書く。刻み幅が変わったとき（`set_options` など）も取り直すが、そのときは行を書かない（次の行は 1 間隔後）。1 行は約 0.85 kB。`stop_recording` のあとにもう一度 `start_recording` すると、同じファイルの末尾に続けて書く。
- `scenario.yaml` と `model.xml` は開始時のもの。途中の `load_scenario` は `commands.jsonl` にシナリオ全体が残る。
- run ディレクトリは消さない。古い記録の整理は運用者が行う（上限も自動削除もない）。

### 7.2 再生（`fingersim replay <run ディレクトリ>`）

`replay()` の手順:

1. `manifest.json` を読み、`fingersim`・`mujoco`・`machine` が現在の環境と違えば `notes` に書く（中断はしない）。記録形式がこの版より新しければ、それも `notes` に書く。`code_sha256` が現在のコードと違えば「シミュレータのコードが記録時と異なります」と `notes` に書く（版の番号は、開発中はコードを書き換えても変わらないため。ハッシュが一致していれば、結果は `ok` のままである）。指紋を比べられない記録（`code_sha256` の無い古い記録や、ソースを読めない環境で `unknown` になった場合）で不一致が出たときは、コードが変わった可能性があることを `notes` に書く。
2. `scenario.yaml` を読み、その SHA-256 を `manifest.json` の `scenario_sha256` と比べる。違えば不一致にする（`scenario.yaml does not match the manifest (scenario_sha256)`）。
3. `scenario.yaml` と `engine_config` から `Engine` を作る。`model_hash` が記録と違えば `notes` に書く。
4. `checkpoints.jsonl` を行の順に読む。各チェックポイントは「`commands.jsonl` の `ok:true` の行を、先頭から `commands` 個だけ適用した後」で照合する。同じ tick にコマンドとチェックポイントがあっても、前後を推測しない（`commands` の無い形式 1 の記録は、周期チェックポイントの約束どおり「チェックポイントが先」として読む）。
5. 各 tick までエンジンを進め、コマンドなら適用し、チェックポイントならハッシュを比べる。食い違いが 5 件になったら打ち切る。
6. 記録どうしの食い違いも不一致にする。チェックポイントの `commands` とコマンドの行数が合わない、tick が戻っている、最終チェックポイントの後にコマンドがある、のどれかである。
7. 結果を JSON で出す。終了コードは `ok` が `true` なら 0、`false` なら 1、run ディレクトリを読めなければ 2。

壊れた記録の読み方: 書き込みの途中でプロセスが止まると、ファイルの最後の行だけが途中で切れることがある。その 1 行は捨てて `notes` に書く。それ以外の壊れた行は、`commands.jsonl:1: JSON として読めません（JSONDecodeError）` のように場所を示してエラーにする（終了コード 2）。

| フィールド | 内容 |
|---|---|
| `ok` | 照合したチェックポイントが 1 件以上あり、食い違いが 1 件もなければ `true`。チェックポイントが 0 件の記録は `false`（何も照合できていない）。環境の違いなどの `notes` があっても変わらない |
| `ticks` | 再生で進めた tick。記録の最後の行（コマンドかチェックポイント）の tick。正常に閉じた記録では、セッションが終わった時点の tick に等しい |
| `commands` | 適用し直した `ok:true` のコマンドの数 |
| `checkpoints` | 照合したチェックポイントの数 |
| `mismatches` | 食い違い。`{"tick", "expected", "actual"}`、または `{"tick", "reason"}`（シナリオのハッシュ違い、記録どうしの食い違い、再生側でコマンドが拒否された、発散で止まった） |
| `notes` | 注記（環境・コードの指紋・モデルのハッシュが記録時と違う、記録形式がこの版より新しい、チェックポイントが無い、最後の行が切れている、未検証のコマンドがある） |
| `verified_tick` | 一致を確かめられた最後のチェックポイントの tick |
| `unverified_commands` | 最後のチェックポイントより後に適用され、どのチェックポイントにも覆われていないコマンドの数。正常に閉じた記録では 0 |

採取例（7.1 の run を再生。1 件も食い違わなかった場合。実際の出力は字下げつきの複数行）:

```json
{"run_dir": "runs_capture\\20261224-183641-04-428a19", "ok": true, "ticks": 20500, "commands": 15, "checkpoints": 3, "mismatches": [], "notes": [], "verified_tick": 20500, "unverified_commands": 0}
```

この run には、チェックポイントとちょうど同じ tick（10000）で適用したコマンドが 1 つ入っている。

チェックポイントが 1 件もない記録（異常終了した短いセッション）を再生した例:

```json
{"run_dir": "runs_cap2\\f\\20261224-182750-01-48f561", "ok": false, "ticks": 0, "commands": 1, "checkpoints": 0, "mismatches": [],
 "notes": ["チェックポイントが 1 つも無いので、何も照合できませんでした（一致したとは言えません）。",
           "最後のチェックポイントより後のコマンド 1 個（tick 0 以降）は、照合するチェックポイントが無いため未検証です（記録が正常に閉じられていません）。"],
 "verified_tick": 0, "unverified_commands": 1}
```

`ok: true` が保証するのは、記録された各チェックポイントの tick で、再実行したエンジンの積分状態が記録時と**ビット単位で一致**したことである。対話操作（一時停止、速度の変更、遅いクライアント、負荷）が物理に影響していなかった、ということでもある。正常に閉じた記録では最終チェックポイントがあるので、最後の tick まで、全コマンドを適用した後の状態を照合する。580 tick で閉じた短い記録でも、コマンドの値を 1 つ書き換えると不一致になり、`scenario.yaml` を書き換えても不一致になることを確かめた。

保証しないこと:

- **正常に閉じられなかった記録の、最後のチェックポイントより後**の区間。プロセスが強制終了された記録や、シミュレーションスレッドが異常終了した記録には最終チェックポイントが無い。照合できるのは最後の周期チェックポイント（10000 tick ごと）までで、`ok` はそこまでの一致しか意味しない。その後にコマンドがあれば `unverified_commands` と `notes` に出るが、コマンドが無ければ何も出ない（`ticks` と `verified_tick` が、記録の最後の周期チェックポイントで止まるだけである）。最後の行に `"final": true` が無い記録は、そのように読むこと。
- **別の環境での一致**。ビット単位の一致は、同じ MuJoCo の版・同じ CPU アーキテクチャ・同じ OS のビルドの中だけで期待できる（`docs/engine-survey.md` 4.3）。OS・Python・NumPy の違いは `notes` に出ない。
- フレーム・イベント・時系列の内容（照合するのは積分状態のハッシュだけ）。
- 記録そのものの真正性。ハッシュは改ざん防止の署名ではない。`checkpoints.jsonl` まで矛盾なく書き換えられた記録は見分けられない。
- 物理的な正しさ。再現性は「同じ計算を繰り返せる」ことであり、モデルの妥当性は検証スイート（`fingersim validate`）が受け持つ。

## 8. 異常時のふるまい

| 状況 | 検出 | ふるまい | 操作者の復旧手順 |
|---|---|---|---|
| 不正なコマンド（未知の種別・範囲外の値・未知の組織・引数の名前や型の違い） | エンジンの検証（`CommandError`）、モデル構築の失敗（`ModelBuildError`） | 状態は変えない。REST は 400、WebSocket は `ack` の `ok:false`。`commands.jsonl` に `ok:false` で残る。シミュレーションは止まらない | 内容を直して送り直す |
| 検証で拾えなかった例外（エンジン内部の想定外のエラー。これを起こす入力は、いまは分かっていない） | `SimSession._execute` の例外処理 | そのコマンドだけ失敗させる。応答は 400 または `ok:false`（`internal error: ...`）。`command_failed` イベントとログに残り、`commands.jsonl` には残らない。シミュレーションは続く | 同上 |
| 発散（非有限の状態、速度ノルムが 2e4 超、MuJoCo の BADQPOS / BADQVEL / BADQACC 警告） | `HealthMonitor`（毎ステップ。警告の確認は 32 ステップごと） | 積分状態の一式（`mjSTATE_INTEGRATION`）を直前の健全なステップに戻して停止する（`halted` に理由が入る）。`halted` イベント、フレームの `diag.halted`、`fingersim_halted 1`。tick は進まない。スレッドは生きており `/readyz` は 200 のまま。コマンドは受け付ける | 原因を除く（`set_options` で刻みを小さくする、剛性を下げるなど）→ `reset` または `load_scenario`。作り直しだけでは停止は解けない |
| シミュレーションスレッド内の想定外の例外（ステップ中、フレーム生成中、適用済みコマンドの記録中） | `SimSession._run` の例外処理、サーバの見張り（`watchdog`、1 秒周期） | スレッドを終了する。`crashed` に例外の最終行（300 文字まで）が入り、`crashed` イベントを出す。キューで待っていたコマンドは `simulation thread crashed` で失敗させ（待たせない。取り消し済みのものは飛ばす）、記録ファイルを閉じる（最終チェックポイントは書かない）。`/readyz` は 503、`fingersim_up 0`。以後のコマンドはすぐに REST 503、WebSocket `ok:false`。最後のフレームは読み続けられ、WebSocket の新しい接続も `hello` → `scene` → `frame` までは受け取れる。既定ではプロセスは動き続け、止めたときに終了コード 3 を返す。`--exit-on-crash`（`FINGERSIM_EXIT_ON_CRASH=1`）を付けていれば、約 1 秒後にサーバごと終了コード 3 で終わる（どれも、ステップ中の例外を注入して確かめた）。外からの入力でこの状態にする方法は、いまは分かっていない | プロセスを再起動する。`--exit-on-crash` を付けて、再起動を外の仕組み（コンテナの restart ポリシーなど）に任せてもよい。原因は標準エラーのログ（トレースバックはここにだけ出る）と `/readyz` の `crashed` で確認する |
| コマンドキューが満杯（1000 件） | `queue.Full` | 取り消し済みのコマンドが席を塞いでいれば、それを取り除いて入れる。それでも満杯なら、そのコマンドを捨てて `SessionBusy`。REST は 503、WebSocket は `ok:false`（`command queue is full`） | 送信の頻度を下げて送り直す |
| 1 本の接続で応答待ちが 256 件 | サーバの集計 | 新しい `cmd` を `ok:false`（`too many pending commands`）で断る | 応答を待ってから送る |
| 計算が実時間に追いつかない | アキュムレータの上限超過 | 刻みを変えずに遅れて進む。`realtime_factor` が下がり、`overruns` と `lag_dropped` が増える | 速度を下げる、刻みを見直す、`--frame-hz` を下げる（11 章） |
| クライアントが遅い・読まない | その接続の送信が進まない | その接続だけ古いフレームを飛ばす。シミュレーションとほかの接続は待たない。1 回の送信が 10 秒終わらなければ、サーバの側から切断する（3.4） | 不要（クライアントはつなぎ直せばよい） |
| クライアントの切断 | `WebSocketDisconnect` | その接続のタスクを片づける。切断の前にサーバへ届いていたコマンドは、取り消さずに適用する（3.2）。届けられない応答は捨てる。シミュレーションは続く（接続が 0 本でも進む） | 同梱の画面は自動で再接続し、`hello` → `scene` → `frame` を受け取り直す。切断中のイベントは届かない。必要なら `GET /api/v1/events?since=N` で取得する（同梱の画面はこれを行わない。12 章） |
| イベントのあふれ | リングの上限（5000 件）、エンジン内の上限（2000 件） | リングは古いものから捨てる（取得したイベントの `seq` が「手元の番号 + 1」から始まらないことで分かる）。エンジン内では上限に達した後の新しいものを捨て、件数を `events_dropped` で知らせる。`halted` だけは捨てない | `events.jsonl` を見る（エンジン内であふれた分は記録にも残らない） |
| サーバの終了（Ctrl+C、SIGTERM、Windows の Ctrl+Break） | uvicorn の終了処理 | uvicorn が WebSocket をコード 1012 で閉じ、接続がなくなるのを最大 5 秒（`GRACEFUL_SHUTDOWN`）待ってから `lifespan` の終了処理に進む。そこで `session.stop()` がスレッドを止める。スレッドは最終チェックポイントを書いて記録ファイルを閉じる。正常なクライアントだけなら 0.4 秒で終わった（参考値）。読まないクライアントが 2 本つながったままでも、5.4 秒で終了コード 0 で終わり、記録は最終チェックポイントつきで閉じられていた（再生も一致）。大きな `step n` の実行中でも、スレッドは 1 スライス（8 ms）ごとに停止要求を見るので、すぐ止まる。`stop()` が 5 秒待ってもスレッドが止まらない場合（実際には起こせていない）は、記録を閉じるのをスレッド自身に任せ、ログに残す | 不要 |
| サーバの再起動 | — | セッションは新しく作られる。tick・epoch・通し番号は最初から、run ディレクトリも新しくなる。前の状態は引き継がない | 続きが必要なら、事前に `GET /api/v1/scenario?format=yaml` で構成を保存し、`--scenario` に渡す（姿勢と速度は引き継げない）。API のクライアントは、`GET /api/v1/events` の `last` が手元の番号より小さいことで再起動に気づける |
| 起動時の設定の誤り（シナリオを解決できない、`--frame-hz` や `--port` が範囲外、許可ホストの書き方、`--runs-dir` がファイル） | `create_app`（サーバを立ち上げる前に検査する） | 起動しない。`エラー: ...` を標準エラーに出して終了コード 2 | 引数か環境変数を直す |
| 待ち受けを始められない（ポートが使用中など） | uvicorn の起動失敗 | `エラー: http://127.0.0.1:<ポート>/ で待ち受けを始められませんでした（ポートが使用中でないか、--host と --port を確かめてください）` を出して終了コード 2。この場合も、tick 0 の run ディレクトリが 1 つ残る（12 章） | ポートを変える |

## 9. セキュリティ

**認証は意図して持たない**。1 人が手元で使う道具として設計しており、守るのは「手元で動かしている間に、ほかのウェブページやネットワーク上の第三者から操作されない」ことである。

| 対策 | 実装 | 防ぐもの |
|---|---|---|
| 既定で 127.0.0.1 にだけ待ち受ける | `fingersim serve --host` の既定値 | ネットワークからの到達 |
| Host ヘッダの許可リスト | `TrustedHostMiddleware`。既定は `127.0.0.1`, `localhost`, `[::1]`, `::1`。大文字小文字は区別せず、ポート番号は見ない。違えば 400。WebSocket のハンドシェイクにも効く。IPv6 のループバックは角括弧つきの `[::1]` で一致する（括弧なしの `::1` という Host は 400 になる）。`*.example.com` と書けば下位の名前に一致する（`example.com` そのものには一致しない）。`*` は検査なし。書き方の誤り（ポートつきの `localhost:8000`、空、`ex*mple.com` など）は起動時にエラーにする。テスト用の名前 `testserver` は通らない | DNS リバインディング |
| Origin の検査 | GET・HEAD・OPTIONS 以外の HTTP と WebSocket のハンドシェイクで、Origin ヘッダがあれば次のどちらかに限って受け付ける。(1) 同一オリジン: Origin のホストとポートが、その要求の Host ヘッダと同じ。(2) Origin のホスト名が許可ホストに載っている（Host の検査と同じ規則。`*.example.com` も効く。ポートは見ない）。それ以外は拒否する（HTTP は 403。WebSocket は受理せずに閉じる）。`Origin: null`（サンドボックス化された iframe、ファイル）と壊れた Origin も拒否する。Origin を送らないクライアント（curl、スクリプト）は通す。許可ホストが `*` でもこの検査は残り、同一オリジンだけを通す | 利用者が開いた別サイトからのクロスサイト要求、クロスサイト WebSocket ハイジャック |
| CORS を許可しない | `Access-Control-Allow-Origin` を返さない（プリフライトの `OPTIONS` は 405） | 別サイトのスクリプトによる応答の読み取り |
| 応答ヘッダ | `Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' ws: wss:; frame-ancestors 'none'`、`X-Frame-Options: DENY`、`X-Content-Type-Options: nosniff`、`Cache-Control: no-store`。すべての HTTP 応答に付く（Origin を拒否した 403、Host を拒否した 400、413 にも付くことを確かめた） | スクリプトの注入、別サイトの iframe への埋め込み、MIME の誤判定、古い画面のキャッシュ |
| 大きさの上限 | REST 本文と WebSocket メッセージは 256 KiB（アプリが検査。REST は上限を超えると分かった時点で読むのをやめる）、WebSocket の受信は 1 MiB（`fingersim serve` が uvicorn に設定）、接続あたりの応答待ちは 256 件、コマンドキューは 1000 件。シナリオの値の数は 1 万個まで（別名と取り込みを書き出した後の数。5.2） | 過大な入力、溜め込み |
| 入力の検証 | シナリオは pydantic（知らないキーを拒否、値の範囲、有限性、知らない筋の名前）と、モデルを組み立てるときの検査（上限 `fmax` を超える筋力など）。YAML は安全なローダ（`SafeLoader` の派生。任意のオブジェクトを作らない、同じキーの重複を拒否する、シナリオで使わないタグ `!!set` / `!!binary` / `!!omap` / `!!pairs` を拒否する）。別名や取り込みを書き出すと値が 1 万個を超える文書は、値を組み立てる前に断る。コマンドは種別ごとに検証し、UTF-8 にできない文字列は適用する前に断る。入れ子が極端に深い JSON・YAML は 400（WebSocket は `ok:false`）になる | 不正な値による破壊 |
| 送り返す量の制限 | エラー文は 2,000 文字まで。シナリオの検証エラーに入力値を載せない。`ack` の `id` は短い値だけを返す | 入力をそのまま増幅して返すこと |
| クライアントからパスやシェルを受け取らない | 同梱シナリオは id を一覧と照合して読む。シナリオの読み込みは本文で受け取る。記録先は起動時に決まる | パストラバーサル、コマンド注入 |
| 静的ファイル | `web/` だけを配信。`.js` などの MIME 型をコードで明示する（Windows のレジストリ設定に左右されない） | 画面が動かなくなる事故 |
| コンテナ | 非 root（UID 10001）、ルートファイルシステムは読み取り専用、権限をすべて落とす、ホストのループバックにだけ公開（10.5） | 侵害時の影響範囲 |

**守られていないもの**:

- ポートに到達できる人は、だれでもシミュレータを操作でき、状態・シナリオ・モデルを読める。利用者の区別も権限もない。
- ポートに到達できる人は、シミュレーションを一時停止・リセット・入れ替えできる（操作そのものが権限である）。ブラウザ経由のクロスサイト要求は Origin の検査で止まるが、スクリプトや curl は止まらない。
- 通信は暗号化しない（HTTP と WS）。
- 負荷による妨害は防がない。例: `step` に大きな `n` を与える（`pause` で打ち切れるが、その間は後ろのコマンドが待つ）、重い作り直しを連発する、WebSocket を多数つなぐ。接続数にも要求の頻度にも上限はない。
- Origin の検査で許可ホストと比べるのはホスト名だけである。同じホスト名の別ポートで動く別のウェブアプリは通る（`Origin: http://localhost:5173` からの POST と WebSocket が通ることを確かめた）。
- 異常終了の理由（例外の最終行）が、`/readyz`・`/api/v1/status`・503 の応答・`crashed` イベントにそのまま載る。トレースバックは出さないが、例外の文面がファイルパスを含んでいれば、それは見える（`OSError` の例で確かめた）。
- 許可ホストに `*` を指定すると、Host の検査が無効になる（DNS リバインディングへの備えがなくなる）。Origin の検査は残る。

**離れた場所から使う場合**は、ポートを直接公開せず、次のどちらかにする。

- SSH トンネル: `ssh -L 8000:127.0.0.1:8000 <サーバ>` として手元で `http://localhost:8000/` を開く。Host が `localhost` になるので設定の変更は要らない。
- 認証と TLS を受け持つリバースプロキシを前に置く。WebSocket のアップグレードを中継し、ブラウザから見えるホスト名を `--allowed-hosts`（または `FINGERSIM_ALLOWED_HOSTS`）に加える。Host と Origin の検査はどちらもこの一覧を使う。`*.lab.example` のようなワイルドカードも両方の検査で効く（Host が `sim.lab.example`、Origin が `https://sim.lab.example` の POST と WebSocket が通ることを `TestClient` で確かめた。実際のリバースプロキシを置いては確かめていない）。プロキシが Host ヘッダを書き換える場合は、書き換えた後の名前も一覧に要る。

## 10. 運用

### 10.1 起動

- 手元: `uv sync` のあと `uv run fingersim serve --open`（`http://127.0.0.1:8000/`）。
- 開発用プレビュー: `.claude/launch.json` の `fingersim`（`.venv/Scripts/python.exe -m fingersim.cli serve --port 8765`）。
- コンテナ: `docker compose up -d --build`（`http://localhost:8000/`、10.5）。
- 画面なし: `fingersim run <シナリオ> --duration 5 --out result.json`。サーバを起動せず `Engine` を直接動かす。run ディレクトリは作らない。発散したら終了コード 1。

### 10.2 設定

`fingersim serve` の設定は、コマンドライン引数と環境変数 `FINGERSIM_*` の両方で渡せる。既定値は環境変数（`Settings.from_env()`）から取り、引数を指定すればそちらが優先する（環境変数だけで起動した場合と、引数と環境変数の両方を与えた場合を、実際のプロセスで確かめた）。`create_app()` を引数なしで呼んだとき（uvicorn から直接 `fingersim.server.app:create_app` をファクトリとして起動する場合など）も、同じ環境変数を読む。

| 引数 | 環境変数 | 既定値 | 意味 |
|---|---|---|---|
| `--host` | — | `127.0.0.1` | 待ち受けるアドレス（IPv6 のループバック `::1` でも待ち受けられる） |
| `--port` | — | `8000` | 待ち受けるポート（1〜65535） |
| `--scenario` | `FINGERSIM_SCENARIO` | `04_full_finger` | 起動時のシナリオ（同梱 id、または `.yaml` / `.yml` のパス） |
| `--runs-dir` | `FINGERSIM_RUNS_DIR` | `runs` | run ディレクトリの置き場所。環境変数は、空・`none`・`off` で記録なしになる |
| `--no-record` | — | 付けない | 記録を残さない（`FINGERSIM_RUNS_DIR` より優先） |
| `--allowed-hosts` | `FINGERSIM_ALLOWED_HOSTS` | `127.0.0.1`, `localhost`, `[::1]`, `::1` | 許可する Host 名。カンマ区切り。`*.example.com` で下位の名前、`*` で検査なし（9 章） |
| `--frame-hz` | `FINGERSIM_FRAME_HZ` | `60` | フレーム配信の上限 [Hz]。0 より大きく 1000 以下 |
| `--paused` | `FINGERSIM_START_PAUSED` | 付けない | 一時停止の状態で始める |
| `--exit-on-crash` | `FINGERSIM_EXIT_ON_CRASH` | 付けない | シミュレーションスレッドが異常終了したら、サーバを終了する（終了コード 3） |
| `--open` | — | 付けない | 起動の 1 秒後にブラウザを開く |
| `--log-level` | — | `info` | uvicorn のログレベル（`critical` / `error` / `warning` / `info` / `debug` / `trace`） |

- 真偽値の環境変数は、空・`0`・`false`・`no`・`off`（大文字小文字を問わない）が偽で、それ以外は真。空文字列の環境変数は「未指定」として扱う（`FINGERSIM_RUNS_DIR` だけは、空で記録なしになる）。
- 設定の誤りは、サーバを立ち上げる前に検査する。知らないシナリオ、範囲外の `--frame-hz` や `--port`、数でない `FINGERSIM_FRAME_HZ`、許可ホストの書き方の誤り（ポートつきなど）、ファイルを指す `--runs-dir` は、`エラー: ...` を標準エラーに出して終了コード 2 で終わる。
- `FINGERSIM_PORT` は `compose.yaml` だけが使う（ホスト側の公開ポート。既定 8000）。`fingersim serve` は読まない。

コンテナイメージでの扱い（`Dockerfile` を読んだもの。10.5）: 起動コマンドが `--host 0.0.0.0 --port 8000 --runs-dir /data/runs` を引数で固定するので、`FINGERSIM_RUNS_DIR` は効かない。`FINGERSIM_SCENARIO` と `FINGERSIM_ALLOWED_HOSTS` は、設定されていれば起動コマンドが引数に変換して渡す。`FINGERSIM_FRAME_HZ`・`FINGERSIM_START_PAUSED`・`FINGERSIM_EXIT_ON_CRASH` は `fingersim serve` が直接読む。`compose.yaml` は `FINGERSIM_EXIT_ON_CRASH` の既定を 1 にしている。

### 10.3 死活・準備状態・メトリクス

| 口 | 意味 | 使いどころ |
|---|---|---|
| `GET /healthz` | プロセスが応答する（常に 200） | 起動待ち、プロセスの死活 |
| `GET /readyz` | シミュレーションスレッドが生きていて異常終了していない（200 `{"status":"ready"}` / 503 `{"status":"unavailable","crashed":...}`） | コンテナの HEALTHCHECK、外形監視、再起動の判断 |
| `GET /metrics` | Prometheus のテキスト形式（`text/plain; version=0.0.4`）。クライアントライブラリは使わず直接出力する | 傾向の監視 |

発散による停止（`halted`）は「スレッドは正常で、物理が止まっている」状態なので、`/readyz` は 200 のままである。監視では `fingersim_halted` を見る。

異常終了しているとき、`/readyz` の `crashed` には例外の最終行が入る（約 300 文字で切る。トレースバックは出さない）。例外の文面に UTF-8 にできない文字が入っていても、応答は 503 の厳密な JSON である（そのような例外を注入して確かめた）。

| 見るもの | メトリクス（型） |
|---|---|
| スレッドの生死 | `fingersim_up`（gauge。正常なら 1） |
| 進み具合 | `fingersim_sim_steps_total`（counter。tick）、`fingersim_sim_time_seconds`（gauge。物理時刻） |
| 実時間性 | `fingersim_realtime_factor`、`fingersim_step_rate`、`fingersim_sim_thread_load`（いずれも gauge）、`fingersim_realtime_overruns_total`（counter。予算を捨てた回数） |
| 入出力 | `fingersim_frames_published_total`、`fingersim_events_total`、`fingersim_model_builds_total`（いずれも counter。構築回数は `built`・`rebuilt`・`reset` イベントの数で、起動直後は 1）、`fingersim_commands_total`（counter。ラベル `result="ok"` と `result="error"`）、`fingersim_ws_clients`（gauge） |
| 物理の健全性 | `fingersim_halted`（gauge。発散で停止していれば 1）、`fingersim_path_jumps_total`、`fingersim_chatter_events_total`（counter）、`fingersim_energy_residual_joules`（gauge。エネルギー収支の残差）、`fingersim_energy_created_joules`（gauge。数値誤差で湧いたエネルギー）、`fingersim_energy_dissipated_joules`（gauge。散逸したエネルギー） |

出力は 1 項目につき `# TYPE fingersim_up gauge` と `fingersim_up 1` の 2 行（`fingersim_commands_total` だけ値が 2 行）で、`# HELP` 行は出さない。全部で 18 項目である。フレームの値が非有限（配信用のフレームでは `null`）のとき、その項目の値は `NaN` と書く（`/metrics` 自体は 200 を返す）。

### 10.4 ログと終了

- ログは標準出力・標準エラーへの平文で、JSON などの構造化はしていない。アクセスログと起動・終了は uvicorn の既定の形式（`--log-level` で調整）。
- fingersim 自身のロガー（`fingersim.server`, `fingersim.session`, `fingersim.recorder`）にはハンドラを設定していない。`fingersim serve` では WARNING 以上だけが、書式なしで標準エラーに出る（コマンド処理中の例外、スレッドの異常終了とそのトレースバック、見張りの `simulation thread crashed (...); the server no longer simulates`）。INFO の「session started」は出ない。
- 起動時に `fingersim: http://127.0.0.1:8000/` の 1 行を標準エラーに出す（IPv6 のアドレスは角括弧で囲む）。
- MuJoCo は警告（NaN の検出など）をカレントディレクトリの `MUJOCO_LOG.TXT` に追記する。
- 操作の履歴として信頼できるのは、ログではなく run ディレクトリの `commands.jsonl` と `events.jsonl` である。
- 終了は Ctrl+C か SIGTERM（Windows では Ctrl+Break も同じ扱い。8 章「サーバの終了」）。シグナルで止めても、終了処理を済ませてから下の終了コードで終わる。

`fingersim` コマンドの終了コード:

| コード | 意味 |
|---|---|
| 0 | 成功（`serve` は正常に終了した） |
| 1 | 実行はできたが結果が否（`run` が発散して停止した、`replay` の `ok` が `false`、`validate` に失敗した項目がある） |
| 2 | 引数・入力ファイル・設定の誤り（`エラー: ...` を標準エラーに出す）。`serve` が待ち受けを始められなかった場合もこれ |
| 3 | `serve` の実行中にシミュレーションスレッドが異常終了した（`エラー: シミュレーションスレッドが異常終了しました（...）`）。`--exit-on-crash` の有無によらず、異常終了していればプロセスの終了時にこの値になる |

### 10.5 Docker

`Dockerfile`（2 段構成）:

- builder: `python:3.12-slim` に uv 0.11.26 を入れ、`uv sync --frozen --no-dev` で `uv.lock` どおりの仮想環境 `/app/.venv` を作る。本体は `--no-editable` で wheel として入れる（シナリオ YAML と画面のファイルも含まれる）。
- runtime: `python:3.12-slim` に `/app/.venv` だけを写す。UID / GID 10001 の `fingersim` ユーザーで動く。作業ディレクトリと書き込み先は `/data`（ボリューム）で、実行記録は `/data/runs`、MuJoCo の警告ログは `/data/MUJOCO_LOG.TXT`。
- `EXPOSE 8000`。ビルド時に `fingersim run 04_full_finger --duration 0.02` の実行（シナリオが wheel に入っていて、MuJoCo がイメージの上で計算できること）と `index.html` の有無を確かめる。HEALTHCHECK は 30 秒ごとに `/readyz`（タイムアウト 5 秒、開始猶予 30 秒、3 回失敗で unhealthy）。許可ホストを変えても通るよう、許可された名前を Host ヘッダに入れて送る。
- 起動コマンド: `fingersim serve --host 0.0.0.0 --port 8000 --runs-dir /data/runs`。`FINGERSIM_SCENARIO` と `FINGERSIM_ALLOWED_HOSTS` が設定されていれば引数に変換して足す（そのほかの `FINGERSIM_*` は `fingersim serve` が直接読む。10.2）。`exec` でシェルを置き換えるので、`docker stop` の SIGTERM は fingersim に直接届く。

`compose.yaml`（サービス `fingersim`、イメージ `fingersim:local`）:

- 公開は `127.0.0.1:${FINGERSIM_PORT:-8000}:8000`。ホストのループバックだけに出す。
- ボリューム `data` を `/data` に付ける。`read_only: true`、`tmpfs: /tmp`、`cap_drop: ALL`、`no-new-privileges:true`、`init: true`、`restart: unless-stopped`。
- healthcheck は Dockerfile と同じ検査。
- 環境変数 `FINGERSIM_EXIT_ON_CRASH` の既定を 1 にしている。シミュレーションスレッドが異常終了するとサーバが終了コード 3 で終わり、`restart: unless-stopped` がコンテナを起動し直す、という組み立てである（シミュレーションは最初からになる。止まる前の記録はボリュームに残る）。0 にすると終了せず、`/readyz` が 503 を返し続ける。

注意:

- **この環境では Docker を一度も動かしていない**。本節は `Dockerfile`・`compose.yaml`・`ci.yml` を読んで書いたもので、イメージのビルド・起動・HEALTHCHECK・再起動のどれも実行して確かめてはいない。CI のワークフローも実行していない。確かめたのは、コンテナの外の `fingersim serve` が、同じ引数と環境変数で書いてあるとおりに動くことだけである（`--exit-on-crash` と `FINGERSIM_EXIT_ON_CRASH=1` で終了コード 3、SIGTERM に相当する Ctrl+Break で記録を閉じて終了コード 0。Windows で確かめた）。
- `docker run` で直接起動した場合は `FINGERSIM_EXIT_ON_CRASH` が設定されないので、異常終了してもプロセスは動き続ける。HEALTHCHECK は `/readyz` を見るので unhealthy にはなるが、自動では再起動しない。`-e FINGERSIM_EXIT_ON_CRASH=1` と `--restart` を付けるか、unhealthy（または `fingersim_up 0`）を外から監視する。
- 発散による停止（`halted`）では healthy のままである（10.3）。
- `fingersim serve` は、読まない WebSocket クライアントがつながっていても約 5 秒で終了する（8 章）ので、`docker stop` の猶予（既定 10 秒）に収まる見込みである。コマンド・イベント・チェックポイント・時系列は 1 件ごとに書き出している。

CI（`.github/workflows/ci.yml`）は、Ubuntu と Windows で ruff・pytest・`fingersim validate --quick` を実行する定義である。加えて Ubuntu でイメージをビルドして起動し、`/healthz`・`/readyz`・Host ヘッダの検査（400）・HEALTHCHECK が healthy になること・非 root・`/data/runs` に記録ができること・SIGTERM での終了を確かめる手順が書いてある。このワークフローは、本書を書いた時点では一度も実行されていない。

## 11. 性能と拡張

### 11.1 何が実時間比を決めるか

実時間どおりに進めるのに必要なステップ数は、実際の刻み（`diag.timestep`）で決まる。同梱の `04_full_finger` は、指定 0.2 ms に対して実際の刻みが 0.1 ms（RK4）なので、毎秒 10000 ステップが必要である。シミュレーションスレッドの時間は次の 3 つに使われる。

| 処理 | 頻度 | 内容 | 参考値（負荷のかかった開発機、`04_full_finger`。計測のたびに変わる） |
|---|---|---|---|
| ステップ（`Engine.step`） | 1 ステップごと | `mj_step`、発散の確認、健全な状態の保存、派生量をそろえる `mj_forward`、監視（エネルギー台帳、経路の不連続、チャタリング、レール端）。1 ステップごとに Python へ戻る | 監視あり 約 5,800〜11,600 ステップ／秒、監視なし 約 12,400〜12,800 ステップ／秒（同じ Python のループから素の `mj_step` を呼ぶと 約 20,700〜25,400） |
| フレーム生成（`_publish`） | 最大 `frame_hz` 回／秒、およびコマンドの直後 | `snapshot()`（張力、固有値計算による安定余裕、腱経路の線分抽出）と JSON 化 | 1 回あたり約 1.7〜5.6 ms（中央値 約 2 ms） |
| 作り直し | 張り付け・取り外しなどのたび | MJCF の組み立てと 2 回のコンパイル | 1 回あたり約 30〜40 ms |

これらは 2026-12-24 18 時台に、ほかのジョブで負荷のかかった開発機で測った値である。同じ日の別の時間帯とは 2 倍近く違うことがあり、機械の性能を表す数字としては使えない。

- **同梱の既定シナリオは、この開発機では実時間に届かない**。実際のプロセスを自走させて 1 秒ごとに 6 回採取した `realtime_factor` は 0.61〜0.71、`step_rate` は毎秒 6,100〜7,100、`load` は 0.87〜0.88 だった（参考値。検証スイートの V15 は、同じ日に毎秒 7,030 ステップ = 実時間の 0.70 倍と報告した）。画面の動きは実時間より遅く、`overruns` と `lag_dropped` が増え続ける。物理の結果は変わらない（4 章）。
- 支配的なのは、ステップごとの Python での監視である。監視を外すとおよそ 2 倍、素の `mj_step` と比べると 3〜4 倍の差があった（`docs/engine-survey.md` 4.2 にも計測がある）。
- 実時間比は固定の性能値ではなく、`realtime_factor` で常に確かめる値として扱う。
- 追いつけないときの調整手段は、速度倍率を下げる（`set_speed`）、積分器と刻みを見直す（`set_options`。積分器を名指しすれば刻みは指定値のまま使われる。安定余裕 `diag.rate_dt`・`diag.stable` と `warnings` を確認すること）、`--frame-hz` を下げる、の 3 つ。監視を切る設定（`EngineConfig.monitor`）はサーバからは選べない。
- 通信量は、60 Hz・1 接続で毎秒 約 0.45 MB（7.5 kB × 60、参考値）。ローカルでは問題にならない。

### 11.2 拡張の単位

**1 プロセス = 1 セッション = 1 本の指**である。

| 目的 | 方法 |
|---|---|
| 複数の人が同じ指を見る | 同じサーバに WebSocket を複数つなぐ（全員が同じ状態を見て、全員が操作できる） |
| 別々の指を同時に動かす | プロセス（コンテナ）をポートと `--runs-dir` を分けて複数起動する |
| パラメータ掃引 | シナリオ YAML を条件ごとに用意し、`fingersim run <yaml> --duration <秒> --out <json>` を並列に走らせる。各実行はシナリオだけで決まる。発散したものは終了コード 1 で分かる |
| 操作の入る実験の自動化 | Python から `Engine` を直接使う（`apply` と `step`）。サーバ経由なら、一時停止して `step` とコマンドを台本の順に送る。`step` は区切りなので、後ろのコマンドは n ステップ後に適用される（5.7）。落とし穴は 1 つ: `step` の後ろに `pause` を送らないこと（残りのステップが打ち切られる。12 章） |
| 数千条件の一括計算 | まず `mujoco.rollout`（CPU のスレッドプール、同じ物理・倍精度）。その先が GPU 上の MuJoCo Warp。同じ `MjModel` を渡せるが単精度になる。指 1 本の対話実行には不要（`docs/engine-survey.md` 1.3） |

## 12. 既知の制約と、既知の不具合・未解決の課題

### 12.1 設計上の制約（意図したもの）

| 制約 | 内容 | 次の一手 |
|---|---|---|
| セッションは 1 つ | 1 プロセスに 1 本の指。接続した全員が同じ状態を共有する | セッション ID を URL に入れてプロセス内に複数持つ、または 1 セッション 1 プロセスにして前段で振り分ける |
| 認証なし | 9 章のとおり | 認証つきリバースプロキシ、SSH トンネル |
| JSON フレーム | 1 本の指・60 Hz では足りる | 多数のセッションを 1 台で配信するなら MessagePack などのバイナリ化と差分送信 |
| 永続化は run ディレクトリだけ | 再起動で状態は失われる。データベースはない | チェックポイントからの再開（状態そのものの保存） |
| 再現性の範囲 | 同じ MuJoCo の版・同じ CPU アーキテクチャ・同じ OS のビルドの中だけ | 環境ごとに基準の記録を持つ |
| 監視が Python | 実時間比の上限を決めている。同梱の既定シナリオは開発機で実時間に届かない（実時間比 0.6〜0.7、参考値。11.1） | 監視の間引き、または C 側への移設 |
| `step` は区切り、`pause` だけが割り込む | `step n` の後ろのコマンドは n ステップ後まで待つ。進行中のコマ送りを打ち切れるのは、キューの先頭に来た `pause` だけ（5.7） | コマ送りの完了を知らせるイベントを足す |
| 接続ごとの応答待ちは 256 件まで | 応答を読まずに送り続けるクライアントは、257 件目から `too many pending commands` で断られる | 応答を読みながら送る |

### 12.2 既知の不具合・未解決の課題

本書の旧版（2026-12-24 14:07 時点）は、ここに重大 7 件・中 16 件の不具合を載せていた。同じ日に接続層が書き換えられた後、その 1 件ずつについて、旧版の再現手順を 18:28 時点のソースで動かし直した（18:27〜19:10。`TestClient`、`SimSession` の直接操作、空きポートで起動した実際の `fingersim serve` を使った）。直っていることを再現して確かめたものは末尾の「解消したもの」に移し、いまも当てはまるものと、今回新しく分かったものを次の表に残した。

**いまも残っているもの**

| 分類 | 内容 | 影響と、当面の回避 |
|---|---|---|
| `step` | `step n` のすぐ後ろに送った `pause` は、コマ送りを打ち切る。`[step 20000, pause, step 10]` を続けて送ると、3 回の試行で 90〜130 tick しか進まなかった（意図は 20010）。REST で `step 1000` の応答を受けてから `pause` を送った場合も、20 tick で止まった。`pause` に割り込みを許しているのは意図した設計（長いコマ送りを画面から止めるため）だが、打ち切ったことは応答にもイベントにも現れない | 台本で `step` の後ろに `pause` を送らない（`step` は自分で一時停止の状態にする）。進んだ量は `tick` で確かめる |
| `step` | `step` の応答は、進め終えた合図ではない（進め始める前に返る）。コマ送りの完了を知らせるイベントも無い | 後ろに送ったコマンドの応答を待つか、`frame.session.tick`、`GET /api/v1/status` の `tick` を見る |
| `step` | コマ送りの間、後ろのコマンドは待たされる。待ちが 15 秒を超えたコマンドは取り消されて、503 または `ok:false` になる。毎秒 6,000〜11,000 ステップの開発機では、`n` が 10 万前後を超えると起きる計算になる（計算上の見積もり。時間切れそのものは、待ち時間の上限を 0.5 秒に縮めて確かめた） | 大きな `n` は分けて送る。または、`tick` が進み終わってから次のコマンドを送る |
| `step` | 長いコマ送りを `pause` で止められるのは、`pause` がキューの先頭に来たときだけである。先に別のコマンドが待っていると（たとえばコマ送りの最中にスライダを動かした後）、そのコマンドが時間切れで取り消されるまで、`pause` を送っても止まらない（5.7） | コマ送りの間は、`pause` 以外のコマンドを送らない |
| キュー | キューが満杯の間は、`pause` も `command queue is full` で断られる。取り消し済みのコマンドは取り除くが、まだ待っているコマンドで埋まっていれば、それらが取り消されるまで長いコマ送りを止められない（上限を 3 件に縮めて確かめた。既定は 1000 件） | 応答を待たずに大量のコマンドを送らない |
| イベント | WebSocket は接続より前のイベントを送らない。同梱の画面は、再接続したときに切断中のイベントを取得しない（`web/app.js` に `/api/v1/events` の呼び出しが無い） | 必要なら `GET /api/v1/events?since=N` を使う。イベントは `events.jsonl` にも残る |
| イベント | `rebuilt` と新しい `scene` のどちらが先に届くかは決まっていない（3.3） | シーンの新旧は `epoch` で判断する |
| シーン | すでにつながっている WebSocket には、エポックを変えない変更（筋力など）の後のシーンを送り直さない。その接続が持つ `scene.scenario` と `scene.model_hash` は古くなる（6.1） | 構成は `GET /api/v1/scenario`、ハッシュは `frame.diag.model_hash` で読む |
| 再生 | 正常に閉じられなかった記録（プロセスの強制終了、シミュレーションスレッドの異常終了）には最終チェックポイントが無く、最後の周期チェックポイントより後は照合できない。その区間にコマンドがあっても `ok` は `true` のままで、`unverified_commands` と `notes` に出るだけである。コマンドが無ければ、結果には何の注記も出ない（7.2） | `checkpoints.jsonl` の最後の行に `"final": true` があるかと、結果の `verified_tick` を見る |
| 記録 | 待ち受けを始められずに終わった起動（ポートが使用中など）でも、tick 0 の run ディレクトリが 1 つ残る（最終チェックポイントつきで閉じてあり、再生は `ok: true`、`ticks: 0`） | 手で消す |
| 記録 | run ディレクトリは増える一方で、上限も自動削除もない | 古い記録は手で消す |
| 記録 | 時系列の記録中に刻み幅が変わると、格子の起点をその tick に取り直すが、その tick の行は書かない（`reset` と `load_scenario` のときは書く）。行の間隔がそこで 1 回だけ不揃いになる | 行の `tick` と `time` で読む（間隔を仮定しない） |
| 異常終了 | 異常終了の理由（例外の最終行）が、`/readyz`・`/api/v1/status`・503 の応答・`crashed` イベントに載る。文面にファイルパスが含まれることがある（9 章） | ポートを信頼できない相手に見せない |
| 運用 | ログは構造化されておらず、fingersim 自身の INFO は出ない（10.4） | 履歴は run ディレクトリで見る |
| エンジン | ステップの途中で例外が出ると、状態・保持角の駆動・筋力の指令・そのステップのイベントはステップの切れ目に戻すが、監視の内部状態（細分の倍率、経路の飛びの数、端止めに達したことを知らせ済みかどうか、など）は戻さない。例外を受け止めてそのまま続けると、以後の細分やイベントが、中断しなかった実行と違ってくる（検証での実測） | サーバは例外を異常終了として扱い、続行しない。ライブラリとして使って続ける場合は `reset` する |
| エンジン | 発散の検出で止まったステップの中で保持角が目標に着いていた場合、止まった後の表示に、着いた保持角と `lock_reached`（止まった時刻より 1 ステップ先の時刻つき）が残る（検査を強制的に失敗させて確かめた） | 表示だけの問題。止まった後は `reset` か `load_scenario` で作り直す |
| エンジン | 実行中の過大な張力の知らせ（`overstretched`）は、続けて 2 回の点検で上限を超えたときに出す。刻み幅を点検 2 回ぶん（約 0.05 秒）より短い間隔で変え続けると、数え直しが続いて出ない | 刻み幅を頻繁に変えない |
| 入力 | 取り込みの中にじかに書いたマッピング（`<<: {b: 1, b: 2}`）の重複キーは検出しない（後のものが採られる）。別名を付けたマッピングの重複は検出する | 取り込むマッピングには別名を付けて書く |
| 入力 | 誤りが 2 つある YAML では、前のほうにある未定義の別名・アンカーの重複・2 つ目の文書よりも、後ろにある文法の誤りを先に知らせる（値を数えるために、文書の最後まで文法を先に調べるため）。どちらの場合も文書は断る | 知らされた誤りを直して読み直す（次の誤りが知らされる） |
| 入力 | `{` で始まる文書に 400 文字を超える数があると、YAML として読み直した結果の文面で断る。同じ文書に JSON でしか正しくない書き方（`\ud83d\ude00` のような 2 つ組のエスケープ。Python の `json.dumps` が既定で書く）があると、理由が数ではなくその場所を指す（`found invalid Unicode character escape code`）。断ること自体は正しい | 400 文字を超える数を書かない |
| 入力 | `validate --json` の保存先に NTFS の代替ストリームの名前（`a.json:stream`）を渡すと、書けるかどうかを確かめた後に空の `a.json` が残る | 手で消す |
| 記録 | コードの指紋は `model/` の `.py` を全部数える。読み込まれないファイルを `model/` に置いても値が変わり、再生のときに「コードが記録時と異なります」と出る | `model/` に関係のないファイルを置かない |
| 性能 | 同梱の既定シナリオは、開発機では実時間に届かない（11.1） | 速度倍率、刻み、`--frame-hz` を調整する |

**確かめていないこと**

- Linux では動かしていない。確かめたのはすべて Windows 11（Python 3.12.10）の上である。
- Docker イメージのビルドと起動、`compose.yaml`、CI のワークフローは、一度も実行していない（10.5）。コンテナでの異常終了からの自動再起動（`FINGERSIM_EXIT_ON_CRASH` と `restart`）は、設定を読んだだけである。
- ブラウザの画面は操作していない。画面のふるまいについての記述は、`web/app.js` を読んだものと、同じメッセージを WebSocket クライアントから送って確かめたものである。
- リバースプロキシ越し・TLS 越しの動作。9 章のワイルドカードの記述は、`TestClient` でヘッダを与えて確かめた。
- 実際にディスクが満杯になった場合。確かめたのは、記録の書き込みに例外を注入した場合のふるまいである（7.1）。
- `stop()` の 5 秒の時間切れ（スレッドが止まらない場合）は起こせていない。コードの上では、記録を閉じるのをスレッドに任せてログに残す。
- 切断を検知してから 1 秒（`DRAIN_TIMEOUT`）以内に読み切れなかった受信済みメッセージは捨てる、というコード上の上限に当たる場合。
- 既定の 15 秒のまま時間切れを待つ試験。
- 読まないクライアントの送信バッファに残る古いフレームの枚数（3.4）は、測り直していない。
- Mermaid の図は、構文を目で点検しただけで、描画ツールには通していない。

**解消したもの**（旧版の記述のうち、18:28 時点のソースで再現手順を動かし、直っていることを確かめたもの）

| 旧版の記述 | いまのふるまい（確かめた内容） |
|---|---|
| 単独のサロゲートを含むコマンドで、シミュレーションスレッドが異常終了する | 適用する前に断る（REST は 400、WebSocket は `ok:false`）。記録ありで `{"type":"\ud800"}` と `{"type":"attach","tissue":"\udfff"}` を送っても、スレッドは動き続けた |
| 20,000 文字を超える「オブジェクトでない」コマンドで異常終了する | 400 で断り、`commands.jsonl` には `{"type":"<str>","truncated":true}` が残る |
| 単独のサロゲートを含むシナリオ名が検証を通り、画面が使えなくなる | `load_scenario` は断る（シナリオは変わらない）。`POST /api/v1/scenario` は 400 |
| 読まない WebSocket クライアントが残っていると、サーバが終了しない | 2 本残したまま Ctrl+Break を送り、5.4 秒で終了コード 0。記録は最終チェックポイントつきで閉じていて、再生も一致した |
| チェックポイントと同じ tick にコマンドがあると、再生が正しい記録を不一致と報告する | tick 10000（間隔 10000）と tick 3000（間隔 1000）にコマンドを置いた記録が、どちらも一致した |
| チェックポイントが 0 件の記録が `ok: true` になる。短い記録の改変を検出できない | 0 件は `ok: false`。580 tick で閉じた記録でも、コマンドやシナリオを書き換えると不一致になる |
| `step n` の間、コマンドの適用・フレームの配信・終了要求の確認をしない | 8 ms ごとにループへ戻る。100 万ステップのコマ送りの最中に、フレームが出続け、`pause` と `stop()` が効いた |
| `step` の後ろのコマンドが、進む前の tick で適用される | `step` は区切りになった。後ろのコマンドは n ステップ後の tick で記録された |
| `step` で進めた区間の時系列が 1 行しかない | 自走と同じ格子で行が出る（7.1） |
| まとめて取り出したコマンドのイベントが、`control` が先・エンジン由来が後になる | 発生順になった。`[detach, pause]` で `rebuilt` → `control`（pause） |
| 異常終了のとき、取り消し済みのコマンドがキューにあると後始末が止まる | 取り消し済みのものは飛ばし、残りはすぐ `simulation thread crashed` で失敗する |
| 入れ子が極端に深い JSON・YAML が 500 になる（WebSocket は接続が閉じる） | REST は 400。WebSocket は `ok:false` で、接続は続く |
| 空または `null` のシナリオ本文で、既定のシナリオに入れ替わる | 400 で断る（`{}` は正しい入力として受け付ける。5.2） |
| 400 桁の整数が `internal error` になり、`commands.jsonl` に残らない | ふつうの拒否（`bad arguments for ...: int too large to convert to float`）になり、`ok:false` で残る |
| 許可ホストにワイルドカードを使うと、Origin の検査が通らない | Host と同じ規則で通る |
| `testserver` が常に許可される。iframe への埋め込みを防ぐヘッダが無い。Origin を拒否した 403 に応答ヘッダが付かない | `testserver` は 400。`X-Frame-Options: DENY` と `frame-ancestors 'none'` を、403 を含む全応答に付ける。なお、既定の `::1` の項目は Host には一致しないが、Origin の検査（ホスト名を角括弧なしで比べる）で使っている |
| `--frame-hz 0` でシミュレーションスレッドが異常終了する。`fingersim serve` が `FINGERSIM_*` を読まない | 起動時にエラー（終了コード 2）。環境変数を既定値として読む |
| 同じ秒に同じシナリオで始めると、run ディレクトリ名が衝突する。時系列を行ごとに書き出さない | 末尾に `-2`, `-3` を付ける。1 行ごとに flush する |
| `fingersim_model_builds_total` が初期構築を 2 回数える | 起動直後は 1。構築 1 回・作り直し 8 回で 9 |
| 非有限値があると `/metrics` が 500 になる。シーンに `Infinity` がそのまま出る | `/metrics` は `NaN` と書いて 200。シーンは `null` |
| `/api/docs` が Content-Security-Policy の下で動かない。`/docs/oauth2-redirect` が残っている | どちらも 404（画面を出さない）。`/api/openapi.json` だけを配る |
| 異常終了の記録（トレースバック）が応答に載る。`/readyz` が 500 になる場合がある | 載るのは例外の最終行だけ。UTF-8 にできない文字があっても、503 の厳密な JSON を返す |
| コンテナが unhealthy になっても再起動しない | `--exit-on-crash` が加わった（実際のプロセスで終了コード 3 を確かめた）。`compose.yaml` はこれを既定で有効にしている（Docker では確かめていない） |
| `model/build.py` が `sim/` を読み込む。`fingersim run` が FastAPI を読み込む | どちらも無くなった（2.2） |

旧版は「確かめていないこと」に、遅いクライアントの試験の後片づけでサーバの終了に約 30 秒かかったことが 1 度あった、と書いていた。いまは終了時に接続を待つ時間に 5 秒の上限がある。今回測った 2 回（0.4 秒と 5.4 秒）はどちらもその範囲で、同じ現象は見ていない。

旧版が「同じ日のエンジンの更新で解消したもの」として挙げていた 4 件のうち、型の違う引数が `internal error` になり記録に残らなかった点と、`set_pose` が角度の大きさを制限していなかった点は、今回も直っていることを確かめた（`force must be a number`、`pose must be finite and within ±1e+06 deg`）。エンジン内のイベントが満杯のとき `halted` まで捨てていた点と、発散時に位置・速度・時刻しか巻き戻していなかった点は、今回は個別には取り直していない（検証スイートの V14「発散の扱い」は通っている）。
