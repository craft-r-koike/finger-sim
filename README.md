# fingersim — 指背腱膜（指伸展機構）シミュレータ

> **全シミュレーション共通の方針**
>
> 今後は MP・PIP・DIP を含むすべての関節角を、受動的な運動の結果として求めます。屈曲・伸展ともに、筋や腱への入力と組織・骨に働く力から各関節の運動を解きます。関節角の軌道や関節間の連動比は指定せず、目標角は求解後の評価に使います。[開発指針](AGENTS.md)・[厚みのある立体組織での検証](docs/fem/ip-rom.md)

fingersim は、ヒトの指 1 本の伸展機構、すなわち指背腱膜（dorsal aponeurosis / extensor mechanism）の力学を、物理エンジン [MuJoCo](https://mujoco.org/) 4.2.0 の上で再現する研究・教育用のシミュレータです。出発点は、中手骨を空間に固定し、MP・PIP・DIP の 3 関節を可動域制限のないヒンジでつないだだけの「ぶらぶら」の指です。そこへ掌側板、総指伸筋腱、中央索、側索、終止腱、斜支靱帯、内在筋、屈筋腱など 15 種類の組織を 1 つずつ「張り付け」ていき、指の姿勢や関節どうしの連動がどう変わるかを、各組織の張力と一緒に観察できます。

ブラウザで開くと、指を真横（矢状面）から見た図がリアルタイムに動きます。骨と 3 つの関節、その上を走る腱・靱帯が色分けされ、張っている組織は実線で（張力が大きいほど太く）、たるんでいる組織は薄い破線で描かれます。右側のパネルで組織のチェックを入れたり外したり、筋の張力スライダを動かしたりすると、その場で指が動き、各組織の張力 [N]、関節角のグラフ、PIP–DIP の連動を示す位相図が更新されます。計算が健全かどうか（エネルギーの収支、腱経路の不連続、張力のチャタリングなど）も常に画面に出ています。

- 物理の計算は Python のサーバ（FastAPI）が行い、ブラウザは描画と操作だけを受け持ちます。画面は Canvas 2D で描いており、第三者の JavaScript ライブラリは使っていません。
- モデルは「シナリオ」（YAML）で一意に決まります。操作の履歴は実行記録として残り、あとから再実行して結果がビット単位で一致するかを確かめられます。
- 画面を使わずにコマンドラインだけで実行したり、MuJoCo のモデル（MJCF）として書き出したりすることもできます。

> **注意**: これは研究・教育用のツールであり、医療機器ではありません。また、サーバに認証機能はありません。詳しくは「[制限事項と安全上の注意](#制限事項と安全上の注意)」を読んでください。

## 目次

- [クイックスタート（Windows）](#クイックスタートwindows)
- [まず試すこと — 組織を 1 つずつ張り付ける](#まず試すこと--組織を-1-つずつ張り付ける)
- [画面の見方](#画面の見方)
- [同梱シナリオ](#同梱シナリオ)
- [コマンドライン（CLI）](#コマンドラインcli)
- [HTTP / WebSocket API](#http--websocket-api)
- [実行記録（run ディレクトリ）と再生](#実行記録run-ディレクトリと再生)
- [Docker で動かす](#docker-で動かす)
- [プロジェクトの構成](#プロジェクトの構成)
- [ドキュメント](#ドキュメント)
- [開発（テストと CI）](#開発テストと-ci)
- [制限事項と安全上の注意](#制限事項と安全上の注意)

## クイックスタート（Windows）

必要なものは、64 ビット版の Windows 10 / 11、パッケージ管理ツール [uv](https://docs.astral.sh/uv/)、そしてブラウザ（Edge・Chrome・Firefox など）だけです。Python（3.12 または 3.13）が入っていなければ uv が自動で用意します。

uv が未導入なら、PowerShell で次を実行します（ほかの入れ方は [uv の公式ドキュメント](https://docs.astral.sh/uv/getting-started/installation/)を参照）。

```powershell
winget install --id=astral-sh.uv -e
```

リポジトリのフォルダで次の 2 行を実行します。

```powershell
uv sync
uv run fingersim serve --open
```

`uv sync` は `.venv` フォルダに仮想環境を作り、`uv.lock` に固定された版の依存パッケージを入れます。`fingersim serve --open` はサーバを起動し、ブラウザで <http://127.0.0.1:8000/> を開きます。最初に表示されるのは同梱シナリオ「04 全組織（屈筋と伸筋の釣り合い）」です。終了するには、サーバを起動したウィンドウで `Ctrl+C` を押します。

- ポート 8000 がほかで使われていると、`エラー: http://127.0.0.1:8000/ で待ち受けを始められませんでした（ポートが使用中でないか、--host と --port を確かめてください）` と表示して終了します。`uv run fingersim serve --open --port 8765` のように、別のポートを指定してください。
- 起動するたびに、カレントフォルダの `runs\` に実行記録が 1 つ作られます（[後述](#実行記録run-ディレクトリと再生)）。残したくなければ `--no-record` を付けます。
- サーバは既定でこの PC の中（127.0.0.1）からしか接続できません。

## まず試すこと — 組織を 1 つずつ張り付ける

何も付いていない指から始めて、組織を順に足していくと、それぞれの役割がよく分かります。以下の角度は、この版の既定パラメータで実際に動かしたときの値（落ち着いた後のおおよその値）です。正の角度が屈曲、負の角度が過伸展を表します。

**準備** 画面上部の「シナリオ」から「01 ぶらぶら（組織なし）」を選びます。

| 手順 | 操作（右パネル「組織を張り付ける」） | 起きること |
|---|---|---|
| 0 | （何もしない） | 3 つの関節が振り子のように揺れ続けます。可動域制限も減衰もないので、関節は何回転でもします。「診断」のエネルギー収支の残差（この状態では積分器が RK4 なので表示されます）はほぼ 0 のままです。 |
| 1 | 「関節の粘性（軟部組織）」にチェック | 揺れが収まり、指は重力でまっすぐ垂れ下がります（MP 約 90°）。 |
| 2 | 「掌側板」を MP・PIP・DIP の 3 つともチェック | 見た目はほとんど変わりません（垂れた姿勢では張らないので、張力の欄は「たるみ」）。掌側板は過伸展を止める組織で、次の手順から効いてきます。ここまでが同梱シナリオ 02 と同じ組織です。 |
| 3 | 「総指伸筋腱（EDC）」にチェックし、「筋の張力」に現れたスライダを 3 N に上げる | チェックしただけでも、筋の受動張力（約 0.6 N）で MP が約 43° まで持ち上がります。3 N に上げると MP は反り返り、掌側板が張って約 −21° で止まります。ところが PIP は逆に約 111° まで曲がります。EDC は基節骨の背面にある結節点 H を引くだけで、その先へ伸展力を伝える経路がまだ無いからです。 |
| 4 | 「中央索」にチェック | PIP が伸び、掌側板が張って約 −4° で止まります。DIP は垂れたままです（約 115°）。 |
| 5 | 「外側索への線維（EDC 側）」「骨間筋・虫様筋」「内側索（骨間筋側）」「側索」を順にチェック | 姿勢はほとんど変わりません。DIP まで届く終止腱がまだ無いためです。筋の張力に「骨間筋・虫様筋」のスライダが増えます。 |
| 6 | 「終止腱」にチェック | DIP が伸びます（約 0°）。ここで初めて、MP → PIP → DIP をつなぐ伸展機構がそろいます。 |
| 7 | 「斜支靱帯（ORL）」にチェックし、骨間筋・虫様筋のスライダを 1 N にする | 同梱シナリオ 03 と同じ状態になります（MP 約 −20.5°、PIP 約 −4.4°、DIP 約 −0.5°）。 |

組織を張り付けた瞬間に衝撃が出ないよう、新しい組織の剛性は 0.2 秒かけて滑らかに立ち上がります。また、モデルは常にカタログの順に組み立て直すので、張り付けた順番が違っても同じ組織の組み合わせなら同じモデルになります（「診断」のモデルのハッシュが一致します）。

**続けて試すこと**

- **可動域を決めているのは組織** — 上の状態で「掌側板（MP 関節）」のチェックを外すと、MP は約 −137° まで反り返ります。チェックを戻すと約 −21° に戻ります。このモデルの関節には可動域制限が無く、止めているのは張り付けた組織だけです。
- **屈筋との釣り合い** — シナリオ「04 全組織」を読み込み（MP 約 16°、PIP 約 20°、DIP 約 4°）、「深指屈筋 FDP」のスライダを 6 N まで上げると、3 関節とも約 93° まで屈曲します。
- **槌指** — シナリオ「05 槌指（終止腱の延長）」では終止腱が 3 mm 延長されていて、DIP が約 48° の伸展不全になります。終止腱の行の ⚙ を押して「延長（たるみ）」を 0 mm に戻すと DIP は約 11° になり、逆に終止腱のチェックを外す（切離）と約 94° まで落ちます。
- **ボタン穴変形の起点** — シナリオ「06」は中央索と内側索を外した状態で、PIP が約 91° まで屈曲し、DIP は約 −12° の過伸展になります。側索と終止腱の張力が大きくなっているのが張力バーで分かります。
- **PIP–DIP の連動** — シナリオ「07」は MP と PIP を固定具で保持した実験用の設定です。「関節の保持と外乱」で PIP のスライダを 30°・60°・90° と動かすと、DIP が約 6.5°・26.5°・61.5° と追従して曲がり、右下の位相図に連動の曲線が描かれます。
- **重力の影響を切り分ける** — シナリオ「08 無重力」、または「計算の設定」の「重力の向き」で、重力を変えたり切ったりできます。

## 画面の見方

**上部のバー**

- 「シナリオ」: 同梱シナリオを読み込みます。
- 「一時停止 / 再開」（スペースキーでも可）、「コマ送り」（10 ms だけ進める）、「リセット」（時刻 0・初期姿勢に戻す。組織と筋力はそのまま）、「速度」（0.05×〜1× のスロー再生）。
- 右端に接続状態、物理時間、実時間比（1.00 なら実時間どおり。計算が追いつかないと下がります）。

**左側: 矢状面ビューとグラフ**

- 右が遠位（指先側）、上が背側です。方眼は 10 mm 間隔で、右上の矢印が重力の向きです。
- 黄色い丸は腱膜の結節点（H・B・T）で、骨の背面のレールに沿って滑ります。レールの端に達すると赤くなります。
- 筋（EDC・内在筋・FDP・FDS）は起始側に矢印が付き、いまの張力が数字で出ます。
- 腱や靱帯にマウスを重ねると、名称・張力・長さが表示されます。
- ドラッグで移動、ホイールで拡大縮小、ダブルクリックで表示を戻します。
- 左上の表は各関節の角度と角速度です。保持中の関節には赤い輪が付きます。
- 下のグラフは、関節角の時間変化（直近 10 秒）と、PIP–DIP の連動（横軸 PIP 角、縦軸 DIP 角）です。

**右側: 操作パネル**

| 欄 | できること |
|---|---|
| 組織を張り付ける | プリセット（なし／関節の受動組織／伸展機構／すべて）と、15 組織それぞれのチェックボックス。各行に現在の張力（張っていなければ「たるみ」）が出ます。⚙ を押すと、自然長の「延長（たるみ）」（−3〜+8 mm）と「剛性」（×0.1〜×10）を調整できます。 |
| 筋の張力 | 張り付けた筋の能動張力をスライダで与えます。 |
| 関節の保持と外乱 | 関節を固定具で保持し、保持したまま角度を動かせます（−30〜120°）。保持に要しているトルクも表示されます。「はじく」は、その関節に伸展または屈曲方向の角速度を与えます。 |
| 計算の設定 | 重力の向き、積分器（自動／RK4／discrete／implicitfast／Euler）、刻み幅（0.05〜1 ms）、経由点・ドラムの表示。積分器が「自動」のときは通常 RK4 が使われ、刻み幅は上限として扱われて、組織の硬さに応じて自動で細かくなります。 |
| 診断（計算の健全性） | 使用中の積分器と刻み幅、「最速モード × 刻み」とその目安、湧いたエネルギーと散逸したエネルギー（積分器が RK4 のときはエネルギー収支の残差も。保持角を動かしている間は「検査は休止」と出ます）、腱経路の不連続の回数、張力チャタリングの回数、計算速度、モデルのハッシュ。項目にマウスを重ねると説明が出ます。 |
| 記録と書き出し | 時系列の記録の開始・停止、いまのシナリオの保存（YAML）、MuJoCo モデル（MJCF）のダウンロード、シナリオファイルの読み込み。 |
| イベント | 張り付け・取り外し、発散による停止、結節点のレール端到達などの履歴。 |

計算が発散した場合は自動で停止し、画面上部に赤い帯で理由が表示されます。刻み幅を小さくするか剛性を下げて「リセット」してください。

## 同梱シナリオ

`fingersim serve --scenario <id>`、画面の「シナリオ」、または `fingersim run <id>` で使えます。「姿勢の目安」は、読み込んで動きが落ち着いた後の MP / PIP / DIP の角度を整数に丸めたものです（この版の既定パラメータでの値。どのシナリオも物理時間で 6 秒以内に落ち着きます）。

| id | 内容 | 姿勢の目安 |
|---|---|---|
| `01_bare` | 組織なし。重力で振り子のように揺れ続ける出発点 | 揺れ続ける |
| `02_passive_joints` | 関節の粘性と掌側板だけ。揺れが収まり、指は垂れ下がる | 90° / 0° / 0° |
| `03_extensor_mechanism` | 受動組織＋伸展機構（EDC 3 N、内在筋 1 N） | −21° / −4° / 0° |
| `04_full_finger` | カタログの全 15 組織。伸筋と屈筋の釣り合いで姿勢が決まる | 16° / 20° / 4° |
| `05_mallet_finger` | 槌指: 終止腱を 3 mm 延長。DIP の伸展不全 | −20° / 22° / 48° |
| `06_boutonniere` | ボタン穴変形の起点: 中央索と内側索を外した状態 | −20° / 91° / −12° |
| `07_coupling_test` | MP と PIP を 0° に保持した、PIP–DIP 連動の実験用設定 | 0° / 0° / 1° |
| `08_zero_gravity` | 重力を切った全組織モデル | 2° / 24° / 5° |

シナリオは YAML で自作できます。画面の「シナリオを保存 (YAML)」で書き出したものを編集するのが手軽です。

```yaml
name: 終止腱を 5 mm 延長した例
description: 同梱シナリオ 05 をもとに、延長量だけを変えたもの。
tissues:
  - joint_viscosity
  - joint_elasticity
  - volar_plate_mcp
  - volar_plate_pip
  - volar_plate_dip
  - edc
  - central_slip
  - lateral_slip
  - intrinsic
  - medial_slip
  - lateral_band
  - terminal_tendon
  - orl
  - fdp
  - fds
tissue_settings:
  terminal_tendon: {slack_mm: 5.0}        # 自然長を 5 mm 延長（正 = たるみ、負 = 短縮）
muscle_forces: {edc: 8.0, intrinsic: 2.0, fdp: 2.0, fds: 1.0}   # 筋張力の初期値 [N]
initial_pose_deg: {mcp: 0, pip: 20, dip: 20}                    # 初期姿勢（正 = 屈曲）
options:
  timestep: 0.0002                 # 物理の刻み幅 [s]（積分器が auto のときは、これより細かくなることがある）
  gravity: [0.0, 0.0, -9.81]       # +x = 遠位、+z = 背側。既定は掌側（-z）向き
```

このほかに `initial_velocity_deg_s`（初期角速度）、`locked_joints_deg`（保持する関節と角度）、`param_overrides`（寸法や剛性などのパラメータの上書き）、`options.integrator` を指定できます。知らないキーや組織 id が含まれているとエラーになります。同じキーを 2 回書いたファイルや、数の欄に `yes` / `on` や引用符つきの数字を書いたファイルもエラーになります。組織 id の一覧は `fingersim catalog` で確認できます。項目の意味は [docs/model.md](docs/model.md) を参照してください。

## コマンドライン（CLI）

uv の環境では `uv run fingersim ...` の形で実行します（`.venv\Scripts\activate` で仮想環境を有効にしていれば `fingersim ...` だけで動きます）。

```text
usage: fingersim [-h]
                 {fem,serve,run,export-xml,replay,validate,catalog,studio} ...

指背腱膜（指伸展機構）シミュレータ

positional arguments:
  {fem,serve,run,export-xml,replay,validate,catalog,studio}
    fem                 FEBio 4.13 で材料・接触試験と動解析ベンチマークを実行
    serve               サーバを起動（ブラウザ UI 付き）
    run                 画面なしで実行
    export-xml          MuJoCo モデル（MJCF）を書き出す
    replay              記録を再実行して再現性を確認
    validate            物理検証スイートを実行
    catalog             組織カタログと同梱シナリオを表示
    studio              MuJoCo 純正ビューアで開く
```

引数の `scenario` には、同梱シナリオの id（例: `04_full_finger`）か、`.yaml` / `.yml` ファイルのパスを指定します。

終了コードは、どのサブコマンドでも次の意味です。

| 終了コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 実行はできたが、結果が否（`run` で計算が発散して停止した、`replay` で記録と一致しなかった、`validate` に失敗した項目がある） |
| 2 | 引数・入力ファイル・設定の誤り。`エラー: unknown scenario: nope（同梱 id か .yaml ファイルのパスを指定してください）` のように、`エラー:` で始まるメッセージを標準エラーに出します。`serve` が待ち受けを始められなかった場合もこれです |
| 3 | `serve` の実行中に、シミュレーションスレッドが異常終了した |

### `fingersim serve` — サーバを起動する

```text
usage: fingersim serve [-h] [--host HOST] [--port PORT] [--scenario SCENARIO]
                       [--runs-dir RUNS_DIR] [--no-record]
                       [--allowed-hosts ALLOWED_HOSTS] [--frame-hz FRAME_HZ]
                       [--paused] [--exit-on-crash] [--open]
                       [--log-level {critical,error,warning,info,debug,trace}]
```

| オプション | 環境変数 | 既定値 | 意味 |
|---|---|---|---|
| `--host` | — | `127.0.0.1` | 待ち受けるアドレス |
| `--port` | — | `8000` | 待ち受けるポート（1〜65535） |
| `--scenario` | `FINGERSIM_SCENARIO` | `04_full_finger` | 起動時に読み込むシナリオ |
| `--runs-dir` | `FINGERSIM_RUNS_DIR` | `runs` | 実行記録の保存先 |
| `--no-record` | — | — | 実行記録を残さない |
| `--allowed-hosts` | `FINGERSIM_ALLOWED_HOSTS` | （localhost のみ） | 受け付ける Host 名。カンマ区切り。`*.example.com` で下位の名前すべて、`*` で無制限 |
| `--frame-hz` | `FINGERSIM_FRAME_HZ` | `60` | 画面へ送るフレームの上限 [Hz]（0 より大きく 1000 以下） |
| `--paused` | `FINGERSIM_START_PAUSED` | — | 一時停止の状態で始める |
| `--exit-on-crash` | `FINGERSIM_EXIT_ON_CRASH` | — | シミュレーションスレッドが異常終了したら、サーバを終了する（終了コード 3） |
| `--open` | — | — | 起動後にブラウザを開く |
| `--log-level` | — | `info` | uvicorn のログレベル |

- 「環境変数」の列に名前がある項目は、オプションを省くとその環境変数の値を使います。両方を指定したときは、オプションが優先します。`FINGERSIM_START_PAUSED` と `FINGERSIM_EXIT_ON_CRASH` は、`1` などを入れると有効になります（空・`0`・`false`・`no`・`off` は無効）。`FINGERSIM_RUNS_DIR` を空・`none`・`off` にすると、実行記録を残しません。
- 設定の誤りは、起動する前に検査します。存在しないシナリオ、範囲外の `--port` や `--frame-hz`、ファイルを指している `--runs-dir` などは、`エラー: ...` を表示して終了コード 2 で終わります。
- シミュレーションスレッドが異常終了しても、既定ではサーバは動き続けます（`/readyz` が 503 になり、コマンドは 503 で断られます）。`--exit-on-crash` を付けると、そのときにサーバが自分で終了します。どちらの場合も、異常終了していればプロセスの終了コードは 3 です。
- 終了は `Ctrl+C`（Windows では `Ctrl+Break` でも同じ）です。実行記録を閉じてから終了します。

サーバは Host ヘッダを検証します（DNS リバインディング対策）。既定で通るのは `localhost`・`127.0.0.1`・`[::1]` だけで、それ以外の名前や IP アドレスで開くと「Invalid host header」（HTTP 400）になります。別の名前で開く必要があるときだけ、`--allowed-hosts localhost,127.0.0.1,sim.lab.example` のように **すべての** 許可名を並べて指定します（指定すると既定の一覧は置き換わります）。ポート番号は検証の対象外で、一覧には名前だけを書きます（`localhost:8000` のようにポート番号を付けると、起動時にエラーになります）。

### `fingersim run` — 画面なしで実行する

```text
usage: fingersim run [-h] [--duration DURATION] [--out OUT] scenario

positional arguments:
  scenario

options:
  -h, --help           show this help message and exit
  --duration DURATION  物理時間 [s]（0 以上の有限値）
  --out OUT            結果 JSON の出力先（省略で標準出力）
```

指定した物理時間（`--duration`、既定は 3.0 秒。0 以上 86400 以下）だけ進め、最終状態を JSON で出力します。計算が発散して停止した場合は終了コード 1 になります。サーバは起動せず、実行記録も作りません。

```powershell
uv run fingersim run 03_extensor_mechanism --duration 2 --out result.json
```

```json
{
  "scenario": "03 指背腱膜（伸展機構）",
  "time": 2.0,
  "steps": 20000,
  "halted": null,
  "integrator": "RK4",
  "model_hash": "（モデルの SHA-256。16 進 64 桁）",
  "joints_deg": {"mcp": -20.54, "pip": -4.43, "dip": -0.46},
  "tension": {"edc": 3.01, "central_slip": 2.71, "…": "張力が 0 より大きい組織だけ [N]"},
  "energy": {"…": "エネルギー収支"},
  "diag": {"…": "積分器・刻み幅・不連続やチャタリングの回数など"},
  "events": []
}
```

（上は見やすいように桁を丸め、一部を省略しています。`model_hash` はコンパイル済みのモデルと MuJoCo の版から計算するので、同じシナリオでも、パラメータやモデル定義、MuJoCo の版が変わると別の値になります。）

`steps` は、実際に使われた刻み幅で数えたステップ数です。積分器が既定の `auto` のときは通常 RK4 が選ばれ、組織の硬さに応じて、刻み幅がシナリオの指定値（0.2 ms）より自動で細かくなります。この例では 0.1 ms になっているので、2 秒で 20,000 ステップです。実際に使われた積分器と刻み幅は `diag` の `integrator` と `timestep` で確認できます。

### `fingersim export-xml` — MuJoCo モデルを書き出す

```text
usage: fingersim export-xml [-h] [-o OUT] scenario
```

シナリオから組み立てたモデルを MJCF（XML）で出力します。MuJoCo 本体やほかのツールでそのまま読み込めます。

```powershell
uv run fingersim export-xml 04_full_finger -o finger.xml
```

Windows PowerShell 5.1 では `>` でのリダイレクトが UTF-16 で保存されるので、ファイルに保存するときは `-o`（`run` では `--out`）を使ってください。

### `fingersim replay` — 記録を再実行して照合する

```text
usage: fingersim replay [-h] run_dir
```

[実行記録](#実行記録run-ディレクトリと再生)を最初から再実行し、チェックポイントのハッシュが記録と一致するかを確かめます。結果を JSON で表示し、一致すれば終了コード 0、不一致があるか照合できるチェックポイントが 1 つも無ければ 1、記録を読めなければ（フォルダが無い、行が壊れているなど）2 を返します。

### `fingersim validate` — 物理検証スイート

```text
usage: fingersim validate [-h] [--quick] [--json JSON]

options:
  -h, --help   show this help message and exit
  --quick      時間のかかる項目を省く
  --json JSON  結果を JSON で保存
```

モデルと数値計算の検証項目を実行し、項目ごとに `[PASS]` / `[FAIL]` / `[INFO]` を表示して、最後に `20 passed, 0 failed, 3 informational` のような集計を出します（これは `--quick` での結果です）。失敗が 1 つでもあれば終了コード 1 です。`--json` の保存先に書けないときは、検証を始める前にエラーで終わります。検証の内容と結果は [docs/validation.md](docs/validation.md) にまとめています。

### `fingersim catalog` — 組織とシナリオの一覧

```text
usage: fingersim catalog [-h]
```

張り付けられる 15 組織の id と名称、組織プリセット（`bare` / `passive_joints` / `extensor_mechanism` / `full`）、同梱シナリオを表示します。

### `fingersim studio` — MuJoCo 純正ビューアで開く

```text
usage: fingersim studio [-h] scenario
```

モデルを MuJoCo の 3D ビューアで開きます。既定の依存は描画機能を含まない最小構成（`mujoco-core`）で、ビューアに必要なパッケージが入っていません。先に `uv sync --extra studio` で追加してください。入っていない状態で実行すると、その旨を表示して終了コード 2 で終わります。

## HTTP / WebSocket API

画面が使っているのと同じ API を、スクリプトなどから直接使えます。プロトコルの詳細は [docs/architecture.md](docs/architecture.md) を参照してください。

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/healthz` | プロセスが生きているか（常に 200） |
| GET | `/readyz` | シミュレーションスレッドが動いているか（異常終了していれば 503 と、その理由） |
| GET | `/metrics` | Prometheus 形式のメトリクス（`fingersim_*`） |
| GET | `/api/v1/meta` | 版、組織カタログ、プリセット、同梱シナリオ、パラメータの出典、使えるコマンドの一覧 |
| GET | `/api/v1/status` | セッションの状態（一時停止、速度、実時間比、実行記録の場所など） |
| GET | `/api/v1/scene` | いまのモデルの静的な情報（モデルを作り直すたびに `epoch` が進む） |
| GET | `/api/v1/state` | 最新フレーム（時刻、関節角、張力、エネルギー収支、診断） |
| GET | `/api/v1/events?since=N` | 通し番号 N より後のイベント |
| POST | `/api/v1/commands` | コマンドを 1 つ適用する（本文は JSON） |
| GET | `/api/v1/scenario` | いまのシナリオ（`?format=yaml` で YAML） |
| POST | `/api/v1/scenario` | YAML または JSON のシナリオ本文を送って読み込む |
| GET | `/api/v1/model.xml` | いまの MuJoCo モデル（MJCF） |
| GET | `/api/v1/scenarios`、`/api/v1/scenarios/{id}` | 同梱シナリオの一覧と中身 |
| WebSocket | `/api/v1/stream` | フレームの配信とコマンドの受け付け |
| GET | `/api/openapi.json` | OpenAPI 形式のスキーマ |
| GET | `/` | ブラウザ UI |

対話的な API ドキュメントの画面（Swagger UI など）は用意していません（`/api/docs` は 404 です）。スキーマは `/api/openapi.json` を使ってください。

### コマンド

`POST /api/v1/commands` と WebSocket の `cmd` は同じコマンドを受け付けます。コマンドは `type` を持つ JSON オブジェクトで、シミュレーションのステップの境目で、受け取った順に適用されます。

| `type` | 引数 | 内容 |
|---|---|---|
| `attach` / `detach` | `tissue` | 組織を張り付ける／外す |
| `set_tissues` | `tissues`（id の配列） | 組織の集合をまとめて置き換える |
| `set_tissue_setting` | `tissue`, `slack_mm`, `stiffness_scale` | 自然長の上乗せ [mm] と剛性の倍率 |
| `set_muscle_force` | `muscle`（`edc` / `intrinsic` / `fdp` / `fds`）, `force` | 筋の能動張力 [N] |
| `lock_joint` | `joint`（`mcp` / `pip` / `dip`）, `deg`, `rate_deg_s` | 関節を保持する（`deg` を省くと現在の角度）。保持角は指定の角速度（`rate_deg_s`、0.001〜3600°/s、既定 90）で動く。関節と一緒に巻き取られる組織（その関節のドラムを通る索・筋、関節の弾性）が付いた関節では、`deg` は基準姿勢から ±360° 以内に限ります（それより遠い値は拒否されます。関節がすでにその外にあるときは、いまの角度と基準姿勢の間の値は受け付けます）。弦だけが通る関節と、組織の無い関節には、この制限はありません |
| `unlock_joint` | `joint` | 保持を解く |
| `set_joint_torque` | `joint`, `torque` | 外部トルク [N·m]（正 = 屈曲） |
| `set_pose` | `pose_deg`, `zero_velocity` | 姿勢を直接設定する |
| `kick` | `joint`, `deg_s` | 角速度を加える [deg/s] |
| `set_options` | `integrator`, `timestep`, `gravity` | 積分器・刻み幅 [s]・重力 |
| `reset` | — | 時刻 0・初期姿勢に戻す |
| `load_scenario` | `scenario`（JSON オブジェクト） | シナリオを読み込む |
| `pause` / `resume` | — | 一時停止／再開 |
| `step` | `n`（1〜1,000,000。省くと 1） | 一時停止して n ステップだけ進める |
| `set_speed` | `speed`（0.01〜4） | 再生速度（実時間に対する倍率） |
| `start_recording` / `stop_recording` | — | 時系列の記録を開始／停止（`--no-record` で起動したサーバでは、開始はエラーになります） |

最後の 4 行（`pause` 以下）は物理に影響しない制御コマンドで、それ以外が物理を変えるコマンドです。

- 不正なコマンド（知らない `type`、引数の不足、範囲外の値など）には HTTP 400 が返ります（WebSocket では `ok: false` の応答）。本文は `{"detail":"unknown command type: nope"}` のような形です。断られたコマンドは適用されません。
- 256 KiB を超える本文は HTTP 413、シミュレーションスレッドが異常終了している・コマンドの待ち行列が満杯・15 秒待っても適用されない、のいずれかの場合は HTTP 503 です。
- `step` の応答は、進め始める前に返ります。`step` の後ろに送ったコマンドは、n ステップを進め終えた後に適用されるので、`step` → 操作 → `step` → … と続けて送れば、その順に実行されます。ただし、`step` のすぐ後ろに送った `pause` だけは、進行中のコマ送りを打ち切ります（`step` は自分で一時停止の状態にするので、後ろに `pause` を送る必要はありません）。どこまで進んだかは、`/api/v1/status` の `tick` で確かめられます。

PowerShell からの例:

```powershell
# 状態を読む
Invoke-RestMethod http://127.0.0.1:8000/api/v1/status

# FDP（深指屈筋）の張力を 6 N にする
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/commands -ContentType "application/json" -Body '{"type":"set_muscle_force","muscle":"fdp","force":6.0}'

# 最新の関節角
(Invoke-RestMethod http://127.0.0.1:8000/api/v1/state).joints
```

### WebSocket（`/api/v1/stream`）

メッセージはすべて JSON のテキストで、種類は `t` で区別します。

| 向き | `t` | 内容 |
|---|---|---|
| サーバ → クライアント | `hello` | 接続直後に 1 回。プロトコル版（現在 1）、フレームレート、fingersim と MuJoCo の版 |
| サーバ → クライアント | `scene` | モデルの静的な情報。接続時と、モデルを作り直すたびに届く |
| サーバ → クライアント | `frame` | 最新の状態。受け取りが遅いクライアントには古いフレームを飛ばして最新だけを送る。10 秒間まったく受け取らない接続は、サーバが切断する |
| サーバ → クライアント | `events` | 接続した後に起きたイベント。フレームと違って間引かれず、順番どおりに届く（接続する前や切断中のイベントは `GET /api/v1/events?since=N` で取得します） |
| サーバ → クライアント | `ack` | コマンドの結果（`id`, `ok`, `result` または `error`） |
| サーバ → クライアント | `pong` | `ping` への応答 |
| クライアント → サーバ | `cmd` | `{"t": "cmd", "id": 1, "command": {"type": "..."}}` |
| クライアント → サーバ | `ping` | `{"t": "ping", "id": 1}` |

JSON として読めないメッセージや、知らない `t` のメッセージには、`ok: false` の `ack` が返ります（接続は続きます）。1 本の接続で応答待ちにできるコマンドは 256 個までです。

Python からの例（`websockets` は依存パッケージに含まれています）:

```python
import json

from websockets.sync.client import connect

with connect("ws://127.0.0.1:8000/api/v1/stream") as ws:
    # FDP（深指屈筋）の張力を 6 N にする
    ws.send(json.dumps({"t": "cmd", "id": 1, "command": {"type": "set_muscle_force", "muscle": "fdp", "force": 6.0}}))
    for _ in range(300):
        msg = json.loads(ws.recv())
        if msg["t"] == "ack":  # コマンドの結果
            print("ack:", msg)
        elif msg["t"] == "frame":  # 最新の状態（既定で毎秒 60 回まで）
            frame = msg["frame"]
            print(f'{frame["time"]:.3f} s', {j: round(v["deg"], 1) for j, v in frame["joints"].items()})
```

### 接続の制限

- 認証はありません。接続できる人は誰でも操作できます。
- Host ヘッダが許可した名前でない要求は拒否されます（HTTP 400）。
- ブラウザからの書き込み要求と WebSocket 接続は、`Origin` がこのサーバ自身（要求の Host と同じホスト名とポート）か、許可したホスト名のときだけ受け付けます（別のウェブページから勝手に操作されるのを防ぐため。HTTP 403）。`Origin` を送らないクライアント（curl、Python スクリプトなど）はそのまま通ります。
- 1 つのコマンド、およびアップロードするシナリオの大きさは 256 KiB までです。WebSocket では、256 KiB を超えるメッセージに `ok: false` の `ack` を返し、1 MiB を超えるメッセージでは接続を閉じます。

## 実行記録（run ディレクトリ）と再生

サーバを起動するたびに、`--runs-dir`（既定は `runs`）の下に run ディレクトリが 1 つ作られます。名前は `日付-時刻-シナリオ名の英数字部分-シナリオのハッシュ先頭 6 桁` です（同じ名前がすでにあれば、末尾に `-2`、`-3` … が付きます）。

```text
runs/20261224-185605-04-428a19/
    manifest.json      実行環境と版（fingersim / mujoco / numpy / python / OS）、コードの指紋、シナリオとモデルのハッシュ
    scenario.yaml      開始時のシナリオ
    model.xml          開始時の MuJoCo モデル（MJCF）
    commands.jsonl     適用したコマンドと、その時点の通算ステップ数（tick）。断られたコマンドも残ります
    events.jsonl       イベント（張り付け、停止、制御コマンドなど）
    checkpoints.jsonl  10,000 tick ごとと、終了時の、積分状態の SHA-256
    trajectory.jsonl   関節角・張力などの時系列（記録を開始している間だけ）
```

- コマンドとチェックポイントは常に記録されます。サーバを `Ctrl+C` などで正常に終了すると、そのときの状態が最後のチェックポイント（`"final": true` の行）として書かれます。
- 時系列（`trajectory.jsonl`）は、画面の「● 時系列の記録を開始」を押している間だけ記録されます（`start_recording` / `stop_recording` コマンドでも同じです）。物理時間で 100 Hz（10 ms）の間隔で、刻み幅が 0.1 ms なら 100 tick ごとに 1 行です。各行に `tick` と物理時間 `time` が入っています。記録の途中で刻み幅を変えると、そこで間隔が 1 回だけ不揃いになるので、解析では行番号ではなく `time` を使ってください。
- tick は、実際に使われた刻み幅で数えます。刻み幅が 0.2 ms なら 10,000 tick は物理時間の 2 秒、0.1 ms なら 1 秒にあたります（積分器が `auto` のときは、組織を張り付けると刻み幅が自動で細かくなることがあります。実際の値は画面の「診断」に出ます）。
- 一時停止や速度の変更は物理に影響しないので、再生の対象にはなりません（`events.jsonl` には残ります）。
- `manifest.json` には、結果を決めるソースコードの指紋（`code_sha256`）も入ります。記録した後でシミュレータのコードを書き換えると、同じ記録でも状態が一致しなくなることがあります。そのとき `replay` は、`notes` に「シミュレータのコードが記録時と異なります」と書きます（この項目が無い古い記録など、指紋を比べられない場合は、一致しなかったときにその可能性を書きます）。

結果は「シナリオ」と「コマンド列とその適用 tick」だけで決まるので、記録から同じ計算をやり直せます。

```powershell
uv run fingersim replay runs\20261224-185605-04-428a19
```

```json
{
  "run_dir": "runs\\20261224-185605-04-428a19",
  "ok": true,
  "ticks": 81760,
  "commands": 3,
  "checkpoints": 9,
  "mismatches": [],
  "notes": [],
  "verified_tick": 81760,
  "unverified_commands": 0
}
```

（既定のシナリオで起動し、筋の張力を変えるコマンドを 3 回送って、物理時間で 8 秒あまり動かしてから終了した記録の例です。チェックポイントは 10,000 tick ごとの 8 個と、終了時の 1 個です。）

`ok` が `true` なら、すべてのチェックポイントで積分状態がビット単位で一致しています。`verified_tick` は照合できた最後の tick、`unverified_commands` はそれより後にあって照合できなかったコマンドの数です。注意点は次のとおりです。

- ビット単位の一致が保証されるのは、同じコードの fingersim と同じ版の MuJoCo を、同じ CPU アーキテクチャで動かした場合だけです（fingersim の版の番号が同じでも、コードを書き換えていれば一致しないことがあります）。条件が違うときは `notes` にその旨が出ます。
- 正常に終了した記録は、10,000 tick に満たない短いものでも、終了時のチェックポイントで照合されます。コマンドや `scenario.yaml` を書き換えた記録は不一致になります。
- チェックポイントが 1 つも無い記録は、照合できないので `ok: false` になります（`notes` に理由が出ます）。
- サーバを強制終了した場合や、シミュレーションスレッドが異常終了した場合の記録には、終了時のチェックポイントがありません。照合されるのは最後の 10,000 tick ごとのチェックポイントまでで、`ok: true` はそこまでの一致しか意味しません（`verified_tick` がその tick です）。それより後にコマンドがあれば、`unverified_commands` にその数が入り、`notes` に「未検証」と出ます（`ok` は `true` のままです）。コマンドが無ければ何も表示されないので、最後まで照合できたかどうかは、`checkpoints.jsonl` の最後の行に `"final": true` があるかで確かめてください。
- ポートが使用中などで待ち受けを始められなかった起動でも、tick 0 の run ディレクトリが 1 つ残ります。
- `runs/` は Git の管理対象外です。run ディレクトリは自動では消えません。不要になったものはフォルダごと削除してかまいません。

## Docker で動かす

Python や uv を入れずに、コンテナで動かすための `Dockerfile` と `compose.yaml` を同梱しています。イメージは `python:3.12-slim` をもとにしたマルチステージ構成で、`uv.lock` に固定された依存だけを入れ、root 以外のユーザー（UID 10001）で動く定義です。

> **この節の手順は、まだ実際に実行して確かめていません。** イメージのビルドも、コンテナの起動も、この版では一度も行っていません。以下は `Dockerfile` と `compose.yaml` の内容にもとづく説明です。確かめてあるのは、コンテナの中で実行されるのと同じ `fingersim serve` が、同じオプションと環境変数で、Windows の上で説明どおりに動くことだけです。

```powershell
docker compose up -d --build
```

ブラウザで <http://localhost:8000/> を開きます。止めるときは `docker compose down` です（実行記録のボリュームは残ります。記録ごと消すなら `docker compose down -v`）。

Compose を使わない場合:

```powershell
docker build -t fingersim .
docker run --rm -p 127.0.0.1:8000:8000 -v fingersim-data:/data fingersim
```

**必ず `127.0.0.1:` を付けてポートを公開してください。** このサーバに認証は無いので、`-p 8000:8000` のように書くと、同じネットワークにいる誰もがシミュレーションを操作できる状態になります。`compose.yaml` はホストのループバックにだけ公開し、さらにルートファイルシステムを読み取り専用にして、権限（capability）をすべて落としています。

| 設定 | 既定値 | 意味 |
|---|---|---|
| `FINGERSIM_ALLOWED_HOSTS` | `localhost,127.0.0.1` | 受け付ける Host ヘッダ（カンマ区切り）。`fingersim serve` の `--allowed-hosts` に渡されます |
| `FINGERSIM_SCENARIO` | （未設定 = `04_full_finger`） | 起動時に読み込むシナリオ |
| `FINGERSIM_EXIT_ON_CRASH` | Compose では `1`、`docker run` では未設定 | シミュレーションスレッドが異常終了したら、サーバを終了コード 3 で終了する |
| `FINGERSIM_FRAME_HZ` | （未設定 = `60`） | 画面へ送るフレームの上限 [Hz] |
| `FINGERSIM_START_PAUSED` | （未設定） | `1` で、一時停止の状態で始める |
| `FINGERSIM_PORT` | `8000` | ホスト側のポート番号（`compose.yaml` だけで使う変数） |

- 既定値のままで、`http://localhost:<ポート>/` と `http://127.0.0.1:<ポート>/` の両方で開けます（Host ヘッダの検証はポート番号を見ません）。ホスト側のポートを変えるには、`docker run` なら `-p 127.0.0.1:8765:8000`、Compose なら環境変数 `FINGERSIM_PORT=8765` を指定します。
- 別のホスト名で開く必要があるときは、`-e FINGERSIM_ALLOWED_HOSTS=localhost,127.0.0.1,sim.lab.example` のように、その名前を加えた一覧で上書きします。
- `FINGERSIM_PORT` 以外の環境変数は、`fingersim serve` が読むものと同じです（[`fingersim serve`](#fingersim-serve--サーバを起動する) の表を参照。コンテナの外で直接実行するときにも使えます）。コンテナの起動コマンドは、待ち受けアドレス（`0.0.0.0:8000`）と記録先（`/data/runs`）をオプションで固定しているので、`FINGERSIM_RUNS_DIR` はコンテナでは効きません。
- 実行記録はコンテナ内の `/data/runs` に保存されます。`/data` はボリュームなので、上の例では名前付きボリューム（`docker run` の例では `fingersim-data`、Compose では `fingersim_data`）に残ります。MuJoCo が警告を書き出す `MUJOCO_LOG.TXT` も `/data` に置かれます。
- イメージには `/readyz` を調べる HEALTHCHECK が入っています（シミュレーションスレッドが異常終了していると `unhealthy` になります）。状態は `docker ps` の STATUS 欄（`healthy`）で確認できます。
- シミュレーションスレッドが異常終了したときの扱いは、起動のしかたで変わります。Compose では `FINGERSIM_EXIT_ON_CRASH=1` と `restart: unless-stopped` の組み合わせで、サーバが終了し、コンテナが起動し直される設定です（シミュレーションは最初からになります。それまでの実行記録はボリュームに残ります）。`docker run` の例では、サーバは動き続けて `unhealthy` になるだけで、自動では再起動しません。同じ動作にするには `-e FINGERSIM_EXIT_ON_CRASH=1` と `--restart unless-stopped` を付けます（`--rm` とは併用できません）。

サーバ以外のサブコマンドは、コマンドを上書きして実行します。

```powershell
docker run --rm fingersim fingersim catalog
docker run --rm fingersim fingersim run 04_full_finger --duration 2

# コンテナで取った実行記録の一覧と、その再生
docker run --rm -v fingersim-data:/data fingersim ls /data/runs
docker run --rm -v fingersim-data:/data fingersim fingersim replay /data/runs/<run id>
```

## プロジェクトの構成

```text
finger-sim/
├─ pyproject.toml, uv.lock        パッケージ定義と、固定した依存（MuJoCo は mujoco-core==4.2.0 に固定）
├─ Dockerfile, .dockerignore      コンテナイメージ
├─ compose.yaml                   手元で動かすための Compose 定義
├─ .github/workflows/ci.yml       CI（Ubuntu / Windows でのテスト、Docker ビルド）
├─ docs/                          設計・モデル・検証の文書
├─ tests/                         pytest のテスト
├─ runs/                          実行記録（自動生成。Git 管理外）
└─ src/fingersim/
   ├─ cli.py                      コマンドラインの入口
   ├─ fem/                        FEBio の試験片、接触・材料検証、結果再生
   ├─ model/
   │  ├─ params.py                指の寸法・質量・組織の剛性と、その出典
   │  ├─ builder.py               骨格、レール上の結節点、ドラム、経由点、索、筋、関節の保持といった部品
   │  ├─ tissues.py               張り付けられる 15 組織のカタログとプリセット
   │  ├─ scenario.py              シナリオ（組織、調整値、筋張力、初期姿勢、保持する関節、計算の設定）
   │  ├─ build.py                 シナリオ → コンパイル済みの MuJoCo モデル
   │  ├─ kinematics.py            コンパイル済みのモデルから運動学の量を取り出す関数
   │  ├─ stability.py             陽解法の安定性の判定（積分器と刻み幅の自動選択、診断で使う）
   │  └─ text.py                  エラー文に入力された名前を載せるときの共通処理（長さの制限など）
   ├─ sim/
   │  ├─ engine.py                物理を進める本体。コマンドの適用、フレームとシーンの生成
   │  ├─ diagnostics.py           エネルギー収支、経路の不連続、チャタリング、安定余裕などの監視
   │  ├─ recorder.py              実行記録の書き出しと再生
   │  └─ session.py               シミュレーション用スレッド。コマンドのキュー、最新フレーム、イベント
   ├─ server/app.py               FastAPI のアプリ（REST、WebSocket、監視用の口、UI の配信）
   ├─ validation/                 物理検証スイート（fingersim validate）
   ├─ scenarios/*.yaml            同梱シナリオ 8 本
   └─ web/                        ブラウザ UI（index.html, app.js, view.js, plots.js, style.css）
```

## FEBio による材料・接触試験

**[連続型腱鞘を通る屈筋腱と右示指の受動屈曲](docs/fem/ip-sheath-contact.md#動画と3dビューア)** を、保存済みの[動画](docs/fem/measurements/ip-sheath-contact/flexion-thin1.mp4)と[3D ビューア](docs/fem/measurements/ip-sheath-contact/flexion-thin1.html)で確認できます。FEBio の入力形状を使った独立計算の結果です。HTML をダウンロードしてブラウザで開くと、オフラインで腱鞘の透過や視点の変更ができます。

**[総指伸筋の単一入力による PIP・DIP の広域屈伸](docs/fem/ip-rom.md)** では、掌側板と側副靱帯の付着・物性を見直し、21 領域の立体軟組織で PIP 81.10° → −10.22°、DIP 89.12° → −10.12° の運動を求めました。中央索と左右の側索の張力は、共通腱を引く力から求まります。[動画](docs/fem/measurements/ip-palmar/ip-palmar.mp4)・[3D ビューア](docs/fem/measurements/ip-palmar/motion.html)・[時系列 CSV](docs/fem/measurements/ip-palmar/motion.csv)

```powershell
uv run --frozen --extra fem fingersim fem ip-rom reports/fem/ip-palmar --solver wsl-contact --threads 4
```

**[PIP の伸展が DIP にどう伝わるか](docs/fem/ip-restraints.md)** を調べるには、次の対照試験を使います。二関節モデルには DIP の掌側板・左右の側副靱帯と、左右の側索に合流する斜支靱帯を追加しました。切替後は深指屈筋腱と伸筋の荷重を一定に保ち、中節骨に停止する浅指屈筋腱だけを緩めます。斜支靱帯の有無と、浅指屈筋腱を緩めずに保つ場合を含む 4 条件を `analysis/drive.html` で比較できます。

```powershell
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/orl-demo --orl-test --solver wsl-contact --threads 2
```

**[腱張力で PIP と DIP を一緒に動かす](docs/fem/pip-dip.md)** には `pip-drive --dip` を使います。深指屈筋腱は末節骨底の掌側、左右の側索が合流する終止腱は背側に付着します。入力は近位の引張力です。両関節の角度と連動比は指定しません。[接触修正版 R5 の導入](docs/fem/running.md)後、Windows では次のコマンドで通常の屈伸、伸筋低荷重、無荷重、深指屈筋腱の半荷重を比較できます。`analysis/drive.html` に 3D、両関節の角度、屈伸の軌跡、末節骨へのモーメントを表示します。

```powershell
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/ip-demo --dip --compare --solver wsl-contact --threads 4
```

**[掌側板と側副靱帯による過伸展の抑制](docs/fem/pip-restraints.md)** を調べるには `uv run --frozen --extra fem fingersim fem pip-drive reports/fem/extension --extension-test --solver wsl-contact` を実行します。伸筋だけを引き、荷重を保ってから放します。4種類の組織構成を `reports/fem/extension/analysis/drive.html` で比較できます。PIP の回転に角度制限は設けていません。

**[腱張力で PIP を動かす](docs/fem/pip-drive.md)** には、屈筋側と伸筋側を一つのモデルで解く `pip-drive` を使います。中節骨の屈伸角度は自由です。実行後に `reports/fem/drive/analysis/drive.html` を開くと、3D の動きと荷重・角度の履歴を確認できます。下の例は Windows と WSL Ubuntu の接触修正版 R5 を使います。

```powershell
uv run --frozen --extra fem fingersim fem pip-drive reports/fem/drive --compare --solver wsl-contact
```

**[M2 の右示指 PIP 関節](docs/fem/pip.md)** では、CT に基づく平均骨形状に腱と靱帯を配置し、0→90→0° の往復で深指・浅指屈筋腱の滑走と A3 腱鞘の伸びを調べます。[実行手順](docs/fem/running.md#pip)で作る単一の HTML から、3D、横断面・縦断面、材料点の両面接触、張力対照、シェルと立体の比較を確認できます。[局所面圧と中央索の付着部の再検証](docs/fem/pip-refinement.md)では、面内の貫入、腱どうしの接触、支持層の圧縮を調べました。分割や接触係数への依存が残るため、M2 は未達です。

厚みと質量のある弾性シェルについて、同一シェルの両面接触、往復滑走、二本の腱から腱鞘への力の伝達を動解析できます。深側の腱だけを引き、浅側の腱にかかる表裏の力と腱鞘の伸びを観察します。接触試験 F07〜F09 は [FEBio 4.13.0 の専用修正版](docs/fem/running.md)と PARDISO を使用します。既存の対話画面は MuJoCo のままです。

```powershell
uv run --extra fem fingersim fem run F09 --level 1 --variant pull --threads 4 --fields --out reports/fem/pull
uv run --extra fem fingersim fem view reports/fem/pull --out reports/fem/pull.html

# 荷重、腱鞘の剛性、摩擦、接触経路を変えた 12 条件を比較
uv run --extra fem fingersim fem study reports/fem/comparison --fields
```

出力先は新しい名前にします。計算後に `pull.html` または `comparison/study.html` を開きます。試験条件の探索には 320 要素、基準荷重での滑走の照合には [2,000 要素のシェルと 16,000 要素の立体参照解](docs/fem/running.md)を使います。合成試験片の結果で、ヒトの組織の物性値は未同定です。局所圧力と接触面積は未収束です。

[両面接触と腱鞘の検証結果](docs/fem/contact.md)・[実行手順](docs/fem/running.md)・[標準版での初回試験](docs/fem/results.md)

## ドキュメント

- [材料力学解析の設計と採用方針](docs/fem/README.md) — M0・M1 の試験片、M2 の PIP 関節と別 PC での計算
- [docs/engine-survey.md](docs/engine-survey.md) — 物理エンジンと周辺技術の調査（何を選び、何を選ばなかったか）
- [docs/architecture.md](docs/architecture.md) — 全体の構成と接続仕様（スレッドの境界、通信プロトコル）
- [docs/model.md](docs/model.md) — 物理モデルの仕様と根拠（骨格、部品、指背腱膜のネットワーク、パラメータの出典と信頼度）
- [docs/validation.md](docs/validation.md) — 物理検証の項目と結果
- [docs/prototype-comparison.md](docs/prototype-comparison.md) — 紐モデルと布モデルの試作比較

## 開発（テストと CI）

```powershell
uv sync                           # 開発用の依存（pytest, ruff）も入ります
uv run pytest                     # すべてのテスト
uv run pytest -m "not slow"       # 時間のかかるテストを除く
uv run ruff check .               # 静的解析
uv run fingersim validate --quick # 物理検証スイート（時間のかかる項目を省く）
```

広域屈伸を追加した時点の[回帰確認と既知の失敗](docs/fem/HANDOFF.md)を記録しています。WSL Ubuntu では変更前にも再現する 3 件の失敗があり、Windows での Ruff と `fingersim validate --quick` は通過しました。

GitHub Actions の定義（[.github/workflows/ci.yml](.github/workflows/ci.yml)）は、Ubuntu と Windows の Python 3.12 で `uv sync --frozen`、ruff、pytest、`fingersim validate --quick` を実行するものです。プルリクエストでは `slow` のテストを除き、main への push では全テストを実行します。あわせて Docker イメージをビルドし（push はしません）、コンテナを起動して `/healthz` などの応答を確かめます。**このワークフローは、まだ一度も実行されていません**（Ubuntu での動作と Docker イメージは、未確認です）。

依存を変えたときは `uv lock` で `uv.lock` を更新してください。CI は `uv lock --check` で、ロックファイルと `pyproject.toml` の食い違いを検出します。

## 制限事項と安全上の注意

**用途について**

- fingersim は、指の伸展機構の力学を理解し、仮説を試すための研究・教育用ツールです。医療機器ではありません。診断、治療方針の決定、手術計画など、個別の患者に関わる判断には使わないでください。
- 「槌指」「ボタン穴変形」などのシナリオは、組織を延長したり外したりしたときにこのモデルがどう振る舞うかを示すもので、実際の病態を再現すると保証するものではありません。

**モデルについて**

- 指を横から見た矢状面の平面モデルです。扱うのは MP・PIP・DIP の屈伸だけで、内外転や回旋はありません。
- 指 1 本（示指を想定した寸法）のモデルです。橈側と尺側に分かれている内在筋や側索は、それぞれ 1 本にまとめています。
- 関節に可動域制限はなく、骨どうしの接触も計算しません。関節を止めるのは張り付けた組織だけなので、組織を外すと生体ではありえない角度まで回ります。
- パラメータは文献値をもとにしていますが、関節の受動特性、腱膜の集中質量、筋の受動弾性など、裏付けの弱い仮の値も含みます。出典と確からしさは `GET /api/v1/meta` の `provenance` と [docs/model.md](docs/model.md) で確認できます。
- この README に書いた角度や張力は、この版の既定パラメータでの値です。パラメータや版が変われば変わります。

**計算速度について**

- 同梱の既定シナリオ（04 全組織）は、開発機では実時間に届きませんでした。サーバを自走させたときの実時間比は 0.6〜0.8（毎秒 6,100〜7,800 ステップ）でした。これは、ほかの処理で負荷のかかった Windows の開発機 1 台で測った参考値で、機械や負荷によって変わります。
- 実時間に届かないとき、画面の動きは実際より遅くなりますが、計算の結果は変わりません。いまの値は、画面右上の実時間比か、`/api/v1/status` の `realtime_factor` で確かめられます。

**ネットワークについて**

- サーバに認証も暗号化（TLS）もありません。接続できる人は誰でも、組織の付け外し、シナリオの読み込み、記録の開始などを行えます。
- 既定ではこの PC の中（127.0.0.1）でしか待ち受けません。`--host 0.0.0.0` や `--allowed-hosts "*"`、Docker の `-p 8000:8000` のような公開は、信頼できるネットワークの中だけにしてください。インターネットには直接公開しないでください。どうしても共有する場合は、認証付きのリバースプロキシを前に置いてください。

**再現性について**

- 物理エンジンは `mujoco-core==4.2.0` に固定しています。版を変えると結果が変わることがあり、過去の実行記録の再生もビット単位では一致しなくなります。fingersim 自身のコード（積分の手順）を書き換えた場合も同じです。記録の再生が一致するのは、記録したときと同じコードで再生したときです（違うときは `replay` が `notes` で知らせます）。
