# FEBio の両面接触から M2 の PIP 試験へ

2026-12-26（日本時間）。**次の着手点は [P01 と P02](verification.md) のうち、P01 の全付着・指定角度試験。** M0・M1 と接触試験 F07〜F09 は実装済み。M2 の入力生成、解析、検証は未着手。指全体の UI は引き続き MuJoCo を使う。

## 次のスレッドでの開始文

> この作業フォルダの docs/fem/HANDOFF.md と docs/fem/verification.md を読んで、M2 の P01 から実装と検証を進めてください。まず PIP の初期配置・支持・接触面を検査し、全付着条件の小角度試験から往復解析へ進んでください。厚み・質量を持つ弾性シェルの両面接触、動摩擦・滑走、腱の張力が腱鞘の伸びに伝わる仕組みは必須です。実時間性より力学的な再現性を優先し、F09 を回帰試験として維持してください。

## 再開時の確認

この引継ぎメモと同じ版に FEBio の実装、テスト、[検証記録](measurements/README.md)、[専用パッチ](../../tools/febio-4.13-contact.patch)が含まれる。比較に使った実装前の版は `b872c3fba6e04e8210d7cc88a12dbc04acbaf319`。同じ作業フォルダの編集は一度に 1 スレッドとし、既存の変更、試験結果と基準値を保持する。

- **新しいクローン**では `uv sync --frozen --extra fem` で依存関係を準備し、`uv run --frozen --extra fem fingersim fem --help` で CLI を確認する。求解する場合は[導入手順](running.md)に従って FEBio を用意する。
- **この PC で保存済みの解析を使う場合**は元の `finger-sim` フォルダを使う。一次出力、再生用 HTML、ZIP、接続先を含む確認スクリプトは Git 管理外の `reports/` にある。以下はリポジトリ直下の PowerShell 7 で実行でき、FEBio の再求解は不要。

```powershell
git status --short --branch
pwsh -NoProfile -File .\reports\fem\handoff\verify.ps1
# 任意で外部 PC の照合と、保存済みの一次出力からの比較を追加する
pwsh -NoProfile -File .\reports\fem\handoff\verify.ps1 -Remote -Compare
```

`-Compare` はシェルと立体の比較結果を新しい JSON に書き、前回の結果との一致を確認する。**荷重伝達 PASS、局所分布 FAIL が保存済みの結果**。直接 `fem converge` を実行すると終了コードは 1 になる。スクリプトは判定を変えず、同じ結果が再現したかを返す。

## M2 で最初に実装する範囲

1. [力学モデル](mechanics.md)と [既存パラメータ](../../src/fingersim/model/params.py) を照合する。PIP 軸を局所原点、遠位を +x、背側を +z、屈曲軸を +y とする。単位は N・mm・s・t。既存の表示用半径や F09 の材料定数を使う場合は合成試験と明示する。実測形状・材料の同定は未実施。
2. 基節骨を固定し、中節骨を指定角度で回す。骨頭と骨幹の接触面、中央索、左右の側索、三角靱帯、横支靱帯、試験用把持部を配置する。面の向き、付着、初期隙間、線維軸、厚み、正のヤコビアンを検査する。初期状態の面反転や異常な経路を検出する陰性対照を作る。
3. まず 0° で釣り合わせ、近位の共通把持部に合計 1 N を漸増する。全付着の 0→15→0° を最初の動作確認に提案する。正式な P01 は 0→90→0° の往復で指定角度を保存する。無摩擦の準静的条件は比較の起点。その後に動摩擦・滑走と、中央索の停止だけを解除する条件などを独立に検証する。既存シナリオ 06 の組織削除とは条件が違う。
4. 左右各側索の位置、線維伸び、断面張力、骨への合力、接触開始角、保持トルクを往復別に出す。P02 ではメッシュ、角度増分、主面、ペナルティ、局所立体解を比較する。許容値と完了条件は [検証計画の第 2・3 節](verification.md) に従う。失敗したケースや圧力の未収束も残す。

P01 の主対象は PIP の伸展機構。深側腱・浅側腱・腱鞘の伝達経路は F09 で別に検査し続ける。[計画](README.md)上の屈筋・プーリーを含む全指への拡張は M3。動作速度は計測し、力学条件を削る判断には使わない。

## 実装の入口

| 対象 | 読む箇所 |
|---|---|
| 試験の指定と入力生成 | [cli.py](../../src/fingersim/fem/cli.py) の試験選択、[model.py](../../src/fingersim/fem/model.py) の `Case`、`Deck`、`make_deck`。P01 はまだ CLI に登録されていない |
| 表裏と材料の対応 | [contact.py](../../src/fingersim/fem/contact.py) の `double_contact` と `tendon_pair`、[solid.py](../../src/fingersim/fem/solid.py)。F09 固有の形状・支持条件は維持する |
| 求解と結果検査 | [jobs.py](../../src/fingersim/fem/jobs.py) の `prepare`、`execute`、`read_trial`、[worker.py](../../src/fingersim/fem/worker.py)、[xplt.py](../../src/fingersim/fem/xplt.py) |
| 力学量と収束 | [contact_metrics.py](../../src/fingersim/fem/contact_metrics.py)、[convergence.py](../../src/fingersim/fem/convergence.py)。現行の収束比較は F09 専用。PIP では往復の同じ角度と枝を対応させる |
| 再生と試験 | [replay.py](../../src/fingersim/fem/replay.py)、[view.js](../../src/fingersim/fem/viewer/view.js)、[材料試験](../../tests/test_fem.py)、[接触試験](../../tests/test_fem_contact.py) |

## 基準結果と避けたい取り違え

- Windows の WSL Ubuntu に標準 FEBio 4.13.0 と接触修正版 R5 を分離して導入済み。接触試験は `--solver wsl-contact`、MKL PARDISO、4 スレッド。外部 PC の接続先と指定ディレクトリは手元の `verify.ps1` 冒頭の `$target` と `$project`。外部の新規ファイルは指定ディレクトリ内に置き、`solver-contact/run` を使う。既存の `finger-contact/` と `contact-r1/` は保存する。
- [F09 の基準](contact.md)は浅側腱の同一 Q4EAS の上下面、深側腱だけに 0.65 N、両面の摩擦係数 0.08、96 ms。CLI の既定主面は腱鞘。推奨条件には `--pulley-primary tendon --level 4 --variant pull --dt 0.0005 --steps 192` を明示する。全立体の比較には `--solid-layers 8` を追加する。[再計算手順](running.md)に従い、新規出力先を使う。
- 2,000 要素シェルで同時両面接触は最大 117 節点、腱鞘の伸びは 0.07121 mm（1.1665%）、持ち上がりは 0.24168 mm。累積滑走は腱間 0.91892 mm、腱鞘側 0.09436 mm。[節点 1007](measurements/node-1007.csv)と[全時系列](measurements/verified-sliding.csv)を参照。
- 16,000 要素の全立体と 0.5 / 0.25 ms の両方で荷重伝達 13 項目が合格。腱鞘側の面圧指標の曲線差は 55.73 / 56.07% で分布は不合格。主面選択、減衰ゼロ、立体の層数による失敗例がある。[比較記録](measurements/convergence.csv)を参照。正則化動摩擦を使用しており、厳密な静止摩擦・自己接触・人体での妥当性は未検証。
- `reports/fem/contact/` の `index.html` が概要、`resolution/precision.html` の 2 番目が推奨条件、`tendon-sheath.html` が 31 条件の対照。`finger-contact.zip` は M2 着手前の保存版。別フォルダに展開した場合は `START-HERE.md` に従う。今回の引継ぎメモは保存版の作成後に追加した。

## 変更後の回帰確認

```powershell
$env:FEBIO4 = 'wsl'
$env:FEBIO4_CONTACT = 'wsl-contact'
uv lock --check
uv run --frozen --extra fem ruff check .
uv run --frozen --extra fem pytest --tb=short
uv run --frozen --extra fem fingersim validate --quick --json "reports/fem/quick-$([guid]::NewGuid()).json"
```

直前の全体試験は Windows 2,260 件合格、Linux 2,257 件合格・2 件失敗・1 件スキップ。Linux の失敗は深い JSON の拒否理由と MuJoCo の高速回転で、変更前にも同じ結果を確認済み。FEBio 関連は Linux 133 件合格。試験条件は緩めず、新たな失敗と分けて報告する。
