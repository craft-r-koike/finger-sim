# 右示指の屈筋腱鞘と総指伸筋を含む受動屈伸

**[全8部位の短い屈伸・腱の滑走（29.4秒）](measurements/ip-glide/pulse-glide.mp4)** ・ [組み付けから標準荷重・短い屈伸まで（48秒）](measurements/ip-glide/sheath-8.mp4) ・ [2.95 N 条件の操作できる3D画面](measurements/ip-glide/pulse295.html) ・ [角度と滑走の CSV](measurements/ip-glide/slip.csv)

**全8部位の腱鞘で両関節の伸展目標を満たした。深い屈曲は未達。** 腱鞘を先に取り付け、FDP と FDS を通す[標準形状](ip-sheath.md)に、短時間の屈筋負荷と伸筋負荷を与えた。総指伸筋 2.95 N の試験では最大屈曲が PIP 2.20°、DIP 4.56°、180 ms の終了角は PIP −10.03°、DIP −10.02°。標準の長い屈筋負荷では、先に腱と腱鞘の貫入が許容値を超えた。

両関節で屈曲・伸展をともに達成したのは、下記の[二つの案内を使う比較モデル](#二つの案内を使う比較モデル)。この結果を8部位版の可動域には使わない。

## 判定方法

屈曲を正、過伸展を負とする。PIP は基節骨に対する中節骨、DIP は中節骨に対する末節骨の相対回転を、各骨の節点変位から個別に復元した。**目標の絶対値に対する不足を5%まで許容**し、80°以上に対して 76°以上、−10°以下に対して −9.5°以下を到達条件とした。最大屈曲後の伸展を判定し、初めて条件を満たした保存時刻を採用した。時刻間の補間はしていない。

[角度の後処理](../../tools/check-ip-goals.py)と[判定データ](measurements/ip-glide/angles.json)で、元の目標と許容幅つきの目標を並べた。許容幅は目標角の到達判定に限る。既存の過伸展・終端検査、貫入、要素反転、力の釣り合いの基準はそのまま保った。数値誤差や実測との一致が5%以内であるという主張は含まない。

## 全8部位での結果

[組み付け画面](measurements/ip-sheath/assembly.html)で A1・A2・C1・A3・C2・A4・C3・A5 と帯間の薄膜を確認できる。標準荷重と短い負荷3条件は FEBio 入力の Mesh、MeshDomains、MeshData、Material、Rigid、Boundary、Contact 各部がすべて一致した。[入力・再生照合](measurements/ip-glide/sheath-proof.json)にハッシュ、保存数、全表示節点の誤差を記録した。基節骨は固定。中手骨と MCP の自由度はなく、A1 近位は仮の板で支持した。

### 短時間の屈筋負荷での伸展

共通の条件は 17,566 節点、22 領域の軟組織、厚さ方向2層の 7,790 HEX8、43 組の接触。FDP、分岐前の FDS、総指伸筋（EDC）にだけ近位荷重を与えた。24〜49 ms に屈筋の負荷を減らして EDC へ移る。FDP と FDS の最大合力はそれぞれ 0.5632 N、0.1463 N。60 ms 以降は 0.030 N、0.022 N に保ち、EDC は表の荷重を保持した。各条件で試験終了時刻は異なる。

| EDC 荷重 | 関節 | 最大屈曲・時刻 | 初回 −9.5° 以下 | 初回 −10° 以下 | 最大伸展・終了時刻 |
|---|---|---:|---:|---:|---:|
| [2.85 N](measurements/ip-glide/pulse-summary.json) | PIP | 2.23°・36 ms | 99 ms | 未到達 | −9.74°・240 ms |
| | DIP | 4.60°・39 ms | 123 ms | 未到達 | −9.79°・240 ms |
| [2.95 N](measurements/ip-glide/pulse295-summary.json) | PIP | 2.20°・33 ms | 87 ms | 132 ms | −10.03°・180 ms |
| | DIP | 4.56°・39 ms | 111 ms | 165 ms | −10.02°・180 ms |
| [3.30 N](measurements/ip-glide/pulse33-summary.json) | PIP | 2.13°・33 ms | 72 ms | 78 ms | −11.03°・210 ms |
| | DIP | 4.42°・39 ms | 93 ms | 102 ms | −10.83°・210 ms |

全条件が正常終了した。各試験で可動域以外の検査は通過し、76°屈曲に届かないため全体判定は `rejected`。各保存状態の軟組織の要素内部についても体積写像の下界は正だった。[2.85 N](measurements/ip-glide/pulse-volume.json) ・ [2.95 N](measurements/ip-glide/pulse295-volume.json) ・ [3.30 N](measurements/ip-glide/pulse33-volume.json)

**滑走と変形の読み方**　2.95 N では FDS 共通部と FDP の累積滑走が 1.008 mm、橈側束と FDP が 1.379 mm、尺側束と FDP が 1.379 mm。接触時の相対移動を法線荷重で平均し、各増分で積算した。終了時の掌側板の尺側縁は PIP が初期長から +14.05%、DIP が +11.43%。板の同じ節点列で測った長さであり、局所最大ひずみとは区別する。

**短い負荷3条件では、腱と腱鞘の接触法線荷重は全8部位と薄膜で 0 N。** 鞘は骨や掌側板の動きに伴って変形した。今回観測した腱同士の滑走や掌側板の伸長から、深屈曲時に腱鞘が腱を押さえる効果までは検証できない。

### 標準荷重での屈曲と停止箇所

- [標準形状の記録](measurements/ip-glide/standard-summary.json)では 37.875 ms に A5 遠位端と FDP が初めて貫入基準 0.004 mm を超過。1つ前の保存時刻 36.75 ms の角度は PIP 3.75°、DIP 6.29°。85.084 ms まで保存後、次の増分で求解不能となった。[診断用の時系列](measurements/ip-glide/standard.csv)と動画には超過後の値も明示して残した。
- [出口と関節部を広げた試験](measurements/ip-glide/flared-summary.json)では FDP 端も丸めた。最初の貫入超過は 48 ms、PIP 掌側板との重なりは 63 ms に検出した。94.5 ms で最初に腱鞘要素の角の体積比が負になった。部位は PIP 掌側板の橈側縁に接合する薄膜。反転を確認して試行を手動で停止し、保存済み44状態のうち反転前の38状態だけを[診断用 CSV](measurements/ip-glide/flared.csv)に出力した。標準形状の動画にこの変更は含めていない。

次の検証箇所は A5 の自由縁での接触の解像度と、PIP 掌側板の可動翼から C2 側へ続く薄膜の折れ込み。単に内腔を広げても、両者を同時には解決できなかった。

## 二つの案内を使う比較モデル

[比較動画（46秒）](measurements/ip-glide/two-guides.mp4) ・ [3D 画面](measurements/ip-glide/two-guides.html) ・ [時系列 CSV](measurements/ip-glide/two-guides.csv) ・ [計算条件と全検査](measurements/ip-glide/two-guides-summary.json)

[従来の近位と中節の案内](ip-rom.md)を用い、FDS の近位を一続きの立体に延ばして橈尺の両束と全厚で節点を共有した。従来の FDS 把持断面では左右・背掌方向のみを案内し、長軸方向は自由。FDS の二束には個別に荷重を与えない。両束の軸力は計算上ほぼ等しく、左右差の最大は約 2.1 × 10⁻¹² N。EDC は共通把持部に1入力で、中央索と両側索に節点を介して張力を伝えた。

| 関節 | 76° 到達 | 80° 到達 | 最大屈曲 | −9.5° 到達 | −10° 到達 | 最大伸展・終了 |
|---|---:|---:|---:|---:|---:|---:|
| PIP | 150 ms | 159 ms | 81.13°・168 ms | 432 ms | 450 ms | −10.22°・600 ms |
| DIP | 129 ms | 135 ms | 89.13°・165 ms | 462 ms | 492 ms | −10.12°・600 ms |

22 領域の 4,826 HEX8。FDP 1.28 N、FDS 合計 0.33 N、EDC 2.85 N が各最大荷重。EDC 一定の 195 ms と 381 ms を比べると、中央索の分岐軸力は 2.833 → 1.723 N、両側索合計は 0.017 → 1.126 N。分岐の力は各組織の変形と材料則から計算した。接触力と慣性も含めた長軸方向の収支誤差は最大で EDC 1.43 × 10⁻⁵ N、FDS 1.22 × 10⁻⁵ N。累積滑走は FDP と近位案内 36.20 mm、終止腱と中節骨 9.68 mm。全107検査と[体積写像の検査](measurements/ip-glide/two-guides-volume.json)に合格した。

## 再現と動画の検算

FEBio 4.13.0 接触修正版 R5、PARDISO、4スレッド、基本刻み 3 ms。軟組織の変形と角度は保存状態から読み、動画には全保存状態を少なくとも1フレームずつ使った。基準角への追従、関節駆動トルク、関節間の連動比、張力分配比、姿勢の補間は使用していない。DIP 拡大図のみ中節骨を基準とする。[表示の照合](measurements/ip-glide/sheath-proof.json)で、2.95 N の表示節点延べ 903,402 点の各座標と保存値との差は最大 0.002 mm。[比較モデルの照合](measurements/ip-glide/two-guides-replay.json)では延べ 2,283,495 点で最大 0.001 mm。これは表示用の量子化誤差。

各コマンドには新しい出力先を使う。可動域未達の試行と途中停止した試行は終了コード 1。集計をやり直す場合は試行先と `--collect-only` を指定する。動画には Chrome、Playwright Core、Node.js、FFmpeg を使う。環境変数 `PWCORE` と `FFMPEG` で場所を指定できる。

```powershell
uv run --frozen --extra fem fingersim fem ip-rom reports/fem/eight-held --sheath full --solver wsl-contact --threads 4
uv run --frozen --extra fem fingersim fem ip-rom reports/fem/eight-short --sheath full --loading pulse --duration 0.24 --steps 80 --solver wsl-contact --threads 4 --fields
uv run --frozen --extra fem fingersim fem ip-rom reports/fem/eight-295 --sheath full --loading pulse --duration 0.18 --steps 60 --extensor 2.95 --solver wsl-contact --threads 4 --fields
uv run --frozen --extra fem python tools/check-ip-volume.py reports/fem/eight-295
uv run --frozen --extra fem python tools/check-ip-goals.py reports/fem/eight-295 --percent 5
node tools/render-ip-sheath-diagnostic.cjs --pulse-only reports/fem/eight-295 reports/fem/pulse-glide.mp4
node tools/render-ip-sheath-diagnostic.cjs reports/fem/eight-held reports/fem/eight-short reports/fem/sheath-8.mp4

uv run --frozen --extra fem fingersim fem ip-rom reports/fem/guide-pair --sheath branch --solver wsl-contact --threads 4 --fields
uv run --frozen --extra fem python tools/check-ip-replay.py reports/fem/guide-pair
node tools/render-ip-rom.cjs reports/fem/guide-pair/analysis/motion.html reports/fem/two-guides.mp4 --glide
```

3.30 N の比較は `--extensor 3.30 --duration 0.21 --steps 70`、出口拡張の比較は標準荷重に `--sheath-section flared` を加える。骨形状の出典とライセンスは[モデルの説明](../../src/fingersim/fem/pip/data/README.md)を参照。
