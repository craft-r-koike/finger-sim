# 連続した8部位の腱鞘で貫入を許容した屈曲試験

[80° を通過した補助計算の動画](measurements/ip-penetration/independent.mp4) ・ [同じ計算の3D再生](measurements/ip-penetration/independent.html) ・ [FEBio本体の動画](measurements/ip-penetration/febio.mp4) ・ [FEBio本体の3D再生](measurements/ip-penetration/febio.html)

分節型を棄却し、[連続膜の元の組み付け](ip-sheath.md)に戻した。**FEBio本体は 111.785 ms まで収束し、PIP 43.96°、DIP 61.23°。同じメッシュを使う別の積分では 160 ms に両方が 80° 以上になった。** どちらにも要素角の反転がある。補助計算は力の残差も大きいため、以下は運動と接触の診断用に限る。

![各計算で独立に計測した屈曲角と到達時刻](measurements/ip-penetration/angles.svg)

## 復元した範囲

A1・A2・C1・A3・C2・A4・C3・A5 と帯間の薄膜は、分節前の一続きの HEX8。骨、掌側板、腱の経路、支持点、材料、線維方向、層数を復元した。PIP 側は左右各5点、DIP 側は左右各2点で掌側板と直接節点を共有する。元の構成どおり MCP 側は基節骨で受ける仮の掌側板を使用し、MCP 関節の自由度は追加していない。

- 通常条件を再生成し、保存していた分節前の FEBio 入力とバイト単位で照合した。[付着点・内腔と組み付け順](measurements/ip-sheath/registration.json)も一致した。
- 通常条件、今回の FEBio 入力、別積分の参照モデルで、Mesh、MeshDomains、MeshData、Material、Boundary、Rigid、Loads の内容が一致した。[照合記録](measurements/ip-penetration/model-comparison.json)
- 全体 17,566 節点、15,597 要素。このうち軟部組織は厚さ方向2層、22領域の 7,790 HEX8。空の鞘を先に組み、FDP、分岐前の FDS とその両束の順に配置した。

## 1. FEBio 4.13.0 接触修正版 R5

[全49状態の CSV](measurements/ip-penetration/febio-partial.csv) ・ [求解ログの集計と検査結果](measurements/ip-penetration/febio-summary.json) ・ [再生照合](measurements/ip-penetration/febio-movie.json)

`--allow-penetration` は通常条件から独立した診断用の選択肢。屈曲を調べるため最初の 180 ms、基本 60 増分を設定した。接触対を残し、鞘と FDP、FDS 共通部、橈側束、尺側束の4対だけ、接触ペナルティを 42 から 0.04 N/mm³ にした。ほかの接触面と元の荷重履歴は維持した。FDP 最大 1.28 N、分岐前の FDS 最大 0.33 N。総指伸筋は共通把持部から牽引した。骨の回転自由度に目標角やトルクを与えず、関節間の連動比や筋腱内の張力分配比は指定していない。

36 ms に接触積分点の貫入量が従来の上限 0.004 mm を超えた後も計算した。最大貫入は 111 ms の 1.194 mm。105 ms から鞘の一部に要素角の反転を認めた。面の内外を一意に判定できない時刻ではその組の幾何学的な深さを欠測とし、積分点の貫入量と骨の運動を維持した。

**最後の保存時刻は 111.785 ms。** 次の 111.82 ms の増分で数値が非有限となり、自動再試行を使い切って FEBio が終了した。動画には収束ログに対応する49状態すべてを収録し、貫入や局所反転を境に切り捨てていない。実行状態は `failed` のまま記録した。この試行の後に別積分の状態をつぎ足していない。

補助的に[質量比例減衰](https://febiosoftware.github.io/febio-docs/features/features/solid_load_mass_damping/)と[粘性材料](https://febiosoftware.github.io/febio-docs/features/features/solid_material_newtonian_viscous_solid/)をそれぞれ試した。いずれも時間刻みが非常に小さくなり、再試行が繰り返されたため、前者は約 67 ms、後者は約 100 ms で比較試験を終了した。これらは採用した動画に含まない。

## 2. 独立した積分による診断

[181状態の CSV](measurements/ip-penetration/independent-motion.csv) ・ [角度・貫入・残差](measurements/ip-penetration/independent-summary.json) ・ [数値実装の検算](measurements/ip-penetration/independent-numerical-check.json) ・ [再生照合](measurements/ip-penetration/independent-movie.json)

同じ初期条件から 0〜180 ms を独立に計算した。全自由節点、伸筋把持部、PIP・DIP の回転を未知量とし、骨に付着した節点の変位は剛体運動から求めた。角度は計算後に中節骨と末節骨の節点から再測定した。保存点の姿勢に補間や角度補正は行っていない。

- 基質と二方向の引張線維の応力およびエネルギーを、元の HEX8 の8積分点で評価した。質量を節点に集中させ、DIP 回転軸は中節骨に厳密に追従させた。関節の受動減衰は PIP 1.31、DIP 0.49 N·mm·s/rad。1 ms ごとに後退差分で増分を解き、正の曲率を使った探索方向で最大4回修正した。
- 接触は面中心1点の近似。腱側から変形後の鞘内面に最近接投影し、押し込みに対して 0.22 N/mm³ の反力を与えた。反力は相手面の節点にも戻した。腱同士は 5、ほかの軟組織は 15、骨との接触は 25 N/mm³ とした。貫入の深さと法線荷重はこの離散化による値であり、FEBio 本体の積分点の値と直接比較できない。
- 元の荷重のままでは [PIP 77.48°、DIP 86.73°](measurements/ip-penetration/bearing-comparison.json) までだった。最大荷重の大きさは維持し、132 ms 時点の荷重を 12 ms 余分に保持して屈筋を緩める時刻と伸筋を強く引く時刻を遅らせた。変更は時間のみで決まり、試行中の角度で切り替えていない。

| 関節 | 初めて 76° 以上 | 初めて 80° 以上 | 最大屈曲と時刻 |
|---|---:|---:|---:|
| PIP | 155 ms | 160 ms | 87.66°・180 ms |
| DIP | 133 ms | 140 ms | 88.98°・173 ms |

160 ms で PIP 80.47°、DIP 87.87°。最大貫入は 119 ms の 1.266 mm。両関節とも 160〜180 ms の保存点で 80° 以上だった。76° は前回の5%の許容幅による判定値で、解法の誤差を保証する値ではない。

**精度上の制限**　鞘は 104 ms、PIP 掌側板は 118 ms から少なくとも一度、要素角の体積比が負になった。積分点の体積比の最小値は 0.146。全保存状態で再計算した最大残差は自由節点成分 0.582 N、PIP 5.608 N·mm、DIP 0.207 N·mm。力の釣り合いに関する通常の合格を主張できない。線維荷重、圧力、組織強度の定量評価には使えない。

130 ms 以降に予測と最大10回の修正を用いた[別の条件](measurements/ip-penetration/long-comparison.json)は PIP 88.80°、DIP 89.04°。最大節点残差は 2.63 N で、補正回数の増加は収束の保証にならなかった。検算した4増分では独立に再計算したひずみエネルギーの最大差は 3.1 × 10⁻¹⁴ N·mm、保存変位から再実行した次の状態との差は最大 5.6 × 10⁻¹² mm。これは計算の再現性に関する確認である。

### 時間刻みの比較

同じ荷重条件で[時間刻みを0.5 msに半減](measurements/ip-penetration/half-summary.json)した。両関節が同時に80°以上になった最初の時刻は 158.5 ms。共通する181時刻での角度差の最大値は PIP 1.23°、DIP 0.25°。局所反転や不釣り合いが残るので、二つの刻みで似た姿勢が得られたことと力学的な収束は分けて考える。

| 時間刻み | 保存状態 | PIP 最大屈曲 | DIP 最大屈曲 | 初めて同時に80°以上 |
|---|---:|---:|---:|---:|
| 1 ms | 181 | 87.66°・180 ms | 88.98°・173 ms | 160 ms |
| 0.5 ms | 361 | 88.87°・180 ms | 88.98°・173.5 ms | 158.5 ms |

0.5 ms の[全時系列](measurements/ip-penetration/half-motion.csv)では、最大貫入は 1.444 mm、最大節点残差は 2.932 N、鞘の最小要素角体積比は −1.445 だった。角度の差は小さくても、局所的な力と形状の誤差が小さくなったとはいえない。

## 再現手順

通常のモデル生成は従来どおり `--sheath full`。診断用には新規ディレクトリを指定する。下記の FEBio 試験は途中終了すると終了コード 1 を返し、保存できた全状態を `analysis/partial.csv` と `partial.html` に記録する。

```powershell
uv run --frozen --extra fem fingersim fem ip-rom reports/fem/penetration-native --allow-penetration 0.04 --solver wsl-contact --threads 4 --fields
uv run --frozen --extra fem python tools/penetration/view.py reports/fem/penetration-native --febio
node tools/penetration/render.cjs reports/fem/penetration-native/flexion.html reports/fem/penetration-native.mp4
```

独立計算のビルドと実行には [tools/penetration](../../tools/penetration/README.md) を参照。動画の再生用メッシュの座標と保存変位を全表示節点で照合した。座標表示の丸めによる最大差は 0.002 mm。骨の形状とライセンスは[骨モデルの説明](../../src/fingersim/fem/pip/data/README.md)を参照。
