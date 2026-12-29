# 貫入を許容する屈曲の診断ツール

[結果と制限](../../docs/fem/ip-penetration.md) ・ [元の形状](../../docs/fem/ip-sheath.md)

- `view.py --febio` は `fingersim fem ip-rom --allow-penetration` の保存された変位と接触記録を読み込む。
- `flex.py` は同一の連続膜モデルから独立に運動を計算する。この結果は補助計算としてのみ出力する。FEBio の収束判定や荷重検証の代用にはできない。
- `check.py` は記録した条件を読み、ひずみエネルギー、仮想仕事、ステップの再現性を検算する。
- `render.cjs` は `view.py` が生成した単体 HTML の全状態を使う。再生時には補間や姿勢の置き換えをしない。

## 独立計算

Ubuntu のリポジトリ直下で実行する例。Python の `fem` 用依存関係に加えて、C++17、Eigen 3、LP64 の PARDISO が必要。検証環境では [接触修正版 R5](../../docs/fem/running.md) に同梱されている線形ソルバを使用した。`EIGEN_DIR` は `Eigen/Dense` があるインクルードディレクトリに合わせる。実行ファイルの格納先は新しい作業ディレクトリを使う。

```sh
lib="$HOME/.local/opt/fingersim/febio-4.13-contact-r5/lib"
export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"
export EIGEN_DIR=${EIGEN_DIR:-/usr/include/eigen3}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
export FINGERSIM_CONTACT_KERNEL="$(mktemp -d)/solid.so"
c++ -std=c++17 -fPIC -shared -O3 -march=native -DNDEBUG -DEIGEN_NO_DEBUG -I"$EIGEN_DIR" tools/penetration/solid.cpp -o "$FINGERSIM_CONTACT_KERNEL" -L"$lib" -lnumcore -lfecore -liomp5
uv run --extra fem --frozen python tools/penetration/flex.py reports/fem/independent --dt-ms 1 --penalty 0.22 --hold-ms 12
uv run --extra fem --frozen python tools/penetration/check.py reports/fem/independent
uv run --extra fem --frozen python tools/penetration/view.py reports/fem/independent
```

`--hold-ms 0` は元の荷重時刻、`--dt-ms 0.5` は刻みの比較。`--predict-after 130 --corrections 10` は130増分後に前進予測と補正を追加する感度試験。予測は過去2状態の未知量から作成し、求解中の目標角や他関節の運動は使わない。

計算の入力形状を `reference.feb` に保存する。補助解法固有の時間刻み・荷重保持・接触計算は `summary.json` と `motion.csv` に含める。`reference.feb` の単独実行は補助計算の再現にはならない。接触の近似やステップ中の補正回数に依存する。残差と要素反転がある状態も追跡できるようすべて出力する。

## 動画

Chrome、Node.js、Playwright Core、FFmpeg を利用する。必要に応じて `PWCORE` と `FFMPEG` で場所を指定する。

```sh
node tools/penetration/render.cjs reports/fem/independent/flexion.html reports/fem/independent.mp4
```

出力された HTML はオフラインで回転・拡大・時刻の選択ができる。数値は各時刻の計測値で、動画の時間はスロー再生。
