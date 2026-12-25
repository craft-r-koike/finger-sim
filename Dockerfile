# syntax=docker/dockerfile:1

# fingersim のコンテナイメージ（マルチステージ）。
#
#   builder : uv で uv.lock どおりの仮想環境 /app/.venv を作る（開発用の依存は入れない）
#   runtime : python:3.12-slim に /app/.venv だけを写した実行用イメージ（uv もソースツリーも含まない）
#
# 使い方（詳しくは README.md の「Docker で動かす」）:
#
#   docker build -t fingersim .
#   docker run --rm -p 127.0.0.1:8000:8000 -v fingersim-data:/data fingersim
#   → ブラウザで http://localhost:8000/
#
# このサーバに認証はありません。ポートは必ずホストのループバック（127.0.0.1）にだけ公開してください。

ARG PYTHON_IMAGE=python:3.12-slim
# uv.lock を生成した uv と同じ版に固定する（ロックファイルは revision = 3 の形式）。
ARG UV_VERSION=0.11.26

# COPY --from ではビルド引数を展開できないので、uv の配布イメージに名前を付けておく。
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /uvx /bin/

# UV_COMPILE_BYTECODE  : .pyc を作っておく（実行時はルートを読み取り専用にできる。起動も速い）
# UV_LINK_MODE=copy    : キャッシュマウントは別ファイルシステムなのでハードリンクではなくコピーする
# UV_PYTHON_DOWNLOADS  : ベースイメージの Python を使い、uv に別の Python を取得させない
#                        （runtime と同じ /usr/local/bin/python3.12 を指す仮想環境にするため）
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# 1) 依存パッケージだけを先に入れる。ソースを書き換えてもこの層はキャッシュから再利用される。
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# 2) fingersim 本体を入れる。--no-editable で wheel として site-packages に入るので、
#    runtime には /app/.venv だけを写せばよい（シナリオ YAML とブラウザ UI も wheel に含まれる）。
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="fingersim" \
      org.opencontainers.image.description="指背腱膜（指伸展機構）の力学を MuJoCo 上で再現する単指シミュレータ"

# root では動かさない。UID/GID を固定しておくと、ボリュームやバインドマウントの権限を合わせやすい。
# /data は書き込み先（実行記録 /data/runs と MuJoCo の警告ログ MUJOCO_LOG.TXT）。
RUN groupadd --gid 10001 fingersim \
 && useradd --uid 10001 --gid 10001 --home-dir /data --no-create-home \
            --shell /usr/sbin/nologin fingersim \
 && install -d -o 10001 -g 10001 -m 0755 /data /data/runs

# 仮想環境は root 所有のまま写す（実行ユーザーからはコードを書き換えられない）。
COPY --from=builder /app/.venv /app/.venv

# FINGERSIM_ALLOWED_HOSTS : 受け付ける Host ヘッダ（カンマ区切り。fingersim serve の --allowed-hosts に渡る）。
#     サーバは DNS リバインディング対策として Host ヘッダを検証し、一覧に無い名前には 400 を返す。
#     ポート番号は見ないので、既定値のままで http://localhost:<公開ポート>/ と http://127.0.0.1:<公開ポート>/
#     のどちらでも開ける。別の名前や IP アドレスで開く場合は、その名前を並べて上書きする
#     （例: -e FINGERSIM_ALLOWED_HOSTS=localhost,127.0.0.1,sim.lab.example）。"*" で検証を無効にできるが勧めない。
# FINGERSIM_SCENARIO      : 起動時に読み込むシナリオ（同梱シナリオ id、またはコンテナ内の YAML のパス）。
#     未設定なら fingersim serve の既定（04_full_finger）。
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FINGERSIM_ALLOWED_HOSTS="localhost,127.0.0.1"

# ビルド時の動作確認。どれかが欠けていればここでビルドが失敗する。
#   1 行目: 既定のシナリオを読み込んで物理時間 0.02 秒ぶんだけ進める。シナリオ YAML が wheel に入っていること
#           （無ければ終了コード 2）と、MuJoCo がこのイメージの上で読み込めて計算できることを確かめる。
#           （fingersim catalog はシナリオが 1 本も無くても正常終了するので、この確認には使えない。）
#   2 行目: ブラウザ UI が wheel に入っていること。
RUN fingersim run 04_full_finger --duration 0.02 > /dev/null \
 && python -c "from fingersim.server.app import WEB_DIR; assert (WEB_DIR / 'index.html').is_file(), WEB_DIR"

USER 10001:10001

# 作業ディレクトリを書き込み可能な /data にする。MuJoCo は警告をカレントディレクトリの
# MUJOCO_LOG.TXT に追記するので、ルートを読み取り専用（--read-only）にしても記録が残る。
WORKDIR /data
VOLUME ["/data"]

EXPOSE 8000

# 死活確認: /readyz に 200 が返れば正常。slim イメージには curl が無いので Python の urllib を使う。
# /healthz は HTTP サーバが応答するかぎり 200 を返すので、シミュレーションスレッドが異常終了していても
# 気付けない。/readyz はその場合に 503 を返す（urlopen が例外を出し、終了コード 1 = unhealthy になる）。
# サーバは Host ヘッダを検証するので、FINGERSIM_ALLOWED_HOSTS を上書きしても通るように、
# 許可された名前（ワイルドカードでない最初の項目）を Host ヘッダに入れて送る。
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as u; hs = [x.strip() for x in os.environ.get('FINGERSIM_ALLOWED_HOSTS', '').split(',') if x.strip()]; host = next((x for x in hs if '*' not in x), None) or ('localhost' if not hs or '*' in hs else hs[0].replace('*', 'healthcheck', 1)); u.urlopen(u.Request('http://127.0.0.1:8000/readyz', headers={'Host': host}), timeout=4)"]

# 待ち受けアドレス・ポート・記録先は、環境変数より優先されるコマンドライン引数で固定する。fingersim serve は
# FINGERSIM_SCENARIO / FINGERSIM_ALLOWED_HOSTS / FINGERSIM_FRAME_HZ / FINGERSIM_START_PAUSED /
# FINGERSIM_EXIT_ON_CRASH を自分でも読むが、前の 2 つは空文字列を「未指定」として扱うために、ここで引数にして渡す。
# コンテナの外から届くよう 0.0.0.0 で待ち受ける（どこへ公開するかは docker run -p / compose.yaml 側で決める）。
# exec でシェルを置き換えるので、docker stop の SIGTERM は fingersim に直接届き、実行記録を閉じて終了する。
# 他のサブコマンドは「docker run --rm fingersim fingersim catalog」のようにコマンドを上書きして使う。
CMD ["sh", "-c", "exec fingersim serve --host 0.0.0.0 --port 8000 --runs-dir /data/runs ${FINGERSIM_SCENARIO:+--scenario \"$FINGERSIM_SCENARIO\"} ${FINGERSIM_ALLOWED_HOSTS:+--allowed-hosts \"$FINGERSIM_ALLOWED_HOSTS\"}"]
