"""検証画面から参照する資料だけを集め、展開後にローカルで開ける ZIP を検査する。"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

PAGE = '<script type="application/json" id="data">'
HEADER = "PIP-M2"
README = """PIP 関節の有限要素解析　M2 再検証

ファイルをすべて展開し、同じフォルダの index.html をブラウザで開いてください。
「立体を動かす」を含む版では骨、屈筋腱、A3、中央索を観察できます。
面圧の比較では接触対を選び、屈曲と伸展の同じ角度を分けて読みます。
各試験の数値と判定は対応する CSV と p02.json にあります。
文献などの外部リンクを除き、閲覧にサーバーやネットワークは不要です。
SHA256SUMS はこのフォルダ内の相対パスを使います。

これは計算結果の閲覧資料です。求解の一次出力は含みません。
M2 の全条件は未達です。単独検査に合格した計算でも、細分や接触条件を
変えたときに局所の面圧や付着部の変形が大きく変わるものがあります。
入力の異なる切り出し・材料の対照を P02 の代用にしないでください。
組織の位置・形状・物性と荷重には仮定があり、生体での妥当性は未確認です。

骨形状は Munyebvu et al. (2024), OpenHands の示指を使用。
https://doi.org/10.1007/s10439-024-03560-7
https://github.com/abel-research/OpenHands/tree/576d5908a453a51f26999f6ec6ecbfb3fba97ee6
末節骨を除外し、重複頂点を統合して座標を変換。改変した骨データは CC BY-SA 4.0。
https://creativecommons.org/licenses/by-sa/4.0/
"""


class Links(HTMLParser):
    """大きな埋め込みデータやインラインスクリプトは対象外。"""

    def __init__(self):
        super().__init__()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        if tag == "base":
            raise ValueError("基準 URL を指定した画面には対応していません")
        for key, url in attrs:
            if key not in {"href", "src", "poster"} or not url or url.startswith(("#", "data:")):
                continue
            if tag == "a" and key == "href" and urlsplit(url).scheme == "https":
                continue
            self.targets.add(url)


def resolve(root, parent, url):
    parsed = urlsplit(url)
    name = unquote(parsed.path, errors="strict")
    if (
        parsed.netloc
        or parsed.scheme
        or not name
        or name.startswith("/")
        or any(c in name for c in "\\:\n\r\t\0")
        or ".." in name.split("/")
    ):
        raise ValueError(f"配布先内の相対参照が必要です {url!r}")
    path = parent / name
    if path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError(f"別の場所を参照しています {name}")
    if (
        not path.is_file()
        or not path.stat().st_size
        or path.suffix not in {".html", ".csv", ".json", ".js", ".css", ".png", ".svg"}
    ):
        raise ValueError(f"配布対象でないファイルです {name}")
    return path


def documents(index):
    """一覧の埋め込みリンクと、各ページから参照するローカルファイルをたどる。"""
    root = index.parent.resolve()
    first = resolve(root, root, index.name)
    pending = [first]
    found = {}
    while pending:
        page = pending.pop()
        rel = page.relative_to(root).as_posix()
        if rel in found:
            continue
        found[rel] = page
        if page.suffix != ".html":
            continue
        parser = Links()
        source = page.read_text(encoding="utf-8")
        parser.feed(source)
        parser.close()
        if page == first:
            _, mark, text = source.partition(PAGE)
            if not mark:
                raise ValueError("PIP 検証の一覧が必要です")
            data = json.loads(text.split("</script>", 1)[0])
            parser.targets.update(r["url"] for r in data["guides"])
            for row in data["studies"]:
                parser.targets.update(row["links"].values())
            del text, data
        pending.extend(resolve(root, page.parent, url) for url in parser.targets)
        del parser, source
    del found[first.name]
    if "index.html" in found:
        raise ValueError("入口の名前が既存ファイルと重複します")
    found["index.html"] = first
    if len({k.casefold() for k in found}) != len(found):
        raise ValueError("大文字と小文字だけの違いがあります")
    return found


def checksum(f):
    return hashlib.file_digest(f, "sha256").hexdigest()


def pack(index, out):
    if out.exists():
        raise FileExistsError(out)
    files = documents(index)
    sums = {"START-HERE.txt": hashlib.sha256(README.encode()).hexdigest()}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        draft = Path(tmp) / "bundle.zip"
        with zipfile.ZipFile(draft, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr(HEADER + "/START-HERE.txt", README.encode())
            for name, path in sorted(files.items()):
                with path.open("rb") as f:
                    sums[name] = checksum(f)
                z.write(path, HEADER + "/" + name)
            manifest = "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())).encode()
            z.writestr(HEADER + "/SHA256SUMS", manifest)
        with zipfile.ZipFile(draft) as z:
            if len(z.namelist()) != len(sums) + 1 or z.read(HEADER + "/SHA256SUMS") != manifest:
                raise ValueError("配布ファイル一覧が不一致です")
            for k, value in sums.items():
                with z.open(HEADER + "/" + k) as f:
                    if checksum(f) != value:
                        raise ValueError(f"展開後の内容が異なります {k}")
        out.hardlink_to(draft)
    return len(sums) + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    count = pack(a.index, a.out)
    print(count, "files", a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
