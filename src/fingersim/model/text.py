"""エラー文に、入力された名前を載せるときの共通処理。

検査で弾いた値をそのままエラー文に写すと、長い文字列（数万文字の id など）がログ・イベント・HTTP の応答に
そのまま載る。名前は先頭の数個だけを、長さを切って載せる。
"""

from __future__ import annotations

from collections.abc import Iterable

NAME_WIDTH = 40  # 名前 1 つの長さの上限 [文字]
NAME_COUNT = 5  # 並べる名前の数の上限
REASON_COUNT = 20  # 検査で弾かれた理由を並べる数の上限
TEXT_LIMIT = 2000  # エラー文 1 つの長さの上限 [文字]（理由 20 件が収まる長さ）


def plain(text: str) -> str:
    """制御文字（改行、NUL、ESC、文字の向きを変える印など）と、UTF-8 にできない文字（対になっていない
    サロゲート）を ``\\x00`` / ``\\ud800`` の形に書き換える。ログや端末にそのまま出しても崩れない文にする。"""
    if text.isprintable():
        return text
    return "".join(
        ch if ch == " " or ch.isprintable() else f"\\x{ord(ch):02x}" if ord(ch) < 0x100 else f"\\u{ord(ch):04x}"
        for ch in text
    )


def clip(text: str, limit: int = TEXT_LIMIT) -> str:
    """文を、長さに上限のある、UTF-8 にできる文にする（改行などの書式はそのまま残す）。"""
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def brief(name: object, width: int = NAME_WIDTH) -> str:
    """名前を 1 つ、長さを切って返す（文字列でなければ「a non-text value」）。"""
    if not isinstance(name, str):
        return "a non-text value"
    return plain(name if len(name) <= width else name[: width - 1] + "…")


def brief_names(names: Iterable[object], count: int = NAME_COUNT, width: int = NAME_WIDTH) -> str:
    """名前の並びを「a, b, c (+N more)」の形で返す。"""
    items = list(names)
    shown = ", ".join(brief(n, width) for n in items[:count])
    return shown if len(items) <= count else f"{shown} (+{len(items) - count} more)"


def validation_summary(error: Exception, count: int = REASON_COUNT) -> str:
    """検査で弾かれた理由を、入力の値を含めずに 1 行で返す（「項目: 理由; 項目: 理由; ... (N more)」）。

    pydantic の ValidationError をそのまま文字列にすると、入力された値（長い文字列でも）と説明ページの URL が
    何行にもわたって写り込む。どの項目が、なぜ弾かれたかだけを、先頭の数件について伝える。項目名（辞書のキーは
    入力そのもの）と理由（自前の検査の文面は名前を含み得る）も、長さを切って載せる。ValidationError でなければ、
    その文をそのまま長さだけ切って返す。
    """
    errors = getattr(error, "errors", None)
    if not callable(errors):
        return clip(str(error))
    rows = errors(include_input=False, include_url=False, include_context=False)
    parts = [f"{brief('.'.join(str(p) for p in row['loc']) or 'value', 60)}: {plain(clip(str(row['msg']), 200))}" for row in rows[:count]]
    if len(rows) > count:
        parts.append(f"... ({len(rows) - count} more)")
    return "; ".join(parts)
