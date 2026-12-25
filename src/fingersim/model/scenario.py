"""シナリオ: モデルを一意に決める宣言的な記述（YAML / JSON で保存・再現できる）。"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .text import brief, brief_names, plain
from .tissues import CATALOG_BY_ID, PRESETS, canonical_tissues

JointName = Literal["mcp", "pip", "dip"]
IntegratorChoice = Literal["auto", "RK4", "discrete", "implicitfast", "Euler"]
# 数の欄は数（整数か小数）だけを受け付ける。真偽値（true → 1.0）や数字の文字列（"5" → 5.0）を数に読み替えない
# （コマンドの引数と同じ扱い。YAML の yes / on は真偽値なので、書き損じが 1.0 として通ってしまう）。
Number = Annotated[float, Field(strict=True)]
# 読み込んだ文書が持てる値の数の上限（別名「*a」は、参照されるたびに数える）。同梱シナリオは 100 個に満たない。
# 1 つの配列に別名を付けて何千回も参照する文書は、数十 kB でも検査の段階で数千万個の値に膨らむので、先に断る。
MAX_SCENARIO_VALUES = 10_000


class TissueSetting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slack_mm: Number = Field(0.0, ge=-10.0, le=30.0, description="自然長の上乗せ [mm]（正 = 延長）")
    # 下限は、剛性が実質 0 になって張力の計算が意味を失う（0/0）のを防ぐためのゆるい値。画面のつまみは 0.1〜10 倍
    stiffness_scale: Number = Field(1.0, ge=1.0e-3, le=100.0, description="剛性の倍率")


class SimOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    integrator: IntegratorChoice = "auto"
    timestep: Number = Field(2.0e-4, ge=1.0e-6, le=5.0e-3, description="物理刻み幅 [s]")
    gravity: tuple[Number, Number, Number] = (0.0, 0.0, -9.81)

    @field_validator("gravity", mode="before")
    @classmethod
    def _ordered_gravity(cls, v):
        if not isinstance(v, list | tuple):  # 集合は順序を持たない（{2, 1, 0} が (0, 1, 2) になる）
            raise ValueError("gravity must be a list of 3 numbers")
        return v

    @field_validator("gravity")
    @classmethod
    def _finite_gravity(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if not all(math.isfinite(x) and abs(x) <= 1.0e3 for x in v):
            raise ValueError("gravity components must be finite and within ±1000 m/s^2")
        return v


class _ScenarioLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):  # libyaml があれば使う（速い）
    """シナリオ用の YAML ローダ。SafeLoader（任意のオブジェクトを作らない安全なローダ）との違いは 2 つ。

    * 同じキーを 2 回書いた文書を受け付けない（PyYAML は黙って後のものを採るので、書き損じに気付けない）。
    * 数の読み方を YAML 1.2 に合わせる。PyYAML（YAML 1.1）は ``1:30`` を 60 進法の 90、``010`` を 8 進法の 8 と読む。
      ここでは ``1:30`` は文字列（数の欄では検査で落ちる）、``010`` は 10、``1e-4`` は数として読む。
    """


def _construct_mapping(loader: _ScenarioLoader, node: yaml.MappingNode) -> dict:
    if not isinstance(node, yaml.MappingNode):  # 「!!map [a, b]」のように、マッピングでない値に付けたタグ
        raise yaml.constructor.ConstructorError(None, None, "expected a mapping", node.start_mark)
    seen = set()
    merges = 0
    for key_node, _ in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":  # 「<<: *別名」の取り込みは、下の construct_mapping が展開する
            merges += 1
            if merges > 1:  # 2 つ書くと PyYAML は後のものだけを採る。複数を取り込むなら「<<: [*a, *b]」と書く
                raise yaml.constructor.ConstructorError(None, None, "found duplicate key '<<'", key_node.start_mark)
            continue
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
            seen.add(key)
        except TypeError:  # 辞書のキーにできない値（配列など）。下の construct_mapping が同じ理由で断る
            continue
        if duplicate:
            raise yaml.constructor.ConstructorError(None, None, f"found duplicate key {str(key)[:40]!r}", key_node.start_mark)
    return loader.construct_mapping(node, deep=True)


_INT_TAG, _FLOAT_TAG = "tag:yaml.org,2002:int", "tag:yaml.org,2002:float"
_INT_PATTERN = re.compile(r"^[-+]?[0-9]+$")
_FLOAT_PATTERN = re.compile(r"^(?:[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|[-+]?[0-9]+[eE][-+]?[0-9]+"
                            r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$")
_ScenarioLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
_ScenarioLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag not in (_INT_TAG, _FLOAT_TAG)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_ScenarioLoader.add_implicit_resolver(_INT_TAG, _INT_PATTERN, list("-+0123456789"))
_ScenarioLoader.add_implicit_resolver(_FLOAT_TAG, _FLOAT_PATTERN, list("-+0123456789."))


class _ScenarioDumper(yaml.SafeDumper):
    """シナリオを書き出すときの YAML ダンパ。上のローダが数として読む文字列（``1e5``、``08`` など）を引用符で囲む。

    PyYAML の既定（YAML 1.1）は、こうした文字列を数に見えないものとして引用符なしで書く。それを上のローダで
    読み戻すと数になり、名前が ``1e5`` のシナリオは書き出したものを読み込めなくなる（記録の再生もできなくなる）。
    YAML 1.1 で数や真偽値に見える文字列（``yes``、``0x10``、``1:30``）は、これまでどおり引用符で囲む。
    """


def _represent_str(dumper: _ScenarioDumper, value: str) -> yaml.ScalarNode:
    # NEL（U+0085）と行・段落の区切り（U+2028 / U+2029）は YAML では改行の一種で、引用符なしや一重引用符で書くと
    # 読み戻すときに空白へ畳まれる。二重引用符で書けば \N / \L / \P と書かれて、元の文字に戻る
    style = '"' if any(ch in value for ch in "\x85\u2028\u2029") else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_ScenarioDumper.add_representer(str, _represent_str)
_ScenarioDumper.yaml_implicit_resolvers = {first: list(resolvers) for first, resolvers in yaml.SafeDumper.yaml_implicit_resolvers.items()}
_ScenarioDumper.add_implicit_resolver(_INT_TAG, _INT_PATTERN, list("-+0123456789"))
_ScenarioDumper.add_implicit_resolver(_FLOAT_TAG, _FLOAT_PATTERN, list("-+0123456789."))


def _construct_int(loader: _ScenarioLoader, node: yaml.ScalarNode) -> int:
    text = str(loader.construct_scalar(node))
    if not _INT_PATTERN.match(text) or len(text) > 400:  # 「!!int abc」や、何千桁もある数
        raise yaml.constructor.ConstructorError(None, None, "expected an integer", node.start_mark)
    return int(text)  # 10 進数だけ（先頭の 0 は 8 進法の印にしない）


def _construct_float(loader: _ScenarioLoader, node: yaml.ScalarNode) -> float:
    text = str(loader.construct_scalar(node))
    if not (_FLOAT_PATTERN.match(text) or _INT_PATTERN.match(text)) or len(text) > 400:  # 「!!float abc」など
        raise yaml.constructor.ConstructorError(None, None, "expected a number", node.start_mark)
    return float(text.replace(".inf", "inf").replace(".Inf", "inf").replace(".INF", "inf")
                 .replace(".nan", "nan").replace(".NaN", "nan").replace(".NAN", "nan"))


def _refuse_tag(loader: _ScenarioLoader, node: yaml.Node) -> None:
    # 集合・バイト列・順序付きの対応は、シナリオのどの欄にも使わない。通すと、検査が配列や文字列として読み替える
    # （「gravity: !!set {2, 1, 0}」が (0, 1, 2) になる、など）
    name = node.tag.rsplit(":", 1)[-1]
    raise yaml.constructor.ConstructorError(None, None, f"the tag !!{name} is not used in scenario files", node.start_mark)


_ScenarioLoader.add_constructor("tag:yaml.org,2002:int", _construct_int)
_ScenarioLoader.add_constructor("tag:yaml.org,2002:float", _construct_float)
for _tag in ("set", "binary", "omap", "pairs"):
    _ScenarioLoader.add_constructor(f"tag:yaml.org,2002:{_tag}", _refuse_tag)


_BYTE_POSITIONS = hasattr(yaml, "CSafeLoader")  # libyaml を使っているか（誤りの位置の数え方が違う）
_TOO_LARGE = f"the document is too large: more than {MAX_SCENARIO_VALUES} values once its aliases are written out"


class _DuplicateKey(ValueError):
    pass


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:  # json は黙って後のものを採る。YAML と同じく断る
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _not_json(name: str) -> float:
    raise ValueError(name)  # NaN / Infinity は JSON ではない（YAML として読み直すと文字列になり、数の欄で落ちる）


def _json_int(text: str) -> int:
    if len(text) > 400:  # 何千桁もある数は、YAML と同じく断る（YAML として読み直すと「expected an integer」になる）
        raise ValueError(text[:40])
    return int(text)


def _json_float(text: str) -> float:
    if len(text) > 400:
        raise ValueError(text[:40])
    return float(text)


def _read_json(text: str) -> tuple[bool, object]:
    """``{`` で始まる文書を JSON として読む。戻り値は（JSON だったか, 値）。JSON でなければ YAML として読み直す。

    JSON は YAML としても読めるが、同じにならない書き方がある。BMP の外の文字（𠮷 や絵文字）を ``\ud842\udfb7`` と
    2 つに分けて書く形（Python の ``json.dumps`` の既定）は YAML では誤りで、文字列の中の U+0085 は YAML では空白に
    畳まれる。JSON の文書は JSON として読む。
    """
    try:
        data = json.loads(text, object_pairs_hook=_json_object, parse_constant=_not_json,
                          parse_int=_json_int, parse_float=_json_float)
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # 対になっていない \ud800 などは、YAML と同じく断る
    except _DuplicateKey as e:
        raise ValueError(f"not valid YAML: found duplicate key {plain(str(e)[:40])!r}") from None
    except UnicodeEncodeError:
        raise ValueError("not valid YAML: found invalid Unicode character escape code") from None
    except (ValueError, RecursionError):
        return False, None
    return True, data


def _read_yaml(text: str) -> object:
    """YAML を値にする。値を組み立てる前に、書き下したときの値の数を確かめる（多すぎれば ValueError）。

    PyYAML は取り込み（``<<: *a``）を、値を組み立てる途中で写しとして展開する。数十 kB の文書でも、組み立ててから
    数えたのでは、数える前に数秒と数百 MB を使ってしまう。別名は同じノードを指しているだけなので、ノードの段階で
    数えれば文書の長さに比例する手間で済む。

    ノードを作る前にも、書かれている値の数（スカラー・配列やマッピングの始まり・別名）と入れ子の深さを数える。どれも書き下した
    ときの値 1 個以上にあたるので、ここで上限を超える文書は必ず断ることになる。値をびっしり並べた 256 kB の文書は、
    ノードを作るだけで 1 秒と 100 MB を使うので、作る前に（1 万個を数えたところで）断る。
    """
    if sum(1 for _ in _DIRECTIVE_LINE.finditer(text)) > _MAX_DIRECTIVES:
        raise ValueError("not valid YAML: too many directives (lines that start with %)")
    loader = None
    try:
        loader = _ScenarioLoader(text)
        written = depth = 0
        while loader.check_event():
            event = loader.get_event()
            if isinstance(event, _VALUE_EVENTS):
                written += 1
                if written > MAX_SCENARIO_VALUES:
                    raise ValueError(_TOO_LARGE)
                if isinstance(event, yaml.CollectionStartEvent):
                    depth += 1
                    if depth > _MAX_DEPTH:
                        raise ValueError("not valid YAML: values are nested too deeply")
            elif isinstance(event, yaml.CollectionEndEvent):
                depth -= 1
        loader.dispose()
        loader = _ScenarioLoader(text)
        node = loader.get_single_node()
        if node is None:
            return None
        if _node_size(node, MAX_SCENARIO_VALUES) > MAX_SCENARIO_VALUES:
            raise ValueError(_TOO_LARGE)
        try:
            return loader.construct_document(node)
        except yaml.YAMLError:
            raise
        except ValueError:  # 日付に見える値（「2001-13-41」）の月や日が範囲外、など。PyYAML の内部の文は出さない
            raise ValueError("not valid YAML: a value could not be read (it looks like a date or a number, but is not one)") from None
    finally:
        if loader is not None:
            loader.dispose()


_VALUE_EVENTS = (yaml.ScalarEvent, yaml.SequenceStartEvent, yaml.MappingStartEvent, yaml.AliasEvent)
# 入れ子の深さの上限。libyaml は 1000 段を超える入れ子を自分で断り、純 Python の読み手は 500 段足らず（再帰の上限の
# 半分足らず）で再帰の上限に達する。それぞれの読み手で読める文書はこれより浅い。純 Python の読み手は、深い入れ子の
# 字句解析に深さの 2 乗の手間が掛かるので、読めない深さまで進ませない（値の数の上限まで進ませると、240 kB の
# 「[[[[…」を断るのに 18 秒、999 段の入れ子を 10 個並べた 20 kB の文書に 7〜10 秒掛かる）。
_MAX_DEPTH = 1000 if hasattr(yaml, "CSafeLoader") else max(500, sys.getrecursionlimit() // 2)
# 指令（行頭が % の行）の数の上限。シナリオには 1 つも要らない。libyaml は %TAG 指令を、数の 2 乗の手間で調べる
# （256 kB に収まる 2 万行で 1.7 秒。その間、ほかのスレッドに譲らないので、シミュレーションも応答も止まる）。
# 引用符の中の行頭の % も数えるが、100 行を超えることはまず無い。
_MAX_DIRECTIVES = 100
_DIRECTIVE_LINE = re.compile(r"(?:\A|[\n\r\x85\u2028\u2029])%")


def parse_scenario_text(text: str) -> object:
    """シナリオの YAML か JSON を値にする。読めなければ ValueError。

    戻り値がマッピングかどうかは :meth:`Scenario.from_mapping` が確かめる。YAML の文法の誤り、同じキーの重複、
    深すぎる入れ子、読めない値（「!!bool maybe」のようにタグと合わない値）、別名で膨らむ文書は、どれも ValueError に
    まとめる（呼び出し側が 1 種類の例外だけ受ければ済むように）。エラー文には、文書の中身を長々と書き戻さない。
    """
    text = text.removeprefix("\ufeff")  # バイト順マーク（メモ帳などが UTF-8 の先頭に付ける）は、どちらの読み方でも外す
    is_json, data = _read_json(text) if text.lstrip(" \t\r\n").startswith("{") else (False, None)
    if not is_json:
        try:
            data = _read_yaml(text)
        except yaml.YAMLError as e:
            problem = str(getattr(e, "problem", None) or getattr(e, "reason", None) or "invalid YAML")
            context = getattr(e, "context", None)  # 「while scanning a simple key」「expected a single document」など
            mark = getattr(e, "problem_mark", None)
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark is not None else ""
            if mark is None and isinstance(getattr(e, "position", None), int):  # 文書に書けない文字（制御文字など）
                position = e.position
                if _BYTE_POSITIONS:  # libyaml は UTF-8 のバイト数で数える。日本語の後ろでは文字の位置と合わない
                    position = len(text.encode("utf-8", "surrogatepass")[:position].decode("utf-8", "ignore"))
                where = f" (character {position + 1})"
            raise ValueError(f"not valid YAML: {plain(f'{context}: {problem}' if context else problem)[:160]}{where}") from None
        except (RecursionError, MemoryError) as e:
            if isinstance(e, MemoryError):
                raise ValueError(_TOO_LARGE) from None
            raise ValueError("not valid YAML: values are nested too deeply") from None
        except UnicodeError:  # 対になっていないサロゲート（\ud800）を含む文字列（Python から直接渡したとき）
            raise ValueError("not valid YAML: the text contains a character that cannot be written in UTF-8") from None
        except ValueError:
            raise
        except Exception:  # noqa: BLE001  タグ付きの値を組み立てる途中の KeyError / TypeError など
            raise ValueError("not valid YAML: a value could not be read (it does not match its tag)") from None
    if _expanded_size(data, MAX_SCENARIO_VALUES) > MAX_SCENARIO_VALUES:
        raise ValueError(_TOO_LARGE)
    return data


def _node_size(root: yaml.Node, limit: int) -> int:
    """組み立てる前のノードで、書き下したときの値の数を数える（``limit`` を超えたら ``limit + 1``）。

    別名（``*a``）は参照のたびに、取り込み（``<<: *a``）は写しとして数える。同じノードは 1 回だけ数えて覚えるので、
    手間は「ノードの数 + 別名の数」に比例する。自分自身を含む値（``&a [*a]``）は書き下すと終わらないので、上限超えとして扱う。
    """
    sizes: dict[int, int] = {}
    opened: set[int] = set()
    stack: list[tuple[yaml.Node, bool]] = [(root, False)]
    while stack:
        node, leaving = stack.pop()
        key = id(node)
        if not leaving and key in sizes:  # 数え終えたノード。中身を並べる前に見る（何千回も参照されるマッピングで効く）
            continue
        if isinstance(node, yaml.SequenceNode):
            children = node.value
        elif isinstance(node, yaml.MappingNode):
            children = [part for pair in node.value for part in pair]
        else:
            sizes[key] = 1
            continue
        if leaving:
            opened.discard(key)
            sizes[key] = min(limit + 1, 1 + sum(sizes[id(child)] for child in children))
        elif key in opened:
            return limit + 1
        elif key not in sizes:
            opened.add(key)
            stack.append((node, True))
            stack.extend((child, False) for child in children if id(child) not in sizes)
    return sizes[id(root)]


def _expanded_size(value: object, limit: int) -> int:
    """値の数を、入れ子をたどって数える（共有されている値は、たどり着くたびに数える）。``limit`` を超えたら打ち切る。

    入れ物は、中身を積む前にその個数を数える（数千個の配列が自分自身を含んでいても、積むのは上限までで済む）。
    """
    count = 1
    stack = [value]
    while stack and count <= limit:
        item = stack.pop()
        if isinstance(item, Mapping):
            count += 2 * len(item)
            if count <= limit:
                stack.extend(item.keys())
                stack.extend(item.values())
        elif isinstance(item, list | tuple | set | frozenset):
            count += len(item)
            if count <= limit:
                stack.extend(item)
    return count


class Scenario(BaseModel):
    """モデルと初期条件の完全な記述。同じシナリオ + 同じエンジン版なら同じ結果になる。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str = "untitled"
    description: str = ""
    preset: str = "index_default"
    param_overrides: dict[str, float | list[float] | str] = Field(default_factory=dict)
    tissues: list[str] = Field(default_factory=list)
    tissue_settings: dict[str, TissueSetting] = Field(default_factory=dict)
    muscle_forces: dict[str, Number] = Field(default_factory=dict, description="筋張力の初期値 [N]")
    initial_pose_deg: dict[JointName, Number] = Field(default_factory=dict)
    initial_velocity_deg_s: dict[JointName, Number] = Field(default_factory=dict)
    locked_joints_deg: dict[JointName, Number] = Field(
        default_factory=dict, description="保持（ロック）する関節とその角度 [deg]。実験用の外部固定具に相当"
    )
    options: SimOptions = Field(default_factory=SimOptions)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, v):
        if type(v) is not int:  # true や 1.0 を 1 として受け取らない
            raise ValueError("schema_version must be the integer 1")
        return v

    @field_validator("param_overrides", mode="before")
    @classmethod
    def _plain_override_values(cls, v):
        # 値は数・数の配列・文字列のどれか。配列の中の数字の文字列（'0.002'）や真偽値を数に読み替えない
        # （数の欄と同じ扱い）。ここで 1 つの理由にまとめて断る（型の候補ごとに理由が 3 つ並ばないように）
        if isinstance(v, Mapping):
            for key, value in v.items():
                if key == "name":  # 文字列の欄は name だけ。数や真偽値を書いたときに「数にせよ」と言わない
                    if not isinstance(value, str):
                        raise ValueError("name must be text")
                    continue
                items = value if isinstance(value, list | tuple) else [value]
                if not isinstance(value, str) and not all(isinstance(x, int | float) and not isinstance(x, bool) for x in items):
                    raise ValueError(f"{brief(key)} must be a number or a list of numbers")
                if not isinstance(value, str) and any(isinstance(x, int) and abs(x) > 2**1000 for x in items):
                    raise ValueError(f"{brief(key)} is out of range")  # 小数にできない桁数の整数（JSON は何千桁でも読む）
        return v

    @field_validator("tissues")
    @classmethod
    def _canonical(cls, v: list[str]) -> list[str]:
        return list(canonical_tissues(v))

    @field_validator("tissue_settings")
    @classmethod
    def _known_tissue(cls, v: dict[str, TissueSetting]) -> dict[str, TissueSetting]:
        unknown = [k for k in v if k not in CATALOG_BY_ID]
        if unknown:
            raise ValueError(f"unknown tissue id(s) in tissue_settings: {brief_names(sorted(unknown))}")
        # その組織で調整できない項目（筋のたるみ量など）はモデルに反映されない。既定値と違う値が書かれていたら拒否する
        # （黙って捨てると「設定したのに効いていない値」に利用者が気づけない。set_tissue_setting コマンドと同じ扱い）。
        defaults = TissueSetting()
        for k, s in v.items():
            tunable = CATALOG_BY_ID[k].tunable
            for name in ("slack_mm", "stiffness_scale"):
                if name not in tunable and getattr(s, name) != getattr(defaults, name):
                    raise ValueError(
                        f"tissue_settings[{k}].{name} is not adjustable for {k} (adjustable: {', '.join(tunable) or 'none'})"
                    )
        return v

    @field_validator("initial_pose_deg", "initial_velocity_deg_s", "locked_joints_deg")
    @classmethod
    def _finite(cls, v: dict[str, float]) -> dict[str, float]:
        for k, x in v.items():
            if not math.isfinite(x) or abs(x) > 1.0e6:
                raise ValueError(f"value for {brief(k)} must be finite")
        return v

    @field_validator("muscle_forces")
    @classmethod
    def _non_negative(cls, v: dict[str, float]) -> dict[str, float]:
        known = {m for t in CATALOG_BY_ID.values() for m in t.muscles}
        unknown = sorted(set(v) - known)
        if unknown:
            raise ValueError(f"unknown muscle(s) in muscle_forces: {brief_names(unknown)} (known: {', '.join(sorted(known))})")
        for k, f in v.items():
            if not (math.isfinite(f) and 0.0 <= f <= 1.0e4):
                raise ValueError(f"muscle force for {brief(k)} must be finite and within [0, 10000] N")
        return v

    @field_validator("param_overrides", mode="before")
    @classmethod
    def _no_booleans(cls, v):
        # pydantic は true を 1.0 に読み替えるので、その前にはじく（node_mass: true が 1 kg になるのを防ぐ）
        if isinstance(v, dict):
            for k, x in v.items():
                if k == "name":  # 文字列の欄。_plain_override_values が「name must be text」で断る
                    continue
                if isinstance(x, bool) or (isinstance(x, (list, tuple)) and any(isinstance(n, bool) for n in x)):
                    raise ValueError(f"param_overrides[{brief(k)}] must be a number, not a boolean")
        return v

    @field_validator("param_overrides")
    @classmethod
    def _finite_overrides(cls, v: dict[str, float | list[float] | str]) -> dict[str, float | list[float] | str]:
        for k, x in v.items():
            numbers = x if isinstance(x, list) else [x]
            if any(isinstance(n, float | int) and not math.isfinite(n) for n in numbers):
                raise ValueError(f"param_overrides[{brief(k)}] must be finite")
        return v

    # ------------------------------------------------------------------ 変換
    def with_tissues(self, tissues) -> Scenario:
        return self.model_copy(update={"tissues": list(canonical_tissues(tissues))})

    @classmethod
    def from_preset(cls, preset: str, **kw) -> Scenario:
        if preset not in PRESETS:
            raise ValueError(f"unknown tissue preset: {brief(preset)}")
        return cls(name=preset, tissues=list(PRESETS[preset]), **kw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Scenario:
        """YAML ファイルからシナリオを読む。空のファイルや、キーと値の組でない内容は ValueError。

        空のファイルを既定のシナリオ（何も付いていない指）として受け取ると、書き損じや保存の失敗に気付けない。
        """
        with open(path, encoding="utf-8") as f:
            return cls.from_mapping(parse_scenario_text(f.read()))

    @classmethod
    def from_mapping(cls, data: object) -> Scenario:
        """YAML / JSON から読んだ値をシナリオにする。キーと値の組でなければ ValueError。"""
        if isinstance(data, Scenario):
            return data
        if not isinstance(data, Mapping):
            kind = "empty" if data is None else type(data).__name__
            raise ValueError(f"a scenario must be a mapping of settings, not {kind}")
        return cls.model_validate(dict(data))

    def to_yaml(self) -> str:
        """YAML にする。:meth:`from_yaml` / :func:`parse_scenario_text` で読み戻すと、同じシナリオになる。"""
        return yaml.dump(self.model_dump(mode="json"), Dumper=_ScenarioDumper, allow_unicode=True, sort_keys=False)
