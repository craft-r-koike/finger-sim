"""同梱シナリオ（YAML）。``fingersim serve --scenario <名前>`` や UI の「シナリオ」から読み込める。"""

from __future__ import annotations

from importlib import resources

from ..model.scenario import Scenario, parse_scenario_text


def list_scenarios() -> list[dict[str, str]]:
    """同梱シナリオの一覧（ファイル名順）。"""
    out = []
    for entry in sorted(resources.files(__name__).iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".yaml"):
            raw = parse_scenario_text(entry.read_text(encoding="utf-8")) or {}
            out.append({"id": entry.name[:-5], "name": str(raw.get("name", entry.name[:-5])),
                        "description": str(raw.get("description", ""))})
    return out


def load_scenario(scenario_id: str) -> Scenario:
    """同梱シナリオを読み込む。未知の id は KeyError。"""
    known = {s["id"] for s in list_scenarios()}
    if scenario_id not in known:
        raise KeyError(scenario_id)
    text = resources.files(__name__).joinpath(f"{scenario_id}.yaml").read_text(encoding="utf-8")
    return Scenario.from_mapping(parse_scenario_text(text))
