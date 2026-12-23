"""ECharts option builders (plain dicts). Tabular data goes in dataset.source as DataFrames."""
from __future__ import annotations

import pandas as pd

FIT_COLORS = {"Strong fit": "#16A34A", "Possible fit": "#F59E0B", "Weak fit": "#DC2626"}


def gauge(value: float, label: str) -> dict:
    return {"series": [{"type": "gauge", "min": 0, "max": 100, "splitNumber": 5,
                        "axisLine": {"lineStyle": {"width": 18, "color": [[0.5, "#DC2626"], [0.75, "#F59E0B"], [1, "#16A34A"]]}},
                        "pointer": {"width": 5}, "axisTick": {"show": False}, "splitLine": {"length": 8},
                        "axisLabel": {"distance": 22, "fontSize": 10},
                        "detail": {"formatter": "{value}", "fontSize": 30, "offsetCenter": [0, "62%"]},
                        "title": {"offsetCenter": [0, "88%"], "fontSize": 12},
                        "data": [{"value": round(value), "name": label}]}]}


def ranking(df: pd.DataFrame) -> dict:
    """df: name, score, label. Highest on top, coloured by fit label. Click a bar to select it."""
    d = df.sort_values("score", kind="stable").reset_index(drop=True)
    return {"grid": {"left": 8, "right": 40, "top": 8, "bottom": 8, "containLabel": True},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "dataset": {"source": d[["name", "score"]]},
            "xAxis": {"type": "value", "min": 0, "max": 100},
            "yAxis": {"type": "category", "axisLabel": {"width": 120, "overflow": "truncate"}},
            "series": [{"type": "bar", "encode": {"x": "score", "y": "name"}, "selectedMode": "single",
                        "label": {"show": True, "position": "right"},
                        "itemStyle": {"color": "#4F46E5"},
                        "select": {"itemStyle": {"borderColor": "#000", "borderWidth": 2}}}]}


def hbar(df: pd.DataFrame, cat: str, val: str, color: str = "#4F46E5") -> dict:
    d = df.sort_values(val, kind="stable").reset_index(drop=True)
    return {"grid": {"left": 8, "right": 40, "top": 8, "bottom": 8, "containLabel": True},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "dataset": {"source": d[[cat, val]]},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category", "axisLabel": {"width": 140, "overflow": "truncate"}},
            "series": [{"type": "bar", "encode": {"x": val, "y": cat}, "itemStyle": {"color": color},
                        "label": {"show": True, "position": "right"}}]}


def components(comp: dict[str, int]) -> dict:
    d = pd.DataFrame({"part": list(comp), "pct": list(comp.values())})
    return hbar(d, "part", "pct", "#0EA5E9") | {"xAxis": {"type": "value", "min": 0, "max": 100}}


def skills_match(df: pd.DataFrame) -> dict:
    """df: name, matched, missing (counts of required skills per candidate)."""
    return {"tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}}, "legend": {"top": 0},
            "grid": {"left": 8, "right": 16, "top": 32, "bottom": 8, "containLabel": True},
            "dataset": {"source": df.reset_index(drop=True)},
            "xAxis": {"type": "value", "minInterval": 1},
            "yAxis": {"type": "category", "axisLabel": {"width": 120, "overflow": "truncate"}},
            "series": [{"type": "bar", "stack": "s", "name": "Matched", "encode": {"x": "matched", "y": "name"}, "itemStyle": {"color": "#16A34A"}},
                       {"type": "bar", "stack": "s", "name": "Missing", "encode": {"x": "missing", "y": "name"}, "itemStyle": {"color": "#FCA5A5"}}]}
