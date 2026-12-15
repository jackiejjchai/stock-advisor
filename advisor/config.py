"""Load config.yaml and resolve the risk preset."""
from pathlib import Path

import yaml

RISK_PRESETS = {
    "low": {"threshold": 0.58, "max_picks": 3, "vol_filter": True, "index_share": 0.8},
    "medium": {"threshold": 0.55, "max_picks": 5, "vol_filter": True, "index_share": 0.6},
    "high": {"threshold": 0.53, "max_picks": 8, "vol_filter": False, "index_share": 0.4},
}


def resolve_risk(level: str) -> dict:
    level = str(level).lower()
    if level not in RISK_PRESETS:
        raise ValueError(f"risk_level must be one of {list(RISK_PRESETS)}, got {level!r}")
    return {"level": level, **RISK_PRESETS[level]}


def load_config(path="config.yaml") -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    benchmark = raw.get("benchmark", "SPY")
    universe = [t for t in dict.fromkeys(raw["universe"]) if t != benchmark]
    return {
        "universe": universe,
        "benchmark": benchmark,
        "capital": float(raw.get("capital", 1000)),
        "risk": resolve_risk(raw.get("risk_level", "low")),
    }
