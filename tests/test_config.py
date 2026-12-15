from advisor.config import load_config


def test_load_config_low_preset():
    cfg = load_config("config.yaml")
    r = cfg["risk"]
    assert r["level"] == "low"
    assert r["threshold"] == 0.58
    assert r["max_picks"] == 3
    assert r["vol_filter"] is True
    assert r["index_share"] == 0.8
    assert cfg["benchmark"] == "SPY"
    assert "SPY" not in cfg["universe"]
    assert len(cfg["universe"]) == 30


def test_other_presets():
    from advisor.config import resolve_risk
    assert resolve_risk("medium") == {"level": "medium", "threshold": 0.55, "max_picks": 5,
                                      "vol_filter": True, "index_share": 0.6}
    assert resolve_risk("high") == {"level": "high", "threshold": 0.53, "max_picks": 8,
                                    "vol_filter": False, "index_share": 0.4}
