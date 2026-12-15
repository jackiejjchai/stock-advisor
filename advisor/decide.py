"""Turn model probabilities into Invest / Hold off calls and a money split."""
import pandas as pd


def decide(scores: pd.DataFrame, proba: pd.Series, risk: dict, capital: float):
    calls = pd.DataFrame({"proba": proba.astype(float)}, index=scores.index)
    calls["call"] = "Hold off"
    calls["reason"] = ""
    eligible = pd.Series(True, index=calls.index)

    if risk["vol_filter"] and len(scores) > 0:
        cut = scores["vol_63"].quantile(2 / 3)
        too_volatile = scores["vol_63"] > cut
        calls.loc[too_volatile, "reason"] = "too volatile for your risk level"
        eligible &= ~too_volatile

    below = calls["proba"] < risk["threshold"]
    calls.loc[eligible & below, "reason"] = f"confidence below {risk['threshold']:.0%}"
    eligible &= ~below

    calls = calls.sort_values("proba", ascending=False, kind="stable")
    eligible = eligible.reindex(calls.index)
    picks = list(calls.index[eligible][: risk["max_picks"]])
    for t in calls.index[eligible][risk["max_picks"]:]:
        calls.loc[t, "reason"] = f"not in top {risk['max_picks']}"
    calls.loc[picks, "call"] = "Invest"
    calls.loc[picks, "reason"] = "passed all checks"

    if not picks:
        return calls, {"index": capital, "picks": {}}
    index_amt = capital * risk["index_share"]
    each = (capital - index_amt) / len(picks)
    return calls, {"index": index_amt, "picks": {t: each for t in picks}}
