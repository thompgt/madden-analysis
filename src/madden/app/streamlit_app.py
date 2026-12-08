"""Streamlit front end: player lookup, Madden-gap and contract-surplus boards, model scorecard.

Calls the FastAPI route functions in-process (same code path, no server needed).
Run with `madden app`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from fastapi import HTTPException

from madden.api import main as api
from madden.api.schemas import PlayerDetail
from madden.config import SNAPSHOTS_BY_ID

st.set_page_config(page_title="Madden vs Reality", page_icon="🏈", layout="wide")

IMPACT_HELP = (
    "Impact z: next-window on-field impact, standardised within position family "
    "(0 = average rated player, +1 = one standard deviation better). "
    "Units per family are listed in the sidebar."
)


def call(fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Run an API route function with a fresh cursor; surface API errors as Streamlit messages."""
    try:
        cur = api._connection().cursor()
    except HTTPException as e:
        st.error(e.detail)
        st.stop()
    try:
        return fn(db=cur, **kwargs) if "db" in inspect.signature(fn).parameters else fn(**kwargs)
    except HTTPException as e:
        st.error(e.detail)
        st.stop()
    finally:
        cur.close()


@st.cache_data(ttl=600)
def snapshots() -> list[dict[str, Any]]:
    return [s.model_dump() for s in call(api.snapshots)]


@st.cache_data(ttl=600)
def families() -> list[dict[str, Any]]:
    return [f.model_dump() for f in api.families()]


def to_frame(items: list[Any]) -> pd.DataFrame:
    return pd.DataFrame([i.model_dump() for i in items])


# --------------------------------------------------------------------------- sidebar
scored = [s for s in snapshots() if s["scored_players"] > 0]
if not scored:
    st.error("No predictions in the warehouse yet: run `madden all`.")
    st.stop()
snap_labels = {
    s["snapshot_id"]: f"Madden {s['madden_version']} · {s['season']} ({s['kind']})" for s in scored
}
with st.sidebar:
    st.title("🏈 Madden vs Reality")
    snapshot = st.selectbox(
        "Madden release", list(snap_labels)[::-1], format_func=snap_labels.__getitem__,
        help="Forecasts are out-of-time: each release is scored by a model trained only on earlier seasons.",
    )  # fmt: skip
    snap = SNAPSHOTS_BY_ID[snapshot]
    window = "weeks 1–17" if snap.cutoff_week == 0 else f"weeks {snap.cutoff_week + 1}–end"
    st.caption(f"Forecast window: {snap.season} regular season, {window}.")
    fam_df = pd.DataFrame(families())
    st.markdown("**Impact units by family**")
    st.dataframe(fam_df[["family", "unit"]], hide_index=True, width="stretch")

tab_player, tab_gap, tab_contract, tab_model = st.tabs(
    ["Player card", "Over / underrated", "Contract value", "Model scorecard"]
)

# --------------------------------------------------------------------------- player card
with tab_player:
    q = st.text_input("Search a player", placeholder="e.g. Mahomes, Garrett, Jefferson")
    if q:
        hits = to_frame(call(api.search_players, q=q, snapshot=snapshot, limit=25))
        if hits.empty:
            st.info("No players match.")
        else:
            labels = {
                r.madden_id: f"{r.name} · {r.position} · {r.team} · {r.madden_rating:.0f} OVR"
                for r in hits.itertuples()
            }
            pick = st.selectbox("Player", list(labels), format_func=labels.__getitem__)
            d: PlayerDetail = call(api.player, madden_id=pick)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Madden overall", f"{d.madden_rating:.0f}")
            c2.metric("Age", f"{d.age:.0f}" if d.age else "–")
            if d.prediction is None:
                st.info(f"{d.position_group} players aren't modelled (no player-level impact metric).")
            else:
                p = d.prediction
                c3.metric("Forecast impact z", f"{p.impact_z:+.2f}", help=IMPACT_HELP)
                c4.metric(
                    "Madden gap", f"{p.madden_gap:+.2f}",
                    help="Rating-implied impact minus full-model forecast. Positive = rating is more "
                    "optimistic than the model (overrated).",
                )  # fmt: skip
                st.caption(
                    f"80% interval: {p.interval_80[0]:+.2f} to {p.interval_80[1]:+.2f} "
                    f"(split-conformal). Unit: {d.unit}. Wide intervals are honest: "
                    "single-season player impact is noisy."
                )
                left, right = st.columns(2)
                with left:
                    st.subheader("Why the model says this")
                    fac = pd.DataFrame([f.model_dump() for f in p.top_factors])
                    if not fac.empty:
                        fac = fac.sort_values("shap")
                        fig = go.Figure(go.Bar(
                            x=fac["shap"], y=fac["feature"], orientation="h",
                            marker_color=["#c0392b" if v < 0 else "#2471a3" for v in fac["shap"]],
                        ))  # fmt: skip
                        fig.update_layout(height=320, margin={"l": 0, "r": 0, "t": 10, "b": 0},
                                          xaxis_title="SHAP contribution (impact z)")  # fmt: skip
                        st.plotly_chart(fig, width="stretch")
                with right:
                    st.subheader("What actually happened")
                    o = d.outcome
                    if o is None or o.impact_z is None:
                        st.info("Outcome window not played yet (or too few snaps).")
                    else:
                        miss = (o.impact_z_shrunk or 0) - p.impact_z
                        st.metric("Realised impact z (shrunk)", f"{o.impact_z_shrunk:+.2f}",
                                  delta=f"{miss:+.2f} vs forecast")  # fmt: skip
                        st.caption(
                            f"Raw rate {o.rate:.3f} {d.unit} over {o.opportunities:.0f} opportunities "
                            f"in {o.games} games; reliability {o.reliability:.2f} (empirical-Bayes "
                            "weight: how much of the raw number is signal rather than noise)."
                        )
                    if d.contract and d.contract.apy_cap_pct is not None:
                        st.subheader("Contract")
                        k1, k2, k3 = st.columns(3)
                        k1.metric("Cap share (APY)", f"{d.contract.apy_cap_pct:.1%}")
                        k2.metric("Fair cap share", f"{(d.contract.fair_cap_pct or 0):.1%}")
                        k3.metric("Surplus", f"{(d.contract.surplus_cap_pct or 0):+.1%}")
            st.subheader("Madden attributes")
            attrs = {k: v for k, v in d.attributes.items() if v is not None}
            st.bar_chart(pd.Series(attrs, name="rating"), horizontal=True, height=420)
            sim = call(api.similar, madden_id=pick, k=5) if d.prediction else []
            if sim:
                st.subheader("Most similar rating profiles")
                st.dataframe(to_frame(sim).drop(columns="madden_id"), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- madden gap
with tab_gap:
    st.markdown(
        "**Overrated** = the Madden rating implies more impact than the full model (ratings + production "
        "+ usage + age + team context) forecasts. **Underrated** = the reverse. Gaps are in impact-z units."
    )
    a, b, c = st.columns(3)
    direction = a.radio("Direction", ["overrated", "underrated"], horizontal=True)
    fam = b.selectbox("Family", ["All", *fam_df["family"]])
    min_rating = c.slider("Minimum Madden overall", 50, 95, 70)
    board = to_frame(call(
        api.madden_gap, direction=api.Direction(direction), snapshot=snapshot,
        family=None if fam == "All" else fam, min_rating=float(min_rating), limit=25,
    ))  # fmt: skip
    if board.empty:
        st.info("No players match these filters.")
    else:
        st.dataframe(
            board[["name", "team", "position", "madden_rating", "impact_z", "madden_gap"]],
            hide_index=True, width="stretch",
            column_config={
                "impact_z": st.column_config.NumberColumn("forecast impact z", format="%+.2f"),
                "madden_gap": st.column_config.NumberColumn("Madden gap", format="%+.2f"),
            },
        )  # fmt: skip

# --------------------------------------------------------------------------- contracts
with tab_contract:
    st.markdown(
        "Forecast impact priced on the veteran market's impact → cap-share curve (isotonic fit), minus "
        "what the player actually costs. Rookie deals dominate by construction: "
        "that is the point of the draft."
    )
    fam_c = st.selectbox("Family ", ["All", *fam_df["family"]])
    rows = call(api.contract_surplus, snapshot=snapshot, family=None if fam_c == "All" else fam_c, limit=25)
    if not rows:
        st.info("No contract data for this release.")
    else:
        df = pd.DataFrame([
            {"name": r.name, "team": r.team, "position": r.position, "madden": r.madden_rating,
             "forecast z": r.prediction.impact_z if r.prediction else None,
             "cap share": r.contract.apy_cap_pct, "fair share": r.contract.fair_cap_pct,
             "surplus": r.contract.surplus_cap_pct}
            for r in rows
        ])  # fmt: skip
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"cap share": pct, "fair share": pct, "surplus": pct})  # fmt: skip

# --------------------------------------------------------------------------- model
with tab_model:
    st.markdown(
        "Rolling-origin, out-of-time evaluation: each fold trains on earlier Madden releases only and "
        "scores the next. Metric: reliability-weighted Pearson r between forecast and realised impact."
    )
    ms = to_frame(call(api.model_summary))
    folds = pd.json_normalize(ms["folds"].tolist()).set_index(ms["model"])
    st.dataframe(
        ms.drop(columns="folds").set_index("model").join(folds),
        width="stretch",
    )
    st.caption(
        "Compare `madden_rating_only` with `production_only` and `lightgbm_no_madden` vs `lightgbm_all` "
        "to see how much Madden ratings add beyond public stats."
    )
