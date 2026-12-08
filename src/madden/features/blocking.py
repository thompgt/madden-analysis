"""Blocking credit from who was on the field: a regularised on-field plus-minus.

Public data never says which lineman allowed a pressure. What it does say (nflverse
participation) is who was on the field for every play. With thousands of plays and
lineups that change through injuries and rotations, a ridge regression can separate
each player's effect from his linemates', the QB's and the opponent's:

* **Pass protection** (dropbacks with charted pressure):
  ``y = -(1.8 * sack + 0.35 * pressure without a sack)`` in expected points, the same
  values the defensive target credits pass rushers with. Design: every offensive player
  on the field (the QB included: holding the ball causes sacks) plus the opposing defense.
* **Run blocking** (designed runs): ``y = EPA`` (clipped to +/-4 so a long touchdown run
  doesn't decide a lineman's season). Design: every offensive player, the ball carrier
  included so his own talent isn't credited to the line, plus the opposing defense.

A player's credit for a play is ``y - prediction + his own coefficient``: his estimated
effect plus the part of the play nobody in the model explains. Summing credits by week
gives the num/den rows the empirical-Bayes machinery in :mod:`madden.features.impact`
expects, so blocking is shrunk for sample size exactly like every other target.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

SACK_VALUE = 1.8
PRESSURE_VALUE = 0.35
RUN_EPA_CLIP = 4.0
RIDGE_ALPHA = 50.0  # ~50 plays of evidence before a player's coefficient is half its raw estimate


def _plays(con: duckdb.DuckDBPyConnection, season: int, week_from: int, week_to: int) -> pd.DataFrame:
    return con.execute(
        """
        SELECT o.game_id, o.play_id, o.week, o.gsis_id, p.opp_abbr,
               p.dropback AND p.pressure_charted AS pass_play, p.designed_run AS run_play,
               p.sack, p.pressure, p.epa
        FROM staging.play_offense o
        JOIN staging.play p USING (game_id, play_id)
        WHERE p.season = $1 AND p.week BETWEEN $2 AND $3
          AND ((p.dropback AND p.pressure_charted) OR p.designed_run)
        """,
        [season, week_from, week_to],
    ).df()


def _fit_credit(rows: pd.DataFrame, y_by_play: pd.Series) -> pd.DataFrame:
    """Ridge on-field plus-minus; returns per (play, player) credit rows."""
    play_keys = rows[["game_id", "play_id"]].drop_duplicates().reset_index(drop=True)
    play_keys["row"] = np.arange(len(play_keys))
    rows = rows.merge(play_keys, on=["game_id", "play_id"])
    players = pd.Index(rows["gsis_id"].unique())
    opp = play_keys.merge(
        rows[["game_id", "play_id", "opp_abbr"]].drop_duplicates(), on=["game_id", "play_id"]
    )
    opps = pd.Index(opp["opp_abbr"].unique())
    n = len(play_keys)
    x_players = sparse.csr_matrix(
        (np.ones(len(rows)), (rows["row"].to_numpy(), players.get_indexer(rows["gsis_id"]))),
        shape=(n, len(players)),
    )
    x_opp = sparse.csr_matrix(
        (np.ones(len(opp)), (opp["row"].to_numpy(), opps.get_indexer(opp["opp_abbr"]))), shape=(n, len(opps))
    )
    x = sparse.hstack([x_players, x_opp]).tocsr()
    y = y_by_play.reindex(pd.MultiIndex.from_frame(play_keys[["game_id", "play_id"]])).to_numpy(float)
    model = Ridge(alpha=RIDGE_ALPHA).fit(x, y)
    resid = y - model.predict(x)
    beta = model.coef_[: len(players)]
    rows["credit"] = resid[rows["row"].to_numpy()] + beta[players.get_indexer(rows["gsis_id"])]
    return rows


def blocking_credit(
    con: duckdb.DuckDBPyConnection, season: int, week_from: int, week_to: int
) -> pd.DataFrame:
    """Weekly blocking credit per player: gsis_id, week, kind ('pass' | 'run'), num, den."""
    cols = ["gsis_id", "week", "kind", "num", "den"]
    if week_to < week_from:
        return pd.DataFrame(columns=cols)
    rows = _plays(con, season, week_from, week_to)
    if rows.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for kind, mask in (("pass", rows["pass_play"]), ("run", rows["run_play"])):
        r = rows[mask.astype(bool)]
        if r.empty:
            continue
        plays = r.drop_duplicates(["game_id", "play_id"]).set_index(["game_id", "play_id"])
        if kind == "pass":
            sack = plays["sack"].astype(float)
            y = -(SACK_VALUE * sack + PRESSURE_VALUE * (plays["pressure"].astype(float) - sack).clip(lower=0))
        else:
            y = plays["epa"].astype(float).clip(-RUN_EPA_CLIP, RUN_EPA_CLIP)
        credited = _fit_credit(r[["game_id", "play_id", "week", "gsis_id", "opp_abbr"]], y)
        wk = credited.groupby(["gsis_id", "week"], as_index=False).agg(
            num=("credit", "sum"), den=("credit", "size")
        )
        out.append(wk.assign(kind=kind))
    return pd.concat(out, ignore_index=True)[cols].astype({"num": float, "den": float})
