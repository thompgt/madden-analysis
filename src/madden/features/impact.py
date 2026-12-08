"""On-field impact: the model's target, measured the way NFL analysts measure value.

The guiding principle is *per opportunity, credited to the player, regressed for
sample size*:

* **QB**   EPA per dropback (pass attempts + sacks + scrambles/designed runs). Sacks
           belong to the QB's line of scrimmage reality: holding the ball is a QB skill.
* **RB**   EPA per opportunity (carries + targets). Rushing EPA is famously line-driven,
           so this family is expected to be the least predictable.
* **WR**   receiving EPA per offensive play on the field: a public-data analog of yards per
           route run that rewards earning targets as well as doing something with them.
           Run-blocking credit is a *feature*, not part of the target: for receivers it adds
           noise (the season-level stabilisation point rises ~30%).
* **TE**   (receiving EPA + run-blocking + pass-protection credit) per play on the field.
           For tight ends blocking is real, stable signal: including it cuts the
           stabilisation point from ~1,200 plays to ~250.
* **OL**   pass-protection credit per charted dropback on the field, from the ridge
           on-field plus-minus in :mod:`madden.features.blocking`, which separates a lineman
           from his linemates, his QB and the defense he faced. Run-blocking credit is too
           noisy as a target (stabilisation can exceed 4,000 runs) and is used as a feature.
* **Defense** an EPA-weighted event value per 60 defensive snaps. Box scores have no
           defensive EPA, so each event gets an approximate expected-points value from
           public play-value research (sack ~1.8, interception ~4, pressure ~0.35, ...)
           and coverage is credited relative to the league-average yards/TDs per target.
           Solo tackles earn a small credit (stopping the play), missed tackles cost.
           This is an explicit approximation, documented as such in the API and UI.
* **ST**   not modelled: public data has no individual special-teams value.

Raw rates are noisy, so every rate is regressed toward its family mean with
empirical Bayes (:func:`eb_shrink`). The stabilization constant ``k`` (opportunities
at which the observed rate is half signal) is estimated from the data each season,
not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from madden.features.blocking import blocking_credit

# Madden position group -> impact family
FAMILY = {
    "QB": "QB",
    "RB": "RB",
    "WR": "WR",
    "TE": "TE",
    "OL": "OL",
    "EDGE": "FRONT",
    "DL": "FRONT",
    "LB": "LB",
    "DB": "DB",
}
FAMILIES = ("QB", "RB", "WR", "TE", "OL", "FRONT", "LB", "DB")
UNITS = {
    "QB": "EPA per dropback",
    "RB": "EPA per opportunity",
    "WR": "receiving EPA per play on field",
    "TE": "receiving EPA + blocking credit per play on field",
    "OL": "pass-protection credit (pressure/sack EP saved) per dropback on field",
    "FRONT": "EPA-weighted defensive value per 60 snaps",
    "LB": "EPA-weighted defensive value per 60 snaps",
    "DB": "EPA-weighted defensive value per 60 snaps",
}

# Approximate expected points saved per defensive event (public play-value research; rounded).
DEF_EVENT_VALUE = {
    "sack": 1.8,
    "pressure_no_sack": 0.35,
    "tfl_no_sack": 1.0,
    "interception": 4.0,
    "pass_defended_no_int": 0.8,
    "forced_fumble": 1.5,
    "def_td": 3.0,
    "missed_tackle": -0.3,
    "solo_tackle": 0.1,
    "coverage_yard": 0.07,  # per yard allowed above/below league average per target
    "coverage_td": 2.5,  # per TD allowed above/below league average per target
}
SNAPS_PER_GAME = 60.0


@dataclass(frozen=True)
class Window:
    """Inclusive regular-season week range within one season."""

    season: int
    week_from: int
    week_to: int


def _weekly_offense(con: duckdb.DuckDBPyConnection, w: Window) -> pd.DataFrame:
    """Per player-week numerators/denominators for the offensive families."""
    return con.execute(
        """
        WITH snaps AS (
            SELECT gsis_id, season, week, team_abbr, offense_pct FROM staging.snaps
            WHERE season = $1 AND week BETWEEN $2 AND $3 AND offense_snaps > 0
        ),
        stats AS (
            SELECT * FROM staging.player_week WHERE season = $1 AND week BETWEEN $2 AND $3
        ),
        games AS (  -- a player-game exists if he took an offensive snap or recorded a stat
            SELECT gsis_id, season, week, team_abbr FROM snaps
            UNION SELECT gsis_id, season, week, team_abbr FROM stats
        )
        SELECT
            g.gsis_id, g.week,
            COALESCE(s.passing_epa, 0)
                + CASE WHEN s.position = 'QB' THEN COALESCE(s.rushing_epa, 0) ELSE 0 END
                                                          AS qb_num,
            COALESCE(s.attempts, 0) + COALESCE(s.sacks_suffered, 0)
                + CASE WHEN s.position = 'QB' THEN COALESCE(s.carries, 0) ELSE 0 END AS qb_den,
            COALESCE(s.rushing_epa, 0) + COALESCE(s.receiving_epa, 0) AS rb_num,
            COALESCE(s.carries, 0) + COALESCE(s.targets, 0)        AS rb_den
        FROM games g
        LEFT JOIN stats s USING (gsis_id, season, week)
        LEFT JOIN snaps n USING (gsis_id, season, week)
        """,
        [w.season, w.week_from, w.week_to],
    ).df()


def _weekly_receivers_blockers(con: duckdb.DuckDBPyConnection, w: Window) -> list[pd.DataFrame]:
    """WR, TE and OL rows: receiving EPA and blocking credit per offensive play on the field."""
    on_field = con.execute(
        """
        WITH on_field AS (
            SELECT o.gsis_id, o.week, COUNT(*) AS plays
            FROM staging.play_offense o JOIN staging.play p USING (game_id, play_id)
            WHERE o.season = $1 AND o.week BETWEEN $2 AND $3 AND (p.dropback OR p.designed_run)
            GROUP BY 1, 2
        ),
        rec AS (
            SELECT receiver_id AS gsis_id, week, SUM(epa) AS rec_epa
            FROM staging.play
            WHERE season = $1 AND week BETWEEN $2 AND $3 AND dropback AND receiver_id IS NOT NULL
            GROUP BY 1, 2
        )
        SELECT gsis_id, week, COALESCE(plays, 0) AS plays, COALESCE(rec_epa, 0) AS rec_epa
        FROM on_field FULL JOIN rec USING (gsis_id, week)
        """,
        [w.season, w.week_from, w.week_to],
    ).df()
    blk = blocking_credit(con, w.season, w.week_from, w.week_to)
    credit = blk.pivot_table(index=["gsis_id", "week"], columns="kind", values=["num", "den"], aggfunc="sum")
    credit.columns = [f"{c[1]}_{c[0]}" for c in credit.columns.to_flat_index()]
    credit = credit.reindex(columns=["pass_num", "pass_den", "run_num", "run_den"]).fillna(0).reset_index()
    df = on_field.merge(credit, on=["gsis_id", "week"], how="outer").fillna(0)
    key = df[["gsis_id", "week"]]
    return [
        key.assign(family="WR", num=df["rec_epa"], den=df["plays"]),
        key.assign(family="TE", num=df["rec_epa"] + df["run_num"] + df["pass_num"], den=df["plays"]),
        key.assign(family="OL", num=df["pass_num"], den=df["pass_den"]),
    ]


def _weekly_defense(con: duckdb.DuckDBPyConnection, w: Window) -> pd.DataFrame:
    df = con.execute(
        """
        WITH snaps AS (
            SELECT gsis_id, season, week, defense_snaps FROM staging.snaps
            WHERE season = $1 AND week BETWEEN $2 AND $3 AND defense_snaps > 0
        )
        SELECT
            n.gsis_id, n.week, n.defense_snaps AS den,
            COALESCE(s.def_sacks, 0)                     AS sacks,
            COALESCE(s.def_tackles_for_loss, 0)          AS tfl,
            COALESCE(s.def_interceptions, 0)             AS ints,
            COALESCE(s.def_pass_defended, 0)             AS pd,
            COALESCE(s.def_fumbles_forced, 0)            AS ff,
            COALESCE(s.def_tds, 0)                       AS tds,
            COALESCE(s.def_tackles_solo, 0)              AS solo_tackles,
            COALESCE(d.def_pressures, 0)                 AS pressures,
            COALESCE(d.def_missed_tackles, 0)            AS missed_tackles,
            COALESCE(d.def_targets, 0)                   AS cov_targets,
            COALESCE(d.def_yards_allowed, 0)             AS cov_yards,
            COALESCE(d.def_receiving_td_allowed, 0)      AS cov_tds
        FROM snaps n
        LEFT JOIN staging.player_week s USING (gsis_id, season, week)
        LEFT JOIN staging.pfr_def_week d USING (gsis_id, season, week)
        """,
        [w.season, w.week_from, w.week_to],
    ).df()
    lg = con.execute(
        "SELECT SUM(def_yards_allowed) / SUM(def_targets), SUM(def_receiving_td_allowed) / SUM(def_targets) "
        "FROM staging.pfr_def_week WHERE season = ?",
        [w.season],
    ).fetchone()
    ypt, tdpt = lg or (7.4, 0.047)
    v = DEF_EVENT_VALUE
    df["num"] = (
        v["sack"] * df["sacks"]
        + v["pressure_no_sack"] * (df["pressures"] - df["sacks"]).clip(lower=0)
        + v["tfl_no_sack"] * (df["tfl"] - df["sacks"]).clip(lower=0)
        + v["interception"] * df["ints"]
        + v["pass_defended_no_int"] * (df["pd"] - df["ints"]).clip(lower=0)
        + v["forced_fumble"] * df["ff"]
        + v["def_td"] * df["tds"]
        + v["missed_tackle"] * df["missed_tackles"]
        + v["solo_tackle"] * df["solo_tackles"]
        - v["coverage_yard"] * (df["cov_yards"] - ypt * df["cov_targets"])
        - v["coverage_td"] * (df["cov_tds"] - tdpt * df["cov_targets"])
    ) * SNAPS_PER_GAME  # rate = num / den -> value per 60 snaps
    return df


def weekly_impact(con: duckdb.DuckDBPyConnection, w: Window) -> pd.DataFrame:
    """Long table: gsis_id, week, family, num, den (one row per player-week-family with den > 0)."""
    off = _weekly_offense(con, w)
    parts = [
        off[["gsis_id", "week"]].assign(family="QB", num=off["qb_num"], den=off["qb_den"]),
        off[["gsis_id", "week"]].assign(family="RB", num=off["rb_num"], den=off["rb_den"]),
        *_weekly_receivers_blockers(con, w),
    ]
    de = _weekly_defense(con, w)
    for fam in ("FRONT", "LB", "DB"):
        parts.append(de[["gsis_id", "week"]].assign(family=fam, num=de["num"], den=de["den"]))
    long = pd.concat(parts, ignore_index=True)
    long = long[long["den"].fillna(0) > 0]
    return long.astype({"num": float, "den": float})


def eb_shrink(weekly: pd.DataFrame, population: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate weekly rows to player rates and regress them toward the family mean.

    Model: observed rate r_i = theta_i + noise, Var(noise) = sigma2 / n_i, theta_i ~ (mu, tau2).
    * sigma2 (per-opportunity variance) is pooled from week-to-week variation within players.
    * tau2 (true-talent variance) = weighted variance of r_i minus the average noise variance.
    * k = sigma2 / tau2 is the stabilization point; shrunk = (n r + k mu) / (n + k).

    Args:
        weekly: output of :func:`weekly_impact` for one window.
        population: optional (gsis_id, family) pairs that define each family's population
            for mu/tau2 (e.g. Madden-rated players at that position). Defaults to everyone.
    Returns:
        gsis_id, family, num, den, games, rate, shrunk, reliability, z (in true-talent SDs), k, mu, tau
    """
    agg = weekly.groupby(["gsis_id", "family"], as_index=False).agg(
        num=("num", "sum"), den=("den", "sum"), games=("week", "nunique")
    )
    agg["rate"] = agg["num"] / agg["den"]

    w = weekly.merge(agg[["gsis_id", "family", "rate"]], on=["gsis_id", "family"])
    w["sq"] = w["den"] * (w["num"] / w["den"] - w["rate"]) ** 2
    out = []
    for fam, grp in agg.groupby("family"):
        pop = (
            grp
            if population is None
            else grp.merge(population[population["family"] == fam][["gsis_id"]], on="gsis_id")
        )
        wf = w[(w["family"] == fam) & w["gsis_id"].isin(pop["gsis_id"])]
        dof = (wf.groupby("gsis_id")["week"].count() - 1).clip(lower=0).sum()
        sigma2 = float(wf["sq"].sum() / dof) if dof > 0 else np.nan
        mu = float(np.average(pop["rate"], weights=pop["den"]))
        var_obs = float(np.average((pop["rate"] - mu) ** 2, weights=pop["den"]))
        noise = float(np.average(sigma2 / pop["den"], weights=pop["den"]))
        # floor tau2 at 5% of observed variance: a noisy season can't prove talent variance is zero
        tau2 = max(var_obs - noise, 0.05 * var_obs)
        k = sigma2 / tau2
        g = grp.copy()
        g["shrunk"] = (g["num"] + k * mu) / (g["den"] + k)
        g["reliability"] = g["den"] / (g["den"] + k)
        g["z"] = (g["shrunk"] - mu) / np.sqrt(tau2)
        g["z_raw"] = (g["rate"] - mu) / np.sqrt(tau2)
        g[["k", "mu", "tau"]] = k, mu, np.sqrt(tau2)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def impact(con: duckdb.DuckDBPyConnection, w: Window, population: pd.DataFrame | None = None) -> pd.DataFrame:
    """Shrunk impact for every player and family over a window (empty frame if no games)."""
    weekly = weekly_impact(con, w)
    if weekly.empty:
        return pd.DataFrame(
            columns=[
                "gsis_id",
                "family",
                "num",
                "den",
                "games",
                "rate",
                "shrunk",
                "reliability",
                "z",
                "z_raw",
                "k",
                "mu",
                "tau",
            ]
        )
    return eb_shrink(weekly, population)
