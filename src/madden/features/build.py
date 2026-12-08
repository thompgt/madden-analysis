"""Point-in-time feature matrix: one row per Madden-rated player per snapshot.

**Leakage rule.** Every feature is computable at the snapshot's publication time:
ratings from the snapshot itself, production only from weeks at or before
``cutoff_week`` (plus earlier seasons), contracts in force that season, and team
context from those same windows. The target is impact strictly *after* the cutoff:
the whole season for launch ratings, the remaining weeks for in-season ratings.

Feature groups (prefixes):

* ``mad_``   Madden ratings, z-scored within snapshot x position group (removes
             scale drift between Madden releases) + football-meaningful composites
* ``bio_``   age curve, experience, draft capital (with its evidential decay), size
* ``prod_``  empirical-Bayes-shrunk production: prior season, season to date, blend
* ``use_``   usage/role signals that stabilize faster than efficiency (snap share,
             target share, WOPR, pressure and coverage rates)
* ``mkt_``   the market's valuation: cap share of the in-force contract, contract year
* ``ctx_``   teammate/team environment: QB quality for receivers, OL quality for QB/RB
"""

from __future__ import annotations

import logging
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from madden import warehouse
from madden.config import REGULAR_SEASON_WEEKS, SNAPSHOTS, MaddenSnapshot, SnapshotKind
from madden.features.impact import FAMILY, Window, impact

log = logging.getLogger(__name__)

# Position-relevant composites: what scouts grade at each spot. ("max", ...) takes the
# best of several attributes, because pass rushers win with *a* plan (power or finesse),
# not the average of both.
COMPOSITES: dict[str, tuple[str, ...] | tuple[str, tuple[str, ...]]] = {
    "athleticism": ("speed", "acceleration", "agility", "change_of_direction"),
    "explosiveness": ("acceleration", "jumping"),
    "processing": ("awareness", "play_recognition"),
    "accuracy": ("throw_accuracy_short", "throw_accuracy_mid", "throw_accuracy_deep"),
    "arm": ("throw_power", "throw_accuracy_deep"),
    "poise": ("throw_under_pressure", "break_sack"),
    "qb_mobility": ("speed", "throw_on_the_run", "break_sack"),
    "route_running": ("short_route_running", "medium_route_running", "deep_route_running", "release"),
    "hands": ("catching", "catch_in_traffic", "spectacular_catch"),
    "elusiveness": ("juke_move", "spin_move", "change_of_direction", "agility"),
    "power_running": ("trucking", "stiff_arm", "break_tackle", "strength"),
    "vision": ("ball_carrier_vision",),
    "pass_rush": ("max", ("power_moves", "finesse_moves")),
    "pass_rush_depth": ("power_moves", "finesse_moves", "block_shedding"),
    "run_defense": ("block_shedding", "tackle", "pursuit", "play_recognition"),
    "coverage": ("man_coverage", "zone_coverage", "press"),
    "ball_skills": ("catching", "jumping", "play_recognition"),
    "tackling": ("tackle", "hit_power", "pursuit"),
    "durability": ("injury", "toughness", "stamina"),
}
MODELLED_GROUPS = tuple(FAMILY)  # OL and ST have no public individual-value metric


def _composites(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for name, spec in COMPOSITES.items():
        if spec and spec[0] == "max":
            out[name] = df[list(spec[1])].astype(float).max(axis=1)
        else:
            cols = [c for c in spec if isinstance(c, str) and df[c].notna().any()]
            out[name] = df[cols].astype(float).mean(axis=1)
    return out


def _zscore_within(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[cols]
    return (df[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def _draft_value(pick: pd.Series) -> pd.Series:
    """Smooth draft-capital curve: expected surplus value decays ~exponentially with pick.

    exp(-0.0165 * (pick - 1)) puts pick 32 at ~0.60, pick 100 at ~0.20, pick 250 at ~0.02:
    the shape of public trade-value charts (Fitzgerald-Spielberger / Baldwin). Undrafted = 0.
    """
    return pd.Series(np.exp(-0.0165 * (pick.astype(float) - 1)), index=pick.index).fillna(0.0)


def _madden_features(snap_df: pd.DataFrame) -> pd.DataFrame:
    attrs = ["rating", "speed", "acceleration", "agility", "strength", "awareness", "injury"]
    comp = _composites(snap_df)
    base = pd.concat([snap_df[attrs].astype(float), comp], axis=1)
    z = _zscore_within(
        pd.concat([base, snap_df[["position_group"]]], axis=1), list(base.columns), ["position_group"]
    )
    z.columns = [f"mad_{c}_z" for c in z.columns]
    z["mad_rating_raw"] = snap_df["rating"].astype(float)
    # rank within the team's position room: depth-chart standing drives opportunity
    z["mad_depth_rank"] = snap_df.groupby(["team_abbr", "position_group"])["rating"].rank(
        ascending=False, method="first"
    )
    return z


def _bio_features(snap_df: pd.DataFrame, snap: MaddenSnapshot) -> pd.DataFrame:
    season_start = pd.Timestamp(date(snap.season, 9, 1))
    age = (season_start - pd.to_datetime(snap_df["birthday"])).dt.days / 365.25
    out = pd.DataFrame(index=snap_df.index)
    out["bio_age"] = age
    out["bio_age_sq"] = (
        age - 27
    ) ** 2  # NFL value peaks ~26-28; centered so it reads as "distance from prime"
    years_pro = snap_df["years_pro"].astype(float)
    out["bio_years_pro"] = years_pro
    out["bio_drafted"] = snap_df["draft_round"].notna().astype(float)
    out["bio_draft_round"] = snap_df["draft_round"].astype(float).fillna(8)
    out["bio_draft_value"] = _draft_value(snap_df["draft_pick"])
    # draft capital is evidence about talent before NFL evidence exists; its weight should fade
    out["bio_draft_value_decayed"] = out["bio_draft_value"] * np.exp(-years_pro.fillna(0) / 3)
    hw = snap_df[["height_in", "weight_lb"]].astype(float)
    out["bio_bmi"] = 703 * hw["weight_lb"] / hw["height_in"] ** 2
    size = _zscore_within(
        pd.concat([hw, snap_df[["position_group"]]], axis=1), ["height_in", "weight_lb"], ["position_group"]
    )
    out["bio_height_z"], out["bio_weight_z"] = size["height_in"], size["weight_lb"]
    # size-adjusted speed (the idea behind Barnwell's Speed Score): fast *for his size*
    speed_z = _zscore_within(
        snap_df.assign(speed=snap_df["speed"].astype(float)), ["speed"], ["position_group"]
    )["speed"]
    out["bio_size_adj_speed"] = speed_z + 0.5 * size["weight_lb"]
    return out


def _production(
    con: duckdb.DuckDBPyConnection, window: Window | None, pop: pd.DataFrame, prefix: str
) -> pd.DataFrame:
    """Shrunk impact for each (gsis_id, family) over a window, as prefixed feature columns."""
    cols = ["gsis_id", "family"]
    if window is None or window.week_to < window.week_from:
        return pd.DataFrame(columns=[*cols, f"{prefix}_z", f"{prefix}_rel", f"{prefix}_n", f"{prefix}_games"])
    im = impact(con, window, pop)
    return im[[*cols, "z", "reliability", "den", "games"]].rename(
        columns={
            "z": f"{prefix}_z",
            "reliability": f"{prefix}_rel",
            "den": f"{prefix}_n",
            "games": f"{prefix}_games",
        }
    )


def _usage(con: duckdb.DuckDBPyConnection, season: int, week_to: int, prefix: str) -> pd.DataFrame:
    """Role/usage rates, which stabilize far faster than per-play efficiency."""
    if week_to < 1:
        return pd.DataFrame(columns=["gsis_id"])
    return con.execute(
        f"""
        WITH s AS (
            SELECT gsis_id,
                   AVG(target_share) AS target_share, AVG(air_yards_share) AS air_yards_share,
                   AVG(wopr) AS wopr,
                   SUM(sacks_suffered) / NULLIF(SUM(attempts) + SUM(sacks_suffered), 0) AS sack_rate
            FROM staging.player_week WHERE season = $1 AND week <= $2 GROUP BY 1
        ),
        n AS (
            SELECT gsis_id, AVG(offense_pct) AS off_snap_pct, AVG(defense_pct) AS def_snap_pct,
                   COUNT(*) AS games_active
            FROM staging.snaps WHERE season = $1 AND week <= $2 GROUP BY 1
        ),
        d AS (
            SELECT gsis_id,
                   SUM(def_pressures) / NULLIF(SUM(sn.defense_snaps), 0) AS pressure_rate,
                   SUM(def_yards_allowed) / NULLIF(SUM(def_targets), 0)   AS cov_yds_per_tgt,
                   SUM(def_targets) / NULLIF(SUM(sn.defense_snaps), 0)    AS cov_tgt_rate,
                   SUM(def_missed_tackles) / NULLIF(SUM(def_missed_tackles) + SUM(def_tackles_combined), 0)
                                                                          AS missed_tackle_pct
            FROM staging.pfr_def_week p
            JOIN staging.snaps sn USING (gsis_id, season, week)
            WHERE season = $1 AND week <= $2 GROUP BY 1
        ),
        q AS (
            SELECT gsis_id,
                   SUM(times_pressured)
                     / NULLIF(SUM(pw.attempts) + SUM(pw.sacks_suffered), 0) AS pressure_faced,
                   SUM(passing_bad_throws) / NULLIF(SUM(pw.attempts), 0) AS bad_throw_pct
            FROM staging.pfr_pass_week p
            JOIN staging.player_week pw USING (gsis_id, season, week)
            WHERE season = $1 AND week <= $2 GROUP BY 1
        )
        SELECT gsis_id,
               s.target_share AS {prefix}_target_share, s.air_yards_share AS {prefix}_air_yards_share,
               s.wopr AS {prefix}_wopr, s.sack_rate AS {prefix}_sack_rate,
               n.off_snap_pct AS {prefix}_off_snap_pct, n.def_snap_pct AS {prefix}_def_snap_pct,
               n.games_active AS {prefix}_games_active,
               d.pressure_rate AS {prefix}_pressure_rate, d.cov_yds_per_tgt AS {prefix}_cov_yds_per_tgt,
               d.cov_tgt_rate AS {prefix}_cov_tgt_rate, d.missed_tackle_pct AS {prefix}_missed_tackle_pct,
               q.pressure_faced AS {prefix}_pressure_faced, q.bad_throw_pct AS {prefix}_bad_throw_pct
        FROM n FULL JOIN s USING (gsis_id) FULL JOIN d USING (gsis_id) FULL JOIN q USING (gsis_id)
        """,
        [season, week_to],
    ).df()


def _team_context(
    con: duckdb.DuckDBPyConnection, snap_df: pd.DataFrame, snap: MaddenSnapshot
) -> pd.DataFrame:
    """Environment: the QB throwing to a receiver and the line blocking for a QB/RB.

    Uses the snapshot's own ratings (known at publication) and offensive EPA from the
    feature window only.
    """
    r = snap_df[["team_abbr", "position_group", "rating"]].astype({"rating": float})
    qb = r[r["position_group"] == "QB"].groupby("team_abbr")["rating"].max().rename("ctx_team_qb_rating")
    ol = (
        r[r["position_group"] == "OL"]
        .sort_values("rating", ascending=False)
        .groupby("team_abbr")
        .head(5)
        .groupby("team_abbr")["rating"]
        .mean()
        .rename("ctx_team_ol_rating")
    )
    season, week_to = (
        (snap.season - 1, 18) if snap.kind == SnapshotKind.LAUNCH else (snap.season, snap.cutoff_week)
    )
    epa = (
        con.execute(
            """
        SELECT team_abbr,
               (SUM(team_passing_epa) + SUM(team_rushing_epa))
                 / NULLIF(SUM(team_pass_attempts + team_sacks_suffered + team_carries), 0) AS ctx_team_off_epa
        FROM staging.team_week WHERE season = ? AND week <= ? GROUP BY 1
        """,
            [season, week_to],
        )
        .df()
        .set_index("team_abbr")
    )
    ctx = pd.concat([qb, ol, epa], axis=1)
    out = snap_df[["team_abbr"]].join(ctx, on="team_abbr").drop(columns="team_abbr")
    for c in ctx.columns:  # express relative to league so seasons are comparable
        out[c] = (out[c] - ctx[c].mean()) / ctx[c].std()
    return out


def _market(snap_df: pd.DataFrame, snap: MaddenSnapshot) -> pd.DataFrame:
    out = pd.DataFrame(index=snap_df.index)
    out["mkt_apy_cap_pct"] = snap_df["apy_cap_pct"].astype(float)
    out["mkt_log_apy"] = np.log(snap_df["apy"].astype(float).clip(lower=0.3))
    out["mkt_contract_year"] = (snap_df["contract_end_season"] == snap.season).astype(float)
    signed_as_rookie = snap_df["year_signed"].astype("Float64") == snap_df["draft_year"].astype("Float64")
    out["mkt_rookie_deal"] = signed_as_rookie.fillna(False).astype(float)
    return out


def snapshot_features(con: duckdb.DuckDBPyConnection, snap: MaddenSnapshot) -> pd.DataFrame:
    snap_df = con.execute(
        "SELECT * FROM marts.player_snapshot WHERE snapshot_id = ? AND gsis_id IS NOT NULL",
        [snap.snapshot_id],
    ).df()
    snap_df["family"] = snap_df["position_group"].map(FAMILY)
    # Madden features are computed over the full roster (depth rank, team context need OL/ST too)
    mad = _madden_features(snap_df)
    bio = _bio_features(snap_df, snap)
    ctx = _team_context(con, snap_df, snap)
    mkt = _market(snap_df, snap)
    keys = snap_df[
        [
            "snapshot_id",
            "season",
            "madden_id",
            "gsis_id",
            "name",
            "team_abbr",
            "position",
            "position_group",
            "family",
        ]
    ]
    feats = pd.concat([keys, mad, bio, ctx, mkt], axis=1)
    feats = feats[feats["position_group"].isin(MODELLED_GROUPS)].copy()

    pop = feats[["gsis_id", "family"]]
    last_week = REGULAR_SEASON_WEEKS[snap.season]
    prior = Window(snap.season - 1, 1, REGULAR_SEASON_WEEKS.get(snap.season - 1, 18))
    to_date = Window(snap.season, 1, snap.cutoff_week) if snap.cutoff_week > 0 else None
    target = Window(snap.season, snap.cutoff_week + 1, last_week)

    feats = feats.merge(_production(con, prior, pop, "prod_prior"), on=["gsis_id", "family"], how="left")
    feats = feats.merge(_production(con, to_date, pop, "prod_ytd"), on=["gsis_id", "family"], how="left")
    feats = feats.merge(_usage(con, prior.season, prior.week_to, "use_prior"), on="gsis_id", how="left")
    feats = feats.merge(_usage(con, snap.season, snap.cutoff_week, "use_ytd"), on="gsis_id", how="left")

    # precision-weighted blend of prior-season and to-date evidence: the best production prior.
    # Last season's evidence is discounted by half (role, scheme, and health change year to year).
    rel_prior = feats["prod_prior_rel"].fillna(0) * 0.5
    rel_ytd = feats["prod_ytd_rel"].astype(float).fillna(0)
    num = rel_prior * feats["prod_prior_z"].fillna(0) + rel_ytd * feats["prod_ytd_z"].astype(float).fillna(0)
    feats["prod_blend_z"] = num / (rel_prior + rel_ytd).replace(0, np.nan)
    feats["prod_blend_rel"] = (rel_prior + rel_ytd).clip(upper=1)

    tgt = impact(con, target, pop)[["gsis_id", "family", "z_raw", "z", "den", "reliability", "rate", "games"]]
    tgt = tgt.rename(
        columns={
            "z_raw": "target_z",
            "z": "target_z_shrunk",
            "den": "target_n",
            "reliability": "target_weight",
            "rate": "target_rate",
            "games": "target_games",
        }
    )
    feats = feats.merge(tgt, on=["gsis_id", "family"], how="left")
    feats["snapshot_kind"] = snap.kind.value
    feats["target_weeks"] = target.week_to - target.week_from + 1
    return feats


def build_features(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    frames = []
    for snap in SNAPSHOTS:
        f = snapshot_features(con, snap)
        log.info("%s: %d feature rows, %d with target", snap.snapshot_id, len(f), f["target_z"].notna().sum())
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    warehouse.write_table(con, "marts", "features", feats)
    return feats


def feature_columns(df: pd.DataFrame) -> list[str]:
    prefixes = ("mad_", "bio_", "prod_", "use_", "mkt_", "ctx_")
    return [c for c in df.columns if c.startswith(prefixes)]
