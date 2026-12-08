"""Match Madden 26 ratings <-> real-world 2025 NFL players, stats, and contracts.

There's no shared player ID between the Madden ratings (Kaggle/EA export) and
nflverse, so each Madden player is first resolved to an nflverse `gsis_id`,
and everything real-world (2025 stats, bio/draft info, the contract in force
during 2025) is then joined on that ID.

Resolution runs in tiers, most reliable first. Each Madden player and each
nflverse player can be claimed at most once (one-to-one):

  1. name_dob        exact normalized name + exact birth date
  2. name_dob_near   exact normalized name + birth date that differs only by a
                     data-entry slip (same date in an adjacent year, same
                     month/day-of-month digits swapped, or within 31 days)
  3. fuzzy_dob       similar name (nickname-aware) + exact birth date
  4. fuzzy_team      similar name (nickname-aware) + same 2025 team (from the
                     2025 stats table) + compatible position family

Birth date is the anchor because it disambiguates homonyms that a name+team
blocker can't (e.g. "Patrick Surtain II" vs his father, or two different
"Byron Young"s). Position is deliberately *not* used as a hard block in tiers
1-3: nflverse labels most edge rushers `LB`/`OLB` and many interior linemen
`DE`, so the previous team+position-group blocking silently failed on ~150
front-seven starters (Micah Parsons, Chris Jones, Cameron Heyward, ...).

Contracts: nflverse's contracts table is a *current* snapshot (it was pulled
during the 2026 offseason, so `is_active` means "active now", and most active
deals were signed in 2026). For a 2025-season analysis we instead take the
contract in force during 2025: signed in or before 2025 with a span covering
2025, most recently signed first, ties broken by higher APY.

Outputs:
  data/processed/madden_clean.csv     full Madden ratings dataset, lightly cleaned
  data/processed/players_merged.csv   Madden players + matched 2025 stats / bio / contract
  data/processed/match_stats.json     match-rate diagnostics
  data/processed/match_audit.csv      every Madden player's match tier/score, for review
"""

import json
import os
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

SEASON = 2025
NAME_MATCH_THRESHOLD = 85
MATCH_TIERS = ["name_dob", "name_dob_near", "fuzzy_dob", "fuzzy_team"]

# Madden's granular position labels -> broad position group used in the notebooks.
MADDEN_POSITION_GROUP = {
    "Quarterback": "QB",
    "Halfback": "RB",
    "Fullback": "RB",
    "Wide Receiver": "WR",
    "Tight End": "TE",
    "Left Tackle": "OL",
    "Left Guard": "OL",
    "Center": "OL",
    "Right Guard": "OL",
    "Right Tackle": "OL",
    "Left Edge": "EDGE",
    "Right Edge": "EDGE",
    "Defensive Tackle": "DL",
    "Mike Backer": "LB",
    "Sam Backer": "LB",
    "Weak Backer": "LB",
    "Cornerback": "DB",
    "Free Safety": "DB",
    "Strong Safety": "DB",
    "Kicker": "ST",
    "Punter": "ST",
    "Long Snapper": "ST",
}

# Position *families* used only as a sanity check in the team-based fuzzy tier.
# Families are wide on purpose: the two sources disagree on EDGE/LB/DL labels,
# and players move between WR/RB/TE or CB/S.
POSITION_FAMILY = {
    "QB": "QB",
    "RB": "SKILL", "WR": "SKILL", "TE": "SKILL",
    "OL": "OL",
    "EDGE": "FRONT", "DL": "FRONT", "LB": "FRONT",
    "DB": "DB",
    "ST": "ST",
}
NFLVERSE_POSITION_FAMILY = {
    "QB": "QB",
    "RB": "SKILL", "FB": "SKILL", "WR": "SKILL", "TE": "SKILL",
    "OT": "OL", "OL": "OL", "G": "OL", "LG": "OL", "RG": "OL", "LT": "OL", "RT": "OL", "C": "OL",
    "DE": "FRONT", "ED": "FRONT", "OLB": "FRONT", "DT": "FRONT", "NT": "FRONT", "IDL": "FRONT",
    "DL": "FRONT", "LB": "FRONT", "ILB": "FRONT", "MLB": "FRONT",
    "CB": "DB", "DB": "DB", "S": "DB", "SAF": "DB", "FS": "DB", "SS": "DB",
    "K": "ST", "P": "ST", "LS": "ST",
}

_SUFFIX_RE = re.compile(r"\s+(jr|sr|ii|iii|iv|v)$")


def normalize_name(name):
    """Lowercase ASCII name with punctuation and generational suffixes removed.

    "D.J. Reader" -> "dj reader", "Tre' Harris" -> "tre harris",
    "Gervon Dexter Sr" -> "gervon dexter", "Patrick Surtain II" -> "patrick surtain".
    """
    if pd.isna(name):
        return ""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    name = name.lower().replace(".", "").replace("'", "").replace("-", " ")
    name = re.sub(r"\s+", " ", name).strip()
    name = _SUFFIX_RE.sub("", name).strip()
    return name


def name_similarity(a, b):
    """Name similarity in [0, 100], nickname-aware.

    Plain token_sort_ratio misses common first-name variants ("chig okonkwo" vs
    "chigoziem okonkwo", "foye oluokun" vs "foyesade oluokun"). If last names
    match exactly and one first name is a prefix of the other (or they share a
    3-letter stem, e.g. kenny/kenneth), treat it as a strong match.
    """
    if not a or not b:
        return 0.0
    score = fuzz.token_sort_ratio(a, b)
    ta, tb = a.split(), b.split()
    if len(ta) >= 2 and len(tb) >= 2 and ta[-1] == tb[-1]:
        fa, fb = ta[0], tb[0]
        if fa.startswith(fb) or fb.startswith(fa) or (len(fa) >= 3 and len(fb) >= 3 and fa[:3] == fb[:3]):
            score = max(score, 90.0)
    return float(score)


def dob_near(a, b):
    """True if two ISO birth dates plausibly describe the same person despite a data-entry slip."""
    if pd.isna(a) or pd.isna(b):
        return False
    da, db = pd.Timestamp(a), pd.Timestamp(b)
    if abs((da - db).days) <= 31:
        return True
    if da.month == db.month and da.day == db.day and abs(da.year - db.year) == 1:
        return True
    if da.year == db.year and da.month == db.day and da.day == db.month:
        return True
    return False


# Madden's roster export abbreviates the two New York teams ("NY Giants"/"NY Jets") while nflverse's
# team_name crosswalk uses the full name ("New York Giants"/"New York Jets"). Without this fix those two
# teams' 132 players never match on team (0%) -- a silent full-roster gap rather than ordinary noise.
MADDEN_TEAM_NAME_FIX = {
    "NY Giants": "New York Giants",
    "NY Jets": "New York Jets",
}


def load_madden():
    df = pd.read_csv(os.path.join(RAW_DIR, "Madden_26_Player_Ratings_Week-15.csv"))
    df["team"] = df["team"].replace(MADDEN_TEAM_NAME_FIX)
    df["position_group"] = df["position"].map(MADDEN_POSITION_GROUP).fillna("Other")
    df["name_norm"] = df["name"].map(normalize_name)
    return df


def load_teams():
    return pd.read_csv(os.path.join(RAW_DIR, "nfl_teams.csv"))


def load_nfl_players():
    """nflverse player universe, restricted to players whose careers overlap the season."""
    players = pd.read_csv(os.path.join(RAW_DIR, "nfl_players.csv"), low_memory=False)
    players = players[players["gsis_id"].notna()].copy()
    in_window = (players["last_season"].fillna(0) >= SEASON - 1) & (
        players["rookie_season"].fillna(SEASON) <= SEASON
    )
    players = players[in_window].copy()
    players["name_norm"] = players["display_name"].map(normalize_name)
    return players.reset_index(drop=True)


def load_stats(teams):
    abbr_to_name = dict(zip(teams["team_abbr"], teams["team_name"]))
    stats = pd.read_csv(os.path.join(RAW_DIR, f"nfl_player_stats_{SEASON}.csv"), low_memory=False)
    stats = stats.rename(columns={"player_id": "gsis_id"})
    stats["team_name"] = stats["recent_team"].map(abbr_to_name)
    return stats


def select_season_contracts(contracts, season=SEASON):
    """One row per gsis_id: the contract in force during `season`.

    In force = signed in or before `season`, with a span (year_signed .. year_signed + years - 1)
    covering it. Among several (released players' old deals stay on file), the most recently
    signed wins; ties (e.g. a practice-squad deal then an active-roster deal in the same year)
    go to the higher APY.
    """
    c = contracts[contracts["gsis_id"].notna()].copy()
    end_year = c["year_signed"] + c["years"].fillna(1) - 1
    c = c[(c["year_signed"] <= season) & (end_year >= season)]
    c = c.sort_values(["gsis_id", "year_signed", "apy"], ascending=[True, False, False])
    return c.drop_duplicates("gsis_id", keep="first")


def load_contracts():
    contracts = pd.read_csv(os.path.join(RAW_DIR, "nfl_contracts.csv"), low_memory=False)
    contracts = select_season_contracts(contracts)
    cols = ["gsis_id", "year_signed", "years", "value", "apy", "guaranteed", "apy_cap_pct"]
    return contracts[cols].rename(
        columns={"value": "contract_value", "years": "contract_years", "guaranteed": "contract_guaranteed"}
    )


def _candidates(madden, players, stats):
    """All plausible (madden id, gsis_id, tier, score) candidate pairs."""
    rows = []

    # tiers 1-3: anchored on birth date (exact or near) -- compare names within DOB neighbourhoods
    players_by_name = players.groupby("name_norm")
    players_by_dob = players.groupby("birth_date")
    for m in madden.itertuples(index=False):
        if m.name_norm in players_by_name.groups:
            for p in players_by_name.get_group(m.name_norm).itertuples(index=False):
                if p.birth_date == m.birthday:
                    rows.append((m.id, p.gsis_id, "name_dob", 100.0))
                elif dob_near(p.birth_date, m.birthday):
                    rows.append((m.id, p.gsis_id, "name_dob_near", 100.0))
        if m.birthday in players_by_dob.groups:
            for p in players_by_dob.get_group(m.birthday).itertuples(index=False):
                score = name_similarity(m.name_norm, p.name_norm)
                if NAME_MATCH_THRESHOLD <= score < 100:
                    rows.append((m.id, p.gsis_id, "fuzzy_dob", score))

    # tier 4: same 2025 team (from stats, i.e. who actually played there) + position family
    s = stats.merge(players[["gsis_id", "name_norm"]], on="gsis_id", how="inner")
    s["family"] = s["position"].map(NFLVERSE_POSITION_FAMILY)
    stats_by_team = s.groupby("team_name")
    for m in madden.itertuples(index=False):
        if m.team not in stats_by_team.groups:
            continue
        fam = POSITION_FAMILY.get(m.position_group)
        for p in stats_by_team.get_group(m.team).itertuples(index=False):
            if p.family != fam:
                continue
            score = name_similarity(m.name_norm, p.name_norm)
            if score >= NAME_MATCH_THRESHOLD:
                rows.append((m.id, p.gsis_id, "fuzzy_team", score))

    return pd.DataFrame(rows, columns=["id", "gsis_id", "match_tier", "real_match_score"])


def resolve_matches(madden, players, stats):
    """Greedy one-to-one assignment: best tier first, then highest name score.

    A pair is only accepted if neither the Madden player nor the nflverse player
    has already been claimed, so two Madden rows can never share one gsis_id.
    """
    cand = _candidates(madden, players, stats)
    cand["tier_rank"] = cand["match_tier"].map({t: i for i, t in enumerate(MATCH_TIERS)})
    cand = cand.sort_values(["tier_rank", "real_match_score"], ascending=[True, False])

    used_m, used_p, keep = set(), set(), []
    for row in cand.itertuples(index=False):
        if row.id in used_m or row.gsis_id in used_p:
            continue
        used_m.add(row.id)
        used_p.add(row.gsis_id)
        keep.append(row)
    out = pd.DataFrame(keep, columns=cand.columns).drop(columns="tier_rank")
    return out


def build_real_table(players, stats, contracts):
    """One row per gsis_id: bio/draft info for every player, plus 2025 stats and contract when present."""
    bio = players[
        ["gsis_id", "display_name", "birth_date", "college_name", "height", "weight",
         "draft_year", "draft_round", "draft_pick", "rookie_season"]
    ].rename(columns={"height": "height_in_bio", "weight": "weight_bio", "college_name": "college_bio",
                      "display_name": "player_display_name"})
    stat_cols = [c for c in stats.columns if c not in ("team_name", "player_display_name")]
    real = bio.merge(stats[stat_cols], on="gsis_id", how="left")
    real = real.merge(contracts, on="gsis_id", how="left")
    return real


def main():
    os.makedirs(PROC_DIR, exist_ok=True)

    madden = load_madden()
    teams = load_teams()
    players = load_nfl_players()
    stats = load_stats(teams)
    contracts = load_contracts()

    madden.to_csv(os.path.join(PROC_DIR, "madden_clean.csv"), index=False)

    matches = resolve_matches(madden, players, stats)
    assert matches["id"].is_unique and matches["gsis_id"].is_unique, "match is not one-to-one"

    real = build_real_table(players, stats, contracts)
    real = real.rename(columns={c: f"real_{c}" for c in real.columns if c != "gsis_id"})

    merged = madden.merge(matches, on="id", how="left").merge(real, on="gsis_id", how="left")
    assert len(merged) == len(madden), "join changed the Madden row count"
    merged["has_real_match"] = merged["gsis_id"].notna()
    merged.to_csv(os.path.join(PROC_DIR, "players_merged.csv"), index=False)

    audit = merged[["id", "name", "team", "position", "birthday", "gsis_id", "match_tier",
                    "real_match_score", "real_player_display_name", "real_birth_date", "real_recent_team"]]
    audit.to_csv(os.path.join(PROC_DIR, "match_audit.csv"), index=False)

    n = len(madden)
    diag = {
        "season": SEASON,
        "madden_players": int(n),
        "nflverse_players_in_window": int(len(players)),
        "nflverse_players_with_2025_stats": int(len(stats)),
        "nflverse_players_with_2025_contract": int(len(contracts)),
        "matched_to_real": int(merged["has_real_match"].sum()),
        "matched_by_tier": {t: int((merged["match_tier"] == t).sum()) for t in MATCH_TIERS},
        "matched_with_stats": int(merged["real_games"].notna().sum()),
        "matched_with_contract": int(merged["real_apy"].notna().sum()),
        "match_rate_pct": round(100 * merged["has_real_match"].mean(), 2),
        "stats_rate_pct": round(100 * merged["real_games"].notna().mean(), 2),
        "contract_rate_pct": round(100 * merged["real_apy"].notna().mean(), 2),
        "min_team_match_rate_pct": round(100 * merged.groupby("team")["has_real_match"].mean().min(), 2),
    }
    with open(os.path.join(PROC_DIR, "match_stats.json"), "w") as f:
        json.dump(diag, f, indent=2)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
