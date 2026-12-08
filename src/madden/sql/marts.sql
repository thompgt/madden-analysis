-- Analysis marts consumed by the notebooks.

CREATE SCHEMA IF NOT EXISTS marts;

CREATE OR REPLACE TABLE marts.teams AS
SELECT DISTINCT ON (team_abbr) team_abbr, team_name, team_nick, team_conf, team_division
FROM raw.teams;

-- Official regular-season totals per player-season.
CREATE OR REPLACE TABLE staging.player_season AS
SELECT * EXCLUDE (player_id), player_id AS gsis_id
FROM raw.player_stats_reg;

-- Each Madden snapshot row + that season's official stat line and in-force contract, with the
-- `real_` column names the analysis notebooks use. One row per Madden player per snapshot.
CREATE OR REPLACE TABLE marts.players_merged AS
SELECT
    s.* EXCLUDE (height_in, weight_lb),
    s.height_in                     AS height,
    s.weight_lb                     AS weight,
    t.team_name                     AS team,
    s.gsis_id IS NOT NULL           AS has_real_match,
    s.match_score                   AS real_match_score,
    s.draft_round                   AS real_draft_round,
    s.draft_pick                    AS real_draft_pick,
    s.draft_year                    AS real_draft_year,
    s.apy                           AS real_apy,
    s.apy_cap_pct                   AS real_apy_cap_pct,
    s.year_signed                   AS real_year_signed,
    s.contract_years                AS real_contract_years,
    ps.games                        AS real_games,
    ps.recent_team                  AS real_recent_team,
    ps.completions                  AS real_completions,
    ps.attempts                     AS real_attempts,
    ps.passing_yards                AS real_passing_yards,
    ps.passing_epa                  AS real_passing_epa,
    ps.passing_cpoe                 AS real_passing_cpoe,
    ps.carries                      AS real_carries,
    ps.rushing_yards                AS real_rushing_yards,
    ps.rushing_epa                  AS real_rushing_epa,
    ps.targets                      AS real_targets,
    ps.receptions                   AS real_receptions,
    ps.receiving_yards              AS real_receiving_yards,
    ps.receiving_epa                AS real_receiving_epa,
    ps.def_sacks                    AS real_def_sacks,
    ps.def_interceptions            AS real_def_interceptions
FROM marts.player_snapshot s
LEFT JOIN marts.teams t ON t.team_abbr = s.team_abbr
LEFT JOIN staging.player_season ps ON ps.gsis_id = s.gsis_id AND ps.season = s.season;
