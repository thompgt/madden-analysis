-- Staging layer: typed, renamed, regular-season-only views over the raw Parquet extracts.
-- Raw views (schema `raw`) are created in Python from the Parquet directory layout.

CREATE SCHEMA IF NOT EXISTS staging;

CREATE OR REPLACE TABLE staging.players AS
SELECT
    gsis_id,
    display_name,
    TRY_CAST(birth_date AS DATE)          AS birth_date,
    position,
    position_group                        AS nfl_position_group,
    pfr_id,
    TRY_CAST(rookie_season AS INTEGER)    AS rookie_season,
    TRY_CAST(last_season AS INTEGER)      AS last_season,
    TRY_CAST(draft_year AS INTEGER)       AS draft_year,
    TRY_CAST(draft_round AS INTEGER)      AS draft_round,
    TRY_CAST(draft_pick AS INTEGER)       AS draft_pick,
    college_name,
    TRY_CAST(height AS DOUBLE)            AS height_in,
    TRY_CAST(weight AS DOUBLE)            AS weight_lb
FROM raw.players
WHERE gsis_id IS NOT NULL;

-- One row per player-game, regular season only.
CREATE OR REPLACE TABLE staging.player_week AS
SELECT
    player_id                             AS gsis_id,
    season, week, team AS team_abbr, opponent_team, position,
    completions, attempts, passing_yards, passing_tds, passing_interceptions,
    sacks_suffered, passing_air_yards, passing_epa, passing_cpoe,
    carries, rushing_yards, rushing_tds, rushing_fumbles_lost, rushing_epa,
    receptions, targets, receiving_yards, receiving_tds, receiving_fumbles_lost,
    receiving_air_yards, receiving_yards_after_catch, receiving_epa,
    target_share, air_yards_share, wopr,
    def_tackles_solo, def_tackles_for_loss, def_fumbles_forced, def_sacks, def_qb_hits,
    def_interceptions, def_pass_defended, def_tds
FROM raw.player_stats_week
WHERE season_type = 'REG';

-- Snap counts are keyed by PFR id; resolve to gsis_id through the players crosswalk.
CREATE OR REPLACE TABLE staging.snaps AS
SELECT
    p.gsis_id, s.season, s.week, s.team AS team_abbr, s.position,
    s.offense_snaps, s.offense_pct, s.defense_snaps, s.defense_pct, s.st_snaps
FROM raw.snap_counts s
JOIN staging.players p ON p.pfr_id = s.pfr_player_id
WHERE s.game_type = 'REG';

CREATE OR REPLACE TABLE staging.pfr_def_week AS
SELECT
    p.gsis_id, d.season, d.week, d.team AS team_abbr,
    d.def_targets, d.def_completions_allowed, d.def_yards_allowed, d.def_receiving_td_allowed,
    d.def_ints, d.def_times_blitzed, d.def_times_hurried, d.def_times_hitqb, d.def_sacks,
    d.def_pressures, d.def_tackles_combined, d.def_missed_tackles
FROM raw.pfr_def_week d
JOIN staging.players p ON p.pfr_id = d.pfr_player_id
WHERE d.game_type = 'REG';

CREATE OR REPLACE TABLE staging.pfr_pass_week AS
SELECT
    p.gsis_id, d.season, d.week, d.team AS team_abbr,
    d.passing_bad_throws, d.times_pressured, d.times_sacked, d.passing_drops
FROM raw.pfr_pass_week d
JOIN staging.players p ON p.pfr_id = d.pfr_player_id
WHERE d.game_type = 'REG';

-- Team-game context (offense quality, pass volume) for usage and environment features.
CREATE OR REPLACE TABLE staging.team_week AS
SELECT
    team AS team_abbr, season, week,
    attempts AS team_pass_attempts, carries AS team_carries, sacks_suffered AS team_sacks_suffered,
    passing_epa AS team_passing_epa, rushing_epa AS team_rushing_epa
FROM raw.team_stats_week
WHERE season_type = 'REG';

CREATE OR REPLACE TABLE staging.contracts AS
SELECT
    gsis_id, player, position, team,
    TRY_CAST(year_signed AS INTEGER)      AS year_signed,
    TRY_CAST(years AS INTEGER)            AS contract_years,
    value                                 AS contract_value,
    apy, guaranteed, apy_cap_pct,
    TRY_CAST(draft_round AS INTEGER)      AS draft_round
FROM raw.contracts
WHERE gsis_id IS NOT NULL AND apy > 0;

-- The contract in force for each player-season: signed in/before the season with a span covering it;
-- most recently signed wins, ties (practice-squad then active deal in one year) go to the higher APY.
-- The contracts source is a *current* snapshot, so "is_active" is deliberately ignored.
CREATE OR REPLACE TABLE staging.contract_season AS
WITH seasons AS (SELECT DISTINCT season FROM staging.player_week)
SELECT c.gsis_id, s.season, c.year_signed, c.contract_years, c.contract_value, c.apy,
       c.guaranteed, c.apy_cap_pct
FROM staging.contracts c
JOIN seasons s
  ON c.year_signed <= s.season
 AND c.year_signed + COALESCE(c.contract_years, 1) - 1 >= s.season
QUALIFY ROW_NUMBER() OVER (PARTITION BY c.gsis_id, s.season ORDER BY c.year_signed DESC, c.apy DESC) = 1;
