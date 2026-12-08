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
