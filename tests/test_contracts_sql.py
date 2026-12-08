"""The contract-in-force rule, run against the real SQL file on stub tables."""

import duckdb

from madden.warehouse import run_sql_file


def _con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE SCHEMA staging")
    con.execute("CREATE TABLE staging.player_week AS SELECT 2025 AS season")
    con.execute("""
        CREATE TABLE staging.contracts AS SELECT * FROM (VALUES
            -- Rodgers: released players' old deals stay on file; the latest-signed deal covering 2025 wins
            ('rodgers', 2022, 5, 250.0, 50.3, 0.0, 0.0),
            ('rodgers', 2023, 3, 112.0, 37.5, 0.0, 0.0),
            ('rodgers', 2025, 1, 13.65, 13.65, 0.0, 0.0),
            -- extension signed for 2026 must not be used for 2025
            ('mcduffie', 2025, 2, 8.0, 4.0, 0.0, 0.0),
            ('mcduffie', 2026, 1, 4.85, 4.85, 0.0, 0.0),
            -- practice-squad then active deal in the same year: higher APY wins
            ('prater', 2025, 1, 0.315, 0.315, 0.0, 0.0),
            ('prater', 2025, 1, 1.255, 1.255, 0.0, 0.0),
            -- expired before 2025
            ('retired', 2020, 3, 30.0, 10.0, 0.0, 0.0)
        ) t(gsis_id, year_signed, contract_years, contract_value, apy, guaranteed, apy_cap_pct)
    """)
    run_sql_file(con, "contract_season.sql")
    return con


def test_contract_in_force_rules() -> None:
    rows = dict(
        _con()
        .execute("SELECT gsis_id, apy::DOUBLE FROM staging.contract_season WHERE season = 2025")
        .fetchall()
    )
    assert rows == {"rodgers": 13.65, "mcduffie": 4.0, "prater": 1.255}
