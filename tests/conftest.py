"""Test fixtures. The numbers in this database are SYNTHETIC test values,
not real company figures; the real database comes from build_db.py."""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fintool.build_db import SCHEMA  # noqa: E402

ROWS = [
    # ticker, metric, year, value
    ("AAA", "revenue", 2022, 100e9), ("AAA", "revenue", 2023, 110e9), ("AAA", "revenue", 2024, 121e9),
    ("AAA", "net_income", 2022, 20e9), ("AAA", "net_income", 2023, 22e9), ("AAA", "net_income", 2024, 30e9),
    ("AAA", "total_assets", 2023, 300e9), ("AAA", "total_assets", 2024, 320e9),
    ("BBB", "revenue", 2022, 50e9), ("BBB", "revenue", 2023, 40e9), ("BBB", "revenue", 2024, 45e9),
    ("BBB", "net_income", 2022, 5e9), ("BBB", "net_income", 2023, -2e9), ("BBB", "net_income", 2024, 3e9),
    ("BBB", "operating_income", 2023, 1e9), ("BBB", "operating_income", 2024, 4e9),
    ("CCC", "revenue", 2023, 70e9), ("CCC", "revenue", 2024, 75e9),
    ("CCC", "net_income", 2023, 7e9), ("CCC", "net_income", 2024, 8e9),
]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO companies VALUES (?,?,?)",
                    [("AAA", "ALPHA ANALYTICS INC.", 1), ("BBB", "Beta Bank Corp", 2), ("CCC", "Gamma Co", 3)])
    con.executemany("INSERT INTO facts VALUES (?,?,?,?, 'USD', 'TestConcept', '0000-00-000000', '10-K')", ROWS)
    con.execute("INSERT INTO facts VALUES ('AAA','eps_diluted',2024,6.5,'USD/shares','EarningsPerShareDiluted','x','10-K')")
    con.commit()
    con.close()
    return path
