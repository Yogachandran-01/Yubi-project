import csv
import os

import pytest

from bondengine.cli import main

ROOT = os.path.dirname(os.path.dirname(__file__))
SAMPLE = os.path.join(ROOT, "data", "sample_bonds.csv")
CURVE = os.path.join(ROOT, "data", "sample_curve.csv")


def test_demo_end_to_end_is_deterministic(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for out in (a, b):
        main(["demo", "--input", SAMPLE, "--curve", CURVE, "--output", str(out), "--zspread-n", "20"])
    assert a.read_bytes() == b.read_bytes()
    rows = list(csv.DictReader(open(a)))
    assert len(rows) == 2000
    assert all(float(r["mod_duration"]) > 0 and float(r["dv01"]) > 0 for r in rows)
    # sample quotes were generated from yields in [2%, 9%]
    assert all(0.015 < float(r["ytm"]) < 0.095 for r in rows)


def test_bad_input_fails_loudly(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("isin,coupon_rate,frequency,issue_date,maturity_date,day_count,bdc,market_clean_price\n"
                   "X,0.05,3,2020-01-01,2030-01-01,30/360US,UNADJUSTED,99\n")
    with pytest.raises(ValueError, match="bad.csv:2"):
        main(["price", "--input", str(bad), "--output", str(tmp_path / "o.csv")])
