"""Check the published aggregates with Python's standard library."""
import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).parent / "tables"


def read(run, name="summary"):
    with (ROOT / run / (name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["method"], row["model"]


def zone(n):
    return "green" if n <= 4 else "amber" if n <= 9 else "red"


def main():
    risk = {key(r):r for r in read("R004")}
    assert len(risk) == 10
    for r in risk.values():
        assert int(r["n"]) == 2426
        assert isclose(float(r["PF"]), int(r["breaches"])/2426)
    es = read("R006")
    assert len(es) == 20
    for r in es:
        v = risk[key(r)]
        assert r["n"] == v["n"] and int(r["below_var"]) == 0
        if float(r["confidence"]) == .99:
            assert r["hits"] == v["breaches"]
            assert isclose(float(r["var_pct"]),float(v["mean_var_pct"]))
    lights = read("R005")
    assert len(lights)==10
    for r in lights:
        n = int(r["hits"])+int(r["missing"])
        assert n == int(r["exceptions"]) and zone(n)==r["zone"]
        assert zone(int(r["valid_hits"]))==r["valid_zone"]
        assert isclose(float(r["lee_equiv"]),250*float(risk[key(r)]["PF"]))
        assert sum(int(r[c]) for c in ("green","amber","red")) == 2252
    for r in read("R005","quarterly"):
        assert int(r["missing"])+int(r["observed"]) == 250
        assert zone(int(r["hit"])+int(r["missing"])) == r["zone"]
    for r in read("R008","sources"):
        assert isclose(float(r["change"]),sum(float(r[k]) for k in ("price","dividend","option","interest")),abs_tol=1e-7)
    print("OK: VaR, ES, traffic lights and strategy attribution")


if __name__ == "__main__":
    main()
