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
    assert {r["pricing"]:int(r["hits"]) for r in read("R010")} == dict(close=5,iv=0,black=5,parity=5)
    fwd = {key(r):r for r in read("R011","comparison") if r["sample"]=="all"}
    joint = {(key(r),r["version"],r["sample"]):r for r in read("R012","comparison")}
    sample = {(key(r),r["version"],r["sample"]):r for r in read("R013","comparison")}
    final = read("R014","comparison")
    assert len(final)==20 and len(fwd)==10
    for k in risk:
        assert fwd[k]["old_hits"] == risk[k]["breaches"]
        assert fwd[k]["new_hits"] == joint[k,"R011","all"]["hits"]
        for version in ("R004","R011","R012"):
            krx, proxy = (sample[k,version,s] for s in ("krx","proxy"))
            assert (krx["n"],proxy["n"]) == ("2378","48")
            assert int(krx["hits"])+int(proxy["hits"]) == int(joint[k,version,"all"]["hits"])
    for row in final:
        ref = sample[key(row),"R012","krx"]
        assert ref["hits"] == row["old"]
        assert isclose(float(ref["score_bp"]),float(row["old_score"]))
        assert int(row["new"]) == int(row["old"])+int(row["added"])-int(row["removed"])
        assert isclose(float(row["pct"]),100*int(row["new"])/2378)
        if row["method"]=="EWMA" and row["version"]=="cov_only":
            assert row["added"]==row["removed"]=="0"
    print("OK: VaR, ES, traffic lights, attribution and matched IV samples")


if __name__ == "__main__":
    main()
