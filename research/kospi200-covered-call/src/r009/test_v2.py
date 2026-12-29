"""Synthetic checks, no private prices required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from R009_v2 import Z, attribute, bound_loss, interval, run


def day(m=0.1, delta=0.2, h=1.0, ref=0.0):
    return pd.DataFrame(
        [
            {
                "m": m,
                "alt_m": m,
                "q": 1.0,
                "net_delta": delta,
                "gamma_unit": 0.0,
                "h": h,
                "loss_pt": ref + m,
            }
        ]
    )


class Tests(unittest.TestCase):
    def test_isolation(self):
        for key, base, target, value in [
            ("magnitude", day(), day(m=0.3), 1),
            ("hedge", day(), day(delta=0.05), 1),
            ("context", day(), day(h=0.4), 1),
            ("sign", day(m=-0.3), day(m=0.3), 1),
            ("sign", day(m=-0.3, ref=0.35), day(m=0.3, ref=0.35), 1),
        ]:
            ans = attribute(base, target).iloc[0]
            self.assertAlmostEqual(ans[key], value)
            self.assertAlmostEqual(ans["diff"], value)
        self.assertEqual(attribute(day(), day(m=0.2)).iloc[0]["diff"], 0)
        x = attribute(day(), day(delta=0.15, m=0.18)).iloc[0]
        self.assertAlmostEqual(x.magnitude, 0.5)
        self.assertAlmostEqual(x.hedge, 0.5)

    def test_interval(self):
        ks = (100, 102)
        val = interval(ks, {94: 16, 97: 13, 100: 1, 102: 2, 104: 6, 107: 3}, 1.0)
        self.assertEqual(val[0], "ok")
        np.testing.assert_allclose(val[1:], [9, 9])
        self.assertEqual(interval(ks, {94: 16, 97: 13, 104: 6}, 1.0)[0], "missing")
        self.assertEqual(
            interval(ks, {94: 22, 97: 13, 104: 6, 107: 3}, 1.0)[0], "infeasible"
        )
        self.assertEqual(
            interval(ks, {94: 16.01, 97: 13, 104: 6, 107: 3}, 1.0, 0.01)[0], "ok"
        )

    def test_ends(self):
        for v, result in [(1, "always_hit"), (2, "mixed"), (3, "never_hit")]:
            self.assertEqual(bound_loss(4, v, 8, 7, (9, 10), (7, 7)), (2, 3, result))
        self.assertEqual(bound_loss(4, 3, 8, 7, (9, 10), (6, 9)), (1, 5, "mixed"))

    def test_csv_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            for s in ("R004", "R007"):
                (r / s).mkdir()
            t = pd.bdate_range("2025-01-05", periods=7)
            e = t[5]
            b = pd.DataFrame(
                {
                    "date": t,
                    "expiry": [e] * 5 + [t[-1] + pd.Timedelta(10, "D")] * 2,
                    "spot": 110.0,
                    "iv1": 0.2,
                    "iv2": 0.2,
                    "n": 1.0,
                    "nav": 10000.0,
                    "pnl": [0, -2, 0, -2, -2, -2, -2],
                    "k1": 100.0,
                    "k2": 102.0,
                    "rate": 0.0,
                    "delta": 0.1,
                    "gamma": 0.0,
                    "op": 9.0,
                    "settlement": 9.0,
                }
            )
            b["dte"] = (b.expiry - b.date).dt.days
            rows = []
            calls = []
            gap = np.array([-1.0, 0.0, 0.0, -0.5, -1.0, 0.0, 0.0])
            b["op"] += gap
            for i, x in b.iterrows():
                for k in (100, 102):
                    rows.append(
                        {
                            "date": x.date,
                            "expiry": x.expiry,
                            "code": f"X{i // 5}_{k}",
                            "strike": k,
                            "quantity": -0.5,
                            "mark": 110 - k + gap[i],
                            "theory": 110 - k,
                        }
                    )
                for k in [94, 97, 100, 102, 104, 107]:
                    calls.append(
                        {
                            "date": x.date,
                            "expiry": x.expiry,
                            "strike": k,
                            "cp": "C",
                            "kind": "monthly",
                            "volume": 3.0,
                            "close": 110 - k + (gap[i] if k in (100, 102) else 0.0),
                        }
                    )
                for k in [108, 109, 110]:
                    calls.append(
                        {
                            "date": x.date,
                            "expiry": x.expiry,
                            "strike": k,
                            "cp": "C",
                            "kind": "monthly",
                            "volume": 3.0,
                            "close": 111.0 - k,
                        }
                    )
                    calls.append(
                        {
                            "date": x.date,
                            "expiry": x.expiry,
                            "strike": k,
                            "cp": "P",
                            "kind": "monthly",
                            "volume": 3.0,
                            "close": 1.0,
                        }
                    )
                for k in [100, 102]:
                    calls.append(
                        {
                            "date": x.date,
                            "expiry": x.expiry,
                            "strike": k,
                            "cp": "P",
                            "kind": "monthly",
                            "volume": 3.0,
                            "close": 0.05,
                        }
                    )
            pd.DataFrame(calls).to_parquet(r / "chain.parquet")
            pd.DataFrame(rows).to_csv(r / "R004/legs.csv", index=False)
            b.to_csv(r / "R004/daily.csv", index=False)
            f = pd.DataFrame(
                {
                    "date": t[:-1],
                    "method": "EWMA",
                    "valid": True,
                    "sigma": 0.01,
                    "partial_symmetric": 0.11 * Z,
                    "cornish_fisher": 1.0,
                }
            )
            f.to_csv(r / "R004/forecasts.csv", index=False)
            z = pd.DataFrame(
                {
                    "date": t[:-1],
                    "next_date": t[1:],
                    "roll": t[1:] == e,
                    "moneyness": [0.06, 0.03, 0.06, 0.025, 0.08, 0.01],
                    "proxy": False,
                    "end_proxy": False,
                    "min_volume": 3,
                    "dte": b.dte.values[:-1],
                    "net_delta": 0.1,
                    "loss": -b.pnl.values[1:],
                    "var": 1.0,
                }
            )
            z["hit"] = z.loss > z["var"]
            z["basis"] = gap[:-1] - np.where(z.roll, 0.0, gap[1:])
            z["alt_basis"] = z.basis
            z["model_hit"] = z.loss + z.basis > z["var"]
            z["both_removed"] = z.hit & ~z.model_hit
            z.to_csv(r / "R007/daily.csv", index=False)
            run(r, r / "out", r / "chain.parquet", official=False)
            parity = pd.read_csv(r / "out/parity.csv")
            np.testing.assert_allclose(parity.A_t, 110)
            self.assertAlmostEqual(parity.parity_loss.iloc[0], 1.0)
            a = pd.read_csv(r / "out/bounds.csv")
            self.assertEqual(len(a), 18)
            self.assertEqual(a.iloc[0].result, "never_hit")
            self.assertEqual(a.loc[a.roll, "status_u"].iloc[0], "expiry")
            self.assertEqual(len(pd.read_csv(r / "out/pairs_main.csv")), 2)


if __name__ == "__main__":
    unittest.main()
