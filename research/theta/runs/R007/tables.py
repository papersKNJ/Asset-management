from pathlib import Path

import pandas as pd

out = Path(__file__).parent


def table(name, cols):
    t = pd.read_csv(out / (name + ".csv"))[cols.split()]
    print("| " + " | ".join(t.columns) + " |")
    print("|" + "---|" * len(t.columns))
    for row in t.itertuples(index=False, name=None):
        print(
            "| "
            + " | ".join(
                "—" if pd.isna(v) else f"{v:.4f}" if isinstance(v, float) else str(v) for v in row
            )
            + " |"
        )
    print()


table("summary", "group strategy n hits early first signal_avg held calendar gamma vega")
table("summary", "group strategy total_pct cagr mdd sharpe sortino mean_bp worst5 worst5sum")
print("## S0 대비 신호 변화와 최대 손익 차이\n")
table("changes", "group strategy lost new delayed faster same changed max_roll max_diff_bp")
print("## S0 대비 차이의 95% 구간\n")
table("ci", "group strategy cagr_low cagr_high sortino_low sortino_high finite")
