"""Local CSV contract. Only the optional migration step reads notebook JSON."""

from __future__ import annotations

import ast
import base64
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = {
    "regime": ("daily", "cycles", "ev", "panel", "ev10", "panel10", "miss10"),
    "vkospi": ("px", "daily", "opt", "cyc", "fc1", "fc21", "main7", "sig7"),
}


def extract(study: str, notebook: Path, dest: Path) -> None:
    """Decode only the expected literal dictionary. Never import or run notebook cells."""
    marker, decode = (
        ("DATA", zlib.decompress) if study == "regime" else ("PAYLOAD", gzip.decompress)
    )
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        src = "".join(cell["source"]).lstrip()
        if cell["cell_type"] != "code" or not src.startswith(f"{marker} = {{"):
            continue
        node = ast.parse(src).body[0]
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            raise TypeError("Expected a dictionary of compressed CSV tables")
        payload = ast.literal_eval(node.value)
        if set(payload) != set(TABLES[study]):
            raise ValueError(f"Unexpected {study} table list: {list(payload)}")
        raw = {
            k: decode(base64.b64decode("".join(payload[k].split()), validate=True))
            for k in TABLES[study]
        }
        dest.mkdir(exist_ok=True, parents=True)
        if any((dest / f"{k}.csv").exists() for k in raw):
            raise FileExistsError(f"Choose a fresh extraction directory: {dest}")
        for k, data in raw.items():
            (dest / f"{k}.csv").write_bytes(data)
        return
    raise ValueError(f"No {marker} payload in {notebook.name}")


def validate_calendar(cal: pd.DatetimeIndex, cycles: pd.DataFrame) -> None:
    """Reject ambiguous calendars before positional signal and fill lookups."""
    if not cal.is_monotonic_increasing or cal.has_duplicates or cal.hasnans:
        raise ValueError("Calendar must be sorted and unique")
    if (
        cycles.index.has_duplicates
        or not cycles.roll.is_monotonic_increasing
        or cycles.roll.duplicated().any()
    ):
        raise ValueError("Duplicate or out-of-order monthly cycles")
    for date, key in (("roll", "i_roll"), ("expiry", "i_exp")):
        active = cycles.loc[cycles.complete] if date == "expiry" else cycles
        actual = cal.get_indexer(active[date])
        if (actual < 0).any() or not np.array_equal(actual, active[key].to_numpy()):
            raise ValueError(f"Calendar mismatch for {key}")


def load_tables(study: str, root: Path) -> dict[str, pd.DataFrame]:
    """Load one study. Codes stay strings and all dates use the same precision."""

    def read(name, **kw):
        return pd.read_csv(root / f"{name}.csv", **kw)

    cycle_dates = ["prev_expiry", "roll", "expiry", "nominal"]
    cycles = read(
        "cycles" if study == "regime" else "cyc",
        index_col=0,
        dtype={"code": str},
        parse_dates=cycle_dates,
    ).rename_axis("j")
    daily = read("daily", index_col=0, parse_dates=[0]).rename_axis("date")
    cal = daily.index
    validate_calendar(cal, cycles)
    if study == "vkospi":
        aligned = {
            k: read(k, index_col="date", parse_dates=["date"]) for k in ("px", "fc1", "fc21")
        }
        for name, table in aligned.items():
            if not table.index.equals(cal):
                raise ValueError(f"{name} must align with the trading calendar")
        opt = read("opt", parse_dates=["date"], dtype={"cp": str, "expiry_code": str})
        if opt.duplicated(["date", "expiry_code", "cp", "strike"]).any():
            raise ValueError("Duplicate option quote")
        return dict(
            aligned,
            daily=daily,
            cyc=cycles,
            opt=opt,
            main7=read("main7", index_col="j"),
            sig7=read("sig7", index_col="roll", parse_dates=["roll"]),
        )
    data = {"daily": daily, "cycles": cycles}
    for name in ("ev", "ev10", "miss10"):
        data[name] = read(
            name, index_col=0, parse_dates=["roll", "expiry"], dtype={"code": str}
        ).rename_axis("j")
        table = data[name]
        if table.index.has_duplicates or not table[["roll", "expiry"]].equals(
            cycles.loc[table.index, ["roll", "expiry"]]
        ):
            raise ValueError(f"Invalid monthly cycle in {name}")
    included, omitted = data["ev10"].index, data["miss10"].index
    if not included.intersection(omitted).empty or set(included.union(omitted)) != set(
        data["ev"].index
    ):
        raise ValueError("10% included and omitted cycles must partition the 5% sample")
    for suffix in ("", "10"):
        table = data["ev" + suffix]
        panel = read("panel" + suffix, parse_dates=["date"])
        if set(panel.j) != set(table.index) or not table.roll.is_monotonic_increasing:
            raise ValueError(f"Mismatched cycles and panel{suffix}")
        for j, g in panel.groupby("j"):
            expected = cal[(cal >= table.at[j, "roll"]) & (cal <= table.at[j, "expiry"])]
            if not pd.DatetimeIndex(g.date).equals(expected):
                raise ValueError(f"Non-contiguous panel{suffix} in cycle {j}")
        data["panel" + suffix] = panel
    return data


def by_cycle(panel: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {j: g.drop(columns="j").set_index("date") for j, g in panel.groupby("j")}
