"""Separate analytical results from filesystem writes and interactive display."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import pandas as pd


def settings(study: str, directory: Path | None = None) -> dict:
    root = directory or Path(__file__).with_name("configs")

    def read(name):
        return json.loads((root / f"{name}.json").read_text(encoding="utf-8"))

    cfg = read("common") | read(study)
    if cfg["judgment"]["boot"]["level"] != 0.9:
        raise ValueError("The replication tables have fixed 90% headings")
    if study == "regime":
        ticks = cfg["cost_scenarios"]["ticks"]
        if (
            not ticks
            or ticks[0] != 0
            or ticks != sorted(set(ticks))
            or any(type(t) is not int for t in ticks)
        ):
            raise ValueError("Cost scenarios require ascending integer ticks starting at zero")
        if cfg["rs"].get("switching_mean", False):
            raise ValueError("The daily filter assumes a common mean")
    if study == "vkospi" and cfg["rule1"]["q_base"] not in cfg["rule1"]["q_grid"]:
        raise ValueError("Include q_base in q_grid")
    return cfg


@dataclass
class Report:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    paths: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict = field(default_factory=dict)
    no_index: set[str] = field(default_factory=set)

    def add(self, frame: pd.DataFrame, name: str, index: bool = True):
        if name in self.tables:
            raise ValueError(f"Duplicate table: {name}")
        self.tables[name] = frame
        if not index:
            self.no_index.add(name)

    def figure(self, fig, name):
        from matplotlib import pyplot as plt

        self.figures[name] = fig
        plt.close(fig)

    @property
    def checks(self):
        return pd.concat([t for t in self.tables.values() if "통과" in t], ignore_index=True)

    def write(self, root: Path, cfg: dict, hashes: dict) -> None:
        root.mkdir(exist_ok=False, parents=True)
        for folder, frames in (("tables", self.tables), ("paths", self.paths)):
            (root / folder).mkdir()
            for name, t in frames.items():
                t.to_csv(
                    root / folder / f"{name}.csv",
                    index=name not in self.no_index,
                    encoding="utf-8-sig",
                    lineterminator="\n",
                )
        if self.figures:
            (root / "figures").mkdir()
        for name, fig in self.figures.items():
            fig.savefig(root / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        meta = {
            "config": cfg,
            "input_sha256": hashes,
            "python": platform.python_version(),
            "versions": {
                p: version(p)
                for p in ("numpy", "pandas", "scipy", "statsmodels", "arch", "matplotlib")
            },
            "checks": len(self.checks),
            "passed": int(self.checks["통과"].sum()),
        }
        (root / "run.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
