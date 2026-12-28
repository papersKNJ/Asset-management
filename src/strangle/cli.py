"""Command-line entry points for extraction, execution and local verification."""

import argparse
import hashlib
import json
from pathlib import Path

from .data import TABLES, extract, load_tables
from .report import settings


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(study: str, output: Path, manifest: Path) -> list[str]:
    """Exact hashes compare original CSV bytes including labels, ordering and float text."""
    expected = json.loads(manifest.read_text(encoding="utf-8"))[study]
    actual = {f.stem: _hash(f) for f in (output / "tables").glob("*.csv")}
    return sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))


def _setup_plots():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = [
        "Malgun Gothic",
        "AppleGothic",
        "Apple SD Gothic Neo",
        "NanumGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]
    selected = next((n for n in fonts if n in installed), None)
    if selected:
        matplotlib.rcParams["font.family"] = selected
    else:
        print("No Korean font found. Korean plot labels may be missing.")
    matplotlib.rcParams["axes.unicode_minus"] = False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="strangle")
    actions = parser.add_subparsers(dest="action", required=True)
    source = actions.add_parser(
        "extract", help="Decode embedded CSV files without executing notebook code"
    )
    run = actions.add_parser("run", help="Run one study from local CSV files")
    check = actions.add_parser("verify", help="Compare local table files with the original run")
    for action in (source, run, check):
        action.add_argument("study", choices=TABLES)
    source.add_argument("notebook", type=Path)
    source.add_argument("directory", type=Path)
    run.add_argument("directory", type=Path)
    run.add_argument("--out", type=Path, required=True, help="New directory for this run")
    run.add_argument(
        "--config-dir", type=Path, help="Directory containing common.json and study JSON"
    )
    run.add_argument(
        "--figures", action="store_true", help="Save the original analytical plots as PNG"
    )
    check.add_argument("output", type=Path)
    check.add_argument("--manifest", type=Path, default=Path("reports/checksums.json"))
    args = parser.parse_args(argv)
    study = args.study
    if args.action == "extract":
        extract(study, args.notebook, args.directory)
        print(f"{study} — extracted {len(TABLES[study])} tables")
        return 0
    if args.action == "verify":
        mismatches = verify(study, args.output, args.manifest)
        if mismatches:
            print("Missing, extra or different tables", *mismatches, sep="\n")
            return 1
        print(f"{study} — all CSV files match the original run")
        return 0
    if args.out.exists():
        parser.error("Output exists. Choose a new --out directory.")
    if args.figures:
        _setup_plots()
    if study == "regime":
        from .regime.study import run as analyze
    else:
        from .vkospi.study import run as analyze
    cfg = settings(study, args.config_dir)
    hashes = {k: _hash(args.directory / f"{k}.csv") for k in TABLES[study]}
    report = analyze(load_tables(study, args.directory), cfg, figures=args.figures)
    report.write(args.out, cfg, hashes)
    checks = report.checks
    print(
        f"{study} — {len(report.tables)} tables, {len(report.figures)} plots, "
        f"{int(checks['통과'].sum())}/{len(checks)} replication checks passed"
    )
    for message in checks.loc[~checks["통과"], "확인"]:
        print(f"Failed: {message}")
    return int(not checks["통과"].all())


if __name__ == "__main__":
    raise SystemExit(main())
