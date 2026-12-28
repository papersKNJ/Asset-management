"""Run the complete regime study from validated inputs, without notebook state."""

from ..report import Report
from .attribution import run_attribution
from .cost_study import run_costs
from .sample import estimate, prepare
from .theta_study import diagnose_theta, run_theta
from .unwind_study import check_unwind, diagnostics, run_unwind, sensitivity
from .width_study import compare_widths


def run(tables: dict, cfg: dict, *, figures: bool = False) -> Report:
    report = Report()
    sample = prepare(tables, cfg, report)
    signals = estimate(sample, tables["cycles"], cfg, report, figures)
    unwind, judgments, reference, reference_ok = run_unwind(sample, signals, cfg, report, figures)
    diagnostics(sample, signals, cfg, report, unwind)
    sensitivity(sample, signals, cfg, report)
    check_unwind(sample, signals, cfg, report, unwind, reference_ok)
    targets, theta = run_theta(sample, signals, cfg, report, unwind, judgments, reference, figures)
    diagnose_theta(sample, signals, cfg, report, unwind, targets, theta)
    run_costs(sample, signals, cfg, report, unwind, targets, theta, figures)
    compare_widths(sample, signals, cfg, report, unwind, targets, theta, tables, figures)
    run_attribution(sample, signals, cfg, report, unwind, theta, figures)
    return report
