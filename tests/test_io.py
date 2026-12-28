import base64
import gzip
import json
import zlib

import pandas as pd
import pytest

from strangle.cli import verify
from strangle.data import TABLES, extract, validate_calendar


@pytest.mark.parametrize(
    "study,marker,compress",
    [("regime", "DATA", zlib.compress), ("vkospi", "PAYLOAD", gzip.compress)],
)
def test_extract_ignores_code_and_refuses_overwrite(tmp_path, study, marker, compress):
    payload = {name: base64.b64encode(compress(b"x,y\n1,2\n")).decode() for name in TABLES[study]}
    notebook = tmp_path / "input.ipynb"
    source = f"{marker} = {payload!r}\nraise RuntimeError('must not execute')"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": source}]}))
    extract(study, notebook, tmp_path)
    assert (tmp_path / "daily.csv").read_bytes() == b"x,y\n1,2\n"
    with pytest.raises(FileExistsError):
        extract(study, notebook, tmp_path)


def test_misaligned_calendar_fails_before_execution():
    cal = pd.bdate_range("2024-01-02", periods=4)
    cycles = pd.DataFrame(
        {"roll": [cal[1]], "expiry": [cal[3]], "i_roll": [2], "i_exp": [3], "complete": [True]}
    )
    with pytest.raises(ValueError, match="i_roll"):
        validate_calendar(cal, cycles)


def test_manifest_detects_changed_missing_and_extra_tables(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"regime": {"changed": "old", "missing": "none"}}))
    (tmp_path / "tables").mkdir()
    for name in ["extra", "changed"]:
        (tmp_path / "tables" / f"{name}.csv").write_text("a,b\n")
    assert verify("regime", tmp_path, manifest) == ["changed", "extra", "missing"]
