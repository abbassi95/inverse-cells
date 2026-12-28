"""Presets, command line and demo server give both method families through the same calls."""
import sys
from pathlib import Path
import numpy as np
import pytest
from invcells import Request, preset
from invcells.cli import main, parse
from invcells.presets import LABELS
from invcells.rules import loose

sys.path.insert(0, str(Path(__file__).parents[1] / "demo"))


def test_parse():
    assert parse(["vf=:0.6", "k11=0.4", "C11=0.2:", "k22=0.1:0.3"]) == dict(k11=0.4, k22=(0.1, 0.3), vf=(None, 0.6), C11=(0.2, None))
    for bad in ("k11", "k11=a", "k11=:", "k11=1:2:3"):
        with pytest.raises(ValueError):
            parse([bad])


def test_command_line(tmp_path, capsys):
    out, image = tmp_path / "cells.npz", tmp_path / "cells.png"
    main(["design", "k11=0.4", "vf=:0.6", "--method", *LABELS, "--calls", "3", "--candidates", "2", "--out", str(out), "--image", str(image)])
    d, text = np.load(out), capsys.readouterr().out
    for k, label in LABELS.items():
        assert d[k + "_cells"].shape == (2, 64, 64) and (np.diff(d[k + "_error"]) >= 0).all() and label in text
    assert image.stat().st_size > 1000


def test_special_generator_for_exact_requests():
    p = preset("generator_disc")
    names = ["k11", "k22", "k12", "vf", "C11", "C22", "C12", "C33", "C13", "C23"]
    assert p.method(Request({n: 0.2 for n in names})) is p.full and p.method(Request(k11=0.2)) is p.run


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        preset("generator", data=tmp_path)
    with pytest.raises(ValueError):
        preset("other")


def test_server():
    from server import App, unpack
    from invcells.solvers import DEVICE
    app = App(DEVICE, str(Path(__file__).parents[1] / "data" / "library_small.npz"))
    assert [m["key"] for m in app.info()["methods"]] == list(LABELS)
    r = app.design(dict(targets=dict(k11=dict(value=0.4, mode="equal"), vf=dict(value=0.6, mode="most")), methods=list(LABELS), calls=3,
                        candidates=2, polish=True))
    for m in r["results"]:
        assert 0 <= m["different"] <= m["valid"] <= 2
        c = m["candidates"][0]
        assert len(c["steps"]) == len(c["errors"]) == 3 and loose(unpack(c["cell"], DEVICE)) < 1e-6
        assert len(app.field(dict(cell=c["cell"], kind="flux"))["data"]) > 4096
