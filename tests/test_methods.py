"""Both method families on a small library: improvement, call counting, rules, open requests, a condition added at run time."""
from pathlib import Path
import pytest
import torch
from invcells import Condition, Generator, Library, Optimiser, Problem, Request, Rules, design, register
from invcells.conditions import CONDITIONS
from invcells.library import NAMES
from invcells.rules import loose
from invcells.structures import ellipses

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DATA = Path(__file__).parents[1] / "data"
WEIGHTS = DATA / "feedback_disc_0.pt"


@pytest.fixture(scope="module")
def setup():
    H = Problem(NAMES, DEV)
    r = Request.equal(H(ellipses(8, torch.Generator(DEV).manual_seed(11))), NAMES)
    H.calls = 0
    return H, r, Library.load(DATA / "library_small.npz", DEV).subset(1024)


def methods():
    m = [Optimiser()]
    return m + [Generator.load(WEIGHTS, DEV)] if WEIGHTS.exists() else m


def test_improves_and_counts(setup):
    H, r, lib = setup
    for m in methods():
        for start in ("foam", "library"):
            H.calls = 0
            q = design(m, r, H, 6, start=start, library=lib, keep=True)
            first = q.history[0][2].to(q.error)
            assert H.calls == q.calls == len(q.history) == 6 and q.error.median() < 0.7 * first.median()
            assert (H.error(H(q.cells), r).sqrt() - q.error).abs().max() < 5e-3
            assert ((q.cells == 0) | (q.cells == 1)).all()


def test_rules_hold(setup):
    H, r, lib = setup
    for m in methods():
        assert loose(design(m, r, H, 5, candidates=2, rules=Rules()).cells).abs().max() < 1e-6


def test_library_build_and_storage(setup, tmp_path):
    lib = Library.build(48, 5, batch=24, device=DEV)
    lib.save(tmp_path / "library.npz")
    new = Library.load(tmp_path / "library.npz", DEV)
    x = new.cells(torch.arange(48))
    assert len(new) == 48 and (setup[0](x) - new.values).abs().max() < 5e-3
    assert ((loose(x) <= 0.01) == new.tidy).all()


def test_stored_labels(setup):
    """The library of the repository belongs to the present solvers."""
    lib = setup[2].subset(48)
    H = Problem(lib.names, DEV)
    assert ((H(lib.cells(torch.arange(48))) - lib.values) / H.scale).abs().max() < 0.05


def test_library_finds_its_own_cell(setup):
    H, _, lib = setup
    i, _ = lib.rank(Request.equal(lib.values[:5], NAMES), H, 1)
    assert i[:, 0].tolist() == [0, 1, 2, 3, 4]


def test_ranges(setup):
    lib, req = setup[2], Request(k11=(0.4, None), vf=(None, 0.6), device=DEV)
    H = Problem(req.names, DEV)
    for m in methods():
        q = design(m, req, H, 17, candidates=4, start="library", library=lib)
        assert q.error.min() < 0.02


def test_new_condition(setup):
    @register
    class Balance(Condition):
        """Share of the solid in the upper half."""
        key, names, mean, std, solves = "balance", ("upper",), (0.5,), (0.1,), False

        def __call__(self, rho):
            return (rho[:, :rho.shape[1] // 2].sum((1, 2)) / rho.sum((1, 2)))[:, None]
    try:
        req = Request(upper=0.7, vf=0.5, device=DEV)
        for m in methods():
            q = design(m, req, Problem(req.names, DEV), 17, candidates=4)
            assert q.error.min() < 0.3
    finally:
        del CONDITIONS["balance"]
