"""Command line: inverse-cells design k11=0.45 vf=:0.6 --method library generator_disc, inverse-cells properties, or inverse-cells demo."""
import argparse
import runpy
import sys
import numpy as np
from .conditions import CONDITIONS
from .presets import DATA, LABELS, folder, preset
from .problem import Request
from .rules import Rules
from .solvers import DEVICE


def parse(items):
    """"k11=0.45" is an exact value, "vf=:0.6" at most, "C11=0.25:" at least, "k22=0.2:0.3" a range."""
    spec = {}
    for s in items:
        name, _, v = s.partition("=")
        try:
            ends = [float(e) if e else None for e in v.split(":")]
        except ValueError:
            ends = []
        if len(ends) not in (1, 2) or all(e is None for e in ends):
            raise ValueError(f"cannot read {s!r}; use name=value, name=:highest, name=lowest: or name=lowest:highest")
        spec[name] = ends[0] if len(ends) == 1 else tuple(ends)
    order = [n for c in CONDITIONS.values() for n in c.names]
    return dict(sorted(spec.items(), key=lambda q: order.index(q[0]) if q[0] in order else len(order)))


def picture(rows, path, zoom=3, gap=8):
    """One row of cells per method, each cell repeated 2 x 2 times. Solid is dark."""
    from PIL import Image
    tiles = [[np.kron(np.tile(1 - c, (2, 2)), np.ones((zoom, zoom))) for c in r] for r in rows]
    n = tiles[0][0].shape[0]
    page = np.ones((len(rows) * (n + gap) - gap, max(map(len, rows)) * (n + gap) - gap))
    for i, r in enumerate(tiles):
        for j, t in enumerate(r):
            page[i * (n + gap):i * (n + gap) + n, j * (n + gap):j * (n + gap) + n] = 0.15 + 0.75 * t
    Image.fromarray((page * 255).astype(np.uint8)).save(path)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["demo"]:  # the server reads the remaining options itself
        sys.argv = ["inverse-cells demo", *argv[1:]]
        runpy.run_path(str(folder("demo") / "server.py"), run_name="__main__")
        return
    a = argparse.ArgumentParser(prog="inverse-cells", description="Inverse design of periodic two-phase cells")
    sub = a.add_subparsers(dest="command", required=True)
    sub.add_parser("properties", help="names, typical values and spreads of the properties")
    sub.add_parser("demo", help="starts the interactive page; options: --port, --host, --device, --library")
    d = sub.add_parser("design", help="cells for requested properties", description=parse.__doc__)
    d.add_argument("targets", nargs="+", metavar="name=value")
    d.add_argument("--method", nargs="+", choices=list(LABELS), default=["library", "generator_disc"])
    d.add_argument("--calls", type=int, default=9, help="solver calls per cell")
    d.add_argument("--candidates", type=int, default=6)
    d.add_argument("--polish", type=int, default=0, help="calls of a generator that are used for optimisation afterwards")
    d.add_argument("--no-connected", action="store_true", help="allow loose pieces")
    d.add_argument("--feature", action="store_true", help="no features under 3 pixels")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--device", default=DEVICE)
    d.add_argument("--data", default=str(DATA), help="folder with the library and the generators")
    d.add_argument("--library", help="library file, by default library_small.npz in the data folder")
    d.add_argument("--out", help="write cells, values and errors to this .npz file")
    d.add_argument("--image", help="write a picture of the cells to this file")
    a = a.parse_args(argv)
    if a.command == "properties":
        for c in CONDITIONS.values():
            for n, m, s in zip(c.names, c.mean, c.std):
                print(f"{n:8} mean {m:8.4f}  spread {s:7.4f}  {c.key}")
        return
    try:
        if a.calls < 2 or a.candidates < 1 or not 0 <= a.polish < a.calls:
            raise ValueError("needs at least 2 calls, 1 candidate and fewer polish steps than calls")
        r = Request(parse(a.targets), device=a.device)
        presets = {m: preset(m, a.data, a.device, a.library) for m in dict.fromkeys(a.method)}
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"error: {e}")
    rules = Rules(not a.no_connected, a.feature) if not a.no_connected or a.feature else None
    rows, store = [], dict(names=np.array(r.names))
    for m, p in presets.items():
        q = p.design(r, a.calls, a.candidates, rules=rules, seed=a.seed, polish=a.polish if m in ("generator", "generator_disc") else 0)
        i = q.error.argsort()
        x, v, e = (t[i].cpu().numpy() for t in (q.cells, q.values, q.error))
        print(f"\n{p.label}, {a.calls} solver calls per cell, {q.seconds:.1f} s\n{'error':>8} " + " ".join(f"{n:>8}" for n in r.names))
        for k in range(len(e)):
            print(f"{e[k]:8.3f} " + " ".join(f"{u:8.3f}" for u in v[k]))
        rows.append(x)
        store.update({f"{m}_cells": x.astype(np.uint8), f"{m}_values": v, f"{m}_error": e})
    if a.out:
        np.savez_compressed(a.out, **store)
    if a.image:
        picture(rows, a.image)


if __name__ == "__main__":
    main()
