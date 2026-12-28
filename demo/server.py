"""Local demo: set properties, see designed cells. Uses only the standard library and the invcells package.

python demo/server.py [--port 8123] [--host 127.0.0.1] [--device cuda] [--library data/library_small.npz]
or, after the installation: inverse-cells demo
"""
import argparse
import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if (HERE.parent / "invcells").is_dir():  # started from a copy of the repository without installation
    sys.path.insert(0, str(HERE.parent))
from invcells import CONDITIONS, Generator, Library, Problem, Request, Rules, preset  # noqa: E402
from invcells.conditions import Conductivity, Permeability, Stiffness  # noqa: E402
from invcells.presets import DATA, LABELS as METHODS  # noqa: E402
from invcells.rules import distance, distinct, enclosed, loose, thin  # noqa: E402
from invcells.structures import ellipses, struts  # noqa: E402

LABELS = dict(k11="Heat conduction along x", k22="Heat conduction along y", k12="Heat conduction, cross term",
              vf="Solid share", C11="Stiffness along x", C22="Stiffness along y", C12="Lateral coupling", C33="Shear stiffness",
              C13="Shear coupling along x", C23="Shear coupling along y", logK11="Flow permeability along x (log10)",
              logK22="Flow permeability along y (log10)")

VALID, DIFFERENT = 0.10, 0.15  # the same limits as in study S1, see docs/PROTOCOL.md


def pack(x):
    return base64.b64encode(np.packbits(x.bool().cpu().numpy(), -1).tobytes()).decode()


def unpack(s, device, n=64):
    b = np.frombuffer(base64.b64decode(s, validate=True), np.uint8)
    if b.size != n * n // 8:
        raise ValueError("cell must have 64 x 64 pixels")
    return torch.from_numpy(np.unpackbits(b).reshape(1, n, n).copy()).float().to(device)


class App:
    def __init__(self, device, library):
        self.device, self.lock, self.problems = device, threading.Lock(), {}
        self.library = Library.load(library, device)
        self.methods = {}
        for key in METHODS:
            try:
                self.methods[key] = preset(key, device=device, library=self.library)
            except FileNotFoundError as e:
                print(e, flush=True)

    def problem(self, names):
        return self.problems.setdefault(tuple(names), Problem(names, self.device))

    def info(self):
        lib, props = self.library, []
        for c in CONDITIONS.values():
            for i, n in enumerate(c.names):
                if n in lib.names:
                    v = lib.values[:, lib.names.index(n)].float()
                    lo, hi = v[lib.tidy].quantile(torch.tensor([0.002, 0.998], device=v.device)).tolist()
                else:
                    lo, hi = c.mean[i] - 2.5 * c.std[i], c.mean[i] + 2.5 * c.std[i]
                props.append(dict(name=n, label=LABELS.get(n, n), low=lo, high=hi, mean=c.mean[i], std=c.std[i], group=c.key))
        return dict(properties=props, methods=[dict(key=k, label=m.label) for k, m in self.methods.items()],
                    device=torch.cuda.get_device_name() if self.device == "cuda" else "CPU", library=len(lib))

    def example(self, seed):
        f = (ellipses, struts)[seed % 2]
        x = f(32, torch.Generator(self.device).manual_seed(seed))
        x = Rules()(x[loose(x).argmin()][None])  # a cell that is connected by itself; separate islands make odd requests
        names = [n for c in CONDITIONS.values() for n in c.names]
        with torch.no_grad():
            v = self.problem(names)(x)[0]
        return dict(values=dict(zip(names, v.tolist())), family=f.__name__)

    def design(self, q):
        spec = {}
        for n, t in q["targets"].items():
            v = float(t["value"])
            if not np.isfinite(v):
                raise ValueError("values must be finite")
            spec[n] = {"equal": v, "least": (v, None), "most": (None, v)}[t["mode"]]
        order = [n for c in CONDITIONS.values() for n in c.names]
        spec = dict(sorted(spec.items(), key=lambda s: order.index(s[0]) if s[0] in order else 99))
        calls, count = min(max(int(q.get("calls", 9)), 2), 65), min(max(int(q.get("candidates", 6)), 1), 12)
        rules = Rules(bool(q.get("connected", True)), bool(q.get("feature", False)))
        rules = rules if rules.connected or rules.feature else None
        r = Request(spec, device=self.device)
        H, out = self.problem(r.names), []
        for key in q["methods"]:
            m = self.methods[key]
            polish = calls // 3 if q.get("polish") and isinstance(m.run, Generator) else 0
            s = m.design(r, calls, count, problem=H, rules=rules, polish=polish, seed=int(q.get("seed", 0)), keep=True)
            e = torch.stack([h[2] for h in s.history])
            d, good = distance(s.cells, s.cells), s.cells[s.error <= VALID]
            order = s.error.argsort().tolist()
            out.append(dict(method=key, seconds=s.seconds, calls=calls, spread=(d.sum() / max(count * (count - 1), 1)).item(),
                            valid=len(good), different=len(distinct(good, DIFFERENT)) if len(good) else 0,
                            candidates=[dict(error=s.error[i].item(), cell=pack(s.cells[i]), values=s.values[i].tolist(),
                                             loose=loose(s.cells[i:i + 1]).item(), thin=thin(s.cells[i:i + 1]).item(),
                                             enclosed=enclosed(s.cells[i:i + 1]).item(),
                                             steps=[pack(h[0][i]) for h in s.history], errors=e[:, i].tolist(),
                                             stepvalues=[h[1][i].tolist() for h in s.history]) for i in order]))
        return dict(names=r.names, results=out)

    def field(self, q):
        """Physical field on the pixels, scaled to its 99.5 % quantile. Loads have unit size."""
        x, kind, load = unpack(q["cell"], self.device), q["kind"], int(q.get("load", 0))
        with torch.no_grad():
            if kind == "temperature":
                H = Conductivity(self.device).solver
                u = H.solve(0.02 + 0.98 * x)[0, load, 0]
                n = x.shape[-1]
                ramp = torch.arange(n, device=self.device) / n
                f = u / n + (ramp[None] if load == 0 else ramp[:, None])
                top, low = f.max(), f.min()
            else:
                if kind == "flux":
                    m, c = 0.02 + 0.98 * x, Conductivity(self.device).solver
                    e = c.energy(m, torch.eye(2, device=self.device)[load])[0]
                    f = (e * m[0]).sqrt()  # |k grad T|
                elif kind == "strain":
                    f = Stiffness(self.device).solver.energy(0.02 + 0.98 * x, torch.eye(3, device=self.device)[load])[0]
                elif kind == "flow":
                    u = Permeability(self.device).solver.solve(Permeability.drag * x)[0, min(load, 1)]
                    f = u.square().sum(0).sqrt()
                else:
                    raise ValueError("unknown field")
                top, low = f.flatten().quantile(0.995), torch.zeros((), device=self.device)
        v = ((f - low) / (top - low).clamp_min(1e-12)).clamp(0, 1) * 255
        return dict(data=base64.b64encode(v.byte().cpu().numpy().tobytes()).decode(), low=low.item(), high=top.item())


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, kind="application/json", code=200):
            b = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(b)
            except ConnectionError:
                pass

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/":
                return self.reply((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self.run(app.info)
            if path == "/api/example":
                return self.run(lambda: app.example(int(query or 0) % 10**6))
            self.reply(dict(error="not found"), code=404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if size > 10**5 or self.headers.get("Content-Type") != "application/json":
                return self.reply(dict(error="expected a small JSON body"), code=400)
            q = self.rfile.read(size)
            f = {"/api/design": app.design, "/api/field": app.field}.get(self.path)
            return self.run(lambda: f(json.loads(q))) if f else self.reply(dict(error="not found"), code=404)

        def run(self, f):
            try:
                with app.lock:
                    r = f()
                self.reply(r)
            except (KeyError, ValueError, TypeError, IndexError) as e:
                self.reply(dict(error=f"{type(e).__name__}: {e}"), code=400)

        def log_message(self, *a):
            pass
    return Handler


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8123)
    a.add_argument("--host", default="127.0.0.1", help="0.0.0.0 makes the page reachable from other computers")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--library", default=str(DATA / "library_small.npz"))
    a = a.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(2)  # faster than many threads for small arrays
    t, app = time.time(), App(a.device, a.library)
    print(f"ready after {time.time() - t:.0f} s: http://{a.host}:{a.port}  ({a.device}, {len(app.library)} library cells)", flush=True)
    ThreadingHTTPServer((a.host, a.port), handler(app)).serve_forever()
