"""Runs the complete comparison in the right order. python studies/run_all.py [--list] [group ...]

Groups: data, tune, s1, s2, s3, s4, s5, tables, figures. Without a group, all of them are run.
Finished steps are skipped when the script is started again; delete the folder logs to repeat them.
The files in results and figures are overwritten, so work in a copy or on a branch.
"""
import subprocess
import sys
import time
from pathlib import Path

PARTS = ("conventional", "earlier", "general")


def steps():
    """(group, name, arguments for Python)"""
    if not Path("data/library.npz").exists():
        yield "data", "library", ["studies/build_library.py"]
    for kind, seeds, extra in (("general", (0,), ["--general"]), ("feedback", (0, 1, 2), [])):
        for s in seeds:
            for disc in ("", "_disc"):
                name = f"{kind}{disc}_{s}"
                if not Path(f"data/{name}.pt").exists():
                    yield "data", name, ["-m", "invcells.training", "data/library.npz", f"data/{name}.pt", "--seed", str(s), *extra,
                                         *(["--adv", "0.02"] if disc else [])]
    for name in ("tune", "tune_long", "tune_smooth"):
        yield "tune", name, [f"studies/{name}.py"]
    for group, script in (("s1", "s1_diversity"), ("s2", "s2_geometry"), ("s3", "s3_constraints"), ("s5", "s5_warmstart")):
        for part in PARTS + (("control",) if group == "s1" else ()):
            yield group, f"{script}_{part}", [f"studies/{script}.py", part]
    yield "s5", "s5_controls", ["studies/s5_controls.py"]
    for seed in "01":
        for what in ("build", "train"):
            yield "s4", f"s4_{what}_{seed}", ["studies/s4_database.py", what, seed]
    yield "tables", "sound_requests", ["studies/sound_requests.py"]
    yield "tables", "timing", ["studies/timing.py"]
    yield "tables", "summary", ["studies/summary.py"]
    yield "tables", "summary_all", ["studies/summary.py", "all"]
    yield "figures", "figures", ["studies/figures.py", "verdicts", "diversity", "curves", "gallery"]
    yield "figures", "animation_designs", ["studies/animate.py", "design"]
    yield "figures", "diagram", ["studies/diagram.py", "compute"]
    yield "figures", "opening", ["studies/animate.py", "opening", "wide", "portrait", "gif"]
    yield "figures", "sweep", ["studies/animate.py", "sweep", "wide", "gif"]


groups = [a for a in sys.argv[1:] if a != "--list"]
Path("logs").mkdir(exist_ok=True)
for group, name, args in list(steps()):
    done = Path(f"logs/{name}.done")
    if groups and group not in groups or done.exists():
        continue
    if "--list" in sys.argv:
        print(f"{group:8} python {' '.join(args)}")
        continue
    t = time.time()
    print(group, name, "...", flush=True)
    with open(f"logs/{name}.log", "w") as f:
        code = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit(f"{name} failed, see logs/{name}.log")
    done.write_text(f"{time.time() - t:.0f} s\n")
    print(f"   {time.time() - t:.0f} s", flush=True)
