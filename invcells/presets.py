"""The four ready-made design methods, by name. The command line and the demo take them from here."""
from dataclasses import dataclass
from pathlib import Path
from .library import NAMES, Library
from .methods import Generator, Optimiser, design
from .problem import Problem
from .solvers import DEVICE



def folder(name):
    """A folder that lies inside the installed package or, in a copy of the repository, next to it."""
    here = Path(__file__).resolve().parent
    return here / name if (here / name).is_dir() else here.parent / name


DATA = folder("data")
LABELS = {"library": "Library + optimisation", "foam": "Foam + optimisation", "generator": "Generator",
          "generator_disc": "Generator with discriminator"}
WEIGHTS = {"generator": ("general_0", "feedback_0"), "generator_disc": ("general_disc_0", "feedback_disc_0")}


@dataclass
class Preset:
    """run: method for any request. full: method for exact values of all ten properties, if there is a special one."""
    label: str
    start: str
    run: object
    full: object = None
    library: Library = None

    def method(self, request):
        exact = request.names == NAMES and bool((request.lo == request.hi).all())
        return self.full if self.full is not None and exact else self.run

    def design(self, request, calls=9, candidates=6, **options):
        """Result of `design` for one of the two method families, called in the same way."""
        start = self.start
        if start == "library" and not any(n in self.library.names for n in request.names):
            start = "foam"  # the library knows none of the requested values
        problem = options.pop("problem", None) or Problem(request.names, request.lo.device)
        return design(self.method(request), request, problem, calls, candidates, start, self.library, **options)


def preset(name, data=DATA, device=DEVICE, library=None):
    """One of "library", "foam", "generator", "generator_disc". library: a file or a loaded Library, by default the small one."""
    if name not in LABELS:
        raise ValueError(f"unknown method {name}; available: {', '.join(LABELS)}")
    if name == "foam":
        return Preset(LABELS[name], "foam", Optimiser(0.4))
    files = [Path(library or Path(data) / "library_small.npz")] if name == "library" and not isinstance(library, Library) else []
    files = [Path(data) / f"{w}.pt" for w in WEIGHTS[name]] if name in WEIGHTS else files
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"method {name} needs {', '.join(missing)}, see data/README.md")
    if name == "library":
        return Preset(LABELS[name], "library", Optimiser(0.25), library=library if not files else Library.load(files[0], device))
    general, full = (Generator.load(f, device) for f in files)
    return Preset(LABELS[name], "foam", general, full)
