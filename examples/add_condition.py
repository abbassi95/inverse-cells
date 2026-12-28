"""A new physical condition in a few lines: conductivity of the cell when the pores are filled with a better conductor.

The class below is all that is needed. The optimiser uses it at once. A trained generator can use it as well, because it receives the
sensitivity of the total error, but it was not trained with it.
"""
import torch
from invcells import Condition, Request, Rules, preset, register
from invcells.solvers import DEVICE, Homogenizer


@register
class FilledConductivity(Condition):
    key, names = "filled", ("f11", "f22")
    mean, std = (1.7, 1.7), (0.4, 0.4)   # typical value and spread, used to weigh errors
    swap = (1, 0)                        # f11 and f22 change places when the cell is transposed

    def __init__(self, device=DEVICE, dtype=torch.float32, tol=1e-3):
        super().__init__(device, dtype)
        self.solver = Homogenizer("conduction", tol=tol, device=device, dtype=dtype)

    def __call__(self, rho):
        k = self.solver(3 - 2 * rho)     # solid 1, filling 3
        return torch.stack([k[:, 0, 0], k[:, 1, 1]], 1)


request = Request(f11=1.75, f22=1.6, C22=0.2)
for name in ("foam", "generator"):
    r = preset(name).design(request, calls=17, candidates=6, rules=Rules())
    b = r.error.argmin()
    print(preset(name).label, "error", round(r.error[b].item(), 3), dict(zip(request.names, [round(v, 3) for v in r.values[b].tolist()])))
