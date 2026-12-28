# Adding conditions and solvers

A condition turns a batch of cells `[B, H, W]` (1 is solid, 0 is pore) into a few numbers `[B, d]` that can be requested. It has to be
differentiable with respect to the cell. Subclass `Condition`, add `@register`, and the optimiser, the generator and the demo accept the new
names in a `Request`.

```python
from invcells import Condition, register

@register
class UpperShare(Condition):
    """Share of the solid in the upper half."""
    key, names = "upper", ("upper",)
    mean, std = (0.5,), (0.1,)
    solves = False                      # no equation is solved

    def __call__(self, rho):
        return (rho[:, :rho.shape[1] // 2].sum((1, 2)) / rho.sum((1, 2)))[:, None]
```

| attribute | meaning |
|---|---|
| `names` | the values, as used in `Request(...)` |
| `mean`, `std` | typical value and spread. Errors are divided by `std`, so it sets the weight of the value against the others |
| `swap` | index of each value after the cell is transposed. Needed for the library, which also searches mirrored and transposed cells |
| `odd` | values that change sign when the cell is mirrored |

`examples/add_condition.py` is a complete example with a solver. Other points:

- If the condition solves a linear, self-adjoint problem and the requested value is the energy, the derivative follows from the
  solution itself (see the end of `Homogenizer.__call__` and `Stokes.__call__`). Any other solver works if it returns gradients, for example through an adjoint.
- `_cg` in `solvers.py` is a batched conjugate gradient method that can be reused with a new operator and preconditioner.
- Check the gradient against finite differences. `test_gradients` in `tests/test_physics.py` does this for every registered condition.
- The library does not know the new value. `library.label(["name"])` computes it, with one solver call per cell.
- A generator that was not trained with the value receives it only through the sensitivity of the total error.
  See the README for how well this works for the permeability.

A design method needs one function, `run(start, request, problem, calls, rules, keep)`, that returns a `Result`. `Optimiser` in
`methods.py` is the shortest example. A geometric rule is a function on binary cells; see `rules.py`.
