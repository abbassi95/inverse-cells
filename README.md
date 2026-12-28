# Inverse cells

A tool for the inverse design of periodic two-phase cells. The user sets target properties, for example heat conduction along x and y, stiffness
and solid share, and gets several structures that have them. The designs come from gradient optimisation or from a trained generator
that receives feedback from the physics solver. Both are called in the same way and use the same solvers, geometric rules and cost count.

![Four designs for one request](figures/passes.gif)

This is a two-dimensional research prototype with linear physics. The solvers were checked against analytical and published references,
not against experiments. See [Limitations](#limitations).

## Problem

Computing the properties of a given structure is straightforward. The inverse task is harder: many structures share the same
properties, some requests have no solution, and every trial costs a physics solution. An engineer usually wants several different
candidates, connected and without thin parts, for a limited number of trials.

Trained generators are often proposed for this. This repository contains such a generator next to conventional optimisation
and compares them at the same number of solver calls. The generator is ahead in a narrow range only, and the results show where.

## Method

A cell has 64 x 64 pixels, repeats in both directions and consists of solid and pores. The pores have 2 % of the conductivity and stiffness of the solid.

| solver | properties | method |
|---|---|---|
| Homogenizer, conduction | conductivity tensor (k11, k22, k12) | finite elements, preconditioned conjugate gradients |
| Homogenizer, elasticity | plane stiffness tensor (C11, C22, C12, C33, C13, C23) | same |
| Stokes | permeability along x and y (log10) | spectral, the solid is a strong drag |
| none | solid share (vf) | mean |

Every solver works on batches and returns gradients with respect to the cell. One solver call gives the properties and the gradient of one cell.
All costs below are given in solver calls per design.

| method | name in the code | how it works | preparation |
|---|---|---|---|
| Library and optimisation | `library` | the nearest labelled cell is improved by gradient steps | labels for the library |
| Foam and optimisation | `foam` | the same steps from a random foam | none |
| Generator | `generator` | a U-Net changes a random foam in several passes and receives the current cell, the property errors and the solver gradient in each pass | training |
| Generator with discriminator | `generator_disc` | same, trained with a discriminator that keeps the shapes close to foam cells | training |

The result of a generator can be passed on to the optimisation. Rules such as "one connected piece" and "no features under 3 pixels" are applied
to the cell before the solver sees it, so the final cell fulfils them. A request can contain equal values, minimum and maximum limits.

The error in this repository is the root mean square of the property errors, each divided by the standard deviation of that property in the library.

## Installation

```
git clone https://github.com/abbassi95/inverse-cells.git
cd inverse-cells
pip install -e .
```

Python 3.10 or newer is needed. The download has about 80 MB because it contains a small library and four trained generators.
A CUDA GPU is recommended. On Windows, `pip` installs PyTorch without GPU support, so install the CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/) first. Everything except the scripts in `studies` also runs on a CPU.

PyTorch 2.16.0 is excluded. On a CPU under Windows it sometimes crashed inside its Fourier transforms during our tests, which did not happen
with 2.14.1 and 2.15.0. The cause is not known.

## Usage

On the command line:

```
inverse-cells design k11=0.45 k22=0.25 vf=:0.6 C11=0.25: --method library foam generator generator_disc --image cells.png --out cells.npz
inverse-cells properties
```

`k11=0.45` is an exact value, `vf=:0.6` means at most and `C11=0.25:` at least. The first command prints the errors and achieved properties of six cells per method.

In Python:

```python
from invcells import Request, Rules, preset

request = Request(k11=0.45, k22=0.25, vf=(None, 0.6), C11=(0.25, None))
for name in ("library", "generator_disc"):
    r = preset(name).design(request, calls=9, candidates=6, rules=Rules(connected=True, feature=True))
    print(name, r.error)      # r.cells, r.values: structures and achieved properties
```

New conditions and solvers are added as one class, see [docs/EXTENDING.md](docs/EXTENDING.md) and `examples/add_condition.py`.

## Demo

```
python demo/server.py          # then open http://localhost:8123
```

The page has a slider for each property, the designs of the selected methods, the error after each solver call, and
the heat flux, temperature, strain energy and flow fields. The server only accepts connections from the same computer.
On a CPU, 12 designs took 13 to 18 s in our test.

![Demo](figures/demo.jpg)

In the next animation the requested conductivities change slowly, and gradient optimisation adapts the previous cell with 8 solver calls per frame.

![Designs for a changing request](figures/sweep.gif)

Both animations are also available as video: [passes.mp4](figures/passes.mp4), [sweep.mp4](figures/sweep.mp4).

## Results

The requests come from two families of cells, ellipses and struts, that are neither in the library nor in the training data. The
[protocol](docs/PROTOCOL.md) was written before the runs. A difference under 10 % counts as a tie, and an advantage needs at least 20 % on both families.

![Errors of the generator relative to the library](figures/verdicts.png)

| question | generator with discriminator against library and optimisation |
|---|---|
| Several different solutions for one request | advantage at 9 solver calls (13.6 and 15.8 different valid cells of 16, against 11.0 and 11.1), not at 17 |
| Accuracy with connected cells | 16 % (ellipses) and 26 % (struts) lower error at 9 calls, which misses the threshold on ellipses, and no advantage at 17 |
| Loose pieces | fewer on ellipses without a rule (4 % of the solid against 28 %). With the connectivity rule there are none for any method |
| Other combinations of properties | disadvantage, the error is mostly about twice as high |
| Simulation databases | no advantage, random cells cover more |
| Start for the optimisation | lower error for struts only, and none with the 3-pixel rule |

Library and optimisation is the default. The generator with discriminator is useful for many different candidates with few solver calls,
when the requested properties are the ten it was trained with. Without a library, the generators are mostly better than optimisation from a foam at 9 calls.
Speed does not separate the methods (17 to 23 ms per design with 9 calls on a Quadro RTX 5000 Max-Q).
All results, including the generators for changing requests, are in [docs/RESULTS.md](docs/RESULTS.md).

## Limitations

- Part of the test requests was left out of the main tables after the results were known: 55 of 128 ellipse requests and 18 of 128 strut requests.
  Their reference cells fall apart under the connectivity rule. The choice changes some numbers in favour of the library.
  Both versions are given in [docs/LIMITATIONS.md](docs/LIMITATIONS.md#excluded-requests).
- 64 x 64 pixels, two dimensions, linear conduction, elasticity and slow flow, one material contrast. No structure was built or measured.
- All cells are synthetic, and two test families are few.
- The generators for changing requests have one training seed each. They can leave details of one or two pixels, which the 3-pixel rule removes.
- The permeability is up to about 10 % off and should only be used to compare cells.
- A request that no cell can fulfil is not detected. The tool returns the closest cells and their errors.

The full list is in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Tests and reproduction

```
pip install -e .[studies,test]
pytest
python studies/check_reproduction.py     # needs a CUDA GPU
```

The tests compare the solvers with laminates (exact), a flow channel and a published cylinder array, all gradients with finite differences, and
run every method, the command line and the demo server. The last command repeats a part of the comparison and prints the stored and new errors.
How to repeat the studies, and which files are not in the repository, is described in [studies/README.md](studies/README.md) and [data/README.md](data/README.md).

## Repository structure

| folder | content |
|---|---|
| `invcells` | solvers, conditions, rules, library, optimiser, generator, training, command line |
| `demo` | interactive page and its server |
| `examples` | designs with all four methods, a new condition |
| `tests` | physics, methods and interfaces |
| `docs` | results, limitations, protocol, how to add conditions and solvers |
| `studies`, `results`, `figures` | scripts of the comparison, stored results, figures and animations |
| `data` | small library and trained generators |

## License

No license has been chosen yet. Until then the code and data may not be reused without permission of the author.

## References

- Drummond, J. E. and Tahir, M. I. (1984). Laminar viscous flow through regular arrays of parallel solid cylinders. International Journal of Multiphase Flow 10(5), 515-540.
- Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015.
- Goodfellow, I. et al. (2014). Generative adversarial nets. NeurIPS 27.
