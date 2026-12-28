# InverseCells — Physics-Guided Generative Design of Material Microstructures

InverseCells finds material structures for properties that an engineer asks for. A request says, for example, how well a material should conduct heat
along x and y, how stiff it should be and how much solid it may contain. The tool returns several small structures of solid and pores that repeat
in both directions, like the cells of a foam or a printed lattice. A physics solver computes the properties of every design that is returned.

![Four different designs for one request, from random foams to the finished cells, with heat flux and strain energy](figures/opening.gif)

The four designs above were made for the same ten properties by the trained generator, with nine solver calls each. The same tool also designs by conventional optimisation,
and both ways are compared at an equal number of physics solver calls. The preparation before the first design differs and is
listed under [Method](#method). The request was selected for illustration. Only the cells after each solver call are computed designs, the frames between them are interpolated. [Video](figures/opening.mp4), [other formats](figures/README.md).

This is a two-dimensional research prototype with linear physics. The solvers were checked against analytical and published references,
not against experiments. See [Limitations](#limitations).

## Problem

Computing the properties of a given structure is straightforward. The inverse task is harder: many structures share the same
properties, some requests have no solution, and every trial costs a physics solution. An engineer usually wants several different
candidates, connected and without thin parts, for a limited number of trials.

Trained generators are often proposed for this. InverseCells contains such a generator next to conventional optimisation. Both use the same solvers, geometric rules and
interface, so that the user can choose, and the comparison shows where each of them is better.

## Which method to use

| situation | recommended | evidence |
|---|---|---|
| Any selection of properties or limits | library and optimisation (default) | about half the error of the generator for other combinations of properties |
| Many different candidates with few solver calls, all ten trained properties given | generator with discriminator | 13.6 and 15.8 different valid designs of 16 with 9 calls, against 11.0 and 11.1 |
| 17 solver calls or more | library and optimisation | the accuracy of the generator is no longer better on both families |
| No library and no training for the material | foam and optimisation | needs no preparation, but two to four times as many calls |

Details and the cases where the conclusion depends on the selection of the test requests are given under [Results](#results).

## Method

![Design loop with current cell, proposed update, updated cell and final design, and the training of the generator with an optional discriminator](figures/architecture.png)

A cell has 64 x 64 pixels, repeats in both directions and consists of solid and pores. The pores have 2 % of the conductivity and stiffness of the solid.
In each step the solver computes the properties of the current cell and the sensitivities, which are the derivatives of the total error with respect to each pixel.
The cell is then changed in one of two ways: by a gradient step, or by the generator. The generator is a U-Net that receives the cell, the request, the property errors and the
sensitivities. It predicts a change for every pixel of a smooth structure field, not a finished cell. Both changes are applied in the same way: the field is updated and cut into solid and
pores, and the geometric rules follow. The best solved cell is the final design. The discriminator is optional and only used during the training. It compares small patches of the designs with random foams and keeps the shapes similar to them.

| method | name in the code | start | preparation |
|---|---|---|---|
| Library and optimisation | `library` | nearest cell of a library with known properties | labels for the library |
| Foam and optimisation | `foam` | random foam | none |
| Generator | `generator` | random foam | training |
| Generator with discriminator | `generator_disc` | random foam | training |

| solver | properties | method |
|---|---|---|
| Conduction | conductivity tensor (k11, k22, k12) | finite elements, preconditioned conjugate gradients |
| Elasticity | plane stiffness tensor (C11, C22, C12, C33, C13, C23) | same |
| Slow flow | permeability along x and y (log10) | spectral, the solid is a strong drag |
| none | solid share (vf) | mean |

One solver call gives the properties and the sensitivities of one cell. All comparisons use the number of solver calls per design. Preparation is not included: labelling the full library took 262,144 solver calls,
training one generator about 192,000 solver calls and 37 to 46 minutes on the GPU used here, and foam and optimisation needs none.
Rules such as "one connected piece" and "no features under 3 pixels" are applied to the cell before the solver sees it, so the final cell fulfils them.
The error is the root mean square of the property errors, each divided by the standard deviation of that property in the library.

## Research background

InverseCells follows two earlier projects by the same author on generative models that are guided by knowledge instead of examples of the wanted result.

| | [KE-GAN](https://github.com/abbassi95/KE-GAN) [1] | [CondInv-GAN](https://github.com/abbassi95/condinv-gan) | InverseCells |
|---|---|---|---|
| task | guided-wave signals of a damaged plate | recolouring of toy images, as a test with known answers | cells with requested properties |
| data | signals of the intact plate | images of the source condition (red objects) | random foams and property values, no example solutions |
| knowledge | damage condition in the generator loss | fixed measurement of the condition in the loss | physics solver in the loss and as an input of the network |
| generation | from noise, in one pass | from a source sample, in one pass | from a foam, in several passes with solver feedback |
| discriminator | knows the intact state | sees source-condition images only, mainly after a round trip | optional, compares patches with random foams |

- Inherited: no examples of the target are needed. A known function measures the condition on the generated output, a source sample is changed instead of generating from noise (CondInv-GAN),
  and the discriminator only knows source data.
- Abandoned: the two training phases of KE-GAN, and the round trip, identity and path consistency losses of CondInv-GAN. In our unpublished preliminary tests
  on these cells, the CondInv-GAN losses did not improve a generator with one pass, and such a generator was less accurate than the best cell of a library.
- New: the solver returns errors and sensitivities before every pass, the network corrects the cell step by step, geometric rules hold exactly, requests can contain limits, and
  conventional optimisation runs on the same solver.

InverseCells is therefore a different architecture and not a new version of either model. Its closest relative is iterative optimisation with a learned update. The version without discriminator is not a GAN. It shares no
code or data with the wave signals, and its results say nothing about KE-GAN or damage detection.

## Installation

```
git clone https://github.com/abbassi95/inverse-cells.git
cd inverse-cells
pip install .
```

Python 3.10 or newer is needed. The package contains a small library and four trained generators (about 55 MB), so nothing else has to be downloaded.
Use `pip install -e .[studies,test]` to change the code, run the tests or repeat the studies.
A CUDA GPU is recommended. On Windows, `pip` installs PyTorch without GPU support, so install the CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/) first. Everything except the scripts in `studies` also runs on a CPU.

PyTorch 2.16.0 is excluded. On a CPU under Windows it sometimes crashed inside its Fourier transforms during our tests, which did not happen
with 2.14.1 and 2.15.0. The cause is not known.

## Interactive demo

```
inverse-cells demo          # then open http://localhost:8123
```

![Demo page with two methods side by side](figures/demo.png)

The page starts with an example. Properties are set with sliders as exact values or limits. The chosen methods are shown side by side with six designs each,
the achieved values, heat flux, temperature, strain energy or flow, and the error after each solver call. The design process can be played step by step, and cells can be saved.
The server only accepts connections from the same computer. On a GPU a request takes about a second, on two CPU threads 12 designs took 9 to 11 s.
Options for an online version are described in [docs/HOSTING.md](docs/HOSTING.md).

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

New conditions and solvers are added as one class, see [docs/EXTENDING.md](docs/EXTENDING.md) and [examples/add_condition.py](examples/add_condition.py).
The next animation uses gradient optimisation to follow a request that changes slowly ([video](figures/sweep.mp4)). The frames between the computed cells are interpolated here as well.

![The structure follows the requested heat conduction](figures/sweep.gif)

## Results

The requests come from two families of cells, ellipses and struts, that are neither in the library nor in the training data. The
[protocol](docs/PROTOCOL.md) was written before the runs. A difference under 10 % counts as a tie, and an advantage needs at least 20 % on both families.

### Different designs for one request

![Number of different valid designs of 16 for both methods](figures/diversity.png)

This is the main strength of the generator with discriminator. A design counts if its error is at most 0.10 and if at least 15 % of its pixels differ from every other counted design. With 9 calls the generator gives 24 % (ellipses)
and 42 % (struts) more such designs than library and optimisation, and 52 % and 42 % more with the 3-pixel rule. With 17 calls the advantage remains on struts only. Another reservation is shown by the black
lines: with all test requests included, the difference on ellipses is 6 % at 9 calls, just under 20 % with the 3-pixel rule, and the library is ahead at 17 calls.

### Accuracy

![Error of the generator relative to library and optimisation](figures/verdicts.png)

- With all ten properties and 9 calls the generator has 16 % (ellipses) and 26 % (struts) lower errors. This misses the threshold on ellipses. With 17 calls there is no advantage on both families.
- As a start for further optimisation it helps on struts only, and not with the 3-pixel rule.
- For other combinations of properties conventional optimisation is clearly better. The error of the generator is mostly about twice as high.
- For simulation databases random cells cover more of the property space than designed ones.
- Speed does not separate the methods (17 to 23 ms per design with 9 calls on a Quadro RTX 5000 Max-Q).

### Excluded requests

55 of 128 ellipse requests and 18 of 128 strut requests were left out of the main numbers after the results were known, because their reference cells fall apart under the
connectivity rule. The open symbols and black lines in the figures show all requests. The choice is not neutral: including them makes the accuracy of the generator look better and its diversity on ellipses
worse. With all requests the generator reaches the threshold for accuracy at 9 calls (32 and 29 % lower errors), and it loses the advantage in diversity on ellipses. The disadvantage
for other combinations of properties exists in both versions. All numbers are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md#excluded-requests) and [docs/RESULTS.md](docs/RESULTS.md).

## Limitations

- 64 x 64 pixels, two dimensions, linear conduction, elasticity and slow flow, one material contrast. No structure was built or measured.
- All cells are synthetic, and two test families are few.
- The ten-property generators have three training seeds, the generators for changing requests one each. The latter can leave details of one or two pixels, which the 3-pixel rule removes.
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
How to repeat all studies, and which files are not in the repository, is described in [studies/README.md](studies/README.md) and [data/README.md](data/README.md).

## Repository structure

| folder | content |
|---|---|
| `invcells` | solvers, conditions, rules, library, optimiser, generator, training, command line |
| `demo` | interactive page and its server |
| `examples` | designs with all four methods, a new condition |
| `tests` | physics, methods and interfaces |
| `docs` | results, limitations, protocol, extensions, hosting of the demo |
| `studies`, `results`, `figures` | scripts of the comparison, stored results, figures and animations |
| `data` | small library and trained generators |

## Citation

Please cite the software with the data in [CITATION.cff](CITATION.cff). There is no paper about InverseCells. The knowledge-guided training it started from is described in [1].

## License

The code, the trained generators, the library and the results are released under the [MIT License](LICENSE).

## References

1. Abbassi, A., Römgens, N., Grießmann, T. and Rolfes, R. (2026). Simulation of damage-induced wave propagation in composites using knowledge-embedded generative adversarial networks for structural health monitoring.
   Structural Health Monitoring 25(6), 4397-4419. [doi:10.1177/14759217251377871](https://doi.org/10.1177/14759217251377871)
2. Drummond, J. E. and Tahir, M. I. (1984). Laminar viscous flow through regular arrays of parallel solid cylinders. International Journal of Multiphase Flow 10(5), 515-540.
3. Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015.
4. Goodfellow, I. et al. (2014). Generative adversarial nets. NeurIPS 27.
