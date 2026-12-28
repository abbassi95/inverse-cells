# Results of the method comparison

The comparison follows [PROTOCOL.md](PROTOCOL.md), which was written before the runs. Requests come from two families of cells, ellipses and
struts, that are neither in the library nor in the training data. A difference under 10 % counts as a tie. An advantage needs at least 20 % on both families.
The generators with and without discriminator were trained with three seeds on ten properties. Two "general" generators, one seed each, were trained with
changing subsets and limits.

![Errors of the generator relative to the library](../figures/verdicts.png)

Filled symbols are the main tables with 95 % intervals, open symbols include the requests described below.

After the runs we found that the connectivity rule turns 43 % of the ellipse cells and 14 % of the strut cells into something else than intended,
often a single island. Requests derived from them are of little practical use. The numbers below leave them out.
See [LIMITATIONS.md](LIMITATIONS.md#excluded-requests) for both versions side by side. This choice was made after seeing the results. It makes the generator look worse on ellipses, and with all requests
its advantage at 9 calls is larger ([results/summary_all.md](../results/summary_all.md)). All tables are in [results/summary.md](../results/summary.md).

| question | result |
|---|---|
| Several different solutions for one request | advantage at 9 calls, not at 17 |
| Geometry and accuracy | small advantage at 9 calls, tie at 17. Explicit rules replace the discriminator |
| Other combinations of constraints | disadvantage |
| Simulation databases | no advantage: random cells cover more, surrogate errors change by 10 % or less |
| Start for the optimisation | advantage for struts only, and none with the 3-pixel rule |

## Several solutions for one request

Each method designed 16 cells per request. Counted are the cells with an error of at most 0.10 that differ from each other in at least 15 % of the pixels.

| connected cells | ellipses, 9 calls | struts, 9 calls | ellipses, 17 calls | struts, 17 calls |
|---|---|---|---|---|
| library and optimisation | 11.0 | 11.1 | 14.3 | 12.4 |
| foam and optimisation | 2.0 | 2.7 | 6.9 | 10.5 |
| generator | 13.9 | 12.1 | 14.4 | 13.3 |
| generator with discriminator | 13.6 | 15.8 | 14.2 | 16.0 |

![Different valid designs of 16](../figures/diversity.png)

With the 3-pixel rule and 9 calls the numbers are 7.7 and 10.1 for the library and 11.8 and 14.4 for the generator with discriminator.
On ellipses the library has at least one valid cell for slightly more requests (93 % against 90 % at 9 calls). With all requests included, the difference on ellipses at 9 calls is a tie (9.8 against 10.3), and with the 3-pixel rule it stays just under 20 % (7.9 against 9.5). On struts the generator with discriminator is ahead in every case.

![Five designs per method for one request](../figures/gallery.png)

The five columns are different designs for the same ten properties, with 17 calls each. This is one example; the table above gives the averages.

## Geometry

Without any rule, 28 % of the solid in the ellipse designs of the library method is not connected to the rest, against 21 % for the generator and 4 % with discriminator.
The connectivity rule sets this to zero for every method. A penalty on the perimeter did not help: it left the loose pieces and raised the error in most cases.
The remaining question is the error under equal rules (median, ellipses / struts):

| rule and calls | library and optimisation | generator | generator with discriminator |
|---|---|---|---|
| connected, 9 | 0.078 / 0.077 | 0.058 / 0.072 | 0.065 / 0.058 |
| connected, 17 | 0.045 / 0.047 | 0.043 / 0.059 | 0.049 / 0.041 |
| connected and 3 pixels, 9 | 0.099 / 0.070 | 0.079 / 0.064 | 0.077 / 0.048 |
| connected and 3 pixels, 17 | 0.052 / 0.037 | 0.065 / 0.055 | 0.061 / 0.036 |

With 9 calls the generator with discriminator has 16 to 31 % lower errors. With 17 calls this is gone, and with the 3-pixel rule it is 18 % worse on ellipses.
"Manufacturable" here only means connected and without thin parts. No manufacturing process was considered.

## Other combinations of constraints

| request, 9 calls (ellipses / struts) | library and optimisation | foam and optimisation | general generator | same with discriminator |
|---|---|---|---|---|
| three conductivities | 0.015 / 0.009 | 0.092 / 0.047 | 0.031 / 0.018 | 0.034 / 0.017 |
| stiffness and solid share | 0.038 / 0.021 | 0.329 / 0.114 | 0.054 / 0.095 | 0.085 / 0.038 |
| mixed subset | 0.032 / 0.020 | 0.223 / 0.086 | 0.057 / 0.044 | 0.089 / 0.043 |
| limits | 0.000 / 0.000 | 0.019 / 0.048 | 0.013 / 0.082 | 0.000 / 0.034 |
| permeability and conductivity | 0.065 / 0.032 | 0.380 / 0.075 | 0.210 / 0.054 | 0.197 / 0.049 |

The library finds a good cell for almost any subset, and fewer constraints make its search easier. The generators do not profit in the same way.
Those trained only with all ten properties fail on subsets such as conductivity (error about 0.3 on ellipses). The training with subsets reduces this but does not reach the library, and it makes
the generator worse on full requests. Permeability was never used in training. The one exception is the request with all ten trained properties plus permeability, where the specialised
generator with discriminator has 22 to 23 % lower errors at 9 calls.

The library needs labels for a new property first. For permeability this took 6 minutes for all cells. When labels are too
expensive, the comparison is with the foam start, and there the generators are mostly better at 9 calls.

## Simulation databases

Each database cost 32,768 solver calls. The designed ones start with 4096 random cells, request values from sparse regions and keep all intermediate cells.
A surrogate network was then trained on each database (two database seeds, mean errors in units of the library standard deviation).

| database | occupied property bins | surrogate error, ellipses | struts | training families |
|---|---|---|---|---|
| random cells | 2560 | 0.105 | 0.163 | 0.030 |
| optimisation | 2078 | 0.117 | 0.162 | 0.049 |
| generator | 2079 | 0.131 | 0.174 | 0.044 |
| generator with discriminator | 2080 | 0.111 | 0.151 | 0.044 |
| half random, half optimisation | | 0.095 | 0.173 | 0.034 |
| half random, half generator with discriminator | | 0.094 | 0.150 | 0.034 |

Random cells cover the most bins. The mixture with the generator gives 10 and 8 % lower surrogate errors on the two new families and a 15 % higher error on the training families.
Only one generator of each kind was used here, so differences of this size are not reliable. Speed is no reason for a generator either: its databases took 79 and 118 s
and the random ones 93 and 131 s, measured while other jobs were running.

## Start for the optimisation

![Error against solver calls](../figures/curves.png)

For strut requests, five passes of the generator with discriminator followed by optimisation reach 0.027 after 33 calls and 0.022 after 65 calls, against 0.041 and 0.036 from the library.
On ellipses there is no gain (0.037 and 0.024 against 0.031 and 0.018). Two controls were added after this result. Smoothing the library cell first closes about two thirds of the gap on struts after 65 calls,
and with the 3-pixel rule the gap disappears (0.018 against 0.020). This suggests that the gain comes mainly from smoother starting shapes.
The curves include all requests.

## When to use which method

- Library and optimisation is the default. It is accurate for any combination of properties, and it only needs a labelled library.
- The generator with discriminator is useful for many different candidates with few solver calls, when the requested properties are the ones it was trained with.
- Speed does not separate the methods. One design with 9 calls takes 20 ms with the library, 17 ms from a foam and 23 ms with the generator (batches of 64, Quadro RTX 5000 Max-Q).
- Foam and optimisation is the choice without preparation. In the start study it needed two to four times as many calls for the same error.
- A new set of properties or a new material contrast requires new labels for the library, or a new training for the generator.

The comparisons use an equal number of solver calls per design and leave out the preparation: 262,144 solver calls for the library, about 192,000 for the training of one generator, which took 37 to 46 minutes on the GPU used here, and none for foam and optimisation.
