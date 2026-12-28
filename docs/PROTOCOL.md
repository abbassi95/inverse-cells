# Protocol of the method comparison

Written on 2026-12-28 before any of the runs below. Changes are listed at the end with their reason.

The question is where a physics-feedback generator is preferable to conventional design of periodic two-phase cells,
and where it is not. Earlier unpublished work on the same cells found that the generator is
as accurate as a library cell improved by gradient steps, that plain optimisation with about 100 solver calls is the most
accurate, and that a discriminator reduces loose pieces. Those findings stand and are not tested again here.

## Rules for all comparisons

- Cost is counted in solver calls per design. One call gives the properties and their gradient. The call that evaluates the
  starting cell counts. Wall-clock time is reported next to it.
- Error is the root mean square of the property errors, each divided by its standard deviation in the library.
  Every final cell is binary and is solved again in double precision.
- New requests: properties of ellipse and strut cells drawn with seed 90003, not used in earlier work. Neither family is in the training
  data or the library. 128 requests per family unless stated.
- Settings of the baselines are tuned on development requests (seed 80001), never on the test requests.
- The generators are the six trained earlier (three seeds without, three with discriminator). Main tables use the mean over seeds and give the range.
- The library has 262,144 labelled cells.
- Every method can use the same geometric rules (largest connected piece only, minimum feature size). The rule is applied
  to the cell before the solver sees it, so the final cell obeys it exactly.
- Difference below 10 % is called a tie, above 20 % a clear difference.

## Studies

| | question | conventional alternatives | measure | generator has an advantage if |
|---|---|---|---|---|
| S1 | Several valid solutions for one request | nearest distinct library cells + optimisation, many foam starts + optimisation | number of clearly different valid cells among 16 candidates at 9 and 17 calls each | at least 20 % more than the best alternative on both families |
| S2 | Geometric quality | library + optimisation with perimeter penalty, with rules, and a library of connected cells | error, loose pieces, thin features, enclosed pores | lower error at equal or better geometry, 20 % on both families |
| S3 | Unseen combinations of constraints | library + optimisation, foam + optimisation | error at 9 calls for subsets, ranges, and a physics never used in training (permeability) | 20 % lower error on both families |
| S4 | Large simulation databases | random sampling, optimisation towards spread targets | coverage of the property space, and test error of a surrogate trained on databases of equal solver cost | better coverage and lower surrogate error |
| S5 | Start for optimisation | start from foam, from the library | error at equal total calls (17, 33, 65) | 20 % lower error at equal calls on both families |

Valid in S1 means error at most 0.10 and, with rules, no loose pieces. Two cells are clearly different if
at least 15 % of the pixels differ after the best relative shift, mirror or
quarter turn.

In S3, new physics means that the generator receives only the sensitivity of the total error. It was not trained with it.
The library needs labels for the new property first; this cost is stated separately.

## Changes

1. 2026-12-28, before any run of the studies. Two more generators are trained, one without and one with discriminator, called "general". They see random
   subsets and one-sided limits of the ten properties and the connectivity rule during training. The earlier generators were trained with all ten
   properties and no rule, so using them on other requests is a test outside their training. Permeability is new to all generators. One seed first; more seeds
   if a claim depends on them.
2. Mirrored and turned copies do not count as different designs (noticed in the demo, before S1 was run).
3. The library cell chosen as a start is also a candidate without a solver call, as in the earlier work.
4. S3, conventional part repeated: requests with an open limit failed on the GPU. The error was corrected and a test added.
5. S4 uses one earlier generator of each kind (seed 0) and two database seeds.
6. S2: larger perimeter weights were tried on the development requests, without benefit.
7. S5, after the first results: two controls for the library start (smoothed start, best of three starts), and the same comparison with the 3-pixel rule. S1 was repeated with the 3-pixel rule at 9 calls.
8. After all runs: requests whose reference cell loses more than 1 % of its solid through the connectivity rule are left out of the main tables. The remaining cell is often an island with little
   practical meaning. The tables with all requests are kept in results/summary_all.md. On ellipses the exclusion is to the disadvantage of the generator.
