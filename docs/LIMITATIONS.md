# Limitations

## Excluded requests

The test requests are the properties of 128 ellipse cells and 128 strut cells. The connectivity rule was applied to these cells first, so that every
request can be fulfilled by a connected cell. After the runs we found that the rule removes more than 1 % of the solid in 55 of the ellipse cells (43 %)
and 18 of the strut cells (14 %). Often a single island remains, for example when the ellipses do not touch. A request for its properties is of little practical use.

The main tables leave these requests out wherever a connectivity rule was used. Runs without a rule and the databases are not affected.
This was decided after the results were known, so it is a post hoc choice, and it is not neutral. The table shows both versions
for the generator with discriminator and library and optimisation, ellipses / struts.

| measure | without these requests (main tables) | all requests |
|---|---|---|
| Different valid cells of 16, 9 calls, library | 11.0 / 11.1 | 9.8 / 9.2 |
| same, generator | 13.6 / 15.8 | 10.3 / 15.8 |
| Different valid cells of 16, 17 calls, library | 14.3 / 12.4 | 12.4 / 10.6 |
| same, generator | 14.2 / 16.0 | 9.9 / 16.0 |
| Different valid cells of 16, 9 calls, 3-pixel rule, library | 7.7 / 10.1 | 7.9 / 8.3 |
| same, generator | 11.8 / 14.4 | 9.5 / 12.0 |
| Error ratio generator to library, connected, 9 calls | 0.84 / 0.74 | 0.68 / 0.71 |
| Error ratio, connected, 17 calls | 1.04 / 0.87 | 0.86 / 0.72 |
| Error ratio, 3-pixel rule, 9 calls | 0.79 / 0.69 | 0.73 / 0.69 |
| Error ratio, 3-pixel rule, 17 calls | 1.18 / 0.95 | 0.98 / 0.92 |
| Error ratio, ten properties and permeability, 9 calls | 0.77 / 0.78 | 0.93 / 0.75 |
| Error ratio as a start, 33 calls in total | 1.12 / 0.66 | 0.95 / 0.55 |
| Error ratio as a start, 65 calls in total | 1.11 / 0.63 | 0.88 / 0.56 |

Three statements depend on the choice. With all requests, the error at 9 calls with connected cells reaches the threshold of an advantage (20 % on both families),
which it misses on ellipses in the main tables. The number of different cells at 9 calls has an advantage in the main tables, but only a tie on ellipses with all requests.
With the 3-pixel rule this difference on ellipses falls from 52 % to just under 20 %.
The same change from an advantage to a tie on ellipses holds for the error of requests with ten properties and permeability.
The other conclusions are the same in both versions. The number of different cells was measured with 48 requests per family, of which 27 and 37 remain.

`studies/sound_requests.py` marks the requests, `results/sound.json` contains the marks, and the stored results contain all requests.
The complete tables are [summary.md](../results/summary.md) and [summary_all.md](../results/summary_all.md).

## Physics

- Two dimensions, 64 x 64 pixels, linear conduction, linear elasticity and slow flow. The pores have 2 % of the conductivity and stiffness of the solid. Other contrasts need new labels or a new training.
- The permeability is about 10 % too high for a narrow channel, because the drag in the solid is finite, and 7 % off for a cylinder array of Drummond and Tahir (1984). It should be used for comparisons between cells, not as an absolute value.
- All final errors were recomputed in double precision on the binary cells with the same discretisation. Refinement of the pixel grid was not part of the comparison.
- No structure was built or measured.

## Data and generators

- The library, the training cells and the test families are synthetic, and two test families are few.
- The ten-property generators have three training seeds, the generators for changing requests one seed each. The database study used one generator of each kind and two database seeds.
- The generators know ten properties. Any other condition reaches them only through the gradient of the total error, and this works clearly less well.
- The generators for changing requests can leave details of one or two pixels in the cells. The 3-pixel rule removes them at the cost of a higher error on ellipses.
- The six ten-property generators were trained with an earlier version of the training script, see [data/README.md](../data/README.md).

## Use

- Requests that no cell can fulfil are not detected in advance. The tool returns the closest cells and their errors.
- "Manufacturable" means connected and without features under 3 pixels. No manufacturing process was considered.
- The number of solver calls was the measure of cost. For other solvers, the ratio between solver and network time will differ.
