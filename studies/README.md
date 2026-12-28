# Studies

Scripts of the method comparison in [docs/PROTOCOL.md](../docs/PROTOCOL.md). They need a CUDA GPU, the installed package with the extra `studies`, and are started from the
main folder of the repository. All results of our runs are stored in `results`, so tables and figures can be made without repeating them.

| script | purpose | needs the full library |
|---|---|---|
| `run_all.py` | runs the complete comparison in the right order | computes it if missing |
| `check_reproduction.py` | repeats a part of S2 and compares it with the stored results | optional |
| `build_library.py` | computes the library with 262,144 cells | writes it |
| `tune.py`, then `tune_long.py`, `tune_smooth.py` | settings of the optimiser on development requests | yes |
| `s1_diversity.py` | several solutions for one request | yes |
| `s2_geometry.py` | error and geometry with and without rules | yes |
| `s3_constraints.py` | other combinations of properties | yes |
| `s4_database.py` | simulation databases | yes |
| `s5_warmstart.py`, `s5_controls.py` | start for the optimisation | yes |
| `sound_requests.py` | marks requests whose reference cell falls apart under the connectivity rule | no |
| `timing.py` | time per design | yes |
| `summary.py`, `summary.py all` | tables in `results/summary.md` and `results/summary_all.md` | no |
| `figures.py verdicts diversity curves gallery` | figures, only `gallery` computes new designs | `gallery` |
| `diagram.py compute` | records one design step in `results/diagram.npz` and draws the diagram, without `compute` it only draws | no |
| `animate.py design` | computes the designs of the animations and stores them in `results/animations.npz` | no |
| `animate.py opening`, `animate.py sweep` | animations as GIF and MP4 from the stored designs | no |

The studies S1 to S5 take the part as an argument, for example `python studies/s2_geometry.py conventional`. The first lines of each script name the parts.
The seeds 1 and 2 of the ten-property generators are not in the repository, see [data/README.md](../data/README.md). Without them the scripts run with seed 0 only.

On the same GPU and software, `check_reproduction.py` gave the stored errors for every request. With other hardware or PyTorch versions small differences are expected.

## Repeating the complete comparison

A CUDA GPU is needed. On a Quadro RTX 5000 Max-Q (16 GB) the designs of S1, S2, S3 and S5 took about 2.1 hours without the evaluation, and the surrogate models of S4 about 1.2 hours.
The tuning took 20 minutes and S2 16 minutes in a repeated run. Training takes about 40 minutes for each missing generator.

1. Work in a copy or on a new branch, because the scripts overwrite `results` and `figures`.
2. Install the package: CUDA version of PyTorch, then `pip install -e .[studies,test]`.
3. Provide the large files listed in [data/README.md](../data/README.md). If you have the original `library.npz` and the generator seeds 1 and 2, copy them into `data`
   and compare the SHA-256 sums. Files that are missing are computed in the first step.
4. Run everything in the right order:

```
python studies/run_all.py --list       # shows the commands without running them
python studies/run_all.py              # runs them, one after the other
```

Single groups can be chosen, for example `python studies/run_all.py s2 tables`. The output of each step is written to `logs`, and finished steps are skipped after an interruption.
The settings in `results/tune.json` are read by S1 to S5, so `tune` has to come first if it is repeated.

5. Compare with the stored results: `git diff results/summary.md results/summary_all.md`.

What to expect:

| starting point | result |
|---|---|
| original library and generators, same GPU and software | the same errors. This was checked for the tuning, all of S2 and the tables, not for the other studies |
| original files, other GPU or PyTorch version | small differences |
| new library or newly trained generators | other random numbers and networks, so only the conclusions can be compared |

The random requests are drawn on the GPU and depend on its random number generator. The stored results come from a Quadro RTX 5000 Max-Q (16 GB) with PyTorch 2.14.1 and CUDA 12.6.
