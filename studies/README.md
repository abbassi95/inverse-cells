# Studies

Scripts of the method comparison in [docs/PROTOCOL.md](../docs/PROTOCOL.md). They need a CUDA GPU, the installed package with the extra `studies`, and are started from the
main folder of the repository. All results of our runs are stored in `results`, so tables and figures can be made without repeating them.

| script | purpose | needs the full library |
|---|---|---|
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
| `figures.py verdicts curves gallery` | figures, only `gallery` computes new designs | `gallery` |
| `animate.py`, `mp4.py` | animations, the videos on Windows only | no |

The studies S1 to S5 take the part as an argument, for example `python studies/s2_geometry.py conventional`. The first lines of each script name the parts.
The seeds 1 and 2 of the ten-property generators are not in the repository, see [data/README.md](../data/README.md). Without them the scripts run with seed 0 only.

On the same GPU and software, `check_reproduction.py` gave the stored errors for every request. With other hardware or PyTorch versions small differences are expected.
