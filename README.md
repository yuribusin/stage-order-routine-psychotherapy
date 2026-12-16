# Stage order in routine psychotherapy records

Analysis code and aggregate results for the manuscript *Sequential but Recursive: Temporal Organisation of Therapist-Documented Stage Use in a 12-Stage Integrative Psychotherapy Framework*.

The study asks whether therapist-documented use of a 12-stage framework shows temporal organisation in routine records (2,257 sessions, 271 cases, 26 psychologists). It concerns documented implementation, not treatment effectiveness.

## Contents

| Path | What it is |
| --- | --- |
| `code/main_analysis.py` | Main analysis: Jaccard continuity, within-case temporal permutations, strict run-preserving null, label-order cost, matched directionality, seriation, sensitivity analyses, GEE |
| `code/complementary_analysis.py` | Exact enumeration of all 12! label orders (dynamic programming), phase-preserving orders, phase order, case and therapist bootstraps |
| `code/exact_enumeration.c` | Independent brute-force check of the exact enumeration |
| `code/figures.py` | Regenerates all figures from the files in `results/` |
| `results/resultados_agregados.json` | Aggregate results of the main analysis |
| `results/resultados_complementares.json` | Aggregate results of the complementary analysis |
| `results/*.csv` | Aggregate tables and simulated null and bootstrap distributions |
| `figures/` | Figures 1 to 4 and S1 at 300 dpi |

File and key names produced by the scripts are in Portuguese; `resultados` means results, `matriz_ativacoes` is the 12 x 12 new-activation matrix, `permutacoes` are permutation distributions.

## Data

Session-level psychotherapy records are not included and are not publicly available, owing to confidentiality and ethical restrictions. Everything in this repository is aggregate and non-identifying. In the public copy of the main results file, per-therapist entries were replaced by ranges and counts.

The study was approved by a Brazilian research ethics committee (CAAE 02608826.1.0000.0081; approval 8.955.047).

## Reproducing

With access to the pseudonymised analytic archive:

```
python code/main_analysis.py --input ARCHIVE.zip --output results --historical-archive
python code/complementary_analysis.py --input ARCHIVE.zip --output results
python code/figures.py results figures
```

Without the archive, the figures can be regenerated from the aggregate files:

```
python code/figures.py results figures
```

Requirements: Python 3.13, NumPy, SciPy, statsmodels, Matplotlib. Results were identical under NumPy 2.3.5 and 2.5.3, SciPy 1.17.0 and 1.18.1, statsmodels 0.14.6 and 0.15.0. The exact enumeration was obtained by two independent implementations with the same result.

## Key results

- Mean Jaccard similarity between consecutive recorded sessions: 0.414 versus 0.234 under within-case permutation.
- Among non-identical pairs: 0.160 versus 0.128 under the strict run-preserving null.
- Transition cost of the theoretical order: 3.098 versus an exact mean of 4.333 over all 479,001,600 orders; 2,024 orders have equal or lower cost (exact p = 4.2e-6).
- Rank among the 1,728 orders preserving the four phases: 11th.
- Matched successor minus predecessor activation: 4.24 percentage points.

## Competing interests

The author developed the framework studied and founded the service from which the records originate. The stage fields were displayed on screen in the theoretical order, which the manuscript discusses as an alternative explanation for the order result.

## Licence

Code: MIT. Aggregate results and figures: CC BY 4.0.
