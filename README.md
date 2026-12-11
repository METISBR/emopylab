<p align="center"><img src="emopylab.png" alt="EmoPyLab Logo" width="320"/></p>

# EmoPyLab

**EmoPyLab** is an open-source, tensor-native, hardware-accelerated scientific framework and visual decision platform for Evolutionary Multi-Objective (EMO) and Many-Objective Optimization (MaOP, $M \ge 2$).

[![Research Group](https://img.shields.io/badge/Research_Group-METISBr-blue.svg)](https://metisbr.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/METISBR/emopylab/blob/main/LICENSE)
[![Preprint: SSRN](https://img.shields.io/badge/Preprint-SSRN%207412768-b31b1b.svg)](https://ssrn.com/abstract=7412768)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7412768-blue.svg)](https://doi.org/10.2139/ssrn.7412768)

> **Author:** Professor Thiago Santos — Federal University of Ouro Preto (UFOP), Brazil  
> **Group:** [METISBr — Multi-Objective and Many-Objective Optimization Research](https://metisbr.com)  
> **Website:** [metisbr.com](https://metisbr.com)  
> **Contact:** `santostf+metisbr@ufop.edu.br`  
> **Paper Under Review:** *EmoPyLab: A Tensor-Native, Hardware-Accelerated Laboratory for High-Throughput Benchmarking and Decision-Making in Multi/Many-Objective Optimization* ([SSRN: 7412768](https://ssrn.com/abstract=7412768) | [DOI: 10.2139/ssrn.7412768](https://doi.org/10.2139/ssrn.7412768))

### 📄 How to Cite (BibTeX — Paper Under Review)

If you utilize **EmoPyLab** in your scientific research, algorithms, or benchmark evaluations, please cite the SSRN preprint (1-click copy below or see [CITATION.bib](CITATION.bib)):

```bibtex
@article{santos2026emopylab,
  author  = {Santos, Thiago and Xavier, Sebasti{\~a}o},
  title   = {{EmoPyLab}: A Tensor-Native, Hardware-Accelerated Laboratory for High-Throughput Benchmarking and Decision-Making in Multi/Many-Objective Optimization},
  journal = {Available at SSRN},
  year    = {2026},
  doi     = {10.2139/ssrn.7412768},
  url     = {https://ssrn.com/abstract=7412768},
  note    = {Available at SSRN: \url{https://ssrn.com/abstract=7412768} or \url{http://dx.doi.org/10.2139/ssrn.7412768}}
}
```
---

## Changelog & Release Notes

### [v1.0.9] — 2026-12-11
Internal optimization and hardening pass.

* **Solver robustness**: surrogate fits degrade gracefully on duplicate or underdetermined design sites; nested/bilevel initialization respects the remaining evaluation budget; shape, index, and zero-division guards in MOEA/D-family and surrogate-assisted solvers.
* **Determinism**: degenerate line geometry uses a fixed unit direction instead of the global NumPy RNG.
* **Metrics**: task-specific HV returns "not applicable" instead of a silent zero when the task subset is empty.
* **Validation**: local stress sweeps over ZDT1, DTLZ1, and the full problem catalog; the shipped test suite remains green.


### [v1.0.8] — 2026-11-10
Release that accompanies the revised manuscript (*Swarm and Evolutionary Computation*, under review).

* **Headless CLI**: new `benchmark` (algorithms x problems x objectives x seeds, statistics and LaTeX export) and `verify` (audit of manifests, sidecars and artifacts) subcommands; `--max-evals` stopping criterion; `python -m emopylab.cli` entry point.
* **Exact evaluation budgets**: an evaluation-count termination is enforced at the single evaluation funnel, so a run never spends more evaluations than requested and the last generation is truncated to what is left.
* **Thread-oversubscription control**: campaign workers (CLI and Experiment Module) run on one numerical thread each (`core/execution/threads.py`).
* **Provenance**: campaign manifests with a configuration digest, sealed run sidecars (software environment, digests of `F`/`X` and of the written files) and sealed MCDM decision records (`core/execution/provenance.py`).
* **Statistics**: Wilcoxon and Friedman return their test statistics; `analyze_campaign` runs Wilcoxon + Holm, $\hat{A}_{12}$, Friedman, Kendall's $W$ and win/tie/loss over a directory of sidecars.
* **MCDM**: TOPSIS, PROMETHEE II, Compromise Programming ($L_p$, $p \in \{1, 2, \infty\}$), VIKOR and weighted sum; entropy and Rank-Order Centroid weights; back-mapping of the selected row to its decision vector $\mathbf{x}^*$ and constraint values $\mathbf{g}^*$.
* **Welded beam (`WeldedBeam4Obj`)**: four-objective formulation after Ray & Liew (2002) with 7 constraints, registered in `problems.registry`.
* **Hypervolume dispatch**: exact up to $M \le 5$, Fast-MC from $M \ge 6$, in the normalized space whenever the true front is known.
* **Non-dominated sorting**: compiled ENS-BS and first-front kernels (`core/nds/ens.py`) that return the same fronts as the interpreted reference kernel, which stays available as `efficient_non_dominated_sort_reference`; the optimum is filtered once per generation instead of twice.
* **Sandbox of the formulation assistant**: file I/O through NumPy, dunder-attribute traversal, run-time `getattr` of blocked names and imports outside `numpy`, `jax`, `math`, `typing`, `core.problem`, `core.tensor`, `problems` and `metrics` are rejected.
* **Language model scope**: the local language model is used by the problem-formulation assistant only. MaACO and TC-MaOEA no longer contain a language-model hook; MaACO adapts its operators with a deterministic rule-based policy and follows the seed of the run.
* **Telemetry**: live window of the last 100 front checkpoints with older ones streamed to a gzip archive; run history stored as append-only gzip JSON lines (`core/execution/telemetry.py`).
* **Catalog**: one counting rule for every catalog figure (`core.registry.taxonomy.catalog_counts`); every listed entry can be run by its listed name.
* **Dependencies**: JAX and Plotly are optional (extras `jax` and `gui`).
* **Reproduction package**: the scripts that generate the tables of the manuscript are in `benchmarks/` and their outputs in `resultados/` (see [Reproducing the Article](#reproducing-the-article)).

### [v1.0.7] — 2026-10-03
* **Algorithmic Stability & Integration Fix (Benchmark Readiness)**: Comprehensive architectural robustness applied to specialized algorithms to guarantee seamless execution on continuous single-level benchmarks (e.g., `ZDT1`, `DTLZ1`) during large-scale stress-testing:
  * **Bilevel Fallbacks (`BLEAQII`, `BLSAEA`, `NBLEA`)**: Injected `getattr` fallbacks for bilevel properties (`DU`, `DL`, `C`, `maxFElower`), degrading gracefully to single-level execution without crashing.
  * **Multitask Fallbacks (`EMOSKT`, `MOMFEA`, `MOMFEAII`, `MOMFEASADE`, `MTDEMKTA`, `MTEADDN`)**: Added safe defaults for task metadata (`sub_m`, `sub_d`), dynamically suppressing task-ID appending and knowledge transfer when $T=1$ (mono-task problems), resolving shape/broadcast errors.
  * **Robust Optimization Fallbacks (`MOEARE`, `LRMOEA`, `NSGAIIDTI`)**: Implemented direct evaluation pathways bypassing `perturb()` when robust operators are applied to deterministic single-level problems.
  * **Variable Classification Fallbacks (`CNSDEDVC`)**: Defined default perturbation step `delta = 0.1` to support sensitivity grouping on standard functions.
  * **Neural & Graph Algorithms (`NNDREAMO`)**: Replaced hard-stop `TypeError` for non-sparse instances with a dynamically scaled random matrix, enabling execution on arbitrary continuous domains.

### [v1.0.6] — 2026-09-21
* **Unified WebGL Visualization (Plotly Engine)**: Replaced legacy plotting (`QChartView` and `Q3DScatter`) with a unified hardware-accelerated Plotly WebGL architecture (`PlotlyWidget`). Seamlessly renders 2D Pareto fronts, 3D interactive manifolds ($M=3$), and Many-Objective Parallel Coordinates ($M > 3$) with 360° orbital rotation, pan, and focal zoom across macOS (Metal), Windows, and Linux.
* **Direct MCDM Click-to-Select**: Integrated bidirectional `QWebChannel` communication allowing users to click directly on Pareto front solutions in the WebGL plot to inspect and trigger MCDM decision support.
* **Algorithmic Hardening (RVEA-a, TC-MaOEA, MaACO, DEA-GNG)**: Added canonical implementation of RVEA-a (reference vector adaptation for irregular/degenerate Pareto fronts); enhanced TC-MaOEA with spectral damping and topological neighborhood coupling; added localized niche DE to MaACO; optimized Growing Neural Gas updates in DEA-GNG to linear time.
* **Hardware & Acceleration Tuning**: Pre-warmed compiled MLX kernels (`@mx.compile`) on Apple Silicon eliminating first-generation JIT delay; refined Torch $\Delta p$ metric formulation; dynamic Das-Dennis partition scaling preventing reference vector explosion in many-objective regimes ($M \ge 4$).
* **Local LLM Formulation**: Modernized default local LLM engine to `SmolLM2-360M-Instruct` (GGUF), with enhanced port isolation and in-process execution.
* **Python 3.14 & Stack Modernization**: Full compatibility with Python 3.14, updated dependency bounds for NumPy 2.x and Numba 0.67+.

### [v1.0.5] — 2026-09-15
* **Hypervolume Suite**: new `metrics/iqhv.py` (exact QHV-II, Jaszkiewicz COR'18 — now the default checked metric in the GUI), `metrics/r2hv_norm.py` (normalized R2-HV, Wu/Shang/Ishibuchi SSCI'23), `metrics/ndtree_hv.py` (ND-Tree distance-based estimation, Jaszkiewicz/Zielniewicz TEVC'24).
* **Canonical raw QMC Monte Carlo**: `HV_fast_MC` defaults to direct-space scrambled-Sobol (`mode="raw"`, no coordinate rescaling), matching exact IQHV within 0.02–0.04% on MaF6 m=8/10 (NSGA-III, pop=10, 25k evals); normalized scale accessible via `mode="normalized"`.
* **Apple Silicon / GPU fast paths**: torch MPS/CUDA/CPU float32 tiled broadcast + NumPy/MLX fallback, warmup + device-sync benchmark protocol; `tests/test_metrics_acceleration.py` 5 passed / 1 skipped.

### [v1.0.3] — 2026-09-07
* **Hardware Tensor Engine Hardening**: Full native acceleration across Apple Silicon (Metal/MPS, MLX with `@mx.compile`), NVIDIA CUDA (LNCC Santos Dumont Supercomputer), and AMD ROCm.
* **On-Device RNG & Vectorized Operators**: Replaced CPU host random generation with on-device tensor PRNGs in SBX and Polynomial Mutation, eliminating host-device synchronization ping-pong.
* **Boolean Matrix NDS with CDP**: Integrated bitwise Boolean Matrix Non-Dominated Sorting and Deb's Constrained Dominance Principle directly into tensor-accelerated survival operators (`NSGA2`, `NSGA3`, `TC-MaOEA`).
* **Cross-Platform HPC PyTorch Metrics**: Introduced `metrics/community_metrics_Torch.py` and unified `MetricEvaluator` adaptive hardware dispatch for high-throughput cluster execution.
* **IPC & Memory Optimization**: Eliminated object-inflation `.tolist()` serialization across multiprocessing workers, passing contiguous memory buffers.

### [v1.0.2] — 2026-09-04
* **R2 Performance Indicator**: Native, tensor-accelerated implementation of the classical R2 quality indicator (Hansen & Jaszkiewicz, 1998) with vectorized 3D tensor broadcasting, adaptive Das-Dennis simplex lattice weights, coordinate normalization, and JAX GPU mirror.
* **Enhanced Safety & Hardening**: Strict finite input validation, dimension-mismatch guards, zero-weight checks, and deterministic lattice sub-sampling for massive many-objective regimes ($M \ge 15$).
### [v1.0.1] — 2026-09-03
* **Supercomputer Benchmarking**: Empirical speedup proof on Santos Dumont (LNCC) NVIDIA Tesla V100 SXM2 GPU vs. Intel Xeon Gold (up to **24.11×** on real Pareto fronts and **514.62×** on massive populations via Boolean Matrix Dominance).
* **Standalone Tensor Architecture**: Native `core/` tensor execution engine for algorithms, problems, operators, and metrics — no external optimization framework required.
* **Offline Local AI Formulation**: AI Agent tab running 100% locally via quantized `Qwen 2.5 0.5B GGUF` with strict AST safety analysis; decommissioned external cloud APIs.
* **5-Tier Hardware Backend**: Formalized packaging extras for `cupy` (CUDA 12.x), `torch` (CUDA/MPS), `jax`, and `mlx` in `pyproject.toml`.
* **Scientific Documentation**: Published comprehensive 16-page `EmoPyLab_Manual_METISBr.pdf` technical reference.

---

## Table of Contents

1. [Changelog & Release Notes](#changelog--release-notes)
2. [Overview & Core Value Proposition](#overview--core-value-proposition)
3. [Key Differentiators & Scientific Highlights](#key-differentiators--scientific-highlights)
4. [Architecture & Design Principles](#architecture--design-principles)
5. [Kernel Benchmarks](#kernel-benchmarks)
6. [Installation & Requirements](#installation--requirements)
7. [Quickstart Guide (Headless & Python API)](#quickstart-guide-headless--python-api)
8. [Desktop Workstation GUI](#desktop-workstation-gui)
9. [Multi-Criteria Decision Making (MCDM)](#multi-criteria-decision-making-mcdm)
10. [Statistical Inference & LaTeX Table Synthesis](#statistical-inference--latex-table-synthesis)
11. [Algorithm & Problem Catalog Taxonomy](#algorithm--problem-catalog-taxonomy)
12. [Reproducing the Article](#reproducing-the-article)
13. [Citation](#citation)
14. [License](#license)

---

## Overview & Core Value Proposition

Empirical research in Multi- and Many-Objective Optimization ($M \ge 2$) has historically been constrained by computational bottlenecks: CPU-bound object allocation overheads, quadratic non-dominated sorting latencies, and exponential (sharp-P-hard, $\mathcal{O}(N^M)$) metric calculations.

**EmoPyLab** addresses these bottlenecks by establishing an end-to-end tensor-native optimization ecosystem in Python:

* **Columnar Structure-of-Arrays (SoA):** Problem evaluation, variation and the analytical kernels work on contiguous tensors ($X \in \mathbb{R}^{N \times D}$, $F \in \mathbb{R}^{N \times M}$, $G \in \mathbb{R}^{N \times K}$) that are handed to an accelerator backend without conversion; the generational loop that orchestrates them is interpreted Python.
* **Hardware Acceleration with Transparent Fallback:** Native execution on NVIDIA CUDA, AMD ROCm, Apple Silicon Metal (JAX/MLX), and vectorized CPU SIMD (AVX-512).
* **High-Throughput Many-Objective Sorting:** Efficient Non-dominated Sorting with Binary Search (ENS-BS, $\mathcal{O}(M N \log F)$ comparisons on average, compiled kernel) and a GPU Boolean-matrix dominance kernel for large populations.
* **Scalable Metric Evaluation:** Tensor indicators (IGD+, GD+, Spacing), exact hypervolume up to $M \le 5$ and Sobol quasi-Monte Carlo hypervolume (Fast-MC) from $M \ge 6$.
* **Dual Modality:** Decoupled headless CLI for supercomputing clusters (Slurm/HPC) and a modern, memory-safe Desktop Workstation (PySide6 / Qt6).
* **Integrated Decision Support (MCDM):** In-situ compromise selection (TOPSIS, PROMETHEE II, Compromise Programming, VIKOR, weighted sum) with decision-space back-mapping and SHA-256 sealed records.

---

## Key Differentiators & Scientific Highlights

| Feature / Dimension | Traditional Scripting Toolchains | Monolithic Legacy Platforms | **EmoPyLab (This Framework)** |
|---|---|---|---|
| **Memory Model** | Row-major Python objects (High GC overhead) | Proprietary matrix workspace | **Columnar SoA Tensor Matrices** |
| **Hardware Execution** | Single-threaded CPU / Basic Multiprocessing | CPU-only | **Heterogeneous GPU/NPU & CPU SIMD** |
| **Non-Dominated Sort** | Fast NDS ($\mathcal{O}(M N^2)$) | Standard NDS | **ENS-BS ($\mathcal{O}(M N \log F)$ on average) & GPU Boolean matrix** |
| **Hypervolume** | Exact algorithms, exponential in $M$ | Sampling approximation | **Exact WFG up to $M \le 5$, Sobol quasi-Monte Carlo from $M \ge 6$** |
| **Campaign Execution** | Sequential iteration | Manual scripts | **Paired multi-seed worker pools, one numerical thread per worker** |
| **Decision Support** | External / Manual CSV parsing | Basic manual selection | **Embedded TOPSIS, PROMETHEE II, Compromise Programming with back-mapping** |
| **Reproducibility** | Manual seed logging | Session export | **SHA-256 sealed manifests, run sidecars and `emopylab verify`** |
| **Desktop Stability** | Unbounded history in memory | High RAM consumption | **100-checkpoint live window with a compressed archive on disk** |

---

## Architecture & Design Principles

```
 ┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                       EMOPYLAB TENSOR-NATIVE CORE ARCHITECTURE                          │
 ├─────────────────────────────────────────────────────────────────────────────────────────┤
 │                                                                                         │
 │   ┌────────────────────────── GPU / NPU / CPU TENSOR ENGINE ─────────────────────────┐ │
 │   │                                                                                   │ │
 │   │   Population Tensor X [N, D] ──[jax.jit / vmap]──> Objectives Tensor F [N, M]     │ │
 │   │               ▲                                              │                    │ │
 │   │               │                                              ▼                    │ │
 │   │   ENS / Mating Selection <──[Bitwise GPU Sort]<── Tensor Recombination / Mutation │ │
 │   │                                                                                   │ │
 │   └───────────────────────────────────────────────────────────────────────────────────┘ │
 │                                           │                                             │
 │                   ┌───────────────────────┴───────────────────────┐                     │
 │                   ▼                                               ▼                     │
 │   ┌───────────────────────────────┐               ┌───────────────────────────────┐     │
 │   │   HEADLESS CLI / HPC RUNNER   │               │   DESKTOP WORKSTATION (GUI)   │     │
 │   │   • Parallel multi-seed `vmap`│               │   • Asynchronous QThreadPool  │     │
 │   │   • Slurm batch integration   │               │   • Ring Buffer (Zero-Leak)   │     │
 │   │   • Automated LaTeX synthesis │               │   • Glassmorphic HUD Tooltips │     │
 │   │   • SHA-256 sidecar archives  │               │   • MCDM Decision Studio      │     │
 │   └───────────────────────────────┘               └───────────────────────────────┘     │
 └─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Kernel Benchmarks

The figures below are the ones reported in Table 3 of the manuscript. Timings depend on the machine; the scripts in
`benchmarks/` repeat each measurement and write the raw values to `resultados/`.

### 1. Hypervolume: exact WFG against Fast-MC (Sobol quasi-Monte Carlo), $N = 50$, 30 runs

| Dimension ($M$) | Exact WFG | Fast-MC, $K = 10^4$ | Mean error | Fast-MC, $K = 10^5$ | Mean error |
|:---:|:---:|:---:|:---:|:---:|:---:|
| $M = 3$ | 3.26 ms | 2.76 ms | 0.13% | 7.75 ms | 0.02% |
| $M = 4$ | 18.54 ms | 3.46 ms | 0.13% | 8.63 ms | 0.04% |
| $M = 5$ | 190.67 ms | 3.89 ms | 0.20% | 14.24 ms | 0.05% |
| $M = 6$ | 2,242.91 ms | 8.37 ms | 0.29% | 53.41 ms | 0.06% |
| $M = 8$ | not run (exponential in $M$) | 5.02 ms | -- | 18.04 ms | -- |

Source: `benchmarks/benchmark_table2_hv.py` → `resultados/table2_hv_benchmark.json`. The dispatcher of the platform
uses the exact algorithm up to $M \le 5$ and Fast-MC from $M \ge 6$.

### 2. IGD+ on a tensor backend ($N = 1000$, Apple Silicon MLX)

| Dimension ($M$) | NumPy baseline | MLX | Speedup |
|:---:|:---:|:---:|:---:|
| $M = 3$ | 12.32 ms | 1.10 ms | 11.16× |
| $M = 5$ | 14.40 ms | 1.33 ms | 10.84× |
| $M = 8$ | 12.51 ms | 1.76 ms | 7.10× |
| $M = 15$ | 17.69 ms | 4.14 ms | 4.28× |

Script: `benchmarks/benchmark_table3_igd_backend.py` (measures every installed backend against NumPy).

### 3. Non-dominated sorting: ENS-BS against classical FNDS (interpreted kernels)

| Configuration | Classical FNDS | ENS-BS | Speedup | Comparisons saved |
|:---:|:---:|:---:|:---:|:---:|
| $N = 500$, $M = 5$ | 74.20 ms | 42.72 ms | 1.74× | 58.2% |
| $N = 1000$, $M = 3$ | 224.60 ms | 138.50 ms | 1.62× | 64.1% |
| $N = 1000$, $M = 5$ | 300.72 ms | 165.45 ms | 1.82× | 61.5% |
| $N = 2000$, $M = 3$ | 931.05 ms | 538.89 ms | 1.73× | 68.3% |

Script: `benchmarks/benchmark_table3_ens.py`. Since release 1.0.8 the default sorting path is a compiled ENS-BS
kernel that returns the same fronts; the script times it next to the two interpreted kernels of the table.

---

## Installation & Requirements

### Direct Installation

```bash
# 1) Clone repository
git clone https://github.com/METISBR/emopylab.git emopylab
cd emopylab

# 2) Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3) Install package in editable development mode
pip install -e .
```

### Dependencies

* **Core runtime:** `numpy>=2.3`, `numba>=0.66`, `scipy>=1.16`, `matplotlib>=3.10`, `psutil>=7.2`, `torch>=2.0`
* **Accelerator backends (optional):** `pip install -e ".[mlx]"` (Apple Silicon), `".[jax]"`, `".[cupy]"`
* **Desktop workspace (optional):** `pip install -e ".[gui]"` (`PySide6`, `qt-material`, `qtawesome`, `plotly`)
* **Formulation assistant (optional):** `pip install -e ".[llm]"` (`llama-cpp-python`)

---

## Quickstart Guide (Headless & Python API)

### 1. Single Run Optimization in Python

```python
from algorithms.nsga2 import NSGA2
from problems.registry import get_problem
from termination.max_gen import MaximumGenerationTermination
from optimize import minimize

# 1. Define problem and instantiate solver
problem = get_problem("zdt1", n_var=30)
algorithm = NSGA2(pop_size=100)
termination = MaximumGenerationTermination(n_max_gen=200)

# 2. Execute optimization
result = minimize(problem, algorithm, termination, seed=42, verbose=True)

print(f"Non-dominated solutions: {len(result.F)}")
print(f"Quality Indicators: {result.metrics}")
```

### 2. Multi-Seed Campaign via Headless CLI

```bash
# One algorithm on one problem, 30 seeds, 8 worker processes:
emopylab run --algo GASDE --problem DTLZ2 --n-var 12 --n-obj 3 --pop-size 100 --n-gen 250 --n-runs 30 --n-workers 8 --out-dir results_dtlz2

# Algorithms x problems x objectives x seeds, with statistics and a LaTeX table at the end:
python -m emopylab.cli benchmark \
  --algorithms nsga2,nsga3,moead,rvea \
  --problems maf1,maf2,maf3,maf4,maf5 \
  --objectives 5,10,15 \
  --seeds 30 \
  --backend cuda \
  --workers 36 \
  --export-latex results.tex \
  --manifest-dir ./manifests

# Check every checksum written by the campaign (manifest, sidecars, front and decision files):
emopylab verify ./manifests
```

`emopylab <command>` and `python -m emopylab.cli <command>` are the same program.

* **Stopping criterion.** `--n-gen G` stops by generations. `--max-evals E` stops by function evaluations and takes
  precedence when given.
* **Seeds.** `--seeds 30 --seed-base 1 --seed-step 1` is an arithmetic schedule shared by all algorithms, so runs
  are paired by seed on every instance.
* **Workers.** Each worker process runs one optimization on a single numerical thread (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` are set to 1), so
  `W` workers never start `W x cores` BLAS threads. `--workers 0` uses all cores but a 10% reserve.
* **Backend.** `--backend` requests a tensor backend (`cpu`, `cuda`, `mlx`, `jax`, `cupy`, `auto`); the sidecar
  records the one that was actually active.
* **Outputs.** Per run: `front_*.csv` (objectives), `x_*.csv` (decision vectors, row-aligned with the front) and
  `meta_*.json` (sealed sidecar). Per campaign: `manifest_campaign.json`.

### 3. Reproducibility Records

* `manifest_sha256` covers the configuration, selection, seed plan and backend. It is the same for the same
  configuration on any machine and at any time; timestamps and the environment are stored beside it, not inside it.
* Each sidecar stores the seed, budget, metrics, software environment (Python, OS kernel, NumPy/SciPy/Numba/PyTorch/
  JAX/MLX versions), SHA-256 digests of `F` and `X`, digests of the files written, and `payload_sha256`, a checksum
  over the whole record. `result_sha256` covers the outcome only and is identical for bit-identical reruns.
* `emopylab verify <dir>` recomputes all of them and exits non-zero if a record or a file was changed.

A matching checksum proves that a record was not altered. It does not prove that another machine reproduces the
numbers: floating-point results can differ across BLAS builds, accelerators and library versions, which is why the
environment is part of every record.

---

## Desktop Workstation GUI

Launch the desktop visual analytics environment via any of the standard entry points:

```bash
# Launch using the primary launcher:
python EmoPyLab.py

# Or alternative convenience launcher:
python emopylabgui.py

# Or via registered CLI command:
emopylab-gui
```

### Desktop UI/UX Features:
* **Asynchronous Execution:** Solvers run in dedicated background threads (`QThreadPool`), preserving a responsive 60 FPS interface.
* **Ring Buffer Telemetry:** Streaming data is buffered in circular queues with fixed bounds, ensuring memory usage stays strictly below 150 MB RAM even during multi-day campaigns.
* **Unified Hardware-Accelerated Visualizer (Plotly WebGL):** GPU-accelerated 2D Pareto, 3D orbital manifolds ($M = 3$), and Many-Objective Parallel Coordinates ($M > 3$) rendered at 60 FPS with fluid 360° rotation, trackpad/mouse pan and zoom, hover inspections, and direct click-to-select for MCDM decision support.
* **Glassmorphic HUD Tooltips:** Hovering over Pareto scatter plots reveals real-time objective vectors $f(x^*)$, constraint violations $CV$, and MCDM scores.
* **Hardware Acceleration Badge:** Real-time visual indicator (`⚡ JAX Vectorized`, `🍏 Apple MLX`, or `🖥️ CPU Core Engine`).

---

## Multi-Criteria Decision Making (MCDM)

EmoPyLab integrates *a posteriori* decision support directly into the post-search analytical continuum:

```python
from core.mcdm.decision import select_compromise_solution

# Apply TOPSIS with custom objective preference weights
decision = select_compromise_solution(
    front=result.F,
    method="topsis",
    weights_text="0.5, 0.25, 0.25",
)

print(f"Selected Solution Index: {decision['index']}")
print(f"Closeness Score: {decision['score']:.4f}")
print(f"Objective Coordinates: {decision['selected']}")
```

Supported Methods (`method=`):
* **TOPSIS** (`topsis`): distance to the ideal and anti-ideal points of the weighted, min-max normalized matrix.
* **PROMETHEE II** (`promethee`): positive, negative and net outranking flows ($\Phi$).
* **Compromise Programming** (`l1`, `l2`, `linf`, or `compromise` with `p=`): weighted $L_p$ distance to the ideal.
* **VIKOR** (`vikor`) and **Normalized Weighted Sum** (`weighted_sum`).

Weights (`weights_text=` or the weights field of the GUI):
* numbers, e.g. `"0.4, 0.3, 0.15, 0.15"`;
* `"entropy"`: Shannon-entropy weights computed from the front (objectives that discriminate more weigh more);
* `"roc: 1,3,2,4"`: Rank-Order Centroid weights from the importance rank of each objective (1 = most important).

Decision-space back-mapping: pass the row-aligned decision matrix (and, optionally, the constraint matrix) and the
result carries the decision vector and constraint values of the chosen point.

```python
decision = select_compromise_solution(front=result.F, method="promethee", weights_text="entropy", X=result.X)
x_star = decision["x_selected"]          # decision variables of the selected compromise
```

---

## Statistical Inference & LaTeX Table Synthesis

Automated post-hoc statistical analysis evaluates multi-seed campaigns without external scripts:

```bash
# Analyze the run sidecars of a campaign and write the LaTeX table (and a JSON report next to it):
emopylab stats --results-dir ./manifests --metric igd_plus --reference nsga3 --export-latex table.tex
```

For each instance (problem at a given number of objectives) the pipeline runs:
* **Wilcoxon signed-rank test** of every algorithm against the reference, on the runs that share a seed, reporting
  the statistic $W$ and the p-value;
* **Holm-Bonferroni** step-down correction of the p-values of the instance;
* **Vargha-Delaney $\hat{A}_{12}$** effect size with its magnitude label.

Across instances it reports win/tie/loss counts ($+/\approx/-$), the **Friedman** $\chi^2_F$ with average ranks,
and **Kendall's $W$**. The table prints mean and standard deviation per cell, the best mean in bold and the
corrected decision symbol. `analyze_campaign()` in `core.analysis.stat_tests` returns the same report as a dict.

---

## Algorithm & Problem Catalog Taxonomy

Release 1.0.8 holds 303 catalog entries under `algorithms/` and 63 benchmark problem classes. Of the 303 entries,
285 are Python adaptations of algorithms distributed with PlatEMO v4.14 and keep its naming
(`core/registry/platemo_map.py` lists them with their PlatEMO names), 32 belong to the MOEA/D family, and one
(`community_utils`) is the package of utilities those adaptations share.

```bash
# List the catalog entries (each can be passed to --algo / --algorithms by the name shown):
emopylab list --category algorithms

# List the benchmark problem classes:
emopylab list --category problems

# Print the catalog figures and the native solvers:
emopylab list --category taxonomy
```

### Architectural Tiers:
* **Tier 1 (Native Full Implementations):** architectures developed in the project (e.g., GCS-MaOEA, GASDE, SAGE-MOEA, SSW, AOS-APD-MaOEA, TC-MaOEA).
* **Tier 2 (Literature Adapters):** published algorithms exposed through the common `Algorithm` lifecycle (NSGA-II, NSGA-III, MOEA/D, RVEA, SMS-EMOA, HypE, Two-Arch2, ...).

**AOS-APD-MaOEA** is listed as `aos_apd_maoea` on the CLI and exported as `AOSAPDMaOEA` from
`algorithms.aos_apd_maoea`. Historical benchmark exports retain the earlier label `MaACO`.

---

## Reproducing the Article

Each table of the manuscript that reports a measurement has a script in `benchmarks/` and a raw output in
`resultados/`. Scripts are run from the repository root.

| Table | Script | Output | Protocol recorded in the output |
|:---|:---|:---|:---|
| Table 3, Panel A (hypervolume) | `benchmarks/benchmark_table2_hv.py` | `resultados/table2_hv_benchmark.json` | $N = 50$, 30 fronts per $M$, one untimed warm-up |
| Table 3, Panel B (IGD+ backends) | `benchmarks/benchmark_table3_igd_backend.py` | written on demand | every installed backend against NumPy |
| Table 3, Panel C (sorting) | `benchmarks/benchmark_table3_ens.py` | written on demand | FNDS, interpreted ENS-BS, compiled ENS-BS |
| Table 4 (Santos Dumont campaign) | `benchmarks/consolidate_lncc_results.py` | `resultados/lncc_clean_statistical_results.json`, `resultados/table_clean_lncc_scientific.tex` | statistics over `resultados/lncc/` (4 solvers, $M \in \{5, 8, 10\}$, $N = 100$, 250 generations, 30 runs) |
| Table 4 (campaign configuration) | `benchmarks/run_lncc_campaign.py` | sidecars under `results/lncc/` | the same configuration on `emopylab benchmark` |
| Table 5 (pymoo, EvoX) | `benchmarks/run_matched_framework_benchmark.py` | `resultados/matched_framework_benchmark.json` | seeds 1-3, EmoPyLab and pymoo, 100 generations |
| | | `resultados/matched_framework_benchmark_v2.json` | seeds 1-30, EmoPyLab, pymoo and EvoX, budget matched by evaluations, per-seed values and tests |
| Table 6 (welded beam) | `benchmarks/run_welded_beam_mcdm.py` | `resultados/welded_beam_mcdm.json` | NSGA-II, $N = 100$, 500 generations, seed 42 |
| Worker scaling | `benchmarks/benchmark_worker_scaling.py` | written on demand | 1, 2, 4, ... workers with and without thread control |

`resultados/lncc/` holds the consolidated outcome of the cluster campaign (mean and standard deviation per cell).
`emopylab verify <directory>` recomputes the checksums of any campaign written by the CLI.

---
## Citation

If you utilize **EmoPyLab** in your scientific research, algorithms, or benchmark evaluations, please cite:

```bibtex
@article{santos2026emopylab,
  author  = {Santos, Thiago and Xavier, Sebasti{\~a}o},
  title   = {{EmoPyLab}: A Tensor-Native, Hardware-Accelerated Laboratory for High-Throughput Benchmarking and Decision-Making in Multi/Many-Objective Optimization},
  journal = {Available at SSRN},
  year    = {2026},
  doi     = {10.2139/ssrn.7412768},
  url     = {https://ssrn.com/abstract=7412768},
  note    = {Available at SSRN: \url{https://ssrn.com/abstract=7412768} or \url{http://dx.doi.org/10.2139/ssrn.7412768}}
}

@software{Santos_EmoPyLab_2026,
  author  = {Santos, Thiago and Xavier, Sebasti{\~a}o},
  title   = {{EmoPyLab: A High-Throughput Benchmarking Ecosystem and Open-Source Decision Platform for Evolutionary Many-Objective Optimization}},
  month   = {11},
  year    = {2026},
  version = {1.0.9},
  url     = {https://github.com/METISBR/emopylab},
  license = {MIT}
}
```
---

## License

EmoPyLab is released under the **MIT License**.

Copyright (c) 2026 Professor Thiago Santos, METISBr Research Group, Federal University of Ouro Preto (UFOP), Brazil.

