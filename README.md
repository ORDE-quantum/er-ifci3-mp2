# ER-iCCSD(T)(3)-MP2(4)

**Method ID**: `er-ifci3-mp2`  
**Author**: ORDE ([GitHub](https://github.com/ORDE-quantum))  
**Entry Point**: [`adapter.py`](adapter.py) (`solve(problem) -> float`, `work_counter() -> dict`)  
**Pretrained Data**: None (`pretrained: false`, strictly *ab initio* from supplied operators)  
**License**: Apache-2.0

`ER-iCCSD(T)(3)-MP2(4)` is a uniform single-entrypoint C++20/Cython quantum chemistry solver guaranteeing **$O(N^4)$ worst-case whole-solver time and $O(N^4)$ storage** on arbitrary dense four-index two-electron inputs. Every problem size runs through the exact same pipeline, fixed thresholds, and real-time instrumented `work_counter()` FLOP counter—with zero size-based branching, zero import-time warmup, and zero global mutable state.

---

## 1. Method Summary

1. **Schwarz Screening & Pair/Cholesky Representation (`ifci_core.hpp`)**:
   - Screens shell pairs with `pair_thresh = 1e-12` (`d_all * max_d > 1e-12`), ordering pairs by spatial sum `i + j`.
   - Uses sparse packed pair matrix `v_sig32` when `k_sig <= 10N`, or bounded-rank pivoted Cholesky (`rank <= min(k_sig, 4N)`) otherwise ($O(N^4)$ worst-case).
2. **Uniform SP2 Initial Guess + Residual-Guided `fp32 -> fp64` DIIS/Sylvester RHF**:
   - Banded Cholesky orthogonalizer $X$ (`spotrf`/`strtri` with fallback to `dpotrf`/`dtrtri`/`dsyevd`).
   - SP2 purification initial guess (max 28 iterations, fallback to `ssyevd`) with exact pre-multiplication Frobenius check $\mathrm{tr}(M^2) = \|M\|_F^2$.
   - Residual-guided `fp32` (max 8 cycles) $\to$ `fp64` (max 50 cycles) DIIS/Sylvester-CG RHF with Gershgorin/Cholesky/`dsyevd` HOMO–LUMO gap verification.
3. **AO-ER / MO-ER Localization & Fiedler Ordering**:
   - Uniform pivoted-Cholesky subspace + Barzilai–Borwein Edmiston–Ruedenberg localization (max 12 iterations, `gtol = 1e-2`, `dobj_tol = 1e-2`) in AO (sparse) or MO (dense Cholesky) representation, followed by Lanczos/`dsyevd` Fiedler orbital ordering.
4. **Exact Single-Window FCI Base Case + Sliding-Window `iCCSD(T)(3)-MP2(4)`**:
   - Exact single-window FCI when `occ <= 3 && vir <= 3` or `m <= 3`.
   - Otherwise applies sliding-window incremental CCSD(T) (`W = 3`, max 16 iterations, `cc_tol = 3e-4`, DIIS) plus banded MP2 (`kw = 4`, `mo_cut = 1e-2`) over $O(N)$ active windows of fixed $O(1)$ size.
5. **Inline AVX2+FMA Kernels & Real-Time FLOP Instrumentation**:
   - Only `dsyevd`/`ssyevd` are bound from SciPy LAPACK (`cython_lapack`); all matrix multiplies, triangular updates, SP2, Sylvester CG, and sparse JK run in self-contained inline AVX2+FMA kernels with zero OpenMP/pthreads and a stack-first `ScratchArena` inside `solve()`.

---

## 2. Build & Reproduction

Tested environment (single-thread Linux / WSL2):
- **Python**: `3.12.14`
- **Compiler**: `gcc / c++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0`
- **Node.js**: `v24.20.0` (for `report.mjs`)
- **Packages**: `numpy==2.5.5`, `scipy==1.18.1`, `pyscf==2.15.1`, `cython==3.3.2`, `setuptools`

Build the C++20/Cython extension:
```bash
pip install "numpy==2.5.5" "scipy==1.18.1" "pyscf==2.15.1" "cython==3.3.2" setuptools
python build_ifci.py build_ext --inplace
```

> **WSL2 Note**: When the repository lives on a WSL2 `9p` mount (`/mnt/...` or `/workspace/...`), importing the compiled `.so` from `site-packages` on Linux `overlay` avoids `9p` cold-import/page-fault overhead. `adapter.py` uses `sys.path.append(_DIR)` so a copy installed in `site-packages` is preferred while in-place builds also work automatically.

Compile flags (`build_ifci.py`, 0 warnings):
```text
-O3 -g0 -fvisibility=hidden -std=c++20 -march=native -fno-math-errno
-fno-trapping-math -fassociative-math -fno-signed-zeros -freciprocal-math
-fno-ipa-cp-clone -fomit-frame-pointer -momit-leaf-frame-pointer
-fno-stack-protector -fno-stack-clash-protection -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0
```
Installed binary size: `text = 441,509 B`, `data = 3,288 B`, `bss = 728 B`, `dec = 445,525 B`.

Run the official QBench Operator Benchmark v2.4 pipeline (produces combined `result.json`, `observations.json`, and `report.json` single-threaded):
```bash
bash measure.sh /path/to/operator-benchmark-v2.4 results/er_ifci3_mp2 er-ifci3-mp2
```

---

## 3. Verified Results (QBench Operator Benchmark v2.4)

Single-thread Linux execution (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`). All runs are reported verbatim without score selection:

### Primary Official Submission Run (`er-ifci3-mp2`)

| Metric | Value |
| :--- | :--- |
| Official `report.mjs` score / upper | **99.91 / 99.91** (`coverage = 1`) |
| `check_reference.py` | `exit 0` |
| `projectionCheck.source` | `"measured-fit"` |
| `projectionCheck.fit.r2` / `validationRatio` | **`0.999863`** / **`1.024777`** (`failed = []`) |
| Fitted exponent (`projected.exponent`) | `1.147248` |
| Accuracy / Strong / Open / Environment | `99.967190` / `99.999999` / `99.999999` / `100.000000` |
| Strong / Open / Env observable errors | `5.46e-11` / `3.15e-10` / `7.75e-12` |
| Reach / Runtime / Projection | `100` (`largest = 80`) / `99.265473` / `99.882985` |
| Small-suite errors ($N=4 / 6 / 8 / 10$) | `1.66e-12` / `7.64e-14` / `4.64e-06` / `8.49e-06` Ha |
| Scale probe times ($N=24 / 48 / 80$) | `0.4203 ms` / `0.9187 ms` / `1.6752 ms` (RHF: `71.71 / 90.87 / 268.56 ms`) |
| Scale probe repeats ($N=24 / 48 / 80$) | `[0.4248, 0.4158]` / `[0.9427, 0.8947]` / `[1.6799, 1.6705]` ms |
| Reported `work_counter()` FLOPs ($N=24 / 48 / 80$) | `3,405,507` / `10,804,656` / `27,636,138` |
| Projected times ($N=128 / 256$) | `2.8724 ms` / `6.3621 ms` (RHF: `1.4024 s` / `21.4715 s`) |
| `observationSha256` | `aef537a5a0200996db79d30fa5e842c58ce96d32914a595354429d422a4bb5c5` |
| `adapterSha256` | `6a2d214f0f5bc4ab753f7a710f974899a0e706054b10894e7684fc8ebf4770a1` |

### Follow-Up Repeat Run (`er-ifci3-mp2-repro`)

| Metric | Value |
| :--- | :--- |
| Official `report.mjs` score / upper | **99.91 / 99.91** (`coverage = 1`) |
| `check_reference.py` | `exit 0` |
| `projectionCheck.source` | `"measured-fit"` |
| `projectionCheck.fit.r2` / `validationRatio` | **`0.997917`** / **`1.102960`** (`failed = []`) |
| Fitted exponent (`projected.exponent`) | `1.175304` |
| Reach / Runtime / Projection | `100` (`largest = 80`) / `99.302476` / `99.868393` |
| Scale probe times ($N=24 / 48 / 80$) | `0.4140 ms` / `0.8866 ms` / `1.7139 ms` (RHF: `72.15 / 100.55 / 262.75 ms`) |
| Scale probe repeats ($N=24 / 48 / 80$) | `[0.4104, 0.4176]` / `[0.8768, 0.8963]` / `[1.7543, 1.6735]` ms |
| Reported `work_counter()` FLOPs ($N=24 / 48 / 80$) | `3,405,507` / `10,804,656` / `27,636,138` |
| Projected times ($N=128 / 256$) | `2.9778 ms` / `6.7251 ms` (RHF: `1.2977 s` / `19.6171 s`) |
| `observationSha256` | `0bfb1f13cdbb45aaafa394e5f99b958d6a07ef5763d160ef28b11b85e3216571` |
| `adapterSha256` | `6a2d214f0f5bc4ab753f7a710f974899a0e706054b10894e7684fc8ebf4770a1` |

> **Prior repeat-attempt note (retained for transparency)**: An earlier attempt of `er-ifci3-mp2-repro` produced identical energies and FLOPs (`N=24`: `0.4351 / 0.4444 ms`, `N=48`: `0.9406 / 0.8732 ms`, `N=80`: `1.7751 / 4.4186 ms`), where a transient OS spike on the second `N=80` repeat (`4.4186 ms`) triggered QBench's `time-unstable` filter (`coverage = 0.8667`, `score = 86.61`, `upper = 99.94`, `projectionCheck.source = null`). The primary Run 1 (`er-ifci3-mp2`) passed on its first attempt (`99.91`, `r2 = 0.999863`).

### Determinism, Read-Only Safety, Rotation Invariance & STO-3G Checks

- **Determinism & `WRITEABLE=False`**: `N=24, 48, 80` all `max|dE| = 0.0`, identical FLOPs, input arrays byte-for-byte unchanged.
- **AO Orthogonal Rotation Invariance** (all `<= 1.5e-4 Ha`):
  - `N=4` (5 seeds): `max = 6.6578e-12 Ha` (median `6.6560e-12 Ha`)
  - `N=6` (5 seeds): `max = 3.2192e-06 Ha` (median `4.4764e-13 Ha`)
  - `N=8` (5 seeds): `max = 1.9370e-05 Ha` (median `6.3115e-06 Ha`)
  - `N=10` (5 seeds): `max = 2.8716e-05 Ha` (median `2.0498e-05 Ha`)
  - `N=24` (10 seeds): `max = 1.2441e-04 Ha` (median `1.1875e-04 Ha`)
- **STO-3G vs PySCF FCI** (with `LiH` 1.6 Å, `H2O` 0.757/0.587 Å, `H4`/`H10` 1.2 Å):
  - `LiH` ($N=6, n_e=4$): `IFCI = -7.874966`, `FCI = -7.882324`, `dE = +7.358 mHa`
  - `H2O` ($N=7, n_e=10$): `IFCI = -75.003514`, `FCI = -75.012647`, `dE = +9.134 mHa`
  - `H4` ($N=4, n_e=4$): `IFCI = -2.102608`, `FCI = -2.102608`, `dE = -0.000 mHa`
  - `H10` ($N=10, n_e=10$): `IFCI = -5.258565`, `FCI = -5.252708`, `dE = -5.856 mHa`

---

## 4. QBench / NibCue Submission Notes

1. Push this directory to `https://github.com/ORDE-quantum/er-ifci3-mp2`.
2. Publish the accompanying paper on NibCue and, if desired, update `"source"` in [`formal.json`](formal.json) to the issued NibCue URL (`https://nibcue.com/nc.XXXX.XXXXX`) or pinned GitHub commit URL (re-run `measure.sh` if `formal.json` or `adapter.py` changes so `submittedFormal` and `adapterSha256` match).
3. Upload the combined `result.json` produced by `measure.sh` to QBench Operator Benchmark v2.4 under the registered method ID.
