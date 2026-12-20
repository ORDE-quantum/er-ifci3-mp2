"""ER-iCCSD(T)(3)-MP2(4): Uniform single-entrypoint C++20 SP2/DIIS-Sylvester RHF + AO/MO-ER + Lanczos Fiedler + windowed iCCSD(T)(3)-MP2(4) solver."""
from pathlib import Path
import sys
import numpy as np

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.append(_DIR)
import fast_ifci

_LAST_WORK_FLOPS = 0


def solve(problem: dict) -> float:
    """Solve closed-shell electronic problem uniformly across all system sizes."""
    global _LAST_WORK_FLOPS
    _LAST_WORK_FLOPS = 0

    ov = problem["overlap"]
    if not (isinstance(ov, np.ndarray) and ov.dtype == np.float64 and (ov.flags.c_contiguous or ov.flags.f_contiguous)):
        ov = np.ascontiguousarray(ov, dtype=np.float64)
    h = problem["oneBody"]
    if not (isinstance(h, np.ndarray) and h.dtype == np.float64 and h.flags.c_contiguous):
        h = np.ascontiguousarray(h, dtype=np.float64)
    v = problem["twoBody"]
    if not (isinstance(v, np.ndarray) and v.dtype == np.float64 and v.flags.c_contiguous):
        v = np.ascontiguousarray(v, dtype=np.float64)

    ne = int(problem["particles"])
    n = int(h.shape[0])
    if problem.get("spin", 0) != 0 or ne % 2 or not (0 < ne < 2 * n):
        raise ValueError("Closed-shell balanced spin sector required")

    e_tot, flops = fast_ifci.solve_ifci(ov, h, v, ne)
    _LAST_WORK_FLOPS = int(flops)
    return float(e_tot)


def work_counter():
    return {
        "unit": "flops",
        "scope": "whole-solver Schwarz/Cholesky + SP2/DIIS-Sylvester RHF + AO/MO-ER + Lanczos Fiedler + windowed iCCSD(T)(3)-MP2(4) (exact single-window FCI base case for m<=3)",
        "count": _LAST_WORK_FLOPS,
    }
