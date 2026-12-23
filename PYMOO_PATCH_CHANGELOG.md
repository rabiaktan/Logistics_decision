# Pymoo 0.6+ Patch Summary

This patch updated code away from deprecated/removed factory API and IntegerSBX.

## Changes
- Removed `from pymoo.factory import get_sampling, get_crossover, get_mutation`.
- Replaced:
  - `get_sampling('int_random')` → `IntegerRandomSampling()`
  - `get_sampling('real_random')` → `FloatRandomSampling()` (if any)
  - `get_crossover('int_sbx', ...)` → `SBX(..., vtype=float, repair=RoundingRepair())`
  - `get_crossover('real_sbx', ...)` → `SBX(...)`
  - `get_mutation('int_pm', ...)` → `PM(..., vtype=float, repair=RoundingRepair())`
  - `get_mutation('real_pm', ...)` → `PM(...)`
  - `type_var=` → `vtype=`
  - `IntegerSBX(...)` → `SBX(...)`
- Added imports where necessary:
  - `from pymoo.operators.sampling.rnd import IntegerRandomSampling`
  - `from pymoo.operators.sampling.rnd import FloatRandomSampling`
  - `from pymoo.operators.crossover.sbx import SBX`
  - `from pymoo.operators.mutation.pm import PM`
  - `from pymoo.operators.repair.rounding import RoundingRepair`
- Updated `requirements.txt` to include:
  - `pymoo>=0.6.1.5`
  - `numpy>=2.0`
  - `scipy>=1.10`
  - `streamlit>=1.33`

> Note: If any elementwise evaluation patterns relied on older signatures, consider using
> `ElementwiseProblem` from `pymoo.core.problem` for stricter compatibility.
