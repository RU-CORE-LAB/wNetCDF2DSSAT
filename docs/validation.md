# Development validation

Validated on Linux (Python 3.12, python-cmethods 2.3.2), two Intel Xeon E5-2670 v3 processors, 24 cores, 46 GiB RAM.

## Computational benchmarks

MPI-ESM-MR historical 2001, 365 days, no bias correction. Timings include reading, ETOPO lookup, WTH writing and QC. One sequential run per worker count without clearing the filesystem cache.

| Workers | 109 grids (s) | 1,633 grids (s) |
|---:|---:|---:|
| 1 | 8.54 | 37.63 |
| 2 | 8.61 | 23.66 |
| 4 | 7.96 | 16.40 |
| 6 | 7.86 | 14.48 |

WTH files were byte-identical across worker counts. Regional QC detected 128 high-rain review flags, 10 RH range flags and 1 dew-point review flag, common to all worker counts. Source values were retained for review. Six workers provided 2.60x speedup for 1,633 grids. Maximum single-process RSS reported by GNU time was about 264 MiB for the regional tests; concurrent memory usage is higher.

## Bias correction

Real ERA5 and MPI-ESM-MR historical 2001, 109 ETOPO-filtered stations. Five methods generated 545 corrected WTH files with zero QC flags after physical consistency screening. 6,606 negative rain values were constrained for variance scaling. The per-value audit records changes to precipitation and temperature extrema. Calibration and evaluation used the same year; daily integration window alignment between ERA5 and MPI was not independently established. These results demonstrate functionality; independent long-term bias-adjustment skill remains to be assessed.

## Packaging

Offline wheel built from a fresh source copy, installed in a separate Python environment with preinstalled dependencies. 3,200 tiles verified by SHA-256. Ten regression tests passed, including synthetic historical/projection bias adjustment. A real MPI conversion from the wheel produced 109 WTH byte-identical to source conversion. Full clean dependency installation from the public GitHub repository is pending publication.
