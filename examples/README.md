# Examples

Run from a checkout after installing wNetCDF2DSSAT. Each example accepts --help.

```bash
python examples/01_historical.py INPUT/historical OUTPUT --start-year 2001
python examples/02_projection.py INPUT/rcp45 OUTPUT --start-year 2006
python examples/03_parallel.py INPUT/historical OUTPUT_PARALLEL --workers 4
python examples/04_quality_control.py OUTPUT/MPI-ESM-MR/historical_2001-2001 review.csv --start-year 2001 --end-year 2001
python examples/05_bias_correction.py INPUT/historical OUTPUT_BIAS --obs OBS/ERA5 --method quantile_mapping
python examples/05_bias_correction.py INPUT/rcp45 OUTPUT_BIAS --obs OBS/ERA5 --period projection --scenario rcp45 --start-year 2006 --method quantile_mapping
```

Defaults use the MPI-ESM-MR example domain 12–15 N, 101–103 E. Specify --model, --scenario, --start-year, --end-year and --domain NORTH SOUTH WEST EAST for your dataset. The projection must reuse the historical model name, grid, domain and output root; for bias correction also reuse the historical calibration cache and method. Use independently prepared daily ERA5 fields following the [user guide](../docs/user_guide.md).
