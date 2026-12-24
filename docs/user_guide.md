# User guide

## Input and calendar

Use one monthly NetCDF file per variable and one daily sample per native date. Temperatures are in K, precipitation flux in kg m-2 s-1, RH in percent, wind in m/s and radiation in W/m2. The converter assumes these units and converts them on output. Preprocess accumulated rain, hourly values and conflicting time stamps before conversion. Inspect the source time bounds and align the daily integration periods. The reader matches native calendar dates and ignores hour differences.

Supported calendars include standard/Gregorian, proleptic Gregorian, 365_day/noleap and 360_day. WTH day-of-year fields retain the native calendar. Check the calendar supported by the intended DSSAT workflow before simulating. Dates missing, duplicated or out of order stop conversion. Source meteorological values that are missing may be written as DSSAT -99 and identified by QC.

## Coordinates and spatial domain

`define_coordinates("lat", "lon", "time")` accepts one-dimensional geographic axes or two-dimensional climate-grid centre coordinates. If the data use projected axes, supply the verified source CRS and pass northing first, easting second, for example `define_coordinates("y", "x", "time", proj="EPSG:3857")` only for Web Mercator input. Where separate geographic coordinates are available, the transformed coordinates must agree within 0.0001 degree. The converter transforms positions without resampling weather values.

`define_domain(north, south, west, east)` selects climate grid centres within the given geographic limits. Use the same domain, native grid, topography database and threshold for historical and projection runs. Grid polygons are estimated from neighbouring centres, with outer edges extrapolated; they approximate grid geometry and may overlap on curvilinear grids. At least two rows and columns are needed. Antimeridian splitting is unavailable.

## Topography

`define_topography(land_fraction_threshold=0.01)` retrieves the mean land elevation from each containing ETOPO cell. Water, cells below the minimum fraction and cells without valid land elevation are excluded. Threshold changes may change sequential station IDs. Match datasets by coordinates when comparing different station selections.

## Historical and projection

Historical conversion creates the model directory with `shp/referance_polygon.shp`, `historical_TAV_table.csv` and scenario-specific WTH files. The scenario label is independent of the period flag. For projections reuse the model name and output root from historical, change the scenario and pass `period="projection"`. Keep the TAV table and same grid and selection. A nonempty scenario-period directory is refused. To write one WTH per station per year in year subfolders use `single_year_file=True`. Station codes run from 0001 to FFFF, ordered north to south then west to east.

## Parallel processing

Set `workers=1` for serial writing or a higher positive integer within your CPU allocation. A Python script using workers > 1 must have an `if __name__ == "__main__":` guard. Parallelism applies to station file writing. Input reads and other stages limit end-to-end speedup.

## Bias correction

Supply reanalysis files as OBS/variable/variable_YYYY_MM.nc. Names in the path and inside the file must match the names passed to define_reanalysis_variable. Time must be named time and geographic coordinates must be one-dimensional. ERA5 daily maximum/minimum downloads may both contain t2m; rename them to mx2t/mn2t respectively, and valid_time to time. Temperature uses K; precipitation uses interval increments in metres. Convert accumulated forecasts beforehand. The reader interpolates observations to station centres, averages temperatures and sums rain within each date. For daily maximum and minimum, supply already-computed daily maximum/minimum values. Ensure complete dates and identical daily time windows; align observations to the native calendar first.

```python
ncObj.define_reanalysis_path("OBS/ERA5")
ncObj.define_reanalysis_coordinates("latitude", "longitude")
ncObj.define_reanalysis_variable("t2m", "mx2t", "mn2t", "tp")
ncObj.bias_correction("linear_scaling", kind="+", rain_kind="auto")
```

| Method | Group | Temperature kind | Default rain kind |
|---|---|---|---|
| linear_scaling | time.month | + | * |
| variance_scaling | time.month | + | + |
| delta_method | time.month | + | * |
| quantile_mapping | no group | + | * |
| quantile_delta_mapping | no group | + | * |

Default n_quantiles is 1000. Delta requires matching monthly sample counts. Variance scaling supports additive only. Other methods permit independent rain_kind "+" or "*". For QM/QDM the upper endpoint uses the observed upper value (QDM retains modeled change). The backend is python-cmethods 2.3.2 in the validation environment. After bias correction, negative adjusted precipitation is set to zero, and Tmin and Tmax are limited to the corrected Tmean where order is violated. Tmean is preserved. The corrections may change precipitation totals and extrema. Per-value adjustments are recorded in bias_consistency_<scenario>_<years>.csv in mm/day or degrees Celsius.

A historical bias run stores model and observation calibration arrays under bias_reference. Keep this directory and the historical TAV table for a projection with identical station selection, variable names and calibration options. Bias correction applies only to tas, tasmax, tasmin and pr; dew point is derived from temperature and RH when WTH is generated. No bias correction is applied to RH, wind or radiation. In-sample one-year agreement demonstrates functionality only; use a suitable multi-year training period and independent validation.

## Quality control

With qc=True, quality_control.csv records individual station-date-variable flags. Read ncObj.qc_report for counts. For independent QC:

```python
from wNetCDF2DSSAT import QC
check = QC("standard", 2001, 2001)
summary = check.check_directory("OUTPUT/MPI-ESM-MR/historical_2001-2001",
                                "review.csv")
```

Use a fresh report path. Missing, date, nonfinite, temperature order, RH range, dew-point and high/negative rain, radiation or wind flags are reported. High-value flags request review. Standalone QC leaves the weather files unchanged. Pass a folder containing one common period and calendar. QC is a screening tool for physical consistency; investigate source data and flagged values before applications.
