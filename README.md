# wNetCDF2DSSAT

A Python library for converting daily gridded NetCDF climate data into DSSAT ASCII weather (WTH) files. The converter supports geographic and projected grids, native climate calendars, optional bias correction, station-level parallel processing and weather quality control.

**Version:** 2.0.0.

## Online weather data service

RU-CORE provides a [CORDEX-SEA DSSAT weather data service](https://rucore.ru.ac.th/SARCCIS/Project-Using-CORDEX-SEA-Data/DSSAT) with preprocessed DSSAT weather datasets derived from CORDEX-SEA CMIP5 and CMIP6 regional climate simulations. Users can visit the service to explore the available models, scenarios, geographic coverage and periods. The web service complements the Python library by providing access to previously converted weather data.

## Installation

Python 3.10 or later. Python 3.12 was used for validation. From a local source checkout:

```bash
python -m pip install .
```

The bundled global ETOPO 2022 elevation database is available immediately after installation. No additional elevation or shoreline download is required for conversion. Climate NetCDF and optional reanalysis inputs are supplied by the user. To install this version from GitHub once the tag is published, run `python -m pip install git+https://github.com/RU-CORE-LAB/wNetCDF2DSSAT.git@v2.0.0`.

## Input data

Store each daily climate variable in its own directory, with one NetCDF file per calendar month and the variable name in the filename.

| Variable | Meaning | Required input unit |
|---|---|---|
| tas | Daily mean temperature | K |
| tasmax | Daily maximum temperature | K |
| tasmin | Daily minimum temperature | K |
| hurs | Relative humidity | % |
| pr | Precipitation flux | kg m-2 s-1 |
| sfcWind | Wind speed | m s-1 |
| rsds | Surface downwelling shortwave radiation | W m-2 |

See [input and API guide](docs/user_guide.md) for calendar, coordinate, topography, bias correction and QC details.

## Quick start

```python
from wNetCDF2DSSAT.convert import WTH

if __name__ == "__main__":
    ncObj = WTH()
    ncObj.define_input_path("INPUT/historical")
    ncObj.define_description("RegCM4.7", "MPI-ESM-MR", "historical")
    ncObj.define_coordinates("lat", "lon", "time")
    ncObj.define_climate_variable("tas", "tasmax", "tasmin", "hurs",
                                  "pr", "sfcWind", "rsds")
    ncObj.define_domain(15, 12, 101, 103)
    ncObj.convert2dssat("OUTPUT", "historical", 2001, 2001,
                       workers=4, qc=True)
```

The [examples](examples/) cover historical conversion, projection, parallel processing, standalone QC and bias correction. Use a new output directory for each historical run. Keep the model's historical TAV table and reference data for projection.

## Topography

The 15 arc-second ETOPO 2022 surface elevation model was aggregated to a global 0.045° grid using spherical area-weighted land elevations and GSHHG 2.3.7 land polygons. The default minimum land fraction is 1%. Each climate-grid centre retrieves the corresponding precomputed elevation cell. Optional build tools are documented in [Topography provenance](docs/topography.md).

## Bias correction

The optional bias adjustment uses python-cmethods and supports linear scaling, variance scaling, delta method, quantile mapping and quantile delta mapping. The default temperature adjustment is additive. Precipitation defaults to multiplicative except for variance scaling. Details, inputs and consistency screening are in the [user guide](docs/user_guide.md#bias-correction).

## Quality control and performance

`qc=True` writes per-period weather flags. Independent QC is available through `from wNetCDF2DSSAT import QC`. Development testing with MPI-ESM-MR 2001 produced 1,633 WTH files in 37.6 s with one worker and 14.5 s with six workers on a 24-core Linux server. The wheel including 3,200 ETOPO tiles is approximately 18.2 MB, excluding dependencies and climate inputs. See [validation](docs/validation.md).

## Developers

J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.

Written by Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.

The original software license and copyright are in [LICENSE](LICENSE). Dataset and third-party attribution are in [topography/etopo2022/ATTRIBUTION.md](wNetCDF2DSSAT/topology/etopo2022/ATTRIBUTION.md) and [topography/licenses](wNetCDF2DSSAT/topology/licenses/).
