# Topography and provenance

The runtime includes 3,200 compressed tiles covering the 32 million cells of a global 0.045° regular geographic grid. NOAA ETOPO 2022 surface elevation and source IDs (15 arc-seconds) and GSHHG 2.3.7 full-resolution shorelines were used to construct this database. Land elevations use SID 9, 10 and 11, with a finite elevation range -500 to 9000 m. The elevation is relative to EGM2008. Source/target/land intersection areas on the sphere weight the valid elevation samples. The land fraction is land area divided by target-cell area. The elevation numerator and denominator use only valid land intersections. The land fraction threshold (default 0.01) is applied to the containing topographic cell of each climate centre.

The original ETOPO migration kept the previously integrated GSHHG encoded land fraction fixed so that the DEM comparison used identical land areas. Fresh integration differed in 7 of 32 million cells by at most 2/65534 fraction units. The released tiles embed this fraction anchor, so no earlier elevation dataset is required to reproduce or use the ETOPO heights.

## Optional source reproduction

Conversion does not require raw rasters, rasterio or rebuild scripts. To reproduce the supplied tiles using official sources in a separate directory, install the additional rasterio dependency and use Linux and the matching numerical environment. Network and approximately 5.4 GB of raw data are needed for this optional operation. The validated source archive hash and source metadata are recorded in the bundled manifest and attribution.

```bash
python -m pip install rasterio
python tools/download_etopo.py BUILD_INPUT
python tools/validate_etopo_sources.py BUILD_INPUT
python tools/build_topography.py BUILD_INPUT BUILD_PILOT --pilot --workers 2
python tools/build_topography.py BUILD_INPUT BUILD_GLOBAL --workers 6
```

The build checks fresh fractions against the distributed anchor within 1e-4 and requires equality of all rebuilt elevation, coverage, classification and encoded fraction arrays to the distributed tiles. Output is separate and only a complete global build is usable by the converter. Pilot tests cover 9 representative tiles. The scripts reuse the original spherical integration and source tile adapter; they do not fetch an old DEM. Reproduction of the full global output may take substantial time. Use the supplied database for routine conversion.

## References

- NOAA National Centers for Environmental Information (2022), ETOPO 2022 15 Arc-Second Global Relief Model. https://doi.org/10.25921/fd45-gt74
- Wessel, P., Smith, W.H.F. (1996). A global, self-consistent, hierarchical, high-resolution shoreline database. Journal of Geophysical Research 101(B4), 8741–8743. https://doi.org/10.1029/96JB00104
- Jones, P.W. (1999). First- and Second-Order Conservative Remapping Schemes for Grids in Spherical Coordinates. Monthly Weather Review 127, 2204–2210. https://doi.org/10.1175/1520-0493%281999%29127%3C2204%3AFASOCR%3E2.0.CO%3B2 (first-order area-weighted remapping principle).

See the bundled ETOPO attribution and GSHHG notices for source links, license texts and specific build provenance.
