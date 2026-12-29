# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  phase2.py
# Purpose    : Example conversion and QC.
# How to use : python examples/phase2.py INPUT OUTPUT
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

import argparse
from wNetCDF2DSSAT.convert import WTH

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()

    # Example :: EC-Earth historical 2000, limited to the paper subdomain
    ncObj = WTH()
    ncObj.define_input_path(args.input)
    ncObj.define_description("RegCM", "EC-Earth", "historical")
    ncObj.define_coordinates("lat","lon","time")
    ncObj.define_climate_variable("tas","tasmax","tasmin","hurs","pr","sfcWind","rsds")
    ncObj.define_domain(16,14,102,105)
    ncObj.convert2dssat(output_path=args.output, period="historical",
                        start_year=2000, end_year=2000, single_year_file=False,
                        workers=args.workers, qc=True)
    print(ncObj.qc_report)

if __name__ == "__main__":
    main()
