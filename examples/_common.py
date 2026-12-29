# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Common command-line arguments and WTH setup for the examples.
# How to use : Import parser and configure from the example scripts.
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
import argparse
from wNetCDF2DSSAT.convert import WTH

def parser(description, scenario="historical", workers=1):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", default="MPI-ESM-MR")
    p.add_argument("--scenario", default=scenario)
    p.add_argument("--start-year", type=int, default=2001)
    p.add_argument("--end-year", type=int, default=None)
    p.add_argument("--domain", type=float, nargs=4, default=[15,12,101,103],
                   metavar=("NORTH","SOUTH","WEST","EAST"))
    p.add_argument("--workers", type=int, default=workers)
    return p

def configure(args):
    ncObj = WTH()
    ncObj.define_input_path(args.input)
    ncObj.define_description("RegCM4.7", args.model, args.scenario)
    ncObj.define_coordinates("lat", "lon", "time")
    ncObj.define_climate_variable("tas", "tasmax", "tasmin", "hurs",
                                  "pr", "sfcWind", "rsds")
    ncObj.define_domain(*args.domain)
    return ncObj

def convert(ncObj, args, period):
    ncObj.convert2dssat(output_path=args.output, period=period,
                        start_year=args.start_year,
                        end_year=args.end_year or args.start_year,
                        workers=args.workers, qc=True)
    print(ncObj.qc_report)
