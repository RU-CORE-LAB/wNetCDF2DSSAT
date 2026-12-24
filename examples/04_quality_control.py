# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Check existing DSSAT WTH files.
# How to use : python 04_quality_control.py WTH_DIRECTORY REPORT.csv
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
import argparse
from wNetCDF2DSSAT import QC

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check a common WTH period")
    p.add_argument("folder")
    p.add_argument("report")
    p.add_argument("--calendar",default="standard")
    p.add_argument("--start-year",type=int,required=True)
    p.add_argument("--end-year",type=int,required=True)
    args=p.parse_args()
    qc = QC(args.calendar,args.start_year,args.end_year)
    print(qc.check_directory(args.folder,args.report))
