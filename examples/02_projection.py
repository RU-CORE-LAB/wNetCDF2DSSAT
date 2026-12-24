# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Example projection conversion with 1 default workers.
# How to use : python 02_projection.py INPUT OUTPUT --help
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
from _common import parser, configure, convert

def main():
    args = parser("projection conversion", scenario="rcp45", workers=1).parse_args()
    ncObj = configure(args)
    convert(ncObj, args, "projection")

if __name__ == "__main__":
    main()
