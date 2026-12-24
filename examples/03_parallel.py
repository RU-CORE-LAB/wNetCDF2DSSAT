# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Example historical conversion with 4 default workers.
# How to use : python 03_parallel.py INPUT OUTPUT --help
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
from _common import parser, configure, convert

def main():
    args = parser("historical conversion", scenario="historical", workers=4).parse_args()
    ncObj = configure(args)
    convert(ncObj, args, "historical")

if __name__ == "__main__":
    main()
