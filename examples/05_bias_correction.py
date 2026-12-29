# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# Purpose    : Convert using prepared daily ERA5 and optional projection cache.
# How to use : python 05_bias_correction.py INPUT OUTPUT --obs OBS/ERA5
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
from _common import parser, configure, convert

def main():
    p = parser("bias-adjusted conversion")
    p.add_argument("--obs",required=True)
    p.add_argument("--period",choices=["historical","projection"],default="historical")
    p.add_argument("--method",choices=["linear_scaling","variance_scaling","delta_method",
                                      "quantile_mapping","quantile_delta_mapping"],default="linear_scaling")
    p.add_argument("--rain-kind",choices=["auto","+","*"],default="auto")
    args = p.parse_args()
    ncObj = configure(args)
    ncObj.define_reanalysis_path(args.obs)
    ncObj.define_reanalysis_coordinates("latitude","longitude")
    ncObj.define_reanalysis_variable("t2m","mx2t","mn2t","tp")
    ncObj.bias_correction(args.method,kind="+",rain_kind=args.rain_kind)
    convert(ncObj,args,args.period)

if __name__ == "__main__":
    main()
