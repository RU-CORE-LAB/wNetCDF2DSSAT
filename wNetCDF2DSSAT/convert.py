# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
# wNetCDF2DSSAT  |  convert.py
# Purpose    : Convert daily NetCDF to DSSAT WTH, reference polygons and TAV/TAMP.
# How to use : from wNetCDF2DSSAT.convert import WTH
#              ncObj = WTH()  # See examples/phase2.py for the complete call.
#
# Developers: J. Santisirisomboon, J. Santisirisomboon, R. Srisawadwong, W. Wongsaree, D. Setsirichok.
# Written By: Ratchanan Srisawadwong (ratchanan.s@rumail.ru.ac.th), Ramkhamhaeng University Center of Regional Climate Change and Renewable Energy, Bangkok, Thailand.
# ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::

import cftime
from . import (calendar_utils as _calendar_utils, shapefile_utils as _shapefile_utils,
               bias_correction as _bias_correction, coordinates as _coordinates)
import xarray as xr
import numpy  as np
import pandas as pd
import os
from os import path
from tqdm import tqdm
import math
from matplotlib import pyplot as plt


### CLASS :: Initial Global variables and Method
class mainDefind:
    # initial variabled
    def __init__(self):
        self.GB_input_path                = ""
        self.GB_projection                = None
        self.GB_calendar                  = None
        self.qc_report                    = []
        
        self.GB_output_path               = ""
        self.GB_climate_variable_name     = {}
        '''
        self.GB_climate_variable_name     = {"rain" : "",
                                            "tmean" : "", 
                                            "tmax":"",
                                            "tmin":"",
                                            "rad" : "",
                                            "wind" : "",
                                            "pa" : "",
                                            "rh" : ""}
        '''
        self.GB_climate_coordinates_name  = {"lat":"lat", "lon":"lon", "time":"time"}
        self.GB_dropvars                  = {"time_bnds","crs","height","bnds"}
        self.debug_level                  = "0"
        self.GB_list_file_process         = pd.DataFrame()
        self.GB_dataset_1y                = pd.DataFrame()
        self.resolution_raw_lat           = 0
        self.resolution_raw_lon           = 0
        self.GB_lonlatbox                 = {"lat_min":None, "lat_max":None, "lon_min":None, "lon_max":None}
        self.GB_unique_lat                = []
        self.GB_unique_lon                = []
        #self.GB_data_latlon               = {"dlat":[],"dlon":[]}
        self.GB_model_detail              = {"model-simulation":"TEST","model-name":"TEST","scenario":"RF_TEST"}
        self.blank                        = " " # " " : is space.
        self.file_wth_name                = ""  # wth file name.
        self.file_wth_proc                = ""  # wth location + filename.
        self.GB_OBS_bias_status           = False
        self.GB_OBS_path                  = ""
        self.GB_OBS_coordinates_name      = {}
        self.GB_OBS_variables_name        = {}
        self.GB_OBS_bias_option           = {}
        self.GB_experiment                = ""
        self.GB_startYear                 = ""
        self.GB_endYear                   = ""
        self.GB_data_topo                 = pd.DataFrame()
        self.GB_lat_topo                  = []
        self.GB_lon_topo                  = []
        self.load_topo                    = False
        self.GB_grids_no                  = []
        self.latlon_convert               = pd.DataFrame()
        self.time_in_file                 = False
        self.startYear                    = 0
        self.endYear                      = 0 
        self.written_header               = False
        self.check_variable_convert       = { "WIND" : False, "AVP" : False, "DEWP" : False}
        self.check_new_process            = False
        self.experiment_process           = ""
        self.tb_historical_global_T       = pd.DataFrame()
        self.TAV                          = {}
        self.TAMP                         = {}
        

    # Display for Debug        
    def display(self,obj , mode="0"):
        if  (self.debug_level == "1"):
            print(obj)
    
    def check_file_exist(self, f):
        self.display("File exists: " + f + ": " + str(path.isfile(f)))
        return path.isfile(f)
    
    def xnc_dataset(self,file,drop_var=""):
        # lib : h5netcdf ; pip install h5netcdf
        # lib : h5py     ; pip install h5py
        # lib : hdf5     ; conda install -c anaconda hdf5
        try:
            return xr.open_dataset(file,drop_variables=drop_var)
        except:
            raise ValueError("Incomplete file: %s"%file)
            
        
    def xnc_to_dataframe(self,nco):
        return nco.to_dataframe()               # xarray open_dataset to dataframe

    def convert_unit(self,v,data):
        # K to C, kg m-2 s-1 to mm/day, W m-2 to MJ m-2/day.
        names = self.GB_climate_variable_name
        if v in (names["tmean"],names["tmin"],names["tmax"]):
            return data - 273.15
        if v == names["rain"]:
            return data * 86400
        if v == names["rad"]:
            return data * 0.0864
        if v == names["rh"]:
            return data / 100
        if v == names.get("pa"):
            return data / 1000
        return data

    def _mkdir(self,dir):
        try: 
            os.makedirs(dir, exist_ok=True) 
        except OSError as error: 
            raise

    def print_attrs(title, attrs):
        print(f"\n{title}:")
        for key, value in attrs.items():
            print(f"  {key}: {value}")
    
    def ncdump(self,f):
        nco = self.xnc_dataset(f)
        var_name = nco.data_vars
        dimen = nco.coords
        #xr.set_options(display_width=1000, display_expand_data=True)
        # ???????????????????? Dataset
        #print(nco)
        print (dimen)
        print (var_name)
        
        #print(nco.attrs)
        
        # ???? attributes ?????????????????
        for var_name in nco.data_vars:
            print(f"\nAttributes of variable '{var_name}':")
            print(nco[var_name].attrs)
        #print (dimen)
        #print (var_name)
       
        print ("")
        
    def map_plot(self,lon,lat,var_name,data):
        data.plot.scatter(x=lon,y=lat,c=var_name,cmap='YlOrBr') #colormap='viridis'
        #data.plot(kind = 'scatter', x = 'xlon', y = 'xlat')
        plt.show()
        
    polygons_from_custom_xy_string = _shapefile_utils.polygons_from_custom_xy_string

class getFileProcess(mainDefind):
    convert_to_dt = staticmethod(_calendar_utils.convert_to_dt)

### CLASS :: DSSAT weather file writer
class nc2wth(mainDefind):
    def __init__(self):
        mainDefind.__init__(self)
        
        
    def decToHex(self,decimal):
        conversion_table = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
                        5: '5', 6: '6', 7: '7',
                        8: '8', 9: '9', 10: 'A', 11: 'B', 12: 'C',
                        13: 'D', 14: 'E', 15: 'F'}
        hexadecimal = ''
        while(decimal > 0):
            remainder   = decimal % 16
            hexadecimal = conversion_table[remainder] + hexadecimal
            decimal     = decimal // 16
        format_hex = hexadecimal
        for p in range(0,4 - len(hexadecimal)):         # 4 positions
            format_hex = "0" + format_hex
        return format_hex
    
    def num_of_grid(self, inx):
        # 2D 
        #num_of_grid(self, lat_data, lon_data, lat_data_1, lon_data_1)
        #nlon        = len(lon_data)
        #clat        = lat_data.index(lat_data_1)
        #clon        = lon_data.index(lon_data_1)
        #limit_row   = (nlon * clat)   

        return nc2wth.decToHex(self,inx + 1)          # GET gridnumber Ex. 010F | 0001 
    
    def wth_header(self,ngrid):
        fl = "$WEATHER DATA: "+ngrid+", Grid "+ngrid+" DATA, ("+self.GB_model_detail["model-simulation"]+":"+self.GB_model_detail["model-name"]+","+self.GB_model_detail["scenario"]+")"
        
        fl += "\n"
        fl += "\n"
        fl += "! T2M  : Temperature at 2 Meters (C)  \n"
        fl += "! TMIN : Temperature at 2 Meters Minimum (C) \n"
        fl += "! TMAX : Temperature at 2 Meters Maximum (C) \n"
        fl += "! TDEW : Dew/Frost Point at 2 Meters (C) \n"
        fl += "! RAIN : Precipitation Corrected (mm/day) \n" 
        fl += "! RH2M : Relative Humidity at 2 Meters (%) \n"
        fl += "! WIND : Wind Speed at 2 Meters (m/s) \n"
        fl += "! SRAD : All Sky Surface Shortwave Downward Irradiance (MJ/m^2/day)\n"
        
        self.display(fl)
        self.file_wth_proc.write(fl+"\n")
        
    def secondLine(self,IN, SI, lat, lon, elev, tav, amp, tmht, wndht) :
        header   = nc2wth.splitType(self,"@ INSI", 5)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"LAT", 8)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"LONG", 8)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"ELEV", 5)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"TAV", 5)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"AMP", 5)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"REFHT", 5)
        header  += nc2wth.splitType(self,self.blank, 1) + nc2wth.splitType(self,"WNDHT", 5)
        header  += "\n"
        strLine  = header
        strLine += nc2wth.splitType(self,IN, "IN")
        strLine += nc2wth.splitType(self,SI, "SI")
        strLine += nc2wth.splitType(self,lat, "LAT")
        strLine += nc2wth.splitType(self,lon, "LONG")
        strLine += nc2wth.splitType(self,elev, "ELEV")
        strLine += nc2wth.splitType(self,tav, "TAV")
        strLine += nc2wth.splitType(self,amp, "AMP")
        strLine += nc2wth.splitType(self,tmht, "TMHT")
        strLine += nc2wth.splitType(self,wndht, "WMHT")
        strLine += "\n"
        self.display(strLine)
        self.file_wth_proc.write(strLine+"\n")  
        
    def splitType(self,value, types) :
        t = types
        if (t == "IN") :
            return nc2wth.formatSet(self,2,'C',2,0,value)
        elif (t == "SI") :
            return nc2wth.formatSet(self,0,'C',2,0,value)
        elif (t == "LAT") or (t == "LONG") :
            return nc2wth.formatSet(self,1,'R',8,3,value)
        elif (t == "ELEV") :
            return nc2wth.formatSet(self,1,'R',5,0,value) 
        elif (t == "TAV") or (t == "AMP") or (t == "TMHT") or \
            (t == "WMHT") or (t == "SRAD") or (t == "TMAX") or \
            (t == "TMIN") or (t == "RAIN") or (t == "TDEW") or \
            (t == "PAR") or (t == "WIND") :
            if isinstance(t, str) :
                return nc2wth.formatSet(self,1,'C',5,1,value)
            else:
                return nc2wth.formatSet(self,1,'R',5,1,value)
        elif (t == "DATE") :
            return nc2wth.formatSet(self,0,'I',5,0,value)
        elif (t >= 0) and (t <= 9) :
            t = t - len(value) + 1
            for i in range(1, t) :
                value = self.blank + value
            return value
        else :
            return self.blank
        
    def formatSet(self, space, types, quantity, decimal, value) :
        f       = ""
        decimal = '.'+str(decimal)+'f'
        #print str(v) + " :: " + str(type(v)) 
        if (types == 'R') and (value != -99 ) :
            f = f + str(format(value, decimal))
        else :
            f = value
        l = len(str(f))
        space += int(quantity) - l + 1 #other space 
        #print value
        for i in range(1, space) :
            f = self.blank + str(f)            
        return f
    
    def num_of_row_df1grid(self,inx):
        # Keep source-calendar day-of-year (including noleap and 360_day).
        if isinstance(inx, cftime.datetime):
            day_of_year = inx.dayofyr
        else:
            day_of_year = inx.day_of_year if hasattr(inx, "day_of_year") else inx.timetuple().tm_yday
        return f"{inx.year:04d}{day_of_year:03d}"
    
    
    
    def format_str_value(self, vv):
        values = pd.to_numeric(vv, errors="coerce")
        values = np.array(values, dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = -99.0
        values = np.round(values, 1)
        return [f"{v:05.1f}" for v in values]


    def avg_Tmaxmin(self, Tmax, Tmin):
        tmax_values = np.asarray(Tmax, dtype=float)
        tmin_values = np.asarray(Tmin, dtype=float)
        if tmax_values.shape != tmin_values.shape:
            raise ValueError("Tmax and Tmin must have matching shapes")
        times = Tmax.index.get_level_values(self.GB_climate_coordinates_name["time"])
        months = np.array([t.month for t in times])
        daily_mean = (tmax_values + tmin_values) / 2.0
        monthly_mean = [np.nanmean(daily_mean[months == month])
                        for month in range(1, 13) if np.any(months == month)]
        if len(monthly_mean) != 12 or not np.all(np.isfinite(monthly_mean)):
            raise ValueError("TAMP requires valid temperature data in all 12 months")
        return float(max(monthly_mean) - min(monthly_mean))

    def convert2wth(self,this_year):
        # --- setting directory and file output ----
        Pout = self.GB_model_detail['scenario'] +"_"+str(self.startYear)+"-"+str(self.endYear)+"/"
        folder = self.GB_output_path + Pout
        self._mkdir(self.GB_output_path + Pout)
        
        workers = getattr(self, "workers", 1)
        if workers > 1:
            from .parallel import write_stations
            write_stations(self, this_year, workers)
        else:
            lat = self.GB_climate_coordinates_name["lat"]
            lon = self.GB_climate_coordinates_name["lon"]
            data = self.GB_dataset_1y
            indices = data.groupby([lat,lon],sort=False).indices
            for station in tqdm(self.latlon_convert.to_dict("records")):
                key = (station["Latitude"],station["Longitude"])
                nc2wth._write_grid(self,this_year,station,data.iloc[indices[key]])

    def _write_grid(self, this_year, latlon_convert, df1grid):
        lat_data_1 = latlon_convert["Latitude"]
        lon_data_1 = latlon_convert["Longitude"]
        
        ngrid           = latlon_convert["Grid_NO"]
        IN              = ngrid[0:2]
        SI              = ngrid[2:4]
        topo_values = pd.to_numeric(
            df1grid["topo"], errors="coerce"
        ).dropna().unique()
        
        if len(topo_values) == 0:
            raise ValueError(f"No valid elevation for grid {ngrid}")
        
        if len(topo_values) > 1:
            raise ValueError(
                f"Multiple elevations for grid {ngrid}: {topo_values}"
            )
        
        elev = float(topo_values[0])
        #print("lat = %s, lon = %s, elev = %s" %(lat,lon,elev))
        # TAMP 
        # T_max_year            = Monthly maximum average : [ max(Jan), max(Feb), ... , max(Dec) ] / 12
        # T_min_year            = Monthly minimum average : [ min(Jan), min(Feb), ... , min(Dec) ] / 12
        # average_max_min_year  = (T_max_year + T_min_year) / 2 
        # TAMP                  = sum(average_max_min_year) / historical long-term
        mock_tav = "tav?"
        mock_amp = "amp?"
        
        if self.experiment_process in ("historical","force"):
            T_mean_avg_year = np.nanmean(df1grid[self.GB_climate_variable_name["tmean"]].to_numpy())
            if not np.isfinite(T_mean_avg_year):
                raise ValueError("No valid annual temperature for station %s" % ngrid)
            T_max           = df1grid[self.GB_climate_variable_name["tmax"]]
            T_min           = df1grid[self.GB_climate_variable_name["tmin"]]
            amp = nc2wth.avg_Tmaxmin(self,T_max,T_min)

            if self.experiment_process == "force":
                mock_tav, mock_amp = str(round(float(T_mean_avg_year),1)), str(round(amp,1))
            grid_year = ngrid # + str(self.startYear)[2:4]
        
            if grid_year in self.TAV: 
                self.TAV[grid_year] += T_mean_avg_year
                self.TAMP[grid_year] += amp
            else:
                self.TAV[grid_year] = T_mean_avg_year
                self.TAMP[grid_year] = amp
        
        elif self.experiment_process == "projection":
            INSI_historical = self.tb_historical_global_T[
                self.tb_historical_global_T["INSI"].astype(str).str.strip() == str(ngrid)
            ]
        
            if INSI_historical.empty:
                raise ValueError(
                    f"Historical TAV/TAMP not found for grid {ngrid}"
                )
        
            if len(INSI_historical) != 1:
                raise ValueError(
                    f"Duplicate historical TAV/TAMP records for grid {ngrid}"
                )
        
            tav = float(INSI_historical["TAV"].iloc[0])
            amp = float(INSI_historical["TAMP"].iloc[0])
        
            if not np.isfinite(tav) or not np.isfinite(amp):
                raise ValueError(
                    f"Invalid historical TAV/TAMP for grid {ngrid}"
                )
        
            mock_tav = str(round(tav, 1))
            mock_amp = str(round(amp, 1))

        
        # amp             = T_max_avg_year - T_min_avg_year     

        tmht            = 2.0                                # m
        wndht           = 2.0                                # m
        
        inx_df1grid     = [nc2wth.num_of_row_df1grid(self,i) for i in  df1grid.index.get_level_values(self.GB_climate_coordinates_name["time"])] 
        
        # Solve : Blank space first
        # df_test_test = pd.DataFrame(inx_df1grid)
        # string_repr = df_test_test.to_string(index=False,line_width=1000000)
        # string_repr = '\n'.join([line.lstrip() for line in string_repr.split('\n')])
        # print(string_repr)
        # with open("test.WTH", 'w') as f:
        #    f.write(string_repr)
        
        Pout = self.GB_model_detail['scenario'] +"_"+str(self.startYear)+"-"+str(self.endYear)+"/"
        subfolder = self.GB_output_path + Pout
        
        post_name = "01"
        if self.time_in_file == False:
            post_name = "%02d" %(self.endYear - self.startYear + 1)
            self.file_wth_name = ngrid + str(self.startYear)[2:4] + post_name + ".WTH"
        
        else:
            subfolder = subfolder + str(this_year) +"/"
            self._mkdir(subfolder)
            self.file_wth_name = ngrid + str(this_year)[2:4] + post_name + ".WTH"
            
            if self.experiment_process != "projection":
                mock_tav = str(round(float(T_mean_avg_year),1))
                mock_amp = str(round(amp,1))

        location_wth_file = subfolder + "/" +self.file_wth_name 
        isExist = os.path.exists(location_wth_file)
        
        file_action = "w"
        
        if(isExist == True):
            file_action = "a"
            self.written_header = False
        else:
            file_action = "w"
            self.written_header = True
        
        self.file_wth_proc = open(location_wth_file, file_action) 
        
        self.display(self.file_wth_name)
        
        local_tmean     = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["tmean"]])
        local_rain      = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["rain"]])
        local_tmax      = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["tmax"]])
        local_tmin      = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["tmin"]])
        local_rad       = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["rad"]])
        
        # **** local_pa        = df1grid[self.GB_climate_variable_name["pa"]]
        local_rh        = df1grid[self.GB_climate_variable_name["rh"]]
        local_wind      = nc2wth.format_str_value(self,df1grid[self.GB_climate_variable_name["wind"]])
    
        
        #AVP = [(6.11 * pow(10,(7.5*float(T))/(237.3+float(T))))*0.1 for T in local_tmean] * local_rh
        # **** AVP = nc2wth.format_str_value(self,local_pa)            
        RH2M = nc2wth.format_str_value(self,local_rh*100)  
        # if <= 0 ; math.exp(46.494 - ( 6545.8/(float(T)+278)))/pow(float(T)+868,2)/1000
        
        ps = [(math.exp(34.494 - ( 4924.99/(float(T)+237.1)))/pow(float(T)+105,1.57)/1000) if float(T) != -99 and float(T) > -105 else np.nan for T in local_tmean] * local_rh
        
        T_dew = nc2wth.format_str_value(self,[(116.91+237.3*math.log(float(T)))/(16.78-math.log(float(T))) if np.isfinite(T) and T > 0 else -99 for T in ps]) 
        
        #=EXP(34.494 - ( 4924.99/(T+237.1)))/(T+105)^1.57
        
        #[ print(x) for x in inx_df1grid]
        
        df_wth_data = pd.DataFrame(
            {"@  DATE":inx_df1grid,
            "T2M" :local_tmean,  
            "TMAX":local_tmax,
            "TMIN":local_tmin,
            "TDEW":T_dew,
            "RH2M":RH2M,
            "RAIN":local_rain,
            "WIND":local_wind,
            "SRAD":local_rad
            #"AVP" :AVP                
            })
        self.display(df_wth_data)
         
        if(self.written_header == True):          
            nc2wth.wth_header(self,ngrid)
            nc2wth.secondLine(self,IN, SI, lat_data_1, lon_data_1, elev, mock_tav, mock_amp, tmht, wndht)  # (v?) = TAV, (p?) = TAMP
            
            
        self.file_wth_proc.close()


        with open(location_wth_file, 'a') as f:

            if(self.written_header ==  True) :
                string_repr = df_wth_data.to_string(index=False,header=True)
            else:
                f.write("\n")
                string_repr = df_wth_data.to_string(index=False,header=False)
                if(self.time_in_file == True):
                    self.written_header = True
                else:
                    self.written_header = False
            
            string_repr = '\n'.join([line.lstrip() for line in string_repr.split('\n')])
            f.write(string_repr)


class topology_control(mainDefind):
    def __init__(self):
        mainDefind.__init__(self)
        
    def load_topology(self, climate_data=None):
        from .topography import TopographyDatabase
        from time import perf_counter
        started = perf_counter()
        data_path = getattr(self, "topography_path", None) or os.environ.get("WNETCDF2DSSAT_TOPOGRAPHY")
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), "topology", "etopo2022")
        self._topography = TopographyDatabase(data_path, getattr(self, "land_fraction_threshold", 0.01))
        self.topography_load_seconds = perf_counter() - started

    def get_topo(self, lat, lon):
        return self._topography.elevation(lat, lon)

    def nearestIDX(self,array, value):
        array   = np.asarray(array)
        idx     = (np.abs(array - value)).argmin()  
        #self.display(array + " " +array.shape + " " + type(array)+ " " + value)  
        return array[idx]
        
    
class WTH(mainDefind):
    def __init__(self):
        mainDefind.__init__(self)
    # efine_climate_variable("tas","tasmax","tasmin","hurs","pr","sfcWind","rsds")
    def define_topography(self, path=None, land_fraction_threshold=0.01, backend="global"):
        if backend not in ("global", "etopo2022"):
            raise ValueError("Only ETOPO 2022 is supported (global or etopo2022)")
        if not 0 < float(land_fraction_threshold) <= 1:
            raise ValueError("land_fraction_threshold must be in (0, 1]")
        self.topography_path = path
        self.land_fraction_threshold = float(land_fraction_threshold)
        self.topography_backend = backend
        self.load_topo = False
        for name in ("_topography",):
            if hasattr(self, name):
                delattr(self, name)

    def define_climate_variable(self, 
                                tas="",
                                tasmax="",
                                tasmin="",
                                hurs="",
                                pr="",
                                wind="",
                                rsns="",
                                ps=""):
        # 
        if pr       != "" : self.GB_climate_variable_name["rain"]   = pr
        if tas      != "" : self.GB_climate_variable_name["tmean"]  = tas    
        if tasmax   != "" : self.GB_climate_variable_name["tmax"]   = tasmax 
        if tasmin   != "" : self.GB_climate_variable_name["tmin"]   = tasmin 
        if rsns     != "" : self.GB_climate_variable_name["rad"]    = rsns   
        if hurs     != "" : self.GB_climate_variable_name["rh"]     = hurs   
        if ps       != "" : self.GB_climate_variable_name["pa"]     = ps     
        if wind     != "" : self.GB_climate_variable_name["wind"]   = wind
        
    
    define_coordinates = _coordinates.define_coordinates

    def define_input_path(self, input_path=""):
        self.GB_input_path = input_path
    
    define_domain = _coordinates.define_domain

    def define_description(self, rcm_ver="", model="", scenario="" ):
        self.GB_model_detail = {"model-simulation":rcm_ver,"model-name":model,"scenario":scenario}
        
    def define_reanalysis_path(self, obs_path=""):
        self.GB_OBS_path = obs_path

    def define_reanalysis_coordinates(self, lat = "latitude", lon = "longitude"):
        self.GB_OBS_coordinates_name = {"lat":lat, "lon":lon, "time":"time"}

    def define_reanalysis_variable(self, tas="t2m", tmax="tmax", tmin="tmin", pr="tp"):
        self.GB_OBS_variables_name = {"tas":tas, "tmax":tmax, "tmin":tmin,"pr":pr}

    bias_correction = _bias_correction.bias_correction

    def topo(self):
        topology_control.load_topology(self)

    ### METHOD :: Convert monthly NetCDF by year and write DSSAT station files
    def convert2dssat(self, output_path="", period="", start_year="", end_year="",
                      single_year_file=False, workers=1, qc=False):
        from .parallel import validate_workers
        from . import climate_input
        from .quality_control import QC
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from time import perf_counter

        started = perf_counter()
        self.workers = validate_workers(workers)
        if not isinstance(start_year,int) or not isinstance(end_year,int):
            raise ValueError("Supply integer start_year and end_year")
        for name in ("model-name","scenario"):
            label = self.GB_model_detail[name]
            if not label or Path(label).name != label or label in (".",".."):
                raise ValueError("Invalid model or scenario name")
        names = list(self.GB_climate_variable_name.values())
        if len(set(names)) != len(names) or any(Path(v).name != v or v in (".","..") for v in names):
            raise ValueError("Use distinct climate variable names")
        if period not in ("historical","projection","force") or not output_path:
            raise ValueError("Specify output_path and period")
        if not self.GB_input_path or start_year > end_year:
            raise ValueError("Check the input folder and year range")
        required = {"rain","tmean","tmax","tmin","rh","rad","wind"}
        if required.difference(self.GB_climate_variable_name):
            raise ValueError("Missing variables: %s" % required.difference(self.GB_climate_variable_name))
        self.startYear = self.GB_startYear = start_year
        self.endYear   = self.GB_endYear   = end_year
        self.experiment_process = self.GB_experiment = period
        self.time_in_file = single_year_file
        self.GB_calendar  = None
        self.load_topo    = False
        self.TAV, self.TAMP = {}, {}
        self.qc_report = []
        root   = Path(output_path) / self.GB_model_detail["model-name"]
        folder = root / ("%s_%s-%s" % (self.GB_model_detail["scenario"],start_year,end_year))
        self.GB_output_path = str(root) + os.sep
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError("Choose an empty run folder: %s" % folder)
        root.mkdir(parents=True,exist_ok=True)
        table = root / "historical_TAV_table.csv"
        if period == "projection":
            self.tb_historical_global_T = pd.read_csv(table,dtype={"INSI":str})
        if period == "historical" and table.exists():
            raise FileExistsError("Use a new output folder to preserve %s" % table)
        print("Checking monthly files", start_year, end_year, flush=True)
        files = climate_input.get_file_list(self,start_year,end_year)
        with TemporaryDirectory(dir=root) as work:
            adjusted = {}
            if self.GB_OBS_bias_status:
                adjusted = _bias_correction.prepare(self,files,Path(work))
            offset = 0
            for year in range(start_year,end_year+1):
                print("Convert", year, self.GB_calendar, "workers", self.workers, flush=True)
                frames = []
                for month in range(1,13):
                    values = {}
                    for var in self.GB_climate_variable_name.values():
                        dates, data = climate_input.read_month(self,files[var,year,month],var)
                        if var in adjusted:
                            data = adjusted[var][offset:offset+len(dates)]
                        values[var] = self.convert_unit(var,data.ravel())
                    offset += len(dates)
                    ref  = self.latlon_convert
                    name = self.GB_climate_coordinates_name
                    values[name["lat"]] = np.tile(ref.Latitude.values,len(dates))
                    values[name["lon"]] = np.tile(ref.Longitude.values,len(dates))
                    values["topo"] = np.tile(self.GB_elevation,len(dates))
                    index = pd.Index(np.repeat(dates,len(ref)),name=name["time"])
                    frames.append(pd.DataFrame(values,index=index))
                self.GB_dataset_1y = pd.concat(frames)
                frames.clear()
                nc2wth.convert2wth(self,year)
                self.GB_dataset_1y = pd.DataFrame()
            adjusted.clear()
        if period == "historical":
            n = end_year-start_year+1
            rows = []
            for sid in self.TAV:
                tav, amp = self.TAV[sid]/n, self.TAMP[sid]/n
                rows.append((sid,tav,amp))
                if not single_year_file:
                    file = folder / ("%s%02d%02d.WTH" % (sid,start_year%100,n))
                    text = file.read_text().replace("tav?",str(round(float(tav),1)))
                    file.write_text(text.replace("amp?",str(round(float(amp),1))))
            pd.DataFrame(rows,columns=["INSI","TAV","TAMP"]).to_csv(table)
        if qc:
            for year in (range(start_year,end_year+1) if single_year_file else [None]):
                target = folder / str(year) if year else folder
                check  = QC(self.GB_calendar,year or start_year,year or end_year)
                result = check.check_directory(target,target/"quality_control.csv")
                if result["files"] != len(self.latlon_convert):
                    raise ValueError("Unexpected WTH file count")
                self.qc_report.append(result)
                print("QC",result,flush=True)
        print("Processed in seconds:",perf_counter()-started)

