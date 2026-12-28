import numpy as np
import pandas as pd

from data_knmi.clean import clean, read_raw
from data_knmi.solar import solar_elevation
from data_knmi.stations import neighbours, parse_station_header

RAW = """# SOURCE: ROYAL NETHERLANDS METEOROLOGICAL INSTITUTE (KNMI)
# STN         LON(east)   LAT(north)  ALT(m)      NAME
# 260         5.180       52.100      1.90        De Bilt
# 280         6.585       53.125      5.20        Groningen
# 344         4.447       51.962      -4.30       Rotterdam
# YYYYMMDD  : datum (YYYY=jaar;MM=maand;DD=dag)
# STN,YYYYMMDD,HH,   DD,   FH,    T,   RH,    N
  260,20241231,   23,  270,   50,   78,   -1,    9
  260,20241231,   24,   90,   20,  -12,     ,    4
"""


def test_clean(tmp_path):
    f = tmp_path / "260_2024.csv"
    f.write_text(RAW)
    df = clean(read_raw(f))
    assert df.index[0] == pd.Timestamp("2024-12-31 23:00", tz="UTC")
    assert df.index[1] == pd.Timestamp("2025-01-01 00:00", tz="UTC")  # HH=24 -> next day 00 UTC
    assert np.allclose(df["T"], [7.8, -1.2])
    assert df["RH"].iloc[0] == 0.025 and np.isnan(df["RH"].iloc[1])
    assert np.isnan(df["N"].iloc[0]) and df["N"].iloc[1] == 4
    # wind from the west (270) at 5 m/s blows eastward: u = +5, v = 0
    assert np.isclose(df["u"].iloc[0], 5.0) and abs(df["v"].iloc[0]) < 1e-9


def test_stations_and_neighbours():
    st = parse_station_header(RAW)
    assert list(st.index) == [260, 280, 344]
    assert neighbours(st, k=1)[260] == [344]  # Rotterdam is closer to De Bilt than Groningen


def test_solar_elevation_de_bilt():
    t = pd.DatetimeIndex(["2024-06-21 11:40", "2024-12-21 11:40", "2024-06-21 00:00"], tz="UTC")
    e = solar_elevation(t, 52.1, 5.18)
    assert abs(e[0] - 61.3) < 1.0 and abs(e[1] - 14.4) < 1.0 and e[2] < 0
