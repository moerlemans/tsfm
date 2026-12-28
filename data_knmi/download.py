"""Download KNMI hourly station data ("uurgegevens") via the KNMI script endpoint.

Endpoint (checked 2026-12-11): POST https://www.daggegevens.knmi.nl/klimatologie/uurgegevens
with start/end as YYYYMMDDHH, vars as colon-separated codes, stns as colon-separated ids or ALL.
The data are KNMI open data; see KNMI's terms of use (attribution) before redistributing them.

    uv run python -m data_knmi.download --start 2005 --end 2025
Writes $TSFM_DATA/knmi/raw/{stn}_{year}.csv (one request per station-year, skips existing files).
"""

import argparse
import time

import requests

from train.config import data_dir

URL = "https://www.daggegevens.knmi.nl/klimatologie/uurgegevens"
VARS = ["DD", "FH", "FF", "T", "TD", "SQ", "Q", "DR", "RH", "P", "N", "U"]


def fetch(start: str, end: str, stns: str, vars_=VARS, retries=3) -> str:
    for i in range(retries):
        try:
            r = requests.post(URL, data={"start": start, "end": end, "vars": ":".join(vars_), "stns": stns}, timeout=120)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(5 * (i + 1))


def station_header() -> str:
    """One hour for all stations: the header lists every station with lon/lat/alt/name."""
    return fetch("2024010101", "2024010101", "ALL", ["T"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2005)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--stations", default=None, help="colon-separated ids; default: all in the header")
    a = ap.parse_args()
    raw = data_dir() / "knmi" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    hdr = station_header()
    (raw / "stations_header.txt").write_text(hdr)
    from data_knmi.stations import parse_station_header

    stns = a.stations.split(":") if a.stations else [str(s) for s in parse_station_header(hdr).index]
    for s in stns:
        for y in range(a.start, a.end + 1):
            f = raw / f"{s}_{y}.csv"
            if f.exists():
                continue
            # HH runs 1..24; hour 24 of Dec 31 is 00 UT Jan 1 -> request the full year in hour-ending convention
            f.write_text(fetch(f"{y}010101", f"{y}123124", s))
            print(f, flush=True)
            time.sleep(1.0)  # be gentle with the KNMI server


if __name__ == "__main__":
    main()
