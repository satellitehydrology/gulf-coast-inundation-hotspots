#!/bin/bash
# JRC Global Surface Water monthly water history (VER5-0 = v1.4), Gulf tiles, 2003-2021: 912 files of 13 to 21 MB.
# 2021 files are named <row>-<col>.tif (no year-month prefix); they are saved locally with the standard name.
# URL pattern: .../MonthlyHistory/VER5-0/tiles/<YYYY>/<YYYY>_<MM>/<YYYY>_<MM>-<row>-<col>.tif ; values 0 no data, 1 not water, 2 water.
B="https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GSWE/MonthlyHistory/VER5-0/tiles"
# data root: GULF_HOTSPOT_ROOT, otherwise <repository>/data_root
D="${GULF_HOTSPOT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/data_root}/data/jrc_monthly"; mkdir -p "$D"; cd "$D" || exit 1
list() { for y in $(seq 2003 2021); do for m in $(seq -w 1 12); do for r in 0000160000 0000200000; do for c in 0000320000 0000360000; do
  f="${y}_${m}-${r}-${c}.tif"; src="$f"; [ "$y" = 2021 ] && src="${r}-${c}.tif"; [ -s "$f" ] || echo "$B/$y/${y}_${m}/$src $f"; done; done; done; done; }
for pass in 1 2 3; do
  list | xargs -P 8 -n 2 sh -c 'curl -f -s -S --retry 3 --retry-delay 5 -o "$1.part" "$0" && mv "$1.part" "$1" || { echo "FAILED $1"; rm -f "$1.part"; }'
  n=$(ls "$D"/*.tif 2>/dev/null | wc -l); echo "pass $pass: $n of 912 files, $(du -sh "$D" | cut -f1)"; [ "$n" -ge 912 ] && break; sleep 10
done
