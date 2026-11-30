"""File names of the supplementary figures written by final_supp_figures.py.

FIGURE_MAP: internal figure number used in final_supp_figures.py -> (internal section code, internal label 'n-k', file name).
The internal codes only form the file names; the figures appear in the Supplementary Information as Supplementary Figures
1 to 11 in the order listed below.
Figures drawn by final_supp_figures.py whose number is not listed here are written to <root>/final/supplement/dropped/.
"""
FIGURES = [   # (internal number, internal section code, file), in the order of Supplementary Figures 1 to 11
    (1, "S1", "FigS1-1.png"),    # Supplementary Figure 1: share of days with an actual MODIS observation (DLR reliability layers), map
    (2, "S1", "FigS1-2.png"),    # Supplementary Figure 2: share of observed days by state and year
    (3, "S2", "FigS2-1.png"),    # Supplementary Figure 3: 2023 water days relative to 2003-2022, with MODIS tile boundaries
    (4, "S2", "FigS2-2.png"),    # Supplementary Figure 4: daily share of land pixels classified as water, 2021-2024
    (6, "S4", "FigS4-1.png"),    # Supplementary Figure 5: Sen's slope of annual inundation frequency, all and significant pixels
    (7, "S4", "FigS4-2.png"),    # Supplementary Figure 6: sign of the Sen's slope by state and by hotspot category
    (8, "S7", "FigS7-1.png"),    # Supplementary Figure 7: agreement of JRC monthly-data trends with the GWP trends
    (11, "S8", "FigS8-1.png"),   # Supplementary Figure 8: Sentinel-2 check of the sampled hotspot pixels
    (13, "S8", "FigS8-2.png"),   # Supplementary Figure 9: NAIP check of the sampled hotspot pixels
    (12, "S8", "FigS8-3.png"),   # Supplementary Figure 10: Sentinel-1 check of the sampled hotspot pixels
    (10, "S9", "FigS9-1.png"),   # Supplementary Figure 11: census tracts with both a rising Gi* trend and a rising SVI percentile
]


def _number(items):
    counters = {}; out = {}
    for num, sec, fn in items:
        counters[sec] = counters.get(sec, 0) + 1; out[num] = (sec, f"{sec[1:]}-{counters[sec]}", fn)
    return out


FIGURE_MAP = _number(FIGURES)
