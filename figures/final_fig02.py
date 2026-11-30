"""Figure 2 of the paper: the analysis workflow (days-in-year denominator, 21 annual maps with 2023 excluded,
Yue-Wang corrected Mann-Kendall without a magnitude criterion, sensitivity and validation component), drawn at the
printed width (6.5 in) with 9 pt text. Output: <root>/final/figures/fig02.png"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mapstyle import BASE, FIG, DPI

W = 6.5
LH = 0.140          # height of one 9 pt text line (in)
PAD = 0.08          # vertical padding inside a box (in)
GAP = 0.07          # gap between bands (in)
LINE = "#4f5b66"    # arrows and connectors
X0, X1 = 0.03, W - 0.03             # band background
LAB_X, SEP_X = 0.25, 0.47           # band label centre and separator line
CX0, CX1 = 0.62, W - 0.10           # content area
CMID = (CX0 + CX1) / 2
LOOP_X = 0.74                       # left connector that carries the analysis outputs down to the exposure band
COL_X0 = 0.90                       # left edge of the three analysis columns and of the four data/exposure boxes
COL_GAP = 0.14

BAND = {"sat": "#eef2f9", "pre": "#f1f4f2", "ana": "#fbf7ee", "anc": "#eef2f9", "exp": "#eef5ee"}
BOX = {"sat": ("#d7e7f6", "#3f6fa6"), "pre": ("#e5e9ec", "#8c969e"), "ana": ("#f8e6d4", "#b5753c"), "hdr": ("#f1d2b0", "#b5753c"),
       "anc": ("#dde8f2", "#88a4c0"), "exp": ("#e1ecdf", "#6f9a73")}

fig = plt.figure(figsize=(W, 8.2))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.axis("off")
texts = []  # (text artist, box width) for the overflow check


def box(x, y, w, h, text, kind, bold=False, fs=BASE, color="black"):
    fill, edge = BOX[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3))
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
                linespacing=1.18, color=color, zorder=4)
    texts.append((t, w)); return (x, y, w, h)


def arrow(p0, p1, head=True):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=9, color=LINE, linewidth=0.9,
                                 shrinkA=0, shrinkB=0, zorder=5))


def polyline(points, head=True):
    for a, b in zip(points[:-2], points[1:-1]): arrow(a, b, head=False)
    arrow(points[-2], points[-1], head=head)


def band(y0, y1, kind, label):
    ax.add_patch(FancyBboxPatch((X0, y0), X1 - X0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05", facecolor=BAND[kind], edgecolor="none", zorder=1))
    ax.plot([SEP_X, SEP_X], [y0 + 0.08, y1 - 0.08], color="#c9ced3", linewidth=0.8, zorder=2)
    ax.text(LAB_X, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=BASE + 1, fontweight="bold", color="#333333", zorder=2)


def hgt(n): return n * LH + 2 * PAD


# ------------------------------------------------------------------ band 1: satellite data
y = 0.05
b1_top = y; A_h = hgt(2); A_y = b1_top + 0.09; b1_bot = A_y + A_h + 0.09
band(b1_top, b1_bot, "sat", "Satellite\ndata")
A = box(CMID - 2.3, A_y, 4.6, A_h, "Global WaterPack (GWP): MODIS, 250 m, daily, 2003-2024\ngap-filled by DLR", "sat")

# ------------------------------------------------------------------ band 2: preprocessing
b2_top = b1_bot + GAP
B_h = hgt(1); B_y = b2_top + 0.09
C_h = hgt(2); C_y = B_y + B_h + 0.18
b2_bot = C_y + C_h + 0.09
band(b2_top, b2_bot, "pre", "Preprocessing")
B = box(CMID - 1.6, B_y, 3.2, B_h, "Clip to the 54 coastal counties", "pre")
C = box(CMID - 2.7, C_y, 5.4, C_h, "Annual inundation frequency (% of days classified as water)\n21 annual maps per county, 2023 excluded", "pre")
arrow((CMID, A_y + A_h), (CMID, B_y))
arrow((CMID, B_y + B_h), (CMID, C_y))

# ------------------------------------------------------------------ band 3: analysis (three columns)
b3_top = b2_bot + GAP
split_y = b3_top + 0.13
H_h = hgt(2); H_y = split_y + 0.14
R1_h = hgt(2); R1_y = H_y + H_h + 0.16
R2_h = hgt(3); R2_y = R1_y + R1_h + 0.16
R3_h = hgt(2); R3_y = R2_y + R2_h + 0.16
loop_y = R3_y + R3_h + 0.14
b3_bot = loop_y + 0.09
band(b3_top, b3_bot, "ana", "Analysis")
col_w = (CX1 - COL_X0 - 2 * COL_GAP) / 3
col_x = [COL_X0 + i * (col_w + COL_GAP) for i in range(3)]
col_c = [x + col_w / 2 for x in col_x]
HEAD = ["Emerging hotspot\nanalysis", "Pixel trends and\nprojection", "Sensitivity analysis\nand validation"]
ROWS = [
    ["Getis-Ord Gi* for each year",
     "Mann-Kendall and Sen's slope\nof annual frequency",
     "Time window, season and\nobserved-day tests"],
    ["Mann-Kendall trend of the\nGi* series (serial-correlation\ncorrected)",
     "Linear projection to 2044",
     "Independent Landsat products\n(JRC, GLAD)"],
    ["Emerging hotspot classification\n(eight categories)",
     "Projected new hotspots",
     "Imagery check of sampled pixels\n(Sentinel-2, NAIP, Sentinel-1)"],
]
# distribution line from the annual-frequency box to the three columns
arrow((CMID, C_y + C_h), (CMID, split_y), head=False)
arrow((col_c[0], split_y), (col_c[2], split_y), head=False)
for i in range(3):
    arrow((col_c[i], split_y), (col_c[i], H_y))
    box(col_x[i], H_y, col_w, H_h, HEAD[i], "hdr", bold=True, color="#4a2a0e")
    ys = [(R1_y, R1_h), (R2_y, R2_h), (R3_y, R3_h)]
    prev_bot = H_y + H_h
    for (yy, hh), txt in zip(ys, [ROWS[0][i], ROWS[1][i], ROWS[2][i]]):
        arrow((col_c[i], prev_bot), (col_c[i], yy)); box(col_x[i], yy, col_w, hh, txt, "ana"); prev_bot = yy + hh

# ------------------------------------------------------------------ band 4: ancillary data
b4_top = b3_bot + GAP
D_h = hgt(2); D_y = b4_top + 0.09; b4_bot = D_y + D_h + 0.09
band(b4_top, b4_bot, "anc", "Ancillary\ndata")
n4 = 4; w4 = (CX1 - COL_X0 - (n4 - 1) * COL_GAP) / n4
x4 = [COL_X0 + i * (w4 + COL_GAP) for i in range(n4)]; c4 = [x + w4 / 2 for x in x4]
ANC = ["C-CAP land cover\n2021", "WorldPop population\n2024", "CDC/ATSDR SVI\n2022", "Energy facilities\nHIFLD, EIA"]
for i in range(n4): box(x4[i], D_y, w4, D_h, ANC[i], "anc")

# ------------------------------------------------------------------ band 5: exposure assessment
bus_y = b4_bot + 0.13
b5_top = bus_y + 0.13
E_h = hgt(2); E_y = b5_top + 0.09; b5_bot = E_y + E_h + 0.09
band(b5_top, b5_bot, "exp", "Exposure\nassessment")
EXP = ["Land cover", "Residents\n(1 km)", "Social vulnerability", "Energy facilities\n(1.5 km)"]
for i in range(n4): box(x4[i], E_y, w4, E_h, EXP[i], "exp")

# analysis outputs (classification and projected hotspots) -> left connector -> bus -> every exposure box
arrow((col_c[0], R3_y + R3_h), (col_c[0], loop_y), head=False)
arrow((col_c[1], R3_y + R3_h), (col_c[1], loop_y), head=False)
arrow((col_c[1], loop_y), (LOOP_X, loop_y), head=False)
arrow((LOOP_X, loop_y), (LOOP_X, bus_y), head=False)
arrow((LOOP_X, bus_y), (c4[-1] - 0.16, bus_y), head=False)
for i in range(n4):
    arrow((c4[i] - 0.16, bus_y), (c4[i] - 0.16, E_y))                 # from the hotspot results
    arrow((c4[i] + 0.16, D_y + D_h), (c4[i] + 0.16, E_y))             # from the ancillary dataset

H = b5_bot + 0.05
fig.set_size_inches(W, H); ax.set_ylim(H, 0)

# ------------------------------------------------------------------ overflow check: no text may be wider than its box
fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = 0
for t, w in texts:
    bb = t.get_window_extent(renderer=r); tw = bb.width / fig.dpi
    if tw > w - 0.08: bad += 1; print(f"TOO WIDE ({tw:.2f} in in a {w:.2f} in box): {t.get_text()!r}")
print(f"figure {W} x {H:.2f} in, {len(texts)} boxes, {bad} overflowing")
out = f"{FIG}/fig02.png"; fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white"); print("saved", out)
