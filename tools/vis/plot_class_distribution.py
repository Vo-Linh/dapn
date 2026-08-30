"""Class distribution of the 1,500-image OpenEarthMap training subset.

Two panels, same class order (sorted by area share):
  (a) pixel proportion  -- how much labeled AREA each class covers
  (b) image frequency   -- in how many of the 1,500 tiles the class appears

The two disagree on purpose: road is only 6.6% of area but sits in 95% of
tiles (ubiquitous, thin); agriculture is 13.4% of area but only 43% of tiles
(clustered). Area share alone hides that.

Counts are pixel-weighted over variably-sized tiles (406^2..1024^2), label 0
(unknown/no-data) excluded from the 8-class proportions. Numbers are read from
the cached JSON if present, else recomputed from the annotations.

The index->name mapping (label i == i-th OEM class in official order) is not
assumed: the measured per-index proportions match OEM's published global
proportions index-by-index to within 0.4pp, and the alignment is unique (any
class swap breaks it by >2pp). `verify_mapping()` re-checks this on every run.

Run on the box that has the data (matplotlib + OEM annotations):
    python tools/plot_class_distribution.py \
        --data-root /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat \
        --split train_1500_fixed.txt --out-dir /tmp/class_dist
"""
import argparse, json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Official OpenEarthMap mapping (open-earth-map.org). Index 0 = unknown/no-data.
NAMES = ["Unknown", "Bareland", "Rangeland", "Developed space", "Road",
         "Tree", "Water", "Agriculture land", "Building"]
COLORS = ["#000000", "#800000", "#00FF24", "#949494", "#FFFFFF",
          "#226126", "#0045FF", "#4BB549", "#DE1F07"]
# OEM's published global pixel proportions (%), same index order. Used only to
# verify the index->name mapping against measured counts -- not for plotting.
OEM_GLOBAL_PCT = [None, 1.5, 22.9, 16.1, 6.7, 20.2, 3.3, 13.7, 15.6]


def verify_mapping(pct):
    """Assert measured per-index proportions match OEM's published globals in
    official order. Guards against a silently wrong index->name mapping."""
    dev = [abs(pct[i] - OEM_GLOBAL_PCT[i + 1]) for i in range(8)]
    worst = max(dev)
    assert worst < 1.0, (
        f"index->name mapping suspect: max deviation {worst:.2f}pp from OEM "
        f"published proportions (per-class {[round(d, 2) for d in dev]})")
    return worst


def count_split(data_root, split):
    """Per-class pixel totals and per-class image frequency over a split."""
    import cv2
    ann = os.path.join(data_root, "annotations/train")
    names = [os.path.basename(l.strip()) for l in open(os.path.join(data_root, split)) if l.strip()]
    names = [n if n.endswith(".tif") else n + ".tif" for n in names]
    px = np.zeros(9, np.int64); freq = np.zeros(9, np.int64)
    for n in names:
        a = cv2.imread(os.path.join(ann, n), cv2.IMREAD_UNCHANGED)
        c = np.bincount(a.ravel(), minlength=9)[:9]
        px += c; freq += (c > 0)
    return dict(n_images=len(names), px=px.tolist(), img_freq=freq.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat")
    ap.add_argument("--split", default="train_1500_fixed.txt")
    ap.add_argument("--cache", default="/tmp/class_dist.json",
                    help="JSON from the counting pass; recomputed if absent")
    ap.add_argument("--out-dir", default="/tmp/class_dist")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = None
    if os.path.exists(args.cache):
        try:
            d = json.load(open(args.cache)).get(args.split)
        except (ValueError, OSError):
            d = None
    if d is None:
        d = count_split(args.data_root, args.split)

    px = np.array(d["px"], float)
    freq = np.array(d["img_freq"], float)
    n = d["n_images"]

    # 8-class proportions exclude label 0 (unknown/no-data).
    labeled = px[1:9]
    pct = 100.0 * labeled / labeled.sum()
    imgpct = 100.0 * freq[1:9] / n
    names, colors = NAMES[1:9], COLORS[1:9]

    worst = verify_mapping(pct)
    print(f"index->name check: max deviation {worst:.2f}pp vs OEM published (<1.0 ok)")

    order = np.argsort(pct)          # ascending -> largest ends up on top after barh
    y = np.arange(8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)

    def draw(ax, vals, fmt, title, xlabel):
        for yi, i in enumerate(order):
            ax.barh(yi, vals[i], color=colors[i], edgecolor="0.25", linewidth=0.7)
            ax.text(vals[i] + max(vals) * 0.015, yi, fmt.format(vals[i]),
                    va="center", ha="left", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels([names[i] for i in order])
        ax.set_xlim(0, max(vals) * 1.18)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(axis="x", color="0.9", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    draw(a1, pct, "{:.1f}%", "(a) Pixel proportion", "% of labeled pixels")
    draw(a2, imgpct, "{:.0f}%", "(b) Image frequency",
         "% of 1,500 tiles containing the class")

    fig.suptitle("Class distribution of the 1,500-image OpenEarthMap training subset",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.text(0.5, -0.06,
             "Pixel-weighted over variably-sized tiles (406²–1024², "
             f"{int(px.sum()):,} px total). Unknown/no-data (label 0) = "
             f"{100*px[0]/px.sum():.2f}% of all pixels, excluded from (a).",
             ha="center", fontsize=8.5, color="0.35")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out_dir, f"class_distribution.{ext}"),
                    dpi=300, bbox_inches="tight")

    # machine-readable table alongside the figure
    with open(os.path.join(args.out_dir, "class_distribution.csv"), "w") as f:
        f.write("class,pixels,pixel_pct_of_labeled,n_tiles_present,tile_freq_pct\n")
        for i in range(8):
            f.write(f"{names[i]},{int(labeled[i])},{pct[i]:.3f},"
                    f"{int(freq[i+1])},{imgpct[i]:.2f}\n")
    print("wrote figure + csv to", args.out_dir)
    for i in np.argsort(-pct):
        print(f"  {names[i]:<12} {pct[i]:5.1f}% area   {imgpct[i]:5.1f}% tiles")


if __name__ == "__main__":
    main()
