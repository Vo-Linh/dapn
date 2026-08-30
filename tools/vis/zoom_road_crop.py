"""Zoomed road-ribbon strip: Image | Label | GT edge | baseline | +DAPCN.

At 512x512 the two parallel edges of a road are 1-px lines and vanish in print,
which is how the "+DAPCN loses the road ribbon" impression survives. This picks
the crop with the densest road-ADJACENT EDGES and blows it up with NEAREST so
every edge pixel is visible.

Reads the panels already dumped by visualize_boundary_5model_zoom.py, so run
that first. Boundary panels inherit whatever --bd-dilate that run used; pass
--bd-dilate 0 there if you are judging continuity by eye.

Usage:
    python tools/zoom_road_crop.py --panels-dir work_dirs/qual2_fig5_provenance/panels \\
        --ann-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val \\
        --out-dir work_dirs/qual2_fig5_provenance/zoom --crop 128
"""
import argparse
import os
import os.path as osp

import cv2
import numpy as np

ROAD = 4
PANELS = [
    ('1_image', 'Image (RGB)'),
    ('1b_gt_label', 'GT Label'),
    ('2_gt_boundary', 'GT Boundary'),
    ('3_unetformer_baseline_boundary', 'UNetFormer (baseline)'),
    ('4_unetformer_dapcn_boundary', 'UNetFormer +DAPCN'),
]


def road_edge_mask(label):
    """1-px label edges that touch a road region (numpy mirror of
    compute_boundary_gt, restricted to road-adjacent transitions)."""
    e = np.zeros_like(label, bool)
    e[:, :-1] |= label[:, :-1] != label[:, 1:]
    e[:, 1:] |= label[:, :-1] != label[:, 1:]
    e[:-1, :] |= label[:-1, :] != label[1:, :]
    e[1:, :] |= label[:-1, :] != label[1:, :]
    near_road = cv2.dilate((label == ROAD).astype(np.uint8),
                           np.ones((3, 3), np.uint8)) > 0
    return e & near_road


def best_road_crop(label, size, stride=16):
    """Top-left corner of the window with the most road-ADJACENT EDGE pixels.

    Not the most road *area*: the interior of a wide road has no edges at all,
    so an area-based pick lands on empty asphalt and shows nothing. The ribbon
    lives where road meets median / sidewalk / building.
    """
    h, w = label.shape
    re = road_edge_mask(label).astype(np.uint8)   # cv2.integral rejects int32
    integral = cv2.integral(re)
    best = (-1.0, 0, 0)
    for y in range(0, max(1, h - size + 1), stride):
        for x in range(0, max(1, w - size + 1), stride):
            n = (integral[y + size, x + size] - integral[y, x + size]
                 - integral[y + size, x] + integral[y, x])
            if n > best[0]:
                best = (float(n), y, x)
    # report as a density so the caption stays honest about the criterion
    return best[0] / (size * size) * 100.0, best[1], best[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panels-dir', required=True)
    p.add_argument('--ann-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--crop', type=int, default=128)
    p.add_argument('--zoom', type=int, default=4)
    p.add_argument('--ann-suffix', default='.tif')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stems = sorted(d for d in os.listdir(args.panels_dir)
                   if osp.isdir(osp.join(args.panels_dir, d)))

    for stem in stems:
        pdir = osp.join(args.panels_dir, stem)
        ann = osp.join(args.ann_dir, stem + args.ann_suffix)
        ref = cv2.imread(osp.join(pdir, PANELS[0][0] + '.png'))
        if ref is None or not osp.exists(ann):
            print(f'  [skip] {stem}')
            continue
        h, w = ref.shape[:2]
        label = cv2.resize(cv2.imread(ann, cv2.IMREAD_UNCHANGED), (w, h),
                           interpolation=cv2.INTER_NEAREST)
        frac, y, x = best_road_crop(label, args.crop)
        if frac <= 0:
            print(f'  [skip] {stem}: no road pixels')
            continue

        out_sz = args.crop * args.zoom
        tiles, bar = [], 40
        for name, title in PANELS:
            im = cv2.imread(osp.join(pdir, name + '.png'))
            if im is None:
                continue
            crop = im[y:y + args.crop, x:x + args.crop]
            crop = cv2.resize(crop, (out_sz, out_sz), interpolation=cv2.INTER_NEAREST)
            panel = np.full((out_sz + bar, out_sz, 3), 255, np.uint8)
            panel[bar:] = crop
            cv2.putText(panel, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 2, cv2.LINE_AA)
            tiles.append(panel)

        strip = np.hstack(tiles)
        note = (f'{stem}  crop {args.crop}px @({x},{y})  '
                f'road-edge density={frac:.1f}%  '
                f'-- crop chosen by max road-adjacent edge count, not by appearance')
        canvas = np.full((strip.shape[0] + 34, strip.shape[1], 3), 255, np.uint8)
        canvas[34:] = strip
        cv2.putText(canvas, note, (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(osp.join(args.out_dir, f'{stem}_roadzoom.png'), canvas)
        print(f"  {stem}: road-edge density={frac:.1f}% at ({x},{y})")

    print(f'\nSaved to {args.out_dir}')


if __name__ == '__main__':
    main()
