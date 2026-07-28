"""Why does a narrow road lose its black interior in the +DAPCN boundary map?

For a road of width W, the label-edge operator marks the two sides; the middle
stays black only if the region is wide enough to have interior pixels. Measures
"interior survival" = fraction of road-region pixels that are NOT boundary,
stratified by road width, for GT / baseline / +DAPCN, at 512 and at native 1000.
"""
import os, os.path as osp, sys
import cv2, numpy as np, torch
sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised')
sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised/tools')
from visualize_boundary_5model_zoom import (MODELS, build_model, build_pipeline,
                                            inference_single)
from mmseg.models.utils.dapcn_utils import compute_boundary_gt

IMG = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/images/val'
ANN = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val'
ROAD = 4
BINS = [(0, 3), (3, 5), (5, 8), (8, 12), (12, 999)]


def edges(m):
    return compute_boundary_gt(
        torch.from_numpy(m.astype(np.int64)).unsqueeze(0)).squeeze().numpy() > 0.2


def interior_by_width(region, boundary):
    """(kept, total) road pixels per width bin. width = 2 x distance transform."""
    if not region.any():
        return np.zeros(len(BINS)), np.zeros(len(BINS))
    dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    width = 2.0 * dt
    kept = np.zeros(len(BINS)); tot = np.zeros(len(BINS))
    for i, (lo, hi) in enumerate(BINS):
        sel = region & (width >= lo) & (width < hi)
        tot[i] = sel.sum()
        kept[i] = (sel & ~boundary).sum()
    return kept, tot


models = []
for m in MODELS:
    mo, cfg = build_model(m['config'], m['checkpoint'], 'cuda:0',
                          m.get('remap_separable', False))
    models.append((m['tag'], mo, build_pipeline(cfg)))

K3 = np.ones((3, 3), np.uint8)


def maybe_dilate(b, d):
    return (cv2.dilate(b.astype(np.uint8), K3) > 0) if d else b


files = sorted(f for f in os.listdir(IMG) if f.endswith('.tif'))[:400]
for RES, DIL in ((512, 1), (512, 0), (1000, 0)):
    acc = {'GT': [np.zeros(len(BINS)), np.zeros(len(BINS))]}
    for t, _, _ in models:
        acc[t] = [np.zeros(len(BINS)), np.zeros(len(BINS))]
    for f in files:
        ap = osp.join(ANN, f)
        if not osp.exists(ap):
            continue
        gt = cv2.resize(cv2.imread(ap, cv2.IMREAD_UNCHANGED), (RES, RES),
                        interpolation=cv2.INTER_NEAREST)
        gtr = gt == ROAD
        if not gtr.any():
            continue
        k, n = interior_by_width(gtr, maybe_dilate(edges(gt), DIL))
        acc['GT'][0] += k; acc['GT'][1] += n
        for tag, mo, pl in models:
            pr = torch.argmax(inference_single(mo, osp.join(IMG, f), pl),
                              1).squeeze(0).cpu().numpy()
            pr = cv2.resize(pr.astype(np.uint8), (RES, RES),
                            interpolation=cv2.INTER_NEAREST)
            k, n = interior_by_width(pr == ROAD, maybe_dilate(edges(pr), DIL))
            acc[tag][0] += k; acc[tag][1] += n

    print(f'\n=== interior survival at {RES}x{RES}, --bd-dilate {DIL} (% road px staying BLACK) ===')
    hdr = ''.join('{:>10}'.format('%d-%d' % (lo, hi)) for lo, hi in BINS)
    print('{:<12}'.format('width(px)') + hdr)
    for key in ['GT'] + [t for t, _, _ in models]:
        k, n = acc[key]
        row = ''.join('{:>10.1f}'.format(100 * k[i] / max(1, n[i]))
                      for i in range(len(BINS)))
        print('{:<12}'.format(key) + row)
    gtn = acc['GT'][1]
    print('{:<12}'.format('GT road px')
          + ''.join('{:>10}'.format(int(gtn[i])) for i in range(len(BINS))))
