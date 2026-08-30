"""Does +DAPCN preserve the thin two-edge road ribbon, or break it up?

Tests the specific claim "road boundaries are thin elongated parallel strips;
the baseline shows this, +DAPCN does not". Aggregate road IoU cannot answer it
-- a model can cover MORE road-edge pixels while breaking them into SHORTER
runs. So we measure coverage and continuity separately and let them disagree.

All boundary maps here are the raw 1-px label edge (NO --bd-dilate). A 1-px
dilation closes 1-2px gaps, which would partly manufacture the continuity
result we are testing. The 2-px figure in the metrics is match tolerance only.

Outputs, restricted to road-adjacent boundary:
  * P / R / F1 (2px tol)      -- coverage
  * longest-covered-run share -- continuity (1.0 = one unbroken run)
  * fragments per 100 px      -- continuity (lower = fewer breaks)
  * road<->developed confusion -- the mechanism: if +DAPCN absorbs the thin
    developed-space median into road, the two parallel edges disappear because
    the SEGMENTATION merged them, not because of boundary extraction.
"""
import os, os.path as osp, sys

import cv2
import numpy as np
import torch

sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised')
sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised/tools')
from visualize_boundary_5model_zoom import (MODELS, build_model, build_pipeline,
                                            inference_single)
from mmseg.models.utils.dapcn_utils import compute_boundary_gt

IMG = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/images/val'
ANN = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val'
NC, H, W = 9, 512, 512
ROAD, DEV = 4, 3
MIN_COMP = 20        # ignore GT edge fragments too short to call a "ribbon"
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)   # 2-px match tolerance


def edges(label_map):
    """Raw 1-px label-edge map of a class-index array."""
    t = torch.from_numpy(label_map.astype(np.int64)).unsqueeze(0)
    return compute_boundary_gt(t).squeeze().numpy() > 0.2


def continuity(gt_mask, covered):
    """(sum of longest covered run, sum of GT length, n fragments) over the
    connected components of `gt_mask`. `covered` must be a subset of it."""
    n_g, glab = cv2.connectedComponents(gt_mask.astype(np.uint8), connectivity=8)
    if n_g <= 1:
        return 0, 0, 0
    n_c, clab = cv2.connectedComponents(covered.astype(np.uint8), connectivity=8)
    gsizes = np.bincount(glab.ravel(), minlength=n_g)
    longest = np.zeros(n_g, np.int64)
    frags = np.zeros(n_g, np.int64)
    if n_c > 1:
        csizes = np.bincount(clab.ravel(), minlength=n_c)
        m = clab > 0
        # every covered pixel lies inside exactly one GT component
        pair = np.zeros(n_c, np.int64)
        pair[clab[m]] = glab[m]
        np.maximum.at(longest, pair[1:], csizes[1:])
        np.add.at(frags, pair[1:], 1)
    keep = np.zeros(n_g, bool)
    keep[1:] = gsizes[1:] >= MIN_COMP
    return int(longest[keep].sum()), int(gsizes[keep].sum()), int(frags[keep].sum())


models = []
for m in MODELS:
    mo, cfg = build_model(m['config'], m['checkpoint'], 'cuda:0',
                          m.get('remap_separable', False))
    models.append((m['tag'], mo, build_pipeline(cfg)))
    print('built', m['tag'], flush=True)

acc = {t: dict(rec_tp=0, rec_n=0, pre_tp=0, pre_n=0,
               run=0, glen=0, frag=0) for t, _, _ in models}
conf = {t: np.zeros((NC, NC), np.int64) for t, _, _ in models}

files = sorted(f for f in os.listdir(IMG) if f.endswith('.tif'))
for i, f in enumerate(files):
    ap = osp.join(ANN, f)
    if not osp.exists(ap):
        continue
    gt = cv2.resize(cv2.imread(ap, cv2.IMREAD_UNCHANGED), (W, H),
                    interpolation=cv2.INTER_NEAREST)
    gtb = edges(gt)
    road_gt_b = gtb & (cv2.dilate((gt == ROAD).astype(np.uint8), K3) > 0)
    if not road_gt_b.any():
        continue
    gtb_d = cv2.dilate(gtb.astype(np.uint8), K5) > 0

    for tag, mo, pl in models:
        pr = torch.argmax(inference_single(mo, osp.join(IMG, f), pl),
                          1).squeeze(0).cpu().numpy()
        pr = cv2.resize(pr.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        v = gt < NC
        conf[tag] += np.bincount(gt[v].astype(np.int64) * NC + pr[v],
                                 minlength=NC * NC).reshape(NC, NC)

        pb = edges(pr)
        pb_road = pb & (cv2.dilate((pr == ROAD).astype(np.uint8), K3) > 0)
        pb_d = cv2.dilate(pb.astype(np.uint8), K5) > 0

        a = acc[tag]
        # recall: GT road edges covered by ANY predicted edge
        a['rec_tp'] += int((road_gt_b & pb_d).sum())
        a['rec_n'] += int(road_gt_b.sum())
        # precision: PREDICTED road edges landing near a GT edge
        a['pre_tp'] += int((pb_road & gtb_d).sum())
        a['pre_n'] += int(pb_road.sum())
        # continuity of the coverage along each GT road-edge component
        r, g, fr = continuity(road_gt_b, road_gt_b & pb_d)
        a['run'] += r; a['glen'] += g; a['frag'] += fr

    if i % 200 == 0:
        print(f'{i}/{len(files)}', flush=True)

print('\n=== ROAD-adjacent boundary (2px tol, raw 1-px edge maps) ===')
print(f"{'':<18}{'P':>8}{'R':>8}{'F1':>8}{'longest-run':>14}{'frag/100px':>13}")
for t, _, _ in models:
    a = acc[t]
    p = a['pre_tp'] / max(1, a['pre_n'])
    r = a['rec_tp'] / max(1, a['rec_n'])
    f1 = 2 * p * r / max(1e-9, p + r)
    run = a['run'] / max(1, a['glen'])
    frag = 100.0 * a['frag'] / max(1, a['glen'])
    print(f'{t:<18}{100*p:>8.2f}{100*r:>8.2f}{100*f1:>8.2f}'
          f'{100*run:>13.2f}%{frag:>13.3f}')

print('\n=== road <-> developed confusion (px, GT row -> pred col) ===')
for t, _, _ in models:
    c = conf[t]
    print(f'{t:<18} GT road->pred developed {c[ROAD, DEV]:>12,}   '
          f'GT developed->pred road {c[DEV, ROAD]:>12,}   '
          f'road recall {100*c[ROAD,ROAD]/max(1,c[ROAD].sum()):.2f}%')
