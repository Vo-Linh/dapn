"""Per-class IoU + boundary-F1 for baseline vs +DAPCN over the whole OEM val set."""
import os, os.path as osp, sys
import cv2, numpy as np, torch
sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised')
sys.path.insert(0, '/home/ubuntu/SatelliteImageSegSupevised/tools')
from visualize_boundary_5model_zoom import MODELS, build_model, build_pipeline, inference_single
from mmseg.models.utils.dapcn_utils import compute_boundary_gt

IMG = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/images/val'
ANN = '/home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val'
NC, H, W = 9, 512, 512
NAMES = ['unknown','bareland','rangeland','developed','road','tree','water','agri','building']

models = []
for m in MODELS:
    mo, cfg = build_model(m['config'], m['checkpoint'], 'cuda:0', m.get('remap_separable', False))
    models.append((m['tag'], mo, build_pipeline(cfg)))
    print('built', m['tag'], flush=True)

files = sorted(f for f in os.listdir(IMG) if f.endswith('.tif'))
conf = {t: np.zeros((NC, NC), np.int64) for t, _, _ in models}
bd = {t: np.zeros(3, np.int64) for t, _, _ in models}   # tp_p, pred_px, gt_px
bdr = {t: np.zeros(2, np.int64) for t, _, _ in models}  # tp_r, gt_px

for i, f in enumerate(files):
    ap = osp.join(ANN, f)
    if not osp.exists(ap):
        continue
    gt = cv2.resize(cv2.imread(ap, cv2.IMREAD_UNCHANGED), (W, H), interpolation=cv2.INTER_NEAREST)
    gtb = compute_boundary_gt(torch.from_numpy(gt).long().unsqueeze(0)).squeeze().numpy() > 0.2
    gtd = cv2.dilate(gtb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # 2px tolerance
    for tag, mo, pl in models:
        pr = torch.argmax(inference_single(mo, osp.join(IMG, f), pl), 1).squeeze(0).cpu().numpy()
        pr = cv2.resize(pr.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        v = gt < NC
        conf[tag] += np.bincount(gt[v].astype(np.int64) * NC + pr[v], minlength=NC * NC).reshape(NC, NC)
        pb = compute_boundary_gt(torch.from_numpy(pr).long().unsqueeze(0)).squeeze().numpy() > 0.2
        pbd = cv2.dilate(pb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # precision: predicted edge px within 2px of a GT edge
        # recall:    GT edge px within 2px of a predicted edge
        bd[tag] += [(pb & gtd).sum(), pb.sum(), gtb.sum()]
        bdr[tag] += [(gtb & pbd).sum(), gtb.sum()]
    if i % 20 == 0:
        print(f'{i}/{len(files)}', flush=True)

print('\n=== per-class IoU (%) ===')
print(f"{'class':<12}" + ''.join(f'{t:>16}' for t, _, _ in models))
ious = {}
for tag in conf:
    c = conf[tag]
    ious[tag] = 100 * np.diag(c) / np.maximum(1, c.sum(1) + c.sum(0) - np.diag(c))
for k in range(NC):
    print(f'{NAMES[k]:<12}' + ''.join(f'{ious[t][k]:>16.2f}' for t, _, _ in models))
print(f"{'mIoU':<12}" + ''.join(f'{ious[t].mean():>16.2f}' for t, _, _ in models))

print('\n=== boundary (2px tol) ===')
for t, _, _ in models:
    tp, pp, gp = bd[t]
    tr, gp2 = bdr[t]
    p, r = tp / max(1, pp), tr / max(1, gp2)
    print(f'{t:<16} P={100*p:.2f}  R={100*r:.2f}  F1={100*2*p*r/max(1e-9,p+r):.2f}  pred_px={pp}  gt_px={gp}')
