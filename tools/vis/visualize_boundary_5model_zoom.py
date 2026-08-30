#!/usr/bin/env python
"""Qual 2: UNetFormer baseline vs +DAPCN boundary & agreement comparison.

Generates a 2x6 figure per image:
    Row 1 (Boundary): Image (RGB) | GT Label | GT boundary = d(Label) |
                      UNetFormer (base) | UNetFormer +DAPCN | Boundary agreement
    Row 2 (Seg):      Image (RGB) | GT Label | GT boundary (+) Label |
                      UNetFormer (base) | UNetFormer +DAPCN | Outperformance

Columns 0-2 exist to answer the reviewer question "was the GT boundary taken
from the RGB image?". It was not: it is the edge map of the *label* (see
compute_boundary_gt). Col 1 shows that label, col 2 the boundary it yields,
and the row-2 overlay shows every boundary line falling exactly on a label
polygon edge (and never on an RGB texture / shadow edge).

All three boundaries (GT, baseline, +DAPCN) are extracted by the SAME
operator on the SAME kind of input (a class-index map) and dilated by the
same --bd-dilate radius, so no model gets a thickness advantage.

The final ("agreement") column makes the writing's outperformance protocol
directly visible:

    Protocol (segmentation, Row 2): outperformance regions are the connected
    pixel sets satisfying  baseline != GT  AND  +DAPCN == GT  on valid-label
    (non-ignore) pixels. Those pixels are painted GREEN. Regressions
    (baseline == GT AND +DAPCN != GT) are painted RED.

    Boundary agreement (Row 1): on GT-boundary pixels, GREEN = boundary
    recovered only by +DAPCN, ORANGE = only by baseline, GREY = both,
    DARK-RED = both miss.

Usage:
    python tools/visualize_boundary_5model_zoom.py \\
        --img-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/images/val \\
        --ann-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val \\
        --out-dir work_dirs/qual2_boundary_agreement \\
        --num-images 10
"""

import argparse
import os
import os.path as osp
import sys

import cv2
import mmcv
import numpy as np
import torch
from mmcv.runner import load_checkpoint
from mmcv.utils import Config

sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

from mmseg.datasets.pipelines import Compose
from mmseg.models.builder import build_segmentor
from mmseg.models.utils.dapcn_utils import compute_boundary_gt


# ---------------------------------------------------------------
# Model registry — only the two UNetFormer variants we compare
# ---------------------------------------------------------------

MODELS = [
    {
        'name': 'UNetFormer',
        'tag': 'baseline',
        'config': 'configs/unetformer/unetformer_openearthmap_train1500_40k_nodapcn.py',
        'checkpoint': 'work_dirs/openearthmap/unetformer_train1500_baseline/best_mIoU.pth',
        'color': 'C0',  # blue
        'remap_separable': False,  # ckpt is in [DW, PW, BN] order
    },
    {
        'name': 'UNetFormer',
        'tag': '+DAPCN full',
        'config': 'configs/unetformer/unetformer_openearthmap_train1000_40k_resnext101_32x16d.py',
        'checkpoint': 'work_dirs/openearthmap/unetformer_train1500_resnext101_32x16d/best_mIoU.pth',
        'color': 'C3',  # red
        'remap_separable': False,
    },
]


# ---------------------------------------------------------------
# Helpers (mirrored from tools/visualize_boundary_2row.py)
# ---------------------------------------------------------------

def _remap_old_separable_conv(state_dict):
    """Remap checkpoint keys from old [DWConv, BN, Conv1x1] to current order."""
    prefixes = set()
    for k in state_dict:
        for block in ('b2.attn.proj', 'b3.attn.proj', 'b4.attn.proj', 'frh.proj'):
            if block in k:
                prefixes.add(k.rsplit('.proj', 1)[0] + '.proj')
                break

    remapped = dict(state_dict)
    for prefix in prefixes:
        for suffix in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked'):
            old_bn = f'{prefix}.1.{suffix}'
            old_pw = f'{prefix}.2.{suffix}'
            new_bn = f'{prefix}.2.{suffix}'
            new_pw = f'{prefix}.1.{suffix}'
            bn_val = remapped.pop(old_bn, None)
            pw_val = remapped.pop(old_pw, None)
            if bn_val is not None:
                remapped[new_bn] = bn_val
            if pw_val is not None:
                remapped[new_pw] = pw_val
    return remapped


def build_model(cfg_path, checkpoint_path, device='cuda:0', remap_separable=False):
    cfg = Config.fromfile(cfg_path)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if remap_separable:
        checkpoint['state_dict'] = _remap_old_separable_conv(checkpoint['state_dict'])
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.CLASSES = checkpoint['meta'].get('CLASSES', None)
    model.PALETTE = checkpoint['meta'].get('PALETTE', None)
    model.to(device)
    model.eval()
    return model, cfg


def build_pipeline(cfg):
    """Build a callable that returns (img_tensor [1,3,H,W], img_meta dict).

    Replaces the standard Compose-based pipeline (which has non-deterministic
    Resize behavior in single-image inference) with a deterministic,
    per-config transform sequence. Each model's test_pipeline sets a target
    size; we read it and apply the same Resize → Normalize → ToTensor flow.
    """
    test_pipeline_cfg = cfg.data.test.pipeline
    if test_pipeline_cfg[1]['type'] == 'MultiScaleFlipAug':
        msfa = test_pipeline_cfg[1]
        target_size = msfa['img_scale']
        to_rgb = None
        for t in msfa['transforms']:
            if t['type'] == 'Normalize':
                mean = np.array(t['mean'], dtype=np.float32)
                std = np.array(t['std'], dtype=np.float32)
                to_rgb = t.get('to_rgb', True)
                break
    else:
        target_size = test_pipeline_cfg[0].get('img_scale', (1024, 1024))
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        to_rgb = True

    if to_rgb is None:
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        to_rgb = True

    class _DirectPipeline:
        def __call__(self, data):
            filename = data['img_info']['filename']
            img = mmcv.imread(filename)
            img = mmcv.imresize(img, target_size)
            img = mmcv.imnormalize(img, mean, std, to_rgb=to_rgb)
            img = img.transpose(2, 0, 1)
            img_tensor = torch.from_numpy(img).float()
            img_meta = dict(
                filename=filename,
                ori_shape=(1000, 1000, 3),
                img_shape=img_tensor.shape,
                pad_shape=img_tensor.shape,
                scale_factor=1.0,
                flip=False,
                flip_direction='horizontal',
                img_norm_cfg=dict(mean=mean.tolist(), std=std.tolist(), to_rgb=to_rgb),
            )
            return dict(img=[img_tensor], img_metas=[img_meta])

    return _DirectPipeline()


@torch.no_grad()
def inference_single(model, img_path, pipeline, device='cuda:0'):
    data = dict(img_info=dict(filename=img_path), img_prefix=None)
    data = pipeline(data)
    img_tensor = data['img'][0].unsqueeze(0).to(device)
    x = model.extract_feat(img_tensor)
    logits = model.decode_head(x)
    return logits


def get_palette():
    return np.array([
        [0, 0, 0], [255, 255, 255], [0, 0, 255], [0, 255, 255],
        [0, 255, 0], [255, 255, 0], [255, 0, 0], [128, 0, 128],
        [255, 165, 0],
    ], dtype=np.uint8)


def _label_to_rgb(label):
    """Convert a 2D class-index label into an RGB image using the OEM palette."""
    palette = get_palette()
    h, w = label.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(palette)):
        out[label == c] = palette[c]
    return out


def logits_to_seg(logits):
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
    palette = get_palette()
    h, w = pred.shape
    seg_color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id in range(len(palette)):
        seg_color[pred == cls_id] = palette[cls_id]
    return seg_color, pred


def gt_boundary_from_label(label_path, target_h, target_w, ignore_index=255):
    label = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
    if label is None:
        raise FileNotFoundError(f'Cannot read label: {label_path}')
    label = cv2.resize(label, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    label_t = torch.from_numpy(label).long().unsqueeze(0)
    boundary = compute_boundary_gt(label_t, ignore_index=ignore_index)
    return boundary.squeeze(0).squeeze(0).numpy()


def boundary_to_colormap(boundary, cmap='hot'):
    import matplotlib.pyplot as plt
    cm = plt.get_cmap(cmap)
    colored = cm(boundary)[:, :, :3]
    return (colored * 255).astype(np.uint8)


def boundary_to_binary(boundary, threshold=0.2):
    binary = (boundary > threshold).astype(np.uint8) * 255
    return np.stack([binary, binary, binary], axis=-1)


def dilate_boundary(boundary, radius, threshold=0.2):
    """Thicken a boundary map by `radius` px.

    Applied IDENTICALLY to GT, baseline and +DAPCN so the comparison stays
    fair — it is print legibility only, not a per-model advantage. radius=0
    keeps the raw 1-px label edge.
    """
    if radius <= 0:
        return boundary
    k = 2 * radius + 1
    return cv2.dilate((boundary > threshold).astype(np.uint8),
                      np.ones((k, k), np.uint8)).astype(np.float32)


def overlay_boundary_on_image(img, boundary, color=(0, 255, 0),
                              threshold=0.5, alpha=0.6):
    overlay = img.copy()
    mask = boundary > threshold
    overlay[mask] = (np.array(color) * alpha +
                     overlay[mask] * (1 - alpha)).astype(np.uint8)
    return overlay


# ---------------------------------------------------------------
# Agreement / outperformance maps  (the new column)
# ---------------------------------------------------------------

# RGB fills shared by the map builders and the matplotlib legends.
SEG_AGREE_COLORS = {
    'dapcn_fix': (0, 200, 0),      # green      : baseline wrong, +DAPCN correct
    'dapcn_break': (220, 30, 30),  # red        : baseline correct, +DAPCN wrong
    'both_correct': (225, 225, 225),  # light grey : both correct
    'both_wrong': (25, 35, 95),    # dark navy  : both wrong (hue+value contrast vs light grey)
    # ignore / invalid label stays black (0, 0, 0)
}

BD_AGREE_COLORS = {
    'only_dapcn': (0, 200, 0),     # green  : boundary recovered only by +DAPCN
    'only_base': (255, 140, 0),    # orange : boundary recovered only by baseline
    'both': (210, 210, 210),       # light grey : both hit the GT boundary
    'neither': (150, 0, 0),        # dark red   : both miss the GT boundary
    # non-boundary GT pixels stay black (0, 0, 0)
}


def compute_seg_agreement_map(base_pred, dapcn_pred, gt_label, ignore_index=255):
    """Per-pixel outperformance map (writing protocol, segmentation).

    Returns (rgb_map [H,W,3] uint8, stats dict). GREEN pixels are exactly the
    outperformance regions: valid & baseline != GT & +DAPCN == GT.
    """
    h, w = gt_label.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    valid = gt_label != ignore_index
    base_ok = base_pred == gt_label
    dap_ok = dapcn_pred == gt_label

    dapcn_fix = valid & (~base_ok) & dap_ok
    dapcn_break = valid & base_ok & (~dap_ok)
    both_correct = valid & base_ok & dap_ok
    both_wrong = valid & (~base_ok) & (~dap_ok)

    out[both_correct] = SEG_AGREE_COLORS['both_correct']
    out[both_wrong] = SEG_AGREE_COLORS['both_wrong']
    out[dapcn_fix] = SEG_AGREE_COLORS['dapcn_fix']
    out[dapcn_break] = SEG_AGREE_COLORS['dapcn_break']

    # Connected pixel sets of the outperformance mask (protocol language).
    n_comp = 0
    if dapcn_fix.any():
        n_comp, _ = cv2.connectedComponents(dapcn_fix.astype(np.uint8))
        n_comp = max(0, n_comp - 1)  # drop background label

    n_valid = int(valid.sum())
    stats = dict(
        fix_px=int(dapcn_fix.sum()),
        break_px=int(dapcn_break.sum()),
        valid_px=n_valid,
        fix_pct=100.0 * dapcn_fix.sum() / max(1, n_valid),
        break_pct=100.0 * dapcn_break.sum() / max(1, n_valid),
        fix_components=int(n_comp),
    )
    return out, stats


def compute_boundary_agreement_map(gt_boundary, base_bd, dapcn_bd, threshold=0.2):
    """Per-pixel boundary agreement map restricted to GT-boundary pixels."""
    h, w = gt_boundary.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    gt_b = gt_boundary > threshold
    base_b = base_bd > threshold
    dap_b = dapcn_bd > threshold

    both = gt_b & base_b & dap_b
    only_dap = gt_b & dap_b & (~base_b)
    only_base = gt_b & base_b & (~dap_b)
    neither = gt_b & (~base_b) & (~dap_b)

    out[both] = BD_AGREE_COLORS['both']
    out[only_dap] = BD_AGREE_COLORS['only_dapcn']
    out[only_base] = BD_AGREE_COLORS['only_base']
    out[neither] = BD_AGREE_COLORS['neither']

    n_gt = int(gt_b.sum())
    stats = dict(
        gt_boundary_px=n_gt,
        only_dapcn_pct=100.0 * only_dap.sum() / max(1, n_gt),
        only_base_pct=100.0 * only_base.sum() / max(1, n_gt),
    )
    return out, stats


def _legend_handles(color_dict, labels):
    """Build matplotlib legend patches from an RGB dict (0-255)."""
    from matplotlib.patches import Patch
    handles = []
    for key, text in labels:
        rgb = np.array(color_dict[key], dtype=np.float32) / 255.0
        handles.append(Patch(facecolor=rgb, edgecolor='black', label=text))
    return handles


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='UNetFormer baseline vs +DAPCN boundary & agreement comparison')
    p.add_argument('--img-dir', required=True)
    p.add_argument('--ann-dir', required=True)
    p.add_argument('--img-suffix', default='.tif')
    p.add_argument('--ann-suffix', default='.tif')
    p.add_argument('--out-dir', default='work_dirs/qual2_boundary_agreement')
    p.add_argument('--num-images', type=int, default=10)
    p.add_argument('--images', nargs='*', default=None,
                   help='Explicit image stems to render (overrides --num-images). '
                        'Say in the caption how they were selected.')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--remap-baseline-separable', action='store_true',
                   help='Force remap on all models (overrides per-model default)')
    p.add_argument('--bd-threshold', type=float, default=0.2,
                   help='Threshold for binarizing boundary maps in the agreement column')
    p.add_argument('--bd-dilate', type=int, default=0,
                   help='Dilate GT/baseline/+DAPCN boundaries by N px EQUALLY. '
                        'Default 0 = raw 1-px label edge. Do NOT raise it for '
                        'road/ribbon figures: 1 px closes the black interior of '
                        'every road narrower than 5 px, for the GT too.')
    p.add_argument('--ignore-index', type=int, default=255)
    p.add_argument('--models-json', default=None,
                   help='Optional JSON file overriding the default MODELS registry')
    return p.parse_args()


def main():
    args = parse_args()
    import json
    if args.models_json:
        with open(args.models_json) as f:
            models_cfg = json.load(f)
    else:
        models_cfg = MODELS

    os.makedirs(args.out_dir, exist_ok=True)

    # Build the models up-front
    print(f'Building {len(models_cfg)} models...')
    models = []
    for m in models_cfg:
        try:
            # Per-model remap default; --remap-baseline-separable overrides all
            remap = args.remap_baseline_separable or m.get('remap_separable', False)
            model, cfg = build_model(
                m['config'], m['checkpoint'], args.device,
                remap_separable=remap)
            pipeline = build_pipeline(cfg)
            models.append((m, model, pipeline))
            print(f"  [OK] {m['name']} {m['tag']}: {m['checkpoint']}  (remap={remap})")
        except Exception as e:
            print(f"  [FAIL] {m['name']} {m['tag']}: {e}")
            raise

    # Discover images
    all_imgs = sorted(f for f in os.listdir(args.img_dir) if f.endswith(args.img_suffix))
    if args.images:
        wanted = {s if s.endswith(args.img_suffix) else s + args.img_suffix
                  for s in args.images}
        all_imgs = [f for f in all_imgs if f in wanted]
        args.num_images = len(all_imgs)
    img_files = []
    for f in all_imgs:
        stem = f.replace(args.img_suffix, '')
        if osp.exists(osp.join(args.ann_dir, stem + args.ann_suffix)):
            img_files.append(f)
        if len(img_files) >= args.num_images:
            break
    print(f'Processing {len(img_files)} images')

    import matplotlib.pyplot as plt

    for img_name in mmcv.track_iter_progress(img_files):
        stem = img_name.replace(args.img_suffix, '')
        img_path = osp.join(args.img_dir, img_name)
        ann_path = osp.join(args.ann_dir, stem + args.ann_suffix)

        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Canonical inference size: 512x512 (OEM val default for all configs)
        H, W = 512, 512
        gt_boundary = gt_boundary_from_label(ann_path, H, W,
                                             ignore_index=args.ignore_index)
        # GT segmentation label (raw class indices) at the canonical 512x512 res
        gt_label_raw = cv2.imread(ann_path, cv2.IMREAD_UNCHANGED)
        gt_label = cv2.resize(gt_label_raw, (W, H), interpolation=cv2.INTER_NEAREST)
        img_resized = cv2.resize(img_rgb, (W, H))
        gt_boundary = dilate_boundary(gt_boundary, args.bd_dilate,
                                      threshold=args.bd_threshold)
        gt_vis = boundary_to_binary(gt_boundary, threshold=args.bd_threshold)
        gt_seg_vis = _label_to_rgb(gt_label)
        # Provenance proof: the GT boundary drawn ON the colorized label. Every
        # line traces a label-polygon edge and none follows an RGB texture /
        # shadow edge -> the boundary demonstrably comes from the LABEL, not
        # from the RGB image.
        gt_bd_on_label = overlay_boundary_on_image(
            gt_seg_vis, gt_boundary, color=(255, 255, 255),
            threshold=args.bd_threshold, alpha=1.0)

        # Run both models, build per-model boundary + segmentation maps at (W,H)
        per_model = []
        for m, model, pipeline in models:
            logits = inference_single(model, img_path, pipeline, args.device)
            seg, pred = logits_to_seg(logits)

            seg_up = cv2.resize(seg, (W, H), interpolation=cv2.INTER_NEAREST)
            pred_up = cv2.resize(pred.astype(np.uint8), (W, H),
                                 interpolation=cv2.INTER_NEAREST)
            # Predicted boundary computed the SAME way as GT (label-edge of the
            # argmax map, 1-px binary) so the two are directly comparable.
            # NOT Sobel-on-logits, which produced multi-pixel thick bands and an
            # unfair boundary-agreement comparison.
            boundary_up = compute_boundary_gt(
                torch.from_numpy(pred_up).long().unsqueeze(0),
                ignore_index=args.ignore_index).squeeze().numpy()
            # Same dilation radius as the GT — identical for every model.
            boundary_up = dilate_boundary(boundary_up, args.bd_dilate,
                                          threshold=args.bd_threshold)

            per_model.append({
                'meta': m, 'seg': seg_up, 'boundary': boundary_up, 'pred': pred_up,
            })

        # Identify baseline vs +DAPCN by tag (order-independent)
        base_pm = next(pm for pm in per_model if 'DAPCN' not in pm['meta']['tag'])
        dapcn_pm = next(pm for pm in per_model if 'DAPCN' in pm['meta']['tag'])

        # ---- Agreement / outperformance maps ----
        seg_agree, seg_stats = compute_seg_agreement_map(
            base_pm['pred'], dapcn_pm['pred'], gt_label,
            ignore_index=args.ignore_index)
        bd_agree, bd_stats = compute_boundary_agreement_map(
            gt_boundary, base_pm['boundary'], dapcn_pm['boundary'],
            threshold=args.bd_threshold)

        # ---- Also dump each panel as its own file: panels/<stem>/*.png ----
        panel_dir = osp.join(args.out_dir, 'panels', stem)
        os.makedirs(panel_dir, exist_ok=True)
        panels = {
            '1_image': img_resized,
            '1b_gt_label': gt_seg_vis,
            '1c_gt_boundary_on_label': gt_bd_on_label,
            '2_gt_boundary': gt_vis,
            '3_unetformer_baseline_boundary':
                boundary_to_binary(base_pm['boundary'], threshold=args.bd_threshold),
            '4_unetformer_dapcn_boundary':
                boundary_to_binary(dapcn_pm['boundary'], threshold=args.bd_threshold),
            '5_boundary_agreement': bd_agree,
            '6_gt_segmentation': gt_seg_vis,
            '7_unetformer_baseline_seg': base_pm['seg'],
            '8_unetformer_dapcn_seg': dapcn_pm['seg'],
            '9_outperformance': seg_agree,
        }
        for name, arr in panels.items():
            cv2.imwrite(osp.join(panel_dir, name + '.png'),
                        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

        # ============== Build figure (2 rows x 6 cols) ==============
        # Cols 0-2 establish GT provenance (RGB | Label | boundary derived
        # from the Label, plus the overlay proving it). Cols 3-5 compare the
        # two models. Answers the reviewer question "is the GT boundary taken
        # from the RGB image?" -- no: it is the label-polygon edge map.
        base_c = base_pm['meta']['color']
        dapcn_c = dapcn_pm['meta']['color']
        fig, axes = plt.subplots(2, 6, figsize=(28, 12.5))

        def _show(ax, arr, title, fontsize=11, color='black'):
            ax.imshow(arr)
            ax.set_title(title, fontsize=fontsize, fontweight='bold', color=color)
            ax.axis('off')

        # ---- Row 1: boundary ----
        _show(axes[0, 0], img_resized, 'Image (RGB)\ninput to the models', 11)
        _show(axes[0, 1], gt_seg_vis, 'GT Label\n(annotation, class map)', 11)
        _show(axes[0, 2], gt_vis,
              '$\\longleftarrow$ label-edge extraction\n'
              'GT Boundary = $\\partial$(Label), NOT from the RGB', 10)
        axes[0, 2].title.set_color('#b00000')
        _show(axes[0, 3], boundary_to_binary(base_pm['boundary'],
                                             threshold=args.bd_threshold),
              'UNetFormer\n(baseline)', 11, base_c)
        _show(axes[0, 4], boundary_to_binary(dapcn_pm['boundary'],
                                             threshold=args.bd_threshold),
              'UNetFormer\n+DAPCN', 11, dapcn_c)
        _show(axes[0, 5], bd_agree,
              'Boundary Agreement\n'
              f"+DAPCN-only {bd_stats['only_dapcn_pct']:.1f}%  |  "
              f"base-only {bd_stats['only_base_pct']:.1f}%", 10)
        axes[0, 5].legend(
            handles=_legend_handles(BD_AGREE_COLORS, [
                ('only_dapcn', '+DAPCN only'),
                ('only_base', 'baseline only'),
                ('both', 'both'),
                ('neither', 'both miss'),
            ]),
            loc='upper center', bbox_to_anchor=(0.5, -0.04),
            ncol=2, fontsize=9, frameon=False)

        # ---- Row 2: segmentation ----
        _show(axes[1, 0], img_resized, 'Image (RGB)', 11)
        _show(axes[1, 1], gt_seg_vis, 'GT Label', 11)
        _show(axes[1, 2], gt_bd_on_label,
              'GT Boundary $\\oplus$ Label\nevery line traces a label polygon', 10)
        _show(axes[1, 3], base_pm['seg'], 'UNetFormer\n(baseline)', 11, base_c)
        _show(axes[1, 4], dapcn_pm['seg'], 'UNetFormer\n+DAPCN', 11, dapcn_c)
        _show(axes[1, 5], seg_agree,
              'Outperformance\n'
              f"fix {seg_stats['fix_pct']:.1f}% ({seg_stats['fix_components']} regions)  |  "
              f"break {seg_stats['break_pct']:.1f}%", 10)
        axes[1, 5].legend(
            handles=_legend_handles(SEG_AGREE_COLORS, [
                ('dapcn_fix', 'base✗ → +DAPCN✓'),
                ('dapcn_break', 'base✓ → +DAPCN✗'),
                ('both_correct', 'both correct'),
                ('both_wrong', 'both wrong'),
            ]),
            loc='upper center', bbox_to_anchor=(0.5, -0.04),
            ncol=2, fontsize=9, frameon=False)

        # Row labels
        fig.text(0.018, 0.74, 'Boundary', rotation=90, fontsize=13,
                 fontweight='bold', va='center')
        fig.text(0.018, 0.25, 'Segmentation', rotation=90, fontsize=13,
                 fontweight='bold', va='center')

        thickness = ('raw 1-px label edges, no dilation' if args.bd_dilate == 0
                     else f'dilated {args.bd_dilate}px for legibility')
        fig.suptitle(
            f"{stem}  —  UNetFormer baseline vs +DAPCN.  "
            f"GT boundary = label-edge map; all three boundaries extracted "
            f"identically ({thickness}).",
            fontsize=13, fontweight='bold', y=0.965)

        plt.subplots_adjust(left=0.03, right=0.995, top=0.88, bottom=0.06,
                            wspace=0.07, hspace=0.30)

        # ponytail: the extraction step is carried by the red col-2 title
        # ("<- label-edge extraction"). A ConnectionPatch across the 0.07
        # wspace gap renders half-clipped, which reads as a bug in print.
        fig.savefig(osp.join(args.out_dir, f'{stem}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f'\nFigures saved to {args.out_dir}')


if __name__ == '__main__':
    main()
