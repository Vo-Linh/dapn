# DAPN ablation study — SHARED BASE = the full / default DAPN model.
#
# Paper: "Regularising the Segmentation Feature Manifold: Dynamic Anchor
# Prototypes for Very-High-Resolution Remote Sensing" (dapn.pdf).
# This base IS the full-DAPN default row that appears (identically) in all
# three ablation tables:
#   - Table 1 (Sec 4.2): centre point T=3, K'=64
#   - Table 2 (Sec 4.3): L_intra + L_inter + L_quality
#   - Table 3 (Sec 4.3): L_CE + L_DAPG + L_boundary
# Every ablation child inherits this file and overrides exactly ONE knob, so
# the default row is trained once and reused as the shared reference.
#
# Objective (Eq. 8):  L = L_CE + lambda_bnd * L_bnd + lambda_dapg * L_DAPG
#   L_DAPG (Eq. 3)  = L_intra + lambda_inter * L_inter + lambda_quality * L_quality
#
# Protocol (Sec 4.1): UNetFormer host (ResNeXt101 encoder), OEM 1500-image
# train split, fixed 2000-image val, 40k iters, AdamW lr 6e-5 / wd 0.01, poly
# power 0.9 with 1500-iter linear warmup, crop 512. DAPN defaults:
# lambda_bnd=0.30, lambda_dapg=0.10, K'=64, tau=0.10, T=3, Xavier init,
# quality gate ON.

_base_ = [
    '../../_base_/default_runtime.py',
    '../../_base_/datasets/openearthmap_val2000.py',
    '../../_base_/schedules/schedule_40k_openearthmap.py',
]

seed = 0
norm_cfg = dict(type='BN', requires_grad=True)

model = dict(
    type='EncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='TIMMBackbone',
        model_name='resnext101_32x16d.fb_swsl_ig1b_ft_in1k',
        features_only=True,
        pretrained=True,
        out_indices=(1, 2, 3, 4),
    ),
    decode_head=dict(
        type='UNetFormerDAPCNHead',
        in_channels=[256, 512, 1024, 2048],
        in_index=[0, 1, 2, 3],
        channels=64,
        num_classes=9,
        encoder_channels=(256, 512, 1024, 2048),
        decode_channels=256,
        window_size=8,
        num_heads=8,
        mlp_ratio=4.0,
        drop_path_rate=0.1,
        input_transform='multiple_select',
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        ignore_index=255,
        da_position='after_fusion',
        # ---- DAPN full defaults (paper Sec 4.1) ----
        boundary_lambda=0.30,          # lambda_bnd  (Eq. 8)
        proto_lambda=0.10,             # lambda_dapg (Eq. 8)
        contrastive_lambda=0.0,        # not part of the DAPN paper objective
        boundary_mode='sobel',         # Sobel indicator g(Y) (Eq. 5)
        boundary_loss_mode='binary',   # L_bnd^bin (Eq. 6)
        dynamic_anchor=dict(
            type='DynamicAnchorModule',
            max_groups=64,             # K'
            temperature=0.1,           # tau (Eq. 1)
            num_iters=3,               # T  (Algorithm 1)
            init_method='xavier',
            min_quality=0.1,           # q_min (forward-path pruning, Sec 3.2)
            use_quality_gate=True,
            ema_decay=0.0,
        ),
        dapg_loss=dict(
            type='DAPGLoss',
            margin=0.3,                # m
            lambda_inter=0.5,          # L_inter weight
            lambda_quality=0.1,        # L_quality log-barrier weight
        ),
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# Paper Sec 4.1: AdamW lr 6e-5 with 1500-iter warmup. The base schedule ships
# lr 3e-5 / 500-warmup, so override just those two; everything else (poly 0.9,
# 40k iters, wd, grad_clip, paramwise custom_keys) is inherited.
optimizer = dict(lr=6e-5)
lr_config = dict(warmup_iters=1500)

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=2,
    train=dict(split='train_1500_fixed.txt'),
)

work_dir = './work_dirs/openearthmap/ablation_dapn/full'
