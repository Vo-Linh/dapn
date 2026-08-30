# Table 2, row 2 — L_DAPG = L_intra + L_inter (quality off). CE + L_bnd on.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(
    dapg_loss=dict(lambda_inter=0.5, lambda_quality=0.0)))
work_dir = './work_dirs/openearthmap/ablation_dapn/t2_intra_inter'
