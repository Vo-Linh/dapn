# Table 2, row 1 — L_DAPG = L_intra only (inter + quality off). CE + L_bnd on.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(
    dapg_loss=dict(lambda_inter=0.0, lambda_quality=0.0)))
work_dir = './work_dirs/openearthmap/ablation_dapn/t2_intra'
