# Table 3, row 1 — CE only (baseline). L_bnd off, L_DAPG off.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(boundary_lambda=0.0, proto_lambda=0.0))
work_dir = './work_dirs/openearthmap/ablation_dapn/t3_ce'
