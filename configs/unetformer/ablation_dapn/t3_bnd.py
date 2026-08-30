# Table 3, row 2 — CE + L_boundary. L_DAPG off.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(boundary_lambda=0.30, proto_lambda=0.0))
work_dir = './work_dirs/openearthmap/ablation_dapn/t3_bnd'
