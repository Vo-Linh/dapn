# Table 3, row 3 — CE + L_DAPG. L_boundary off.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(boundary_lambda=0.0, proto_lambda=0.10))
work_dir = './work_dirs/openearthmap/ablation_dapn/t3_dapg'
