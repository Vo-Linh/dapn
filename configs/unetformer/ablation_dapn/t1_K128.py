# Table 1 (prototype count) — K' = 128.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(dynamic_anchor=dict(max_groups=128)))
work_dir = './work_dirs/openearthmap/ablation_dapn/t1_K128'
