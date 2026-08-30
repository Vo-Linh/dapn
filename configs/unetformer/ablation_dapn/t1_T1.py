# Table 1 (EM iterations) — T = 1.
_base_ = ['./_base_dapn.py']
model = dict(decode_head=dict(dynamic_anchor=dict(num_iters=1)))
work_dir = './work_dirs/openearthmap/ablation_dapn/t1_T1'
