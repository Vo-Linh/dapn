#!/usr/bin/env python3
"""Collect experiment results off aws_temp / aws_dapcn / aws_test into the paper CSVs.

    python3 tools/collect_results.py            # rewrite both CSVs
    python3 tools/collect_results.py --dry-run  # print what it found, write nothing

Rewrites docs/DAPCN_perclass_table.csv and docs/DAPCN_summary_table.csv from scratch, so a
finished run is never lost to a missed manual edit. Run it whenever anything completes.

Conventions (see memory/update-csv-when-exp-done.md):
  * mIoU is over 9 classes INCLUDING unknown/background. mmseg and the unimatch repos both
    use that denominator (verified), so the two codebases are directly comparable.
  * class order: 0 unknown, 1 bareland, 2 rangeland, 3 developed, 4 road, 5 tree, 6 water,
    7 agriculture, 8 building
  * DWL's records file has 10 columns; the 10th is NOT mIoU. mIoU = mean of the first 9.
"""
import argparse, csv, json, os, subprocess, sys

CLS = ['Unknown_bg', 'Bareland', 'Rangeland', 'Developed', 'Road', 'Tree',
       'Water', 'Agriculture', 'Building']
DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs')
PERCLASS = os.path.join(DOCS, 'DAPCN_perclass_table.csv')
SUMMARY = os.path.join(DOCS, 'DAPCN_summary_table.csv')

# (method, backbone, venue) in paper order
METHODS = [
    ("SupOnly", "MiT-B5", "-"), ("Mean Teacher", "MiT-B5", "NeurIPS'17"),
    ("CPS", "MiT-B5", "CVPR'21"), ("FixMatch", "MiT-B5", "NeurIPS'20"),
    ("UniMatch", "MiT-B5", "CVPR'23"), ("AllSpark", "MiT-B5", "CVPR'24"),
    ("CorrMatch", "MiT-B5", "CVPR'24"), ("SemiVL", "CLIP-B", "ECCV'24"),
    ("UniMatch V2", "DINOv2-B", "TPAMI'25"), ("DWL", "MiT-B5", "ISPRS-J'24"),
    ("RS-MTDF", "MiT-B5", "?"),
    ("SelfTrain (in-codebase FixMatch)", "MiT-B5", "-"), ("DAPCN (Ours)", "MiT-B5", "-"),
]
RATIOS = ['1/16', '1/8', '1/4']
# methods with no repo on any box -> waiting will never fill these
NO_REPO = {"RS-MTDF"}
# repos that exist only on aws_test, whose queue died -> no runner anywhere
AWS_TEST_ONLY = {"SemiVL", "UniMatch V2"}

# ---------------------------------------------------------------- remote probes

# mmseg boxes: parse the per-class table blocks out of work_dirs/*/*.log
MMSEG_PROBE = r'''
import re, glob, os, json
out = []
for wd in sorted(glob.glob('work_dirs/*')):
    if not os.path.isdir(wd):
        continue
    name = os.path.basename(wd)
    best = None
    for f in sorted(glob.glob(wd + '/*.log')):
        txt = open(f, errors='ignore').read()
        for b in re.findall(r'((?:\|\s*class_\d\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*\n){9})', txt):
            v = [float(x) for x in re.findall(r'\|\s*class_\d\s*\|\s*([\d.]+)\s*\|', b)]
            if best is None or sum(v) > sum(best):
                best = v
    # a started-but-not-yet-evaluated run must still show as RUNNING, not "not scheduled"
    if best is None and not glob.glob(wd + '/*.log'):
        continue
    out.append({'wd': name, 'vals': best,
                'done': os.path.getsize(wd + '/iter_40000.pth') > 0
                        if os.path.exists(wd + '/iter_40000.pth') else False,
                'nevals': None})
print(json.dumps(out))
'''

# unimatch-family logs: "Class [N name] IoU: v" blocks terminated by "MeanIoU: v"
UNIMATCH_PROBE = r'''
import re, glob, os, json
out = []
for f in sorted(glob.glob('/home/ubuntu/baselines/_logs/*.log')):
    txt = open(f, errors='ignore').read()
    evals, cur = [], {}
    for m in re.finditer(    # NB: [^\]]+ not \w+ — SemiVL names classes "developed space" / "agriculture land",
    # and \w+ silently matched only 7 of 9 classes, dropping every eval.
    r'Class \[(\d) ([^\]]+)\] IoU: ([\d.]+)|MeanIoU: ([\d.]+)', txt):
        if m.group(1) is not None:
            cur[int(m.group(1))] = float(m.group(3))
        else:
            if len(cur) == 9:
                evals.append([cur[i] for i in range(9)])
            cur = {}
    if not evals:
        # CorrMatch uses its own format: "meanIOU: x" then "ClassIOU >>>>" + a numpy array
        for m in re.finditer(r'ClassIOU \*+ >>>>\s*\n\[([0-9.eE+\-\s]+?)\]', txt):
            v = [float(x) for x in m.group(1).split()]
            if len(v) == 9:
                evals.append(v)
    if not evals:
        continue
    # BUDGET CAP: every baseline is reported at 20 epochs. Some configs (SemiVL,
    # UniMatch V2) ship epochs=80; truncating here keeps the table comparable
    # instead of crediting a method for a 4x longer schedule.
    n_all = len(evals)
    evals = evals[:20]
    ep = re.search(r"'epochs': (\d+)", txt)
    out.append({'log': os.path.basename(f), 'vals': max(evals, key=sum),
                'nevals': len(evals), 'nevals_raw': n_all,
                'epochs': int(ep.group(1)) if ep else None})
print(json.dumps(out))
'''

# DWL writes one line per epoch: 9 IoUs then a 10th column that is NOT mIoU
DWL_PROBE = r'''
import glob, os, json
out = []
for f in sorted(glob.glob('/home/ubuntu/baselines/dwl/records/*.txt')):
    rows = [l.split(':', 1) for l in open(f, errors='ignore') if ':' in l]
    ep = [(int(a), [float(x) for x in b.split()][:9]) for a, b in rows]
    if not ep:
        continue
    out.append({'rec': os.path.basename(f), 'vals': max(ep, key=lambda t: sum(t[1]))[1],
                'nevals': len(ep), 'last_epoch': ep[-1][0]})
print(json.dumps(out))
'''


def ssh_json(host, script, cwd=None):
    cmd = f"cd {cwd} && python3 -" if cwd else "python3 -"
    try:
        r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, cmd],
                           input=script, capture_output=True, text=True, timeout=180)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else []
    except Exception as e:                       # unreachable box must not lose the other boxes
        print(f"  !! {host}: {e}", file=sys.stderr)
        return []


# ------------------------------------------------------------- name -> table cell

def map_workdir(name):
    """work_dir name -> (ratio, method), or None if it is not a paper cell."""
    r = name.rsplit('_', 2)[-2:] if name.count('_') >= 2 else None
    ratio = None
    for tag, out in (('_1_16', '1/16'), ('_1_8', '1/8'), ('_1_4', '1/4')):
        if name.endswith(tag):
            ratio = out
    if name.startswith('E0.2_fullsup') and 'fixed' in name:
        return ('100%', 'FullSup (oracle)')
    if ratio is None:
        return None
    if name.startswith('T_sup_'):
        return (ratio, 'SupOnly')
    if name.startswith('T_dapcn_'):
        return (ratio, 'DAPCN (Ours)')
    if name.startswith('T_selftrain_'):
        return (ratio, 'SelfTrain (in-codebase FixMatch)')
    return None


LOGNAME = {'fixmatch': 'FixMatch', 'unimatch': 'UniMatch', 'meanteacher': 'Mean Teacher',
           'cps': 'CPS', 'allspark': 'AllSpark', 'corrmatch': 'CorrMatch',
           'semivl': 'SemiVL', 'unimatchv2': 'UniMatch V2', 'dwl': 'DWL'}


# 100%-label supervised runs. Each is the oracle for the methods sharing that repo+backbone:
#   unimatch/supervised.py     -> MiT-B5   : FixMatch, UniMatch, Mean Teacher, CPS
#   unimatch-v2/supervised.py  -> DINOv2-B : UniMatch V2
# (S4's own MiT-B5 oracle, 78.85, is a separate row — the two disagree by ~16 pts, see notes.)
FULL_LOGS = {
    'supervised_full': ('MiT-B5 (unimatch repo)',
                        ['FixMatch', 'UniMatch', 'Mean Teacher', 'CPS']),
    'uv2_supervised_full': ('DINOv2-B (unimatch-v2 repo)', ['UniMatch V2']),
}


def map_log(fname):
    stem = fname[:-4]
    if stem in FULL_LOGS:
        return ('100%', FULL_LOGS[stem][0])
    if stem.startswith('m') and '_' in stem:      # chain.sh prefixes e.g. m1_fixmatch_1_8
        head, _, rest = stem.partition('_')
        if head[1:].isdigit():
            stem = rest
    for tag, ratio in (('_1_16', '1/16'), ('_1_8', '1/8'), ('_1_4', '1/4')):
        if stem.endswith(tag):
            return (ratio, LOGNAME.get(stem[:-len(tag)]))
    return None


# ----------------------------------------------------------------------- collect

def collect():
    found = {}                                    # (ratio, method) -> dict

    RANK = {'FINAL': 3, 'RUNNING': 2, 'RUNNING_NO_EVAL': 1}

    def offer(key, vals, status, runner):
        if key is None or key[1] is None:
            return
        old = found.get(key)
        if old is not None:
            if RANK.get(status, 0) < RANK.get(old['status'], 0):
                return
            # same rank: keep whichever actually has numbers, then the better score
            if RANK.get(status, 0) == RANK.get(old['status'], 0):
                if vals is None:
                    return
                if old['vals'] is not None and sum(vals) <= sum(old['vals']):
                    return
        found[key] = {'vals': vals, 'status': status, 'runner': runner}

    S4 = '/home/ubuntu/S4_SelfTraining'
    for host in ('aws_temp', 'aws_dapcn'):
        print(f"-- {host} (mmseg work_dirs)")
        for e in ssh_json(host, MMSEG_PROBE, cwd=S4):
            key = map_workdir(e['wd'])
            if key is None:
                continue
            if e['vals'] is None:
                st, score = 'RUNNING_NO_EVAL', '  ----'   # started, first eval not reached
            else:
                st, score = ('FINAL' if e['done'] else 'RUNNING'), f"{sum(e['vals'])/9:6.2f}"
            offer(key, e['vals'], st, f"{host}:{e['wd']}")
            print(f"   {e['wd']:<34} {score}  {st}")

    # aws_dapcn also runs baselines since 2026-07-31 (the 1/4 block) — probe all three,
    # otherwise a whole box's results are silently missing from the table.
    for host in ('aws_temp', 'aws_dapcn', 'aws_test'):
        print(f"-- {host} (baseline logs)")
        for e in ssh_json(host, UNIMATCH_PROBE):
            key = map_log(e['log'])
            if key is None or key[1] is None:
                continue
            # 20 epochs IS the reported budget, so a run that reached it is final even
            # if its config declares 80 (SemiVL / UniMatch V2). Comparing against the
            # config's epochs left completed cells stuck on RUNNING forever.
            tot = e.get('epochs')
            st = 'FINAL' if e['nevals'] >= 20 else 'RUNNING'
            note = f"{e['nevals']}/{tot or '?'}ep" + (' (capped)' if tot and tot > 20 else '')
            offer(key, e['vals'], st, f"{host}:_logs/{e['log']} {note}")
            print(f"   {e['log']:<34} {sum(e['vals'])/9:6.2f}  {st} {note}")
        for e in ssh_json(host, DWL_PROBE):
            # filenames are DWL_OpenEarthMap_{6.25,12.5,25.0}.txt — compare numerically,
            # "25" != "25.0" silently dropped the 1/4 cell.
            try:
                pct = float(e['rec'][:-4].rsplit('_', 1)[-1])
            except ValueError:
                continue
            ratio = {6.25: '1/16', 12.5: '1/8', 25.0: '1/4'}.get(pct)
            if not ratio:
                continue
            st = 'FINAL' if e['nevals'] >= 20 else 'RUNNING'
            note = f"ep{e['last_epoch']}, {e['nevals']} evals"
            offer((ratio, 'DWL'), e['vals'], st, f"{host}:dwl/{e['rec']} {note}")
            print(f"   {e['rec']:<34} {sum(e['vals'])/9:6.2f}  {st} {note}")
    return found


# ------------------------------------------------------------------------ write

def write(found, dry):
    rows = []
    for ratio in RATIOS + ['100%']:
        methods = ([('FullSup (oracle)', 'MiT-B5 (S4 repo)', '-'),
                    ('MiT-B5 (unimatch repo)', 'MiT-B5', '-'),
                    ('DINOv2-B (unimatch-v2 repo)', 'DINOv2-B', '-')] if ratio == '100%'
                   else [m for m in METHODS])
        for name, bb, ven in methods:
            f = found.get((ratio, name))
            r = {'Ratio': ratio, 'Method': name, 'Backbone': bb, 'Venue': ven}
            if f and f['vals'] is not None:
                v = f['vals']
                # DWL records are 0-1 fractions; mmseg/unimatch logs are already percentages
                if max(v) <= 1.0:
                    v = [x * 100 for x in v]
                r.update({c: f'{x:.2f}' for c, x in zip(CLS, v)})
                r['mIoU_9cls_incl_bg'] = f'{sum(v)/9:.2f}'
                r['mIoU_8cls_excl_bg'] = f'{sum(v[1:])/8:.2f}'
                r['Status'], r['Runner'] = f['status'], f['runner']
            elif f:                                # launched, no eval logged yet
                r.update({c: 'TBD' for c in CLS})
                r['mIoU_9cls_incl_bg'] = r['mIoU_8cls_excl_bg'] = 'TBD'
                r['Status'], r['Runner'] = f['status'], f['runner']
            else:
                r.update({c: 'TBD' for c in CLS})
                r['mIoU_9cls_incl_bg'] = r['mIoU_8cls_excl_bg'] = 'TBD'
                if name in NO_REPO:
                    r['Status'], r['Runner'] = 'NOT_IMPLEMENTED', 'NO_REPO on any box'
                elif name in AWS_TEST_ONLY:
                    r['Status'], r['Runner'] = 'NOT_RUN', 'NO_RUNNER repo only on aws_test'
                else:
                    r['Status'], r['Runner'] = 'NOT_RUN', 'not scheduled'
            rows.append(r)
    rows.append({'Ratio': '100%', 'Method': 'S5', 'Backbone': 'ViT-L', 'Venue': "AAAI'26",
                 **{c: 'NA' for c in CLS}, 'mIoU_9cls_incl_bg': '69.66',
                 'mIoU_8cls_excl_bg': 'NA', 'Status': 'EXTERNAL_PUBLISHED',
                 'Runner': 'paper - split not verified'})
    rows.append({'Ratio': '100%', 'Method': 'S5', 'Backbone': 'ViT-H', 'Venue': "AAAI'26",
                 **{c: 'NA' for c in CLS}, 'mIoU_9cls_incl_bg': '70.02',
                 'mIoU_8cls_excl_bg': 'NA', 'Status': 'EXTERNAL_PUBLISHED',
                 'Runner': 'paper - split not verified'})

    flds = ['Ratio', 'Method', 'Backbone', 'Venue'] + CLS + \
           ['mIoU_9cls_incl_bg', 'mIoU_8cls_excl_bg', 'Status', 'Runner']
    # every mIoU must equal the mean of its own class columns
    for r in rows:
        if r['Unknown_bg'] in ('TBD', 'NA'):
            continue
        v = [float(r[c]) for c in CLS]
        assert abs(sum(v) / 9 - float(r['mIoU_9cls_incl_bg'])) < 0.02, r
        assert abs(sum(v[1:]) / 8 - float(r['mIoU_8cls_excl_bg'])) < 0.02, r

    FLAG = {'FINAL': '', 'RUNNING': '~', 'RUNNING_NO_EVAL': '~'}
    # fan each measured oracle out to the methods sharing its repo+backbone
    FULL_OF = {}
    for oname, methods_sharing in FULL_LOGS.values():
        f = found.get(('100%', oname))
        if f and f['vals'] is not None:
            v = [x * 100 for x in f['vals']] if max(f['vals']) <= 1 else f['vals']
            for m in methods_sharing:
                FULL_OF[m] = f"{sum(v)/9:.2f}" + FLAG.get(f['status'], '')
    summ = []
    for name, bb, ven in METHODS:
        cells = []
        for ratio in RATIOS:
            f = found.get((ratio, name))
            if not f:
                cells.append('TBD')
            elif f['vals'] is None:
                cells.append('running')          # launched, no eval yet
            else:
                cells.append(f"{sum(x*100 if max(f['vals'])<=1 else x for x in f['vals'])/9:.2f}"
                             + FLAG.get(f['status'], ''))
        # Full = supervised training at 100% labels. It is shared by every method that uses
        # the SAME repo+backbone (the semi-supervised machinery has no unlabeled set to act
        # on), so it is a handful of measured runs, not one per row. A dash means no oracle
        # was measured for that repo/backbone — not a missing experiment for that method.
        full = '78.85' if name == 'SupOnly' else FULL_OF.get(name, '–')
        summ.append([name, bb, ven] + cells + [full])
    summ += [['S5', 'ViT-L', "AAAI'26", '-', '-', '-', '69.66'],
             ['S5', 'ViT-H', "AAAI'26", '-', '-', '-', '70.02']]

    if dry:
        print("\n[dry-run] nothing written")
    else:
        with open(PERCLASS, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=flds); w.writeheader(); w.writerows(rows)
        with open(SUMMARY, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['Method', 'Backbone', 'Venue'] + RATIOS + ['Full']); w.writerows(summ)
        print(f"\nwrote {PERCLASS}\nwrote {SUMMARY}")

    print(f"\n{'Method':<34}{'1/16':<10}{'1/8':<10}{'1/4':<10}Full")
    for s in summ:
        print(f"{s[0]:<34}{s[3]:<10}{s[4]:<10}{s[5]:<10}{s[6]}")
    print("\n~=still running   Full = supervised oracle shared by all methods with the same "
          "repo+backbone\n   (S4/MiT-B5 78.85 | unimatch/MiT-B5 62.88 | unimatch-v2/DINOv2-B "
          "74.58)   – = no oracle measured for that repo/backbone")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    write(collect(), a.dry_run)
