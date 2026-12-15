"""Template-sensitivity comparison across population-model presets (Task 10).

Input: a sensitivity run dir holding one sub-directory per preset (written by
scripts/run_sensitivity_bluebear.sh), each with <class>.pkl / <class>.summary.json and, once
scripts/rank_sensitivity_bluebear.sh has run, a rank/ sub-directory of rank_candidates*.json.

Per preset it reports, per class:
  * annual detection rate (sum of the detected events' rate weights) with a 68% bootstrap
    interval. The bootstrap is over ATTEMPTS: each detected event is redrawn Poisson(1) times
    (the n_attempted -> infinity limit of resampling attempts with replacement), so the
    interval includes the "which attempts were detected" noise, not just weight scatter;
  * rate-weighted z quantiles 0.5 / 0.9 / 0.99 (importance_sampling.weighted_quantile);
  * rate-weighted top-10% z-edge share (z > 0.9 z_cap) with a 68% interval, as in
    scripts/diag_z_edge_share.py;
  * n, ESS.
and, per target, the TPR at the 10 / 1 / 0.1 % FPR operating points plus purity, read from the
rank_candidates JSON at the reference epoch. TPR = annual_tp / annual_tp_total of the validation
split (both rate-weighted).

Writes <out-dir>/<preset>.json for each preset and a combined sensitivity_table.md / .csv.
With --brute15-dir, also checks that preset 'legacy' reproduces that run's annual rates within
Monte Carlo error. The paper's lensed_sn2n rate (~70/yr) is tabulated next to every preset.

    python scripts/compare_presets.py --run-dir results/sens_64909327 --out-dir docs/figures/population_model/sensitivity
"""
import argparse, csv, json, os, pickle, sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, '..'))

from cmsne.importance_sampling import effective_sample_size, weighted_quantile
from diag_z_edge_share import weighted_share, bootstrap_share, resolve_z_cap, QUANTILES

PRESET_ORDER = ('legacy', 'nugent_ext', 'v19_base', 'v19_base_supp', 'v19_iin', 'v19_raw')
CLASS_NAMES = ('lensed_Ia', 'unlensed_Ia', 'unlensed_sn1bc', 'lensed_sn1bc', 'unlensed_sn2l',
               'lensed_sn2l', 'unlensed_sn2n', 'lensed_sn2n', 'unlensed_sn2p', 'lensed_sn2p')
TARGETS = {'lensed_ia': '', 'all_lensed': '_alllensed', 'lensed_sn1bc': '_snibc',
           'lensed_sn2l': '_sn2l', 'lensed_sn2n': '_sn2n', 'lensed_sn2p': '_sn2p'}
OP_KEYS = (('10%', '10% FPR'), ('1%', '1% FPR'), ('0.1%', '0.1% FPR'))
PAPER_SN2N_RATE = 70.0   # lensed SN IIn per year, Ponte Perez et al. (approximate)
N_BOOT = 1000


def bootstrap_rate(w, n_boot=N_BOOT, seed=0, level=0.68):
    """(rate, lo, hi, sd): rate = sum(w); interval from a Poisson(1)-count-per-event bootstrap."""
    w = np.asarray(w, float)
    if w.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    vals = np.array([float(np.dot(w, rng.poisson(1.0, w.size))) for _ in range(n_boot)])
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(vals, [a, 100 - a])
    return float(w.sum()), float(lo), float(hi), float(vals.std())


def analyse_class(name, manifest, summary, pkl, n_boot=N_BOOT):
    """Per-class record from one pickle (events with 'z' and 'weight')."""
    z = np.array([e['z'] for e in pkl['events']], float)
    w = np.array([e['weight'] for e in pkl['events']], float)
    rate, lo, hi, sd = bootstrap_rate(w, n_boot)
    z_cap, cap_src = resolve_z_cap(name, None, manifest, summary, pkl)
    out = {'class': name, 'n': int(z.size), 'n_attempted': pkl.get('n_attempted'),
           'ess': float(effective_sample_size(w)) if w.size else 0.0,
           'annual_rate': rate, 'annual_rate_ci68': [lo, hi], 'annual_rate_sd': sd,
           'z_cap': z_cap, 'z_cap_source': cap_src}
    if w.size:
        out['z_quantiles'] = {f'{q:g}': float(weighted_quantile(z, w, q)) for q in QUANTILES}
        thr = 0.9 * z_cap
        out['share_top10pct'] = {'threshold_z': float(thr), 'share': weighted_share(z, w, thr),
                                 'ci68': list(bootstrap_share(z, w, thr, n_boot=n_boot))}
    else:
        out['z_quantiles'] = {f'{q:g}': None for q in QUANTILES}
        out['share_top10pct'] = None
    return out


def read_rank(rank_dir):
    """{target: {'epoch', 'points': {'10%': {tpr, fpr, purity_pct, ...}}}} at the reference
    (last) epoch of each rank_candidates*.json; targets whose file is missing are omitted."""
    res = {}
    for target, suffix in TARGETS.items():
        path = os.path.join(rank_dir, f'rank_candidates{suffix}.json')
        if not os.path.exists(path):
            continue
        with open(path) as f:
            by_epoch = json.load(f)['by_decision_epoch']
        epoch = list(by_epoch)[-1]
        e = by_epoch[epoch]
        pts = {}
        for short, prefix in OP_KEYS:
            op = next((v for k, v in e['operating_points'].items() if k.startswith(prefix)), None)
            if op is None:
                continue
            tp_tot, fp_tot = e['annual_tp_total'], e['annual_fp_total']
            pts[short] = {'tpr': op['annual_tp'] / tp_tot if tp_tot > 0 else None,
                          'fpr': op['annual_fp'] / fp_tot if fp_tot > 0 else None,
                          'purity_pct': op['purity_pct'], 'annual_tp': op['annual_tp'],
                          'annual_fp': op['annual_fp'], 'n_tp': op['n_tp'], 'tp_ess': op['tp_ess'],
                          'fp_ess': op['fp_ess'], 'resolvable': op['resolvable'],
                          'thin_sample': op['thin_sample']}
        res[target] = {'epoch': epoch, 'points': pts}
    return res


def analyse_preset(preset, data_dir, n_boot=N_BOOT):
    """Full record for one preset directory."""
    mpath = os.path.join(data_dir, 'manifest.json')
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    classes = {}
    for name in CLASS_NAMES:
        ppath = os.path.join(data_dir, f'{name}.pkl')
        if not os.path.exists(ppath):
            continue
        spath = os.path.join(data_dir, f'{name}.summary.json')
        summary = json.load(open(spath)) if os.path.exists(spath) else {}
        with open(ppath, 'rb') as f:
            pkl = pickle.load(f)
        classes[name] = analyse_class(name, manifest, summary, pkl, n_boot)
        del pkl
    rdir = os.path.join(data_dir, 'rank')
    return {'preset': preset, 'data_dir': data_dir, 'opsim_db': manifest.get('opsim_db'),
            'git_commit': manifest.get('git_commit'), 'config': manifest.get('config'),
            'n_per_class': manifest.get('n_per_class'),
            'missing_classes': [c for c in CLASS_NAMES if c not in classes],
            'classes': classes, 'rank': read_rank(rdir) if os.path.isdir(rdir) else {}}


def brute15_consistency(legacy, brute_dir):
    """Per class: legacy rate vs brute15 summary rate. z uses the legacy bootstrap sd only
    (brute15's own MC error is not recorded), so |z| < 2 is a lenient criterion."""
    out = {}
    for name, rec in legacy['classes'].items():
        p = os.path.join(brute_dir, f'{name}.summary.json')
        if not os.path.exists(p):
            continue
        ref = float(json.load(open(p))['annual_detection_rate'])
        sd = rec['annual_rate_sd']
        out[name] = {'legacy': rec['annual_rate'], 'brute15': ref,
                     'ratio': rec['annual_rate'] / ref if ref else None,
                     'z': (rec['annual_rate'] - ref) / sd if sd > 0 else None}
    return out


def _f(x, fmt='%.3g'):
    return '-' if x is None else fmt % x


def build_table(results):
    """(header, rows): one row per preset x class."""
    header = ['preset', 'class', 'n', 'ess', 'rate_per_yr', 'ci68_lo', 'ci68_hi',
              'z50', 'z90', 'z99', 'top10_share']
    rows = []
    for p in results:
        for name in CLASS_NAMES:
            r = p['classes'].get(name)
            if r is None:
                continue
            zq, sh = r['z_quantiles'], r['share_top10pct']
            rows.append([p['preset'], name, r['n'], _f(r['ess'], '%.0f'), _f(r['annual_rate']),
                         _f(r['annual_rate_ci68'][0]), _f(r['annual_rate_ci68'][1]),
                         _f(zq['0.5']), _f(zq['0.9']), _f(zq['0.99']),
                         _f(sh['share'] if sh else None, '%.4f')])
    return header, rows


def build_rank_table(results):
    header = ['preset', 'target', 'epoch', 'FPR_budget', 'TPR', 'purity_pct', 'tp_ess', 'thin']
    rows = []
    for p in results:
        for target, rec in p['rank'].items():
            for short, pt in rec['points'].items():
                rows.append([p['preset'], target, rec['epoch'], short, _f(pt['tpr'], '%.4f'),
                             _f(pt['purity_pct'], '%.2f'), _f(pt['tp_ess'], '%.1f'),
                             'thin' if pt['thin_sample'] else ''])
    return header, rows


def sn2n_vs_paper(results):
    rows = []
    for p in results:
        r = p['classes'].get('lensed_sn2n')
        if r:
            rows.append([p['preset'], _f(r['annual_rate']), _f(r['annual_rate_ci68'][0]),
                         _f(r['annual_rate_ci68'][1]), '%.0f' % PAPER_SN2N_RATE,
                         _f(r['annual_rate'] / PAPER_SN2N_RATE, '%.2f')])
    return (['preset', 'lensed_sn2n_per_yr', 'ci68_lo', 'ci68_hi', 'paper_per_yr', 'ratio_to_paper'],
            rows)


def _md(header, rows):
    s = '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n'
    return s + ''.join('| ' + ' | '.join(str(c) for c in r) + ' |\n' for r in rows)


def write_outputs(results, out_dir, brute=None):
    """Write <preset>.json per preset plus sensitivity_table.csv/.md; return the markdown."""
    os.makedirs(out_dir, exist_ok=True)
    for p in results:
        with open(os.path.join(out_dir, f"{p['preset']}.json"), 'w') as f:
            json.dump(p, f, indent=2)
    h, rows = build_table(results)
    with open(os.path.join(out_dir, 'sensitivity_table.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(h)
        w.writerows(rows)
    parts = ['## Annual rates, z distribution, top-10% z-edge share\n\n', _md(h, rows)]
    h2, r2 = sn2n_vs_paper(results)
    parts += ['\n## lensed_sn2n vs paper\n\n', _md(h2, r2)]
    h3, r3 = build_rank_table(results)
    if r3:
        parts += ['\n## TPR / purity at fixed FPR (rank_candidates, reference epoch)\n\n', _md(h3, r3)]
    if brute:
        parts += ['\n## legacy vs brute15 annual rates\n\n',
                  _md(['class', 'legacy', 'brute15', 'ratio', 'z'],
                      [[c, _f(v['legacy']), _f(v['brute15']), _f(v['ratio'], '%.3f'),
                        _f(v['z'], '%.2f')] for c, v in brute.items()])]
    text = ''.join(parts)
    with open(os.path.join(out_dir, 'sensitivity_table.md'), 'w') as f:
        f.write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True, help='dir with one sub-directory per preset')
    ap.add_argument('--out-dir', default='docs/figures/population_model/sensitivity')
    ap.add_argument('--presets', nargs='*', default=None)
    ap.add_argument('--brute15-dir', default=None)
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    args = ap.parse_args()
    presets = args.presets or [p for p in PRESET_ORDER
                               if os.path.isdir(os.path.join(args.run_dir, p))]
    results = [analyse_preset(p, os.path.join(args.run_dir, p), args.n_boot) for p in presets]
    brute = None
    if args.brute15_dir:
        leg = next((r for r in results if r['preset'] == 'legacy'), None)
        brute = brute15_consistency(leg, args.brute15_dir) if leg else None
    print(write_outputs(results, args.out_dir, brute))


if __name__ == '__main__':
    main()
