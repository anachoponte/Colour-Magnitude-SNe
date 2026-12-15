"""Checks for scripts/compare_presets.py on small synthetic pickles.   python tests/test_compare_presets.py"""
import json, os, pickle, sys, tempfile
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
import compare_presets as cp

PASS, FAIL = [], []
def check(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print(('  ok   ' if cond else '  FAIL ') + name + (('  -> ' + str(extra)) if extra else ''))

rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()


def make_preset(root, preset, scale, with_rank):
    d = os.path.join(root, preset)
    os.makedirs(d)
    for name in cp.CLASS_NAMES:
        n = 400
        z = rng.uniform(0.0, 1.0, n)
        w = np.where(z > 0.9, 4.0, 1.0) * scale / n * 100
        ev = [{'z': float(a), 'weight': float(b)} for a, b in zip(z, w)]
        pickle.dump({'class': name, 'n_attempted': 5000, 'z_range': (0.0, 1.0), 'events': ev},
                    open(os.path.join(d, name + '.pkl'), 'wb'))
        json.dump({'annual_detection_rate': float(w.sum()), 'n_attempted': 5000},
                  open(os.path.join(d, name + '.summary.json'), 'w'))
    json.dump({'opsim_db': '/x/db', 'git_commit': 'abc', 'n_per_class': 5000, 'preset': preset},
              open(os.path.join(d, 'manifest.json'), 'w'))
    if with_rank:
        os.makedirs(os.path.join(d, 'rank'))
        ops = {'10% FPR (Standard Broker)': dict(annual_tp=8., annual_fp=10., purity_pct=44.4, n_tp=50,
                                                 tp_ess=20., fp_ess=30., resolvable=True, thin_sample=False),
               '1% FPR (Low Contamination)': dict(annual_tp=5., annual_fp=1., purity_pct=83.3, n_tp=30,
                                                  tp_ess=12., fp_ess=11., resolvable=True, thin_sample=False),
               '0.1% FPR (Strict Filter)': dict(annual_tp=2., annual_fp=0.1, purity_pct=95.2, n_tp=9,
                                                tp_ess=5., fp_ess=4., resolvable=True, thin_sample=True)}
        ep = {'operating_points': ops, 'annual_tp_total': 10., 'annual_fp_total': 100.}
        json.dump({'signal_label': 'lensed Ia', 'by_decision_epoch': {'0d': {}, '60d': ep}},
                  open(os.path.join(d, 'rank', 'rank_candidates.json'), 'w'))


make_preset(tmp, 'legacy', 1.0, True)
make_preset(tmp, 'v19_base', 2.0, False)

w = np.ones(2000) * 0.5
r, lo, hi, sd = cp.bootstrap_rate(w, n_boot=300)
check('rate is the weight sum', abs(r - 1000.0) < 1e-9)
check('rate interval brackets the sum', lo < r < hi, f'[{lo:.1f},{hi:.1f}]')
exp_sd = np.sqrt(np.sum(w ** 2))
check('Poisson bootstrap sd ~ sqrt(sum w^2)', abs(sd - exp_sd) / exp_sd < 0.15, sd)
check('bootstrap deterministic', cp.bootstrap_rate(w, 50) == cp.bootstrap_rate(w, 50))
check('empty weights give zero rate', cp.bootstrap_rate(np.array([]), 10)[0] == 0.0)

leg = cp.analyse_preset('legacy', os.path.join(tmp, 'legacy'), n_boot=100)
v19 = cp.analyse_preset('v19_base', os.path.join(tmp, 'v19_base'), n_boot=100)
c = leg['classes']['lensed_Ia']
ref = json.load(open(os.path.join(tmp, 'legacy', 'lensed_Ia.summary.json')))['annual_detection_rate']
check('all 10 classes analysed', len(leg['classes']) == 10 and not leg['missing_classes'])
check('rate matches summary', abs(c['annual_rate'] - ref) < 1e-9)
check('v19 (2x weights) rate ~2x legacy', 1.5 < v19['classes']['lensed_Ia']['annual_rate'] / c['annual_rate'] < 2.7)
check('z_cap from pickle z_range', c['z_cap'] == 1.0 and c['z_cap_source'] == 'pickle_z_range')
zq = c['z_quantiles']
check('weighted z quantiles ordered', zq['0.5'] < zq['0.9'] < zq['0.99'])
check('top10 share is rate-weighted (not the raw 10% count)',
      0.2 < c['share_top10pct']['share'] < 0.45, c['share_top10pct']['share'])
check('manifest provenance kept', leg['opsim_db'] == '/x/db' and leg['git_commit'] == 'abc')

rk = leg['rank']['lensed_ia']
check('rank read at last epoch', rk['epoch'] == '60d')
check('TPR = annual_tp / annual_tp_total', abs(rk['points']['10%']['tpr'] - 0.8) < 1e-12)
check('FPR = annual_fp / annual_fp_total', abs(rk['points']['1%']['fpr'] - 0.01) < 1e-12)
check('purity and thin flag carried',
      rk['points']['0.1%']['thin_sample'] and rk['points']['1%']['purity_pct'] == 83.3)
check('preset without rank dir has empty rank', v19['rank'] == {})
check('missing targets omitted', set(leg['rank']) == {'lensed_ia'})

b = cp.brute15_consistency(leg, os.path.join(tmp, 'legacy'))
check('legacy vs identical brute15 has ratio 1', all(abs(v['ratio'] - 1) < 1e-12 for v in b.values()))

out = os.path.join(tmp, 'out')
md = cp.write_outputs([leg, v19], out, b)
files = sorted(os.listdir(out))
check('one json per preset + combined table',
      files == ['legacy.json', 'sensitivity_table.csv', 'sensitivity_table.md', 'v19_base.json'], files)
check('table lists both presets', 'legacy' in md and 'v19_base' in md and 'paper_per_yr' in md)
check('rank table in markdown', 'FPR_budget' in md)
check('preset json round-trips',
      json.load(open(os.path.join(out, 'legacy.json')))['classes']['lensed_sn2n']['n'] == 400)

print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    sys.exit(1)
