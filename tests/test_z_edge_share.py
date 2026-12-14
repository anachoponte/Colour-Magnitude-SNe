"""Checks for scripts/diag_z_edge_share.py helpers.   python tests/test_z_edge_share.py"""
import os, sys
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
from diag_z_edge_share import weighted_share, bootstrap_share, resolve_z_cap

PASS, FAIL = [], []
def check(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print(('  ok   ' if cond else '  FAIL ') + name + (('  -> ' + str(extra)) if extra else ''))

z = np.array([0.1, 0.5, 0.95, 0.99]); w = np.array([1., 1., 2., 4.])
check('weighted_share uses weights, not counts', abs(weighted_share(z, w, 0.9) - 6 / 8) < 1e-12)
check('weighted_share of none is 0', weighted_share(z, w, 2.0) == 0.0)
rng = np.random.default_rng(1)
zz = rng.uniform(0, 1, 5000); ww = np.ones(5000)
lo, hi = bootstrap_share(zz, ww, 0.9, n_boot=200)
check('bootstrap interval brackets the true share', lo < 0.1 < hi, f'[{lo:.3f},{hi:.3f}]')
check('bootstrap is deterministic (seed 0)',
      bootstrap_share(zz, ww, 0.9, n_boot=50) == bootstrap_share(zz, ww, 0.9, n_boot=50))
check('z_cap prefers manifest z_range',
      resolve_z_cap('a', 'salt3', {'z_range': {'a': [0, .7]}}, {}, {'z_range': (0, .9)}) == (0.7, 'manifest'))
check('z_cap falls back to pickle z_range',
      resolve_z_cap('a', 'salt3', {}, {}, {'z_range': (0, .9)}) == (0.9, 'pickle_z_range'))
check('z_cap falls back to redshift_limits',
      resolve_z_cap('a', 'salt3', {}, {}, {})[1] == 'redshift_limits')

print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
