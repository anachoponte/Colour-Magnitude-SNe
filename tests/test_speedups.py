"""Equivalence checks for the generator speed-ups (vectorised bandflux, cached
peak normalisation). Needs a real OpSim DB:

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db python tests/test_speedups.py

Exits non-zero if any check fails.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CMSNE_OPSIM_DB', os.path.expanduser('~/opsim_data/baseline_v5.3.5_10yrs.db'))

import numpy as np
import sncosmo
from cmsne import lightcurve as lc
from cmsne.multicolour import MultiColourGenerator
from _equivalence import run_generation, assert_equivalent

PASS, FAIL = [], []
def check(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print(('  ok   ' if cond else '  FAIL ') + name + (('  -> ' + str(extra)) if extra else ''))


def equivalence(source, n=200, seed=1):
    try:
        lc._VECTORISED = False
        legacy = run_generation(source, n, seed)
        lc._VECTORISED = True
        fast = run_generation(source, n, seed)
        assert_equivalent(legacy, fast)
        return True, f'{len(legacy[0])} events'
    except Exception as e:
        return False, repr(e)[:300]
    finally:
        lc._VECTORISED = True


for src in ('salt3', 'nugent-sn2p'):
    ok, msg = equivalence(src)
    check(f'speedup_equivalence_{src}: features and RNG state match legacy path', ok, msg)

# Cached peak normalisation vs sncosmo's set_source_peakabsmag.
try:
    gen = MultiColourGenerator('nugent-sn2p')
    worst = 0.0
    for z, M in [(0.05, -17.0), (0.2, -18.5), (0.5, -19.0), (0.8, -16.0), (1.1, -20.2)]:
        ref = sncosmo.Model(source='nugent-sn2p'); ref.set(z=z)
        ref.set_source_peakabsmag(M, 'lsstr', 'ab')
        new = sncosmo.Model(source='nugent-sn2p'); new.set(z=z)
        gen._set_cached_peakabsmag(new, M)
        worst = max(worst, abs(new.parameters[2] / ref.parameters[2] - 1))
    check('cached_peakabsmag_matches_sncosmo (5 z,M pairs, rtol 1e-10)', worst < 1e-10, f'worst rel diff {worst:.2e}')
except Exception as e:
    check('cached_peakabsmag_matches_sncosmo (5 z,M pairs, rtol 1e-10)', False, repr(e)[:300])

# Multi-parameter sources must NOT take the cached path.
try:
    ok = True; detail = []
    for name in ('salt2', 'salt3'):
        g = MultiColourGenerator(name)
        ref = sncosmo.Model(source=name); ref.set(z=0.3, x1=1.5, c=0.2)
        ref.set_source_peakabsmag(-19.0, 'lsstr', 'ab')
        new = sncosmo.Model(source=name); new.set(z=0.3, x1=1.5, c=0.2)
        g._set_cached_peakabsmag(new, -19.0)
        r = abs(new.parameters[2] / ref.parameters[2] - 1)
        ok = ok and r < 1e-12 and name not in MultiColourGenerator._PEAK0_CACHE
        detail.append(f'{name}: rel diff {r:.1e}')
    check('multi_parameter_source_not_cached (salt2/salt3 with x1,c != 0)', ok, '; '.join(detail))
except Exception as e:
    check('multi_parameter_source_not_cached (salt2/salt3 with x1,c != 0)', False, repr(e)[:300])

print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
