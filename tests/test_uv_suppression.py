"""Checks for the IIn UV-suppression bracket (Task 6).

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db python tests/test_uv_suppression.py

Exits non-zero if any check fails. The slow smoke-ratio check (2000 attempts x 2) is
skipped unless CMSNE_SMOKE=1.
"""
import os, sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CMSNE_OPSIM_DB', os.path.expanduser('~/opsim_data/baseline_v5.3.5_10yrs.db'))

import numpy as np
import sncosmo

PASS, FAIL = [], []
def check(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print(('  ok   ' if cond else '  FAIL ') + name + (('  -> ' + str(extra)) if extra else ''))

def guarded(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, repr(e)[:300]
    check(name, ok, detail)


def t_flux_ratio():
    from cmsne.uv_suppression import UVSuppressedSource, LAWS, FIDUCIAL_LAW
    base = sncosmo.get_source('nugent-sn2n')
    ok, det = FIDUCIAL_LAW in LAWS, []
    for law, p in LAWS.items():
        s = UVSuppressedSource(base, law)
        ok = ok and list(s.param_names) == ['amplitude'] and s.name != base.name
        ok = ok and s.minwave() == base.minwave() and s.maxwave() == base.maxwave()
        ok = ok and s.minphase() == base.minphase() and s.maxphase() == base.maxphase()
        ph = np.array([-5., 0., 10., 40.])
        w = np.concatenate([np.linspace(base.minwave(), p['lam0'] - 1, 40),
                            np.linspace(p['lam0'], base.maxwave(), 40)])
        ph = ph[(ph >= base.minphase()) & (ph <= base.maxphase())]
        f0, f1 = base._flux(ph, w), s._flux(ph, w)
        S = (w / p['lam0']) ** p['beta']
        want = np.where(w < p['lam0'], S, 1.0)
        good = np.allclose(f1, f0 * want[None, :], rtol=1e-12, atol=0)
        good = good and np.all(want <= 1.0) and np.all(f1[:, w >= p['lam0']] == f0[:, w >= p['lam0']])
        ok = ok and good and np.all(want[w < p['lam0']] < 1.0)
        det.append(law)
    # amplitude scales; model copy is independent of the base
    s = UVSuppressedSource(base, FIDUCIAL_LAW)
    m = sncosmo.Model(source=s); m.set(z=0.0, amplitude=3.0)
    m2 = sncosmo.Model(source=s)
    ok = ok and abs(m.flux(0., np.array([5000.]))[0] / (3.0 * s._flux(np.array([0.]), np.array([5000.]))[0, 0]) - 1) < 1e-12
    ok = ok and s.parameters[0] == 1.0 and m2.parameters[2] == 1.0
    return ok, '%d laws' % len(det)
guarded('test_uv_suppressed_source_flux_ratio', t_flux_ratio)


def t_r_norm():
    from cmsne.uv_suppression import UVSuppressedSource, LAWS
    base = sncosmo.get_source('nugent-sn2n')
    ok, det = True, []
    for law in LAWS:
        s = UVSuppressedSource(base, law)
        m0, m1 = sncosmo.Model(source=base), sncosmo.Model(source=s)
        for m in (m0, m1):
            m.set(z=0.05); m.set_source_peakabsmag(-18.0, 'lsstr', 'ab')
        d = abs(m0.bandmag('lsstr', 'ab', 0.0) - m1.bandmag('lsstr', 'ab', 0.0))
        d2 = abs(m0.get('amplitude') / m1.get('amplitude') - 1.0)
        # observer-frame r at z=0.05 sees rest 5900 A+: redward of every cutoff (<=3600 A)
        ok = ok and d < 1e-6 and d2 < 1e-6
        det.append('%s %.1e' % (law, d))
    return ok, '; '.join(det)
guarded('test_uv_suppression_preserves_r_normalisation', t_r_norm)


def t_name_cache():
    from cmsne.templates import load_source
    from cmsne.multicolour import MultiColourGenerator
    s = load_source('nugent-sn2n-uvsupp-yan18_b1.0_l2800')
    ok = type(s).__name__ == 'UVSuppressedSource' and s.beta == 1.0 and s.lam0 == 2800.0
    g = MultiColourGenerator('nugent-sn2n', template_set='v19', iin_model='bb_supp')
    m = sncosmo.Model(source=g._sources[s.name]); m.set(z=0.1)
    g._set_cached_peakabsmag(m, -18.0)
    a = m.get('amplitude')
    m2 = sncosmo.Model(source=g._sources[s.name]); m2.set(z=0.1)
    m2.set_source_peakabsmag(-18.0, 'lsstr', 'ab')
    ok = ok and abs(a / m2.get('amplitude') - 1) < 1e-9
    key_names = {k[0] for k in MultiColourGenerator._PEAK0_CACHE}
    ok = ok and s.name in key_names and 'nugent-sn2n' not in key_names - {s.name} | set()
    return ok, sorted(key_names)
guarded('test_uv_suppressed_peak_cache_distinct', t_name_cache)


def t_iin_model_selection():
    from cmsne.templates import TemplateLibrary, IIN_MODELS
    ok = sorted(IIN_MODELS) == ['bb', 'bb_supp', 'v19']
    v = TemplateLibrary('v19', iin_model='v19')
    ok = ok and len(v.sources('sn2n')) == 6 and all(s.startswith('v19-') for s in v.sources('sn2n'))
    b = TemplateLibrary('v19', iin_model='bb')
    ok = ok and b.sources('sn2n') == ['nugent-sn2n'] and not b.is_multi('sn2n')
    sp = TemplateLibrary('v19_raw', iin_model='bb_supp')
    ok = ok and sp.sources('sn2n') == ['nugent-sn2n-uvsupp-yan18_b1.0_l2800']
    np.random.seed(5); st = np.random.get_state()[1].copy()
    sp.draw('sn2n'); ok = ok and np.array_equal(st, np.random.get_state()[1])   # no RNG draw
    ok = ok and TemplateLibrary('v19').sources('sn2n') == ['nugent-sn2n']       # default bb
    n = TemplateLibrary('nugent')
    ok = ok and n.sources('sn2n') == ['nugent-sn2n']
    try:
        TemplateLibrary('nugent', iin_model='bb_supp'); rejected = False
    except ValueError:
        rejected = True
    try:
        TemplateLibrary('v19', iin_model='nope'); bad = False
    except ValueError:
        bad = True
    return ok and rejected and bad, 'nugent + non-default iin_model rejected'
guarded('test_iin_model_selection', t_iin_model_selection)


def t_plumbing():
    import inspect
    import run_dual_schema as rds
    from cmsne.trajectory import DualSchemaGenerator, TrajectoryGenerator
    from cmsne.multicolour import MultiColourGenerator
    ok = True
    for f in (rds.run_class, rds.class_z_range, DualSchemaGenerator.__init__,
              TrajectoryGenerator.__init__, MultiColourGenerator.__init__):
        ok = ok and 'iin_model' in inspect.signature(f).parameters
    src = open(os.path.join(_ROOT, 'scripts', 'run_dual_schema.py')).read()
    ok = ok and "'--iin-model'" in src and "'config': resolve_config(args)" in src
    return ok, 'CLI flag, manifest key, signatures'
guarded('test_iin_model_plumbing', t_plumbing)


def t_smoke_ratio():
    if os.environ.get('CMSNE_SMOKE') != '1':
        return True, 'skipped (set CMSNE_SMOKE=1)'
    import run_dual_schema as rds
    out = {}
    for model in ('bb', 'bb_supp'):
        cls = next(c for c in rds.CLASSES if c['name'] == 'lensed_sn2n')
        pop, zr, _ = rds.run_class(cls, 2000, 77, template_set='v19', iin_model=model)
        out[model] = float(np.sum([e['weight'] for e in pop]))
    r = out['bb_supp'] / out['bb']
    print('    smoke rates', out, 'ratio', r)
    return 0.4 <= r <= 1.0, 'ratio %.3f' % r
guarded('test_uv_suppression_smoke_rate_ratio', t_smoke_ratio)


print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
