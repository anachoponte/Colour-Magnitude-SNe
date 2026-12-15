"""Checks for the named configuration presets (Task 7) in scripts/run_dual_schema.py.

Needs a real OpSim DB (for the golden-identity checks):

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db conda run -n cmsne-env python tests/test_presets.py

Exits non-zero if any check fails.
"""
import os, sys, json
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CMSNE_OPSIM_DB', os.path.expanduser('~/opsim_data/baseline_v5.3.5_10yrs.db'))

PASS, FAIL = [], []
def check(name, cond, extra=''):
    (PASS if cond else FAIL).append(name)
    print(('  ok   ' if cond else '  FAIL ') + name + (('  -> ' + str(extra)) if extra else ''))

def guarded(name, fn):
    """Run ``fn() -> (ok, detail)``; an exception is a failed check."""
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, repr(e)[:300]
    check(name, ok, detail)

import run_dual_schema as rds

def cfg(*argv):
    return rds.resolve_config(rds.build_parser().parse_args(list(argv)))

KEYS = ('template_set', 'z_range_mode', 'z_cap', 'igm', 'host_dust', 'iin_model')
R14 = 'r14_vincenzi21'
EXPECT = {                         # template_set, z_range_mode, igm, host_dust, iin_model
    'legacy':        ('nugent', 'rband',      False, None, 'bb'),
    'nugent_ext':    ('nugent', 'detectable', True,  R14,  'bb'),
    'v19_base':      ('v19',    'detectable', True,  R14,  'bb'),
    'v19_base_supp': ('v19',    'detectable', True,  R14,  'bb_supp'),
    'v19_iin':       ('v19',    'detectable', True,  R14,  'v19'),
    'v19_raw':       ('v19_raw', 'detectable', True, None,  'bb'),
}

def t_resolution():
    ok, det = True, []
    for p, (ts, zm, igm, hd, iin) in EXPECT.items():
        c = cfg('--preset', p)
        want = dict(template_set=ts, z_range_mode=zm, z_cap=None, igm=igm, host_dust=hd, iin_model=iin)
        if {k: c[k] for k in KEYS} != want:
            ok = False; det.append(f'{p}: {c}')
    # flags override the preset (including turning things off / None)
    c = cfg('--preset', 'v19_base', '--z-cap', '1.5', '--no-igm', '--host-dust', 'none',
            '--iin-model', 'bb_supp', '--z-range-mode', 'rband', '--template-set', 'v19_raw')
    want = dict(template_set='v19_raw', z_range_mode='rband', z_cap=1.5, igm=False,
                host_dust=None, iin_model='bb_supp')
    if {k: c[k] for k in KEYS} != want:
        ok = False; det.append(f'override: {c}')
    c = cfg('--preset', 'legacy', '--igm', '--host-dust', 'h98_vincenzi21')
    ok = ok and c['igm'] is True and c['host_dust'] == 'h98_vincenzi21' and c['z_range_mode'] == 'rband'
    # flags without a preset
    c = cfg('--template-set', 'v19', '--z-cap', '2.0')
    ok = ok and c['template_set'] == 'v19' and c['z_cap'] == 2.0 and c['igm'] is False
    bad = False
    try:
        cfg('--preset', 'nope')
    except SystemExit:
        bad = True
    ok = ok and bad
    return ok, '; '.join(det) or '6 presets, overrides, unknown preset rejected'
guarded('test_preset_resolution', t_resolution)

def t_legacy_equals_default():
    a, b = cfg('--preset', 'legacy'), cfg()
    exp = dict(template_set='nugent', z_range_mode='rband', z_cap=None, igm=False,
               host_dust=None, iin_model='bb')
    return (a == b and {k: b[k] for k in KEYS} == exp), f'{a} vs {b}'
guarded('test_preset_legacy_config_equals_no_preset', t_legacy_equals_default)

def t_golden():
    from _equivalence import assert_matches_golden
    from make_golden import CASES, run_case
    ok, det = True, []
    for label, c in (('--preset legacy', cfg('--preset', 'legacy')), ('no preset', cfg())):
        kw = {k: c[k] for k in ('igm', 'host_dust', 'template_set', 'iin_model')}
        for name, kind, src, n, seed in CASES:
            feats, state = run_case(kind, src, n, seed, **kw)
            try:
                assert_matches_golden(name, feats, state)
            except AssertionError as e:
                ok = False; det.append(f'{label} {name}: {str(e)[:120]}')
    return ok, '; '.join(det) or '4 cases x (legacy, none) match tests/fixtures/golden_cf79e32.pkl'
guarded('test_preset_legacy_identical', t_golden)

def t_manifest():
    import sncosmo
    from cmsne.config import MY_OPSIM_DB
    args = rds.build_parser().parse_args(['--preset', 'v19_base_supp', '--z-cap', '1.2'])
    m = rds.build_manifest(args, 'STAMP')
    ok = (m['preset'] == 'v19_base_supp' and m['config']['iin_model'] == 'bb_supp'
          and m['config']['z_cap'] == 1.2 and m['config']['host_dust'] == R14
          and m['sncosmo_version'] == sncosmo.__version__ and m['opsim_db'] == MY_OPSIM_DB
          and m['git_commit'] == rds._git_commit() and m['started_utc'] == 'STAMP')
    m0 = rds.build_manifest(rds.build_parser().parse_args([]), 'S')
    ok = ok and m0['preset'] is None and m0['config']['template_set'] == 'nugent'
    json.dumps(m)
    return ok, f"{m['preset']} {m['sncosmo_version']} {m['opsim_db']}"
guarded('test_preset_manifest_fields', t_manifest)

def t_validation():
    bad = {
        'host_dust typo': ['--host-dust', 'r14_typo'],
        'template_set': None,
        'iin_model nugent': ['--template-set', 'nugent', '--iin-model', 'v19'],
        'z_cap 0': ['--z-cap', '0'],
        'z_cap neg': ['--z-cap', '-1'],
        'mu_tilt neg': ['--mu-tilt', '-0.5'],
    }
    ok, det = True, []
    for label, argv in bad.items():
        if argv is None:
            continue
        try:
            cfg(*argv); ok = False; det.append(f'{label}: no error')
        except ValueError:
            pass
    # values argparse cannot reject: set directly on a namespace
    import argparse
    for label, kw in (('template_set', dict(template_set='v20')), ('iin_model', dict(iin_model='xx')),
                      ('z_range_mode', dict(z_range_mode='foo'))):
        ns = rds.build_parser().parse_args([])
        for k, v in kw.items():
            setattr(ns, k, v)
        try:
            rds.resolve_config(ns); ok = False; det.append(f'{label}: no error')
        except ValueError:
            pass
    for p in rds.PRESETS:                       # every preset and a tilted one stay valid
        cfg('--preset', p)
    cfg('--preset', 'v19_base', '--mu-tilt', '1', '--z-cap', '3', '--host-dust', 'none')
    return ok, '; '.join(det) or 'invalid values raise ValueError; all presets valid'
guarded('test_resolve_config_validates', t_validation)

def t_failed_classes_exit():
    import tempfile
    orig = rds.run_class
    def boom(*a, **k):
        raise RuntimeError('boom')
    rds.run_class = boom
    old_argv = sys.argv
    sys.argv = ['x', '--n', '10', '--class-index', '0', '--out', tempfile.mkdtemp()]
    code = None
    import io, contextlib
    buf = io.StringIO()
    try:
        try:
            with contextlib.redirect_stdout(buf):
                rds.main()
        except SystemExit as e:
            code = e.code
    finally:
        rds.run_class = orig; sys.argv = old_argv
    out = buf.getvalue()
    has_tb = 'Traceback (most recent call last)' in out and 'RuntimeError: boom' in out
    return (code not in (None, 0)) and has_tb, f'exit code {code}, traceback printed: {has_tb}'
guarded('test_main_exits_nonzero_on_failed_class', t_failed_classes_exit)

def t_cap_rule_weighted():
    import numpy as np
    import smoke_presets as sp
    name = rds.CLASSES[0]['name']
    rng = np.random.RandomState(0)
    # 995 light events at z<1 plus 5 events at z=3.4 carrying half the rate: a cap of 3.0 fails the
    # 1% tolerance although only 0.5% of the EVENTS lie above it (an unweighted rule would accept it)
    z = np.concatenate([rng.uniform(0.1, 0.9, 995), np.full(5, 3.4)])
    w = np.concatenate([np.full(995, 1.0), np.full(5, 995.0 / 5)])
    row = dict(cls=name, preset='v19_base', mu_tilt=0.0, max_z=float(z.max()), z_range=[0.0, 3.54],
               ess=50.0, n_attempted=2000, attempted_z=list(z), detected_z=list(z), detected_w=list(w))
    tilt = dict(row, mu_tilt=1.0, detected_z=list(z[:995]), detected_w=list(w[:995]), max_z=0.9)
    cap = sp.propose_caps([row, tilt])[name]
    sh = sp.share_above(z, w, 3.0)
    ok = (abs(sh - 0.5) < 1e-9 and cap['proposed_cap'] == 3.54 and cap['tolerance'] == 0.01
          and cap['n_sources'] == 2 and 'v19_base@a=1' in cap['weighted_q99_z']
          and cap['weighted_q99_z_max_over_sources'] > 3.0)
    # light tail only: a small cap passes, and the support check flags a cap below the unweighted max
    w2 = np.concatenate([np.full(995, 1.0), np.full(5, 1e-4)])
    c2 = sp.propose_caps([dict(row, detected_w=list(w2))])[name]
    ok = ok and c2['proposed_cap'] == 1.0 and c2['support_check']['cap_below_max_detected_z'] is True
    return ok, f'share above 3.0 = {sh:.3f}; caps {cap["proposed_cap"]}, {c2["proposed_cap"]}'
guarded('test_cap_rule_is_rate_weighted', t_cap_rule_weighted)

print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
if FAIL:
    print('FAILED:', FAIL)
    sys.exit(1)
