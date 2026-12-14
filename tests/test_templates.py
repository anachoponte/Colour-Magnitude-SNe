"""Checks for the per-event template library (Task 5: V19 templates).

Needs a real OpSim DB (for the generator checks) and the V19 sources, which
sncosmo downloads on first use:

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db python tests/test_templates.py

Exits non-zero if any check fails.
"""
import os, sys, subprocess, tempfile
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
    """Run ``fn() -> (ok, detail)``; an exception is a failed check."""
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, repr(e)[:300]
    check(name, ok, detail)


EXPECTED_COUNTS = {'SN II': 23, 'SN IIb': 12, 'SN Ib': 12, 'SN Ic': 7, 'SN Ic-BL': 6, 'SN IIn': 6}


# ---- registry counts -------------------------------------------------------------
def t_counts():
    from cmsne.templates import TemplateLibrary
    ok, det = True, []
    for name, corr in (('v19', True), ('v19_raw', False)):
        lib = TemplateLibrary(name)
        counts = lib.subtype_counts()
        ok = ok and counts == EXPECTED_COUNTS
        names = [s for srcs in lib.subtypes.values() for s in srcs]
        ok = ok and all(s.startswith('v19-') and s.endswith('-corr') == corr for s in names)
        det.append(f'{name}: {counts}')
    return ok, '; '.join(det)
guarded('test_template_library_counts', t_counts)


# ---- class mapping ---------------------------------------------------------------
def t_mapping():
    from cmsne.templates import TemplateLibrary, V19_SN2L, V19_SN2P
    ok, det = True, []
    # user ruling 14 Dec 2026: cut 1.0 mag, 1987A excluded from both
    ok = ok and V19_SN2L == ['2009kr', '2013by', '2014g', '2016bkv']
    ok = ok and V19_SN2P == sorted([
        '1999em', '2004et', '2007od', '2008bj', '2008in', '2009bw', '2009dd', '2009ib',
        '2009n', '2012a', '2012aw', '2013ab', '2013am', '2013ej', '2013fs', '2016x',
        'asassn14jb', 'asassn15oz'])
    ok = ok and '1987a' not in V19_SN2L + V19_SN2P and '2013ej' in V19_SN2P
    for name, suf in (('v19', '-corr'), ('v19_raw', '')):
        lib = TemplateLibrary(name)
        st = lib.subtypes
        se = st['SN IIb'] + st['SN Ib'] + st['SN Ic'] + st['SN Ic-BL']
        ok = ok and sorted(lib.sources('sn1bc')) == sorted(se)
        ok = ok and sorted(lib.sources('nugent-sn1bc')) == sorted(se)     # long form accepted
        p, l = set(lib.sources('sn2p')), set(lib.sources('sn2l'))
        ok = ok and not (p & l) and (p | l) == set(st['SN II']) - {f'v19-1987a{suf}'}
        ok = ok and l == {f'v19-{s}{suf}' for s in V19_SN2L}
        ok = ok and p == {f'v19-{s}{suf}' for s in V19_SN2P}
        ok = ok and sorted(TemplateLibrary(name, iin_model='v19').sources('sn2n')) == sorted(st['SN IIn'])
        ok = ok and lib.sources('sn2n') == ['nugent-sn2n']          # Task 6: default iin_model='bb'
        ok = ok and lib.sources('Ia') == ['salt3'] and lib.sources('salt3') == ['salt3']
        det.append(f'{name}: sn1bc {len(se)}, sn2p {len(p)}, sn2l {len(l)}, sn2n {len(st["SN IIn"])}')
    nug = TemplateLibrary('nugent')
    ok = ok and all(nug.sources(c) == [f'nugent-{c}'] for c in ('sn1bc', 'sn2p', 'sn2l', 'sn2n'))
    ok = ok and nug.sources('Ia') == ['salt3']
    return ok, '; '.join(det)
guarded('test_template_library_mapping', t_mapping)


# ---- DECIDE-1: recorded dV50 table reproduces ---------------------------------------
def t_dv50():
    from cmsne.templates import (V19_SNII_DV50, V19_SN2L, V19_SN2P, FARAN14_DV50_CUT,
                                 SN2L_DV50_CUT, V19_SNII_EXCLUDED, delta_v50)
    ok, bad = FARAN14_DV50_CUT == 0.5 and SN2L_DV50_CUT == 1.0, []
    ok = ok and sorted(V19_SNII_EXCLUDED) == ['1987a']
    ok = ok and sorted(V19_SNII_DV50) == sorted(V19_SN2L + V19_SN2P + ['1987a'])
    for sn, rec in V19_SNII_DV50.items():
        d = delta_v50(f'v19-{sn}-corr')
        if not (np.isfinite(d) and abs(d - rec) < 0.005):
            bad.append(f'{sn}: {d:.3f} vs {rec:.3f}')
        if sn not in V19_SNII_EXCLUDED and (d > SN2L_DV50_CUT) != (sn in V19_SN2L):
            bad.append(f'{sn}: misclassified ({d:.3f})')
    ok = ok and not bad
    return ok, (bad or f'{len(V19_SNII_DV50)} SN II, {len(V19_SN2L)} II-L, {len(V19_SN2P)} II-P, '
                       f'{len(V19_SNII_EXCLUDED)} excluded')
guarded('test_template_dv50_table_reproduces', t_dv50)


# ---- DECIDE-3: draw shares ---------------------------------------------------------
def t_shares():
    from cmsne.templates import TemplateLibrary, SHIVVERS17_SE_FRACTIONS
    lib = TemplateLibrary('v19')
    n = 100000
    ok, det = True, []
    for cls in ('sn1bc', 'sn2p', 'sn2l', 'sn2n'):
        p = lib.probs(cls)
        ok = ok and abs(p.sum() - 1.0) < 1e-12 and len(p) == len(lib.sources(cls))
    # subtype shares of sn1bc
    np.random.seed(123)
    draws = [lib.draw('sn1bc') for _ in range(n)]
    sub_of = {s: st for st, srcs in lib.subtypes.items() for s in srcs}
    for st, f in SHIVVERS17_SE_FRACTIONS.items():
        k = sum(sub_of[d] == st for d in draws)
        sig = np.sqrt(n * f * (1 - f))
        z = (k - n * f) / sig
        ok = ok and abs(z) < 3
        det.append(f'{st} {k / n:.4f} (target {f:.4f}, {z:+.2f} sigma)')
    # uniform within a subtype: every Ib template within 3 sigma of f_Ib / n_Ib
    ib = lib.subtypes['SN Ib']
    f1 = SHIVVERS17_SE_FRACTIONS['SN Ib'] / len(ib)
    zs = [(sum(d == s for d in draws) - n * f1) / np.sqrt(n * f1 * (1 - f1)) for s in ib]
    ok = ok and max(abs(z) for z in zs) < 3.5      # 12 templates: allow the max-of-12 tail
    det.append(f'Ib per-template max |z| {max(abs(z) for z in zs):.2f}')
    # single-subtype classes are uniform
    ok = ok and np.allclose(lib.probs('sn2p'), 1.0 / len(lib.sources('sn2p')))
    return ok, '; '.join(det)
guarded('test_template_draw_shares', t_shares)


# ---- missing source raises -----------------------------------------------------------
_MISSING_SNIPPET = r'''
import sys, sncosmo, sncosmo.utils
def _fail(*a, **k): raise OSError("network disabled for test")
sncosmo.utils._download_file = _fail
sys.path.insert(0, sys.argv[1])
from cmsne.templates import load_source
try:
    load_source("v19-2009n-corr")
except RuntimeError as e:
    print("RUNTIMEERROR::" + str(e)); sys.exit(0)
except Exception as e:
    print("OTHER::" + repr(e)); sys.exit(2)
print("NORAISE"); sys.exit(3)
'''

def t_missing():
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, SNCOSMO_DATA_DIR=d)
        r = subprocess.run([sys.executable, '-c', _MISSING_SNIPPET, _ROOT], env=env,
                           capture_output=True, text=True, timeout=300)
    out = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    ok = r.returncode == 0 and 'v19-2009n-corr' in out and 'SNCOSMO_DATA_DIR' in out
    return ok, out[:300]
guarded('test_template_missing_raises', t_missing)


# ---- peak-normalisation cache keyed per source -------------------------------------
def t_peak_cache():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.templates import load_source
    gen = MultiColourGenerator('nugent-sn2p', template_set='v19')
    ok, det = True, []
    for name in ('v19-2009n-corr', 'v19-2013by-corr', 'v19-2009n-corr'):
        model = sncosmo.Model(source=load_source(name)); model.set(z=0.3)
        gen._set_cached_peakabsmag(model, -17.0)
        got = model.source_peakabsmag('lsstr', 'ab')
        ok = ok and abs(got - (-17.0)) < 1e-6
        det.append(f'{name}: {got:.6f}')
    return ok, '; '.join(det)
guarded('test_template_peak_cache_per_source', t_peak_cache)


# ---- events record template; draw order --------------------------------------------
def t_events():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.templates import TemplateLibrary
    from cmsne.supernovae import redshift_limits
    import cmsne.dust as dust
    lib = TemplateLibrary('v19')
    zr = redshift_limits('nugent-sn1bc', 'lsstr', 'lsstr')
    ok, det = True, []
    # (a) every event records a template of its class
    np.random.seed(5)
    pop = MultiColourGenerator('nugent-sn1bc', template_set='v19').generate_many(
        60, 'lensed', zr, -17.5, 0.7)
    ok = ok and len(pop) > 0 and all(e['template'] in lib.sources('sn1bc') for e in pop)
    det.append(f'{len(pop)} events, {len(set(e["template"] for e in pop))} distinct templates')
    # (b) the template draw follows the existing latents: first attempt's z/mu equal to nugent
    same = None
    for seed in range(40):
        np.random.seed(seed)
        a = MultiColourGenerator('nugent-sn1bc').generate_many(1, 'lensed', zr, -17.5, 0.7)
        np.random.seed(seed)
        b = MultiColourGenerator('nugent-sn1bc', template_set='v19').generate_many(
            1, 'lensed', zr, -17.5, 0.7)
        if a and b:
            same = a[0]['z'] == b[0]['z'] and a[0]['magnification'] == b[0]['magnification']
            break
    ok = ok and bool(same)
    det.append(f'first-attempt latents equal: {same}')
    # (c) template drawn before host_ebv
    calls = []
    gen = MultiColourGenerator('nugent-sn2p', template_set='v19', host_dust='r14_vincenzi21')
    orig_draw, orig_ebv = gen.library.draw, dust.draw_host_ebv
    gen.library.draw = lambda c: (calls.append('template'), orig_draw(c))[1]
    dust.draw_host_ebv = lambda p, size=None: (calls.append('ebv'), orig_ebv(p, size=size))[1]
    try:
        np.random.seed(1)
        gen.generate_many(3, 'lensed', zr, -16.9, 1.1)
    finally:
        dust.draw_host_ebv = orig_ebv
    ok = ok and calls[:2] == ['template', 'ebv'] and calls.count('template') == 3
    det.append(f'call order {calls}')
    # (d) the boosting path (boost draws go through generate_one) records template
    from cmsne.importance_sampling import generate_with_boosting
    np.random.seed(4)
    g2 = MultiColourGenerator('nugent-sn2p', template_set='v19')
    feats, _ = generate_with_boosting(g2, 150, 'lensed', zr, -16.9, 1.1,
                                      rate_weight_fn=lambda z, mu: 1.0 / (1.0 + z), pilot_frac=0.85)
    ok = ok and len(feats) > 0 and all(e['template'] in lib.sources('sn2p') for e in feats)
    det.append(f'{len(feats)} boosting-path events carry template')
    # (e) Ia stays salt3 under v19 and draws nothing extra
    zi = redshift_limits('salt3', 'lsstr', 'lsstr')
    np.random.seed(8); x = MultiColourGenerator('salt3').generate_many(20, 'lensed', zi, -19.3, 0.5)
    s0 = np.random.get_state()
    np.random.seed(8); y = MultiColourGenerator('salt3', template_set='v19').generate_many(
        20, 'lensed', zi, -19.3, 0.5)
    s1 = np.random.get_state()
    ok = ok and len(x) == len(y) and np.array_equal(s0[1], s1[1]) and s0[2] == s1[2]
    ok = ok and all(e.get('template', 'salt3') == 'salt3' for e in y)
    det.append('Ia unchanged under v19')
    return ok, '; '.join(det)
guarded('test_template_events_record_and_draw_order', t_events)


# ---- defaults identical to the golden fixture ----------------------------------------
def t_nugent_identical():
    from _equivalence import assert_matches_golden
    from make_golden import CASES, run_case
    ok, det = True, []
    for variant, kw in (("template_set='nugent'", {'template_set': 'nugent'}), ('omitted', {})):
        for name, kind, src, n, seed in CASES:
            feats, state = run_case(kind, src, n, seed, **kw)
            try:
                assert_matches_golden(name, feats, state)
            except AssertionError as e:
                ok = False; det.append(f'{variant} {name}: {str(e)[:120]}')
    return ok, '; '.join(det) or '4 cases x (nugent, omitted) match tests/fixtures/golden_cf79e32.pkl'
guarded('test_template_set_nugent_identical', t_nugent_identical)


# ---- detectable z range uses the bluest-covering template --------------------------
def t_zrange():
    import run_dual_schema as rds
    from cmsne.supernovae import detectable_redshift_range, redshift_limits
    from cmsne.templates import TemplateLibrary, load_source
    ok, det = True, []
    # synthetic: two sources with different blue edges -> the bluer one sets z_max
    ph = np.linspace(-10, 50, 7)
    wa = np.linspace(1000, 12000, 200); wb = np.linspace(3000, 12000, 200)
    a = sncosmo.TimeSeriesSource(ph, wa, np.ones((7, 200)))
    b = sncosmo.TimeSeriesSource(ph, wb, np.ones((7, 200)))
    za, zb, zab = (detectable_redshift_range(a), detectable_redshift_range(b),
                   detectable_redshift_range([b, a]))
    ok = ok and zab[1] == za[1] and zab[1] > zb[1] and zab[0] == min(za[0], zb[0])
    det.append(f'synthetic {za} / {zb} -> {zab}')
    lib = TemplateLibrary('v19')
    for cls in ('sn1bc', 'sn2p', 'sn2l', 'sn2n'):
        srcs = [load_source(s) for s in lib.sources(cls)]
        zr = rds.class_z_range(f'nugent-{cls}', 'detectable', None, template_set='v19')
        each = [detectable_redshift_range(s) for s in srcs]
        ok = ok and zr[1] == max(e[1] for e in each) and zr[0] == min(e[0] for e in each)
        rb = rds.class_z_range(f'nugent-{cls}', 'rband', None, template_set='v19')
        eachr = [redshift_limits(s, 'lsstr', 'lsstr') for s in srcs]
        ok = ok and rb[1] == max(e[1] for e in eachr) and rb[0] == min(e[0] for e in eachr)
        det.append(f'{cls} detectable {tuple(round(x, 3) for x in zr)} rband {tuple(round(x, 3) for x in rb)}')
    # nugent default unchanged
    for s in ('salt3', 'nugent-sn2p'):
        ok = ok and rds.class_z_range(s, 'detectable', None) == rds.class_z_range(
            s, 'detectable', None, template_set='nugent')
    return ok, '; '.join(det)
guarded('test_template_detectable_range_bluest', t_zrange)


# ---- cached Source instances leak no state between events -----------------------------
def _same_features(a, b):
    if a is None or b is None:
        return a is None and b is None
    if set(a) != set(b):
        return False
    for k in a:
        if k == 'template':
            if a[k] != b[k]:
                return False
            continue
        if not np.allclose(np.asarray(a[k], float), np.asarray(b[k], float),
                           rtol=1e-12, equal_nan=True):
            return False
    return True

def t_no_state_leak():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.opsim import create_sky_pointings
    from cmsne.config import survey_dates
    name = 'v19-2009n-corr'
    probe = MultiColourGenerator('nugent-sn2p', template_set='v19')
    for s in range(200):                      # a sky position / epoch the cadence covers
        np.random.seed(s)
        t0 = np.random.uniform(survey_dates[0], survey_dates[3])
        ra, dec = create_sky_pointings(10)
        if len(ra) and probe.generate_one(0.1, -18.5, 5.0, t0, ra[0], dec[0], source=name):
            break
    # (z, abs_mag, mu, seed): the same template, different amplitude / z / dust draw
    evs = [(0.10, -18.5, 5.0, 100), (0.30, -17.0, 12.0, 200), (0.05, -16.0, 2.0, 300)]
    ok, det = True, []
    for kw in ({'host_dust': 'r14_vincenzi21', 'igm': True}, {}):
        shared = MultiColourGenerator('nugent-sn2p', template_set='v19', **kw)
        inst = shared._sources[name]
        p0 = inst.parameters.copy()
        n_det = 0
        for z, am, mu, seed in evs:
            np.random.seed(seed)
            a = shared.generate_one(z, am, mu, t0, ra[0], dec[0], source=name)
            fresh = MultiColourGenerator('nugent-sn2p', template_set='v19', **kw)
            fresh._sources = {}                        # force a registry-fresh Source
            np.random.seed(seed)
            b = fresh.generate_one(z, am, mu, t0, ra[0], dec[0], source=name)
            ok = ok and _same_features(a, b)
            n_det += a is not None
        ok = ok and shared._sources[name] is inst and np.array_equal(inst.parameters, p0)
        ok = ok and n_det >= 2
        det.append(f'{kw or "no effects"}: {n_det}/3 detected, all equal fresh-model output')
    return ok, '; '.join(det)
guarded('test_template_cached_source_no_state_leak', t_no_state_leak)


# ---- CLI plumbing + docstring ---------------------------------------------------------
def t_cli():
    import inspect
    import run_dual_schema as rds
    import cmsne.templates as tmod
    from cmsne.trajectory import DualSchemaGenerator, TrajectoryGenerator
    from cmsne.multicolour import MultiColourGenerator
    ok = inspect.signature(rds.run_class).parameters['template_set'].default == 'nugent'
    src = open(os.path.join(_ROOT, 'scripts', 'run_dual_schema.py')).read()
    ok = ok and "'--template-set'" in src and "'template_set': args.template_set" in src
    for cls in (DualSchemaGenerator, TrajectoryGenerator, MultiColourGenerator):
        ok = ok and inspect.signature(cls.__init__).parameters['template_set'].default == 'nugent'
    ok = ok and 'source' in inspect.signature(MultiColourGenerator.generate_one).parameters
    ok = ok and 'weight' in tmod.__doc__.lower() and 'proposal' in tmod.__doc__.lower()
    ok = ok and sorted(tmod.TEMPLATE_SETS) == ['nugent', 'v19', 'v19_raw']
    return ok, '--template-set flag, manifest key, run_class/subclass kwargs, generate_one(source=)'
guarded('test_template_cli_and_subclasses', t_cli)


print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
