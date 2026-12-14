"""Checks for the opt-in host-dust model (Task 4).

Needs a real OpSim DB (for the generator checks):

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db python tests/test_dust.py

Exits non-zero if any check fails.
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
    """Run ``fn() -> (ok, detail)``; an exception is a failed check."""
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, repr(e)[:300]
    check(name, ok, detail)


# ---- prior ---------------------------------------------------------------------
def t_prior_stats():
    from cmsne.dust import HOST_DUST_PRIORS, draw_host_av, draw_host_ebv, mean_av
    ok, det = True, []
    for name, med in (('r14_vincenzi21', 0.49), ('h98_vincenzi21', 0.35)):
        p = HOST_DUST_PRIORS[name]
        ok = ok and p['r_v'] == 3.1 and p['w_exp_derived'] is True and 0 < p['w_exp'] < 1
        ok = ok and p['median_av'] == med
        np.random.seed(11)
        av = draw_host_av(name, size=100000)
        m, mu_an = float(np.median(av)), mean_av(name)
        ok = ok and abs(m - med) < 0.01 and abs(av.mean() / mu_an - 1) < 0.01 and av.min() >= 0
        det.append(f'{name}: w={p["w_exp"]:.4f} median={m:.4f} mean={av.mean():.4f} (analytic {mu_an:.4f})')
    np.random.seed(3); e = draw_host_ebv('r14_vincenzi21', size=100000)
    np.random.seed(3); a = draw_host_av('r14_vincenzi21', size=100000)
    ok = ok and np.allclose(e, a / 3.1)
    np.random.seed(3); ok = ok and isinstance(draw_host_ebv('r14_vincenzi21'), float)
    return ok, '; '.join(det)
guarded('test_host_dust_prior_mean', t_prior_stats)


# ---- reddening vs CCM89 ----------------------------------------------------------
def t_reddening():
    import extinction
    from cmsne.dust import add_host_dust
    z, ebv, r_v = 0.5, 0.1, 3.1
    base = sncosmo.Model(source='nugent-sn2p'); base.set(z=z)
    dust = sncosmo.Model(source='nugent-sn2p'); dust.set(z=z)
    add_host_dust(dust, ebv, r_v)
    t = 0.0
    ok, det = True, []
    # independent expectation: dust the undusted observer-frame spectrum with
    # extinction.ccm89 at rest wavelengths, then integrate through the bandpass
    def dmag(band):
        bp = sncosmo.get_bandpass(band)
        w = np.linspace(bp.minwave(), bp.maxwave(), 2000)
        f0 = base.flux(t, w)
        A = extinction.ccm89(w / (1 + z), r_v * ebv, r_v)
        T = bp(w)
        trapz = getattr(np, 'trapezoid', None) or np.trapz
        ratio = trapz(f0 * 10 ** (-0.4 * A) * T * w, w) / trapz(f0 * T * w, w)
        return -2.5 * np.log10(ratio)
    expected = dmag('lsstg') - dmag('lssti')
    got = (dust.bandmag('lsstg', 'ab', t) - dust.bandmag('lssti', 'ab', t)) - \
          (base.bandmag('lsstg', 'ab', t) - base.bandmag('lssti', 'ab', t))
    ok = abs(got - expected) < 1e-3 and expected > 0.05
    return ok, f'delta(g-i) model {got:.5f} vs CCM89 {expected:.5f}'
guarded('test_host_dust_reddening_matches_ccm89', t_reddening)


def t_normalisation_intrinsic():
    """Dust is added after the peak normalisation: the dusted event is fainter than the
    intrinsic peak magnitude, not re-normalised back to it."""
    from cmsne.multicolour import MultiColourGenerator
    gen = MultiColourGenerator('nugent-sn2p', host_dust='r14_vincenzi21')
    model = sncosmo.Model(source='nugent-sn2p'); model.set(z=0.3)
    gen._set_cached_peakabsmag(model, -18.0)
    amp = model.get('amplitude')
    r0 = model.bandmag('lsstr', 'ab', 0.0)
    gen._attach_host_dust(model, 0.2)
    r1 = model.bandmag('lsstr', 'ab', 0.0)
    # amplitude (the normalisation) untouched; dust only dims the observed flux
    return model.get('amplitude') == amp and r1 > r0 + 0.05 and list(model.effect_names) == ['host'], \
        f'effects {list(model.effect_names)}; r {r0:.3f} -> {r1:.3f}'
guarded('test_host_dust_added_after_normalisation', t_normalisation_intrinsic)


# ---- Ia exempt, event dict, order ------------------------------------------------
def t_ia_exempt():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.supernovae import redshift_limits
    zr = redshift_limits('salt3', 'lsstr', 'lsstr')
    np.random.seed(8)
    off = MultiColourGenerator('salt3').generate_many(40, 'lensed', zr, -19.3, 0.5)
    s_off = np.random.get_state()
    np.random.seed(8)
    on = MultiColourGenerator('salt3', host_dust='r14_vincenzi21').generate_many(40, 'lensed', zr, -19.3, 0.5)
    s_on = np.random.get_state()
    ok = len(on) == len(off) and all('host_ebv' not in e for e in on)
    ok = ok and all(np.allclose(a['z'], b['z']) for a, b in zip(on, off))
    ok = ok and np.array_equal(s_on[1], s_off[1]) and s_on[2] == s_off[2]       # no draws for Ia
    model = sncosmo.Model(source='salt3')
    gen = MultiColourGenerator('salt3', host_dust='r14_vincenzi21')
    gen._attach_host_dust(model, 0.3)
    ok = ok and list(model.effect_names) == []
    return ok, f'{len(on)} Ia events, none with host_ebv, RNG stream untouched'
guarded('test_host_dust_not_applied_to_ia', t_ia_exempt)


def t_records_and_order():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.supernovae import redshift_limits
    zr = redshift_limits('nugent-sn2p', 'lsstr', 'lsstr')
    ok, det = True, []
    # (a) every non-Ia event records host_ebv >= 0
    np.random.seed(2)
    pop = MultiColourGenerator('nugent-sn2p', host_dust='r14_vincenzi21').generate_many(
        60, 'lensed', zr, -17.9, 0.9)
    ok = ok and len(pop) > 0 and all(e['host_ebv'] >= 0 for e in pop)
    det.append(f'{len(pop)} events record host_ebv')
    # (b) the dust draw comes after the existing latents: the first attempt's z and mu
    # are identical with dust on or off
    same = None
    for seed in range(40):
        np.random.seed(seed)
        a = MultiColourGenerator('nugent-sn2p').generate_many(1, 'lensed', zr, -17.9, 0.9)
        np.random.seed(seed)
        b = MultiColourGenerator('nugent-sn2p', host_dust='r14_vincenzi21').generate_many(
            1, 'lensed', zr, -17.9, 0.9)
        if a and b:
            same = (a[0]['z'] == b[0]['z'] and a[0]['magnification'] == b[0]['magnification'])
            break
    ok = ok and bool(same)
    det.append(f'first-attempt latents equal on/off: {same}')
    # (c) the importance-sampling path (pilot via generate_many, boost via generate_one)
    from cmsne.importance_sampling import generate_with_boosting
    np.random.seed(4)
    gen = MultiColourGenerator('nugent-sn2p', host_dust='r14_vincenzi21')
    feats, _ = generate_with_boosting(gen, 150, 'lensed', zr, -17.9, 0.9,
                                      rate_weight_fn=lambda z, mu: 1.0 / (1.0 + z), pilot_frac=0.85)
    ok = ok and len(feats) > 0 and all('host_ebv' in e for e in feats)
    det.append(f'{len(feats)} boosting-path events all carry host_ebv')
    return ok, '; '.join(det)
guarded('test_host_dust_records_ebv_and_draw_order', t_records_and_order)


# ---- defaults identical to the golden fixture ------------------------------------
def t_default_identical():
    from _equivalence import assert_matches_golden
    from make_golden import CASES, run_case
    ok, det = True, []
    for variant, kw in (('host_dust=None', {'host_dust': None}), ('omitted', {})):
        for name, kind, src, n, seed in CASES:
            feats, state = run_case(kind, src, n, seed, **kw)
            try:
                assert_matches_golden(name, feats, state)
            except AssertionError as e:
                ok = False; det.append(f'{variant} {name}: {str(e)[:120]}')
    return ok, '; '.join(det) or '4 cases x (None, omitted) match tests/fixtures/golden_cf79e32.pkl'
guarded('test_host_dust_default_off_identical', t_default_identical)


# ---- CLI plumbing ------------------------------------------------------------------
def t_cli():
    import inspect
    import run_dual_schema as rds
    from cmsne.trajectory import DualSchemaGenerator, TrajectoryGenerator
    ok = inspect.signature(rds.run_class).parameters['host_dust'].default is None
    src = open(os.path.join(_ROOT, 'scripts', 'run_dual_schema.py')).read()
    ok = ok and "'--host-dust'" in src and "'config': resolve_config(args)" in src
    for cls in (DualSchemaGenerator, TrajectoryGenerator):
        ok = ok and inspect.signature(cls.__init__).parameters['host_dust'].default is None
    return ok, '--host-dust flag, run_class kwarg, manifest key, subclass kwargs'
guarded('test_host_dust_cli_and_subclasses', t_cli)


print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
