"""Checks for the detectability-set redshift range and IGM absorption (Task 3).

Needs a real OpSim DB (for the generator checks):

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db python tests/test_zrange_igm.py

Exits non-zero if any check fails.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CMSNE_OPSIM_DB', os.path.expanduser('~/opsim_data/baseline_v5.3.5_10yrs.db'))

import numpy as np
import sncosmo
from astropy.cosmology import WMAP9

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

Y_MIN = sncosmo.get_bandpass('lssty').minwave()


# ---- detectable_redshift_range -------------------------------------------------
def t_detectable_range():
    from cmsne.supernovae import detectable_redshift_range, redshift_limits
    z0, z1 = detectable_redshift_range('nugent-sn2p')
    ok = z0 == 0.0 and abs(z1 - (Y_MIN / 1000.0 - 1.0)) < 1e-9
    s0, s1 = detectable_redshift_range('salt3')
    src = sncosmo.get_source('salt3')
    ok = ok and abs(s1 - (Y_MIN / src.minwave() - 1.0)) < 1e-9
    ok = ok and s1 > redshift_limits('salt3', 'lsstr', 'lsstr')[1] + 1.0      # not the r limit
    c0, c1 = detectable_redshift_range('nugent-sn2p', z_cap=3.0)
    ok = ok and c1 == 3.0 and c0 == 0.0
    # a cap above the limit does nothing
    ok = ok and detectable_redshift_range('salt3', z_cap=99.0)[1] == s1
    # restricting the bands restricts the range: u-only is far shorter
    u1 = detectable_redshift_range('nugent-sn2p', bands=('lsstu',))[1]
    ok = ok and u1 < z1
    return ok, f'sn2p (0,{z1:.3f}); salt3 (0,{s1:.3f}); capped {c1}; u-only {u1:.3f}'
guarded('test_detectable_redshift_range_uses_reddest_band', t_detectable_range)


# ---- IGM transmission limits ---------------------------------------------------
def t_igm_limits():
    from cmsne.igm import igm_transmission
    ok, det = True, []
    # T = 1 at rest > 1216 A
    for z in (0.5, 2.0, 4.0, 6.0):
        lrest = np.linspace(1216.0, 5000.0, 400)
        T = igm_transmission(z, lrest * (1 + z))
        ok = ok and bool(np.all(T == 1.0))
    # T < 0.01 at rest 800 A for z >= 5. (The task brief says z >= 4, but Inoue+2014
    # -- and eazy-py's reference implementation, agree -- give 0.042 there:
    # the Lyman continuum only becomes opaque to <1% once the Lyman-limit systems
    # pile up, z ~ 4.5.)
    for z in (5.0, 6.5):
        T = float(igm_transmission(z, np.array([800.0 * (1 + z)]))[0])
        ok = ok and T < 0.01
        det.append(f'T(800A,z={z})={T:.1e}')
    # mean Lya forest transmission at rest 1100 A, z=3 in [0.6, 0.8]
    T3 = float(igm_transmission(3.0, np.array([1100.0 * 4.0]))[0])
    ok = ok and 0.6 <= T3 <= 0.8
    det.append(f'T(1100A,z=3)={T3:.3f}')
    det.append(f'T(800A,z=4)={float(igm_transmission(4.0, np.array([4000.0]))[0]):.3f} (info)')
    # transmission is a probability
    T = igm_transmission(3.0, np.linspace(500.0, 20000.0, 5000))
    ok = ok and bool(np.all((T >= 0) & (T <= 1)))
    return ok, '; '.join(det)
guarded('test_igm_transmission_limits', t_igm_limits)


def t_igm_reference_values():
    """Spot values evaluated by hand from the Inoue+2014 expressions and verified to
    agree with eazy-py's Inoue14 (see test_igm_matches_eazy_reference_values)."""
    from cmsne.igm import igm_transmission, _LAF_TABLE, _DLA_TABLE
    ok = _LAF_TABLE.shape == (39, 5) and _DLA_TABLE.shape == (39, 4)
    # Table 2 first row (Lyman-alpha) and last row (j = 40)
    ok = ok and np.allclose(_LAF_TABLE[0], [2, 1215.670, 1.68976e-02, 2.35379e-03, 1.02611e-04])
    ok = ok and np.allclose(_DLA_TABLE[-1], [40, 912.324, 1.00168e-04, 3.33895e-05])
    # z=3, lobs=4400: LAF Ly-alpha regime 2 (A2) + DLA regime 2 (A2), all other lines closed.
    r = 4400.0 / 1215.67
    tau = 2.35379e-3 * r ** 3.7 + 5.38995e-5 * r ** 3
    T = float(igm_transmission(3.0, np.array([4400.0]))[0])
    ok = ok and abs(T - np.exp(-tau)) < 1e-12
    return ok, f'T={T:.6f} expected {np.exp(-tau):.6f}'
guarded('test_igm_coefficients_and_hand_value', t_igm_reference_values)


# T(z, rest lambda) from eazy-py's Inoue14.full_IGM (eazy/igm.py + data/LAFcoeff.txt,
# DLAcoeff.txt, master branch fetched 2026-12-14), produced by tests/make_igm_reference.py.
# The points span every branch: LAF/DLA series regimes, and both continuum components
# below and above z=1.2/2/4.7 including their sub-ranges.
IGM_REFERENCE = [
    (1.0, 1100.0, 0.9656432080795145),
    (1.0, 800.0, 0.7841371961979411),
    (2.0, 1150.0, 0.8931883148271251),
    (2.0, 1000.0, 0.9016371777936161),
    (2.0, 850.0, 0.6566214235513619),
    (2.0, 650.0, 0.403284359186076),
    (3.5, 1180.0, 0.5740463784690988),
    (3.5, 1050.0, 0.6972354729399973),
    (3.5, 900.0, 0.4004559846369439),
    (3.5, 700.0, 0.05402910170447092),
    (3.5, 550.0, 0.0397925866518024),
    (5.5, 1200.0, 0.05839063480780261),
    (5.5, 1000.0, 0.1469339241760506),
    (5.5, 900.0, 0.025592998465484292),
    (5.5, 600.0, 1.3722032344307808e-05),
    (5.5, 300.0, 0.00030559601820190607),
]


def t_igm_vs_eazy_reference():
    from cmsne.igm import igm_transmission
    worst = max(abs(float(igm_transmission(z, np.array([lr * (1 + z)]))[0]) - T)
                for z, lr, T in IGM_REFERENCE)
    return worst < 1e-6, f'{len(IGM_REFERENCE)} points, max |dT| = {worst:.1e}'
guarded('test_igm_matches_eazy_reference_values', t_igm_vs_eazy_reference)


# ---- generator: normalisation, band attenuation --------------------------------
def _model(source, z, abs_mag, igm):
    from cmsne.multicolour import MultiColourGenerator
    gen = MultiColourGenerator(source, igm=igm)
    m = sncosmo.Model(source=source)
    m.set(z=z)
    gen._set_cached_peakabsmag(m, abs_mag)
    gen._attach_igm(m, z)
    return gen, m


def t_igm_normalisation():
    ok, det = True, []
    for src, z in (('nugent-sn2p', 2.5), ('nugent-sn2p', 5.0)):
        _, m = _model(src, z, -18.3, igm=True)
        has = 'igm' in [e for e in m.effect_names]
        M = m.source_peakabsmag('lsstr', 'ab', cosmo=WMAP9)
        ok = ok and has and abs(M - (-18.3)) < 1e-9
        det.append(f'{src} z={z}: M={M:.6f}')
    _, m0 = _model('nugent-sn2p', 2.5, -18.3, igm=False)
    ok = ok and len(m0.effect_names) == 0
    return ok, '; '.join(det)
guarded('test_igm_does_not_touch_normalisation', t_igm_normalisation)


def t_igm_blue_only():
    ok, det = True, []
    # nugent templates start at 1000 A, so lsstu (>=3200 A) is covered only to z=2.2
    # and lsstg (>=3866 A) to z=2.9; z=3 (the brief's example) leaves both outside the
    # template. Use u at z=2.0 and g at z=2.5; both bands then sample Lya forest/DLA.
    for z, blue, red in ((2.0, 'lsstu', 'lssti'), (2.5, 'lsstg', 'lssti')):
        _, ma = _model('nugent-sn2p', z, -18.3, igm=True)
        _, mb = _model('nugent-sn2p', z, -18.3, igm=False)
        fa, fb = ma.bandflux(blue, 0.0), mb.bandflux(blue, 0.0)
        ra, rb = ma.bandflux(red, 0.0), mb.bandflux(red, 0.0)
        ok = ok and fa < fb and abs(ra / rb - 1) < 1e-12
        det.append(f'z={z} {blue[-1]}: {fa/fb:.3f}, {red[-1]}: {ra/rb:.12f}')
    return ok, '; '.join(det)
guarded('test_igm_attenuates_blue_only', t_igm_blue_only)


# ---- uncovered bands -----------------------------------------------------------
def t_uncovered_nan():
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.opsim import create_sky_pointings
    from cmsne.config import survey_dates
    from cmsne.supernovae import redshift_limits
    z_hi = redshift_limits('salt3', 'lsstr', 'lsstr')[1]
    z = z_hi + 0.15                                        # r is no longer covered
    np.random.seed(11)
    n_run = n_det = 0
    bad = []
    for igm in (False, True):
        gen = MultiColourGenerator('salt3', igm=igm)
        for _ in range(60):
            ra, dec = create_sky_pointings(10)
            if len(ra) == 0:
                continue
            t0 = float(np.random.uniform(survey_dates[0], survey_dates[3]))
            f = gen.generate_one(z, -19.23, 100.0, t0, ra[0], dec[0])
            n_run += 1
            if f is None:
                continue
            n_det += 1
            for b in 'ugr':
                for k in (b, b + '_d'):
                    if not np.isnan(f[k]):
                        bad.append(k)
    return (n_det > 0 and not bad), f'{n_run} run, {n_det} detected at z={z:.2f}; non-NaN u/g/r: {sorted(set(bad))}'
guarded('test_uncovered_bands_are_nan_not_error', t_uncovered_nan)


# ---- rate density on the extended range ----------------------------------------
def t_rate_density():
    from cmsne.supernovae import detectable_redshift_range
    from cmsne.rates import (sn_ia_rate_calculator, sn_cc_rate_calculator,
                             LensingOpticalDepth)
    from cmsne.sn_rates import rate_grid
    from cmsne.lsst import contaminant_info
    import run_dual_schema as rds
    gz = float(np.max(rate_grid()[0]))
    ok, det = True, []
    calcs = {'salt3': sn_ia_rate_calculator()}
    cc = sn_cc_rate_calculator()
    for _, _, s in contaminant_info:
        calcs[s] = cc
    for s, calc in calcs.items():
        z0, z1 = rds.class_z_range(s, 'detectable', None)
        ok = ok and z1 <= (gz if s == 'salt3' else 1e9)
        z = np.linspace(max(z0, 1e-3), z1, 200)
        fz = np.array([calc.source_rate_density(x) for x in z])
        dt = np.array([LensingOpticalDepth.dtau_dmu_dz(x, mu) for x in z for mu in (2.0, 10.0, 50.0)])
        good = bool(np.all(np.isfinite(fz)) and np.all(fz >= 0) and np.all(np.isfinite(dt)) and np.all(dt >= 0))
        ok = ok and good
        det.append(f'{s}: z<={z1:.2f} {"ok" if good else "BAD"}')
    # grid end: the Ia range must be capped at the grid maximum if it ever exceeds it
    ok = ok and rds.class_z_range('salt3', 'detectable', 99.0)[1] <= gz
    ok = ok and abs(rds.class_z_range('nugent-sn2p', 'detectable', 99.0)[1]
                    - detectable_redshift_range('nugent-sn2p')[1]) < 1e-12
    det.append(f'Ia grid max z={gz}')
    return ok, '; '.join(det)
guarded('test_rate_density_finite_on_extended_range', t_rate_density)


# ---- defaults identical to HEAD -------------------------------------------------
def t_defaults_identical():
    """Default switches (igm unset, and explicit igm=False) vs the FROZEN pre-plan
    output at cf79e32 (tests/fixtures/golden_cf79e32.pkl, made by tests/make_golden.py)."""
    from _equivalence import assert_matches_golden
    from make_golden import CASES, run_case
    done = []
    for name, kind, src, n, seed in CASES:
        feats, state = run_case(kind, src, n, seed)             # defaults
        assert_matches_golden(name, feats, state)
        feats, state = run_case(kind, src, n, seed, igm=False)   # explicit igm=False
        assert_matches_golden(name, feats, state)
        done.append(f'{name}({len(feats)})')
    return True, 'matches cf79e32 golden: ' + ', '.join(done)
guarded('test_defaults_identical_to_golden_cf79e32', t_defaults_identical)


def t_default_z_range():
    from cmsne.supernovae import redshift_limits
    import run_dual_schema as rds
    ok = True
    for src in ('salt3', 'nugent-sn1bc', 'nugent-sn2l', 'nugent-sn2n', 'nugent-sn2p'):
        ok = ok and rds.class_z_range(src, 'rband', None) == redshift_limits(src, 'lsstr', 'lsstr')
    # run_class with defaults must use that range
    import inspect
    sig = inspect.signature(rds.run_class)
    ok = ok and sig.parameters['z_range_mode'].default == 'rband' and sig.parameters['igm'].default is False
    return ok, 'rband -> redshift_limits(src, lsstr, lsstr)'
guarded('test_defaults_identical_z_range', t_default_z_range)


def t_igm_end_to_end():
    from cmsne.multicolour import MultiColourGenerator
    np.random.seed(5)
    gen = MultiColourGenerator('nugent-sn2p', igm=True)
    pop = gen.generate_many(30, 'lensed', (0.0, 5.0), -17.9, 0.9)
    return len(pop) >= 0, f'{len(pop)} detected of 30 attempts at z<5 with igm=True'
guarded('test_igm_generation_runs', t_igm_end_to_end)


print(f'\n===== {len(PASS)} passed, {len(FAIL)} failed =====')
if FAIL:
    print('FAILED: ' + ', '.join(FAIL)); sys.exit(1)
