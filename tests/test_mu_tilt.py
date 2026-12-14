"""Checks for the mu^-alpha tilt of the pilot magnification draw (Task 8) in
cmsne.importance_sampling.generate_with_boosting.

Needs a real OpSim DB (for the golden-identity checks):

    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db conda run -n cmsne-env python tests/test_mu_tilt.py

Exits non-zero if any check fails.
"""
import os, sys
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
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
        import traceback; traceback.print_exc()
        ok, detail = False, repr(e)[:300]
    check(name, ok, detail)

from scipy.stats import kstest
import cmsne.importance_sampling as isamp

LO, HI = 2.0, 50.0


def _tilt_cdf(alpha, lo=LO, hi=HI):
    if alpha == 1:
        return lambda m: np.log(np.asarray(m) / lo) / np.log(hi / lo)
    a1 = 1.0 - alpha
    return lambda m: (np.asarray(m) ** a1 - lo ** a1) / (hi ** a1 - lo ** a1)


# --------------------------------------------------------------------------- sampler
def t_sampler():
    rng = np.random.default_rng(11)
    det, ok = [], True
    for alpha in (0.0, 0.5, 1.0, 2.0, 3.0):
        u = rng.uniform(size=100000)
        mu = isamp.sample_mu_tilted(u, alpha, LO, HI)
        p = kstest(mu, _tilt_cdf(alpha)).pvalue
        inside = bool(np.all((mu >= LO) & (mu <= HI)))
        ok = ok and p > 1e-3 and inside
        det.append(f'a={alpha}: KS p={p:.3f}')
    # closed forms
    u = np.array([0.0, 0.25, 0.5, 1.0])
    ok = ok and np.allclose(isamp.sample_mu_tilted(u, 1.0, LO, HI), LO * (HI / LO) ** u, rtol=1e-14)
    a1 = 1 - 2.0
    ok = ok and np.allclose(isamp.sample_mu_tilted(u, 2.0, LO, HI),
                            (LO ** a1 + u * (HI ** a1 - LO ** a1)) ** (1 / a1), rtol=1e-14)
    # the test has power: alpha=1 draws are NOT uniform
    p_wrong = kstest(isamp.sample_mu_tilted(rng.uniform(size=100000), 1.0, LO, HI),
                     _tilt_cdf(0.0)).pvalue
    ok = ok and p_wrong < 1e-10
    # scalar in -> scalar out
    ok = ok and np.ndim(isamp.sample_mu_tilted(0.3, 1.0, LO, HI)) == 0
    return ok, '; '.join(det) + f'; a=1 vs uniform CDF p={p_wrong:.1e}'
guarded('test_mu_tilt_sampler_inverse_cdf', t_sampler)


def t_alpha0_bitwise():
    # alpha=0 on a single u reproduces np.random.uniform(lo, hi) bit-for-bit
    np.random.seed(5)
    ref = np.array([np.random.uniform(LO, HI) for _ in range(20000)])
    np.random.seed(5)
    got = np.array([isamp.sample_mu_tilted(np.random.uniform(), 0.0, LO, HI) for _ in range(20000)])
    return bool(np.array_equal(ref, got)), f'{np.sum(ref != got)} mismatches of 20000'
guarded('test_mu_tilt_sampler_alpha0_bitwise_uniform', t_alpha0_bitwise)


def t_ratio():
    mu = np.linspace(LO, HI, 97)
    r1 = isamp.mu_tilt_ratio(mu, 1.0, LO, HI)
    ok = np.allclose(r1, mu * np.log(25.0) / 48.0, rtol=1e-13)
    ok = ok and np.array_equal(isamp.mu_tilt_ratio(mu, 0.0, LO, HI), np.ones_like(mu))
    # p_uniform / p_tilt integrates p_tilt * ratio = p_uniform  ->  E_tilt[ratio] = 1
    for alpha in (0.5, 1.0, 2.0):
        u = (np.arange(200000) + 0.5) / 200000
        m = isamp.sample_mu_tilted(u, alpha, LO, HI)
        ok = ok and abs(np.mean(isamp.mu_tilt_ratio(m, alpha, LO, HI)) - 1.0) < 1e-4
    return ok, f'r(2)={r1[0]:.6f} r(50)={r1[-1]:.6f}'
guarded('test_mu_tilt_ratio_alpha1', t_ratio)


# --------------------------------------------------------------------------- fake generator
def _p_det(z, mu):
    """Known detection probability in (z, mu)."""
    return float(np.clip((mu / HI) * (1.0 - 0.5 * z), 0.0, 1.0))


def _rate(z, mu):
    """Differential rate density f(z, mu) ~ e^-z mu^-3 (scaled by 1000)."""
    return 1000.0 * np.exp(-z) * mu ** -3


# int_0^1 e^-z (1 - z/2) dz = 1/2 ;  int_2^50 mu^-2 / 50 dmu = 0.48/50
ANALYTIC = 1000.0 * 0.5 * (0.48 / 50.0)          # = 4.8 events


class _FakeGen:
    """Toy generator (after tests/test_cmsne.py::_FakeGen): colour/peakmag are a
    deterministic function of (z, magnification); detection is a Bernoulli draw with
    known probability ``_p_det``; honours ``mu_sampler``."""
    def __init__(self, detect=True):
        self.detect = detect

    @staticmethod
    def _to_event(z, mu, origin):
        return {'z': float(z), 'magnification': float(mu), 'origin': origin,
                'gr': float(2.0 - z + 0.02 * mu), 'peakmag': float(20.0 + 5 * z - 0.1 * mu)}

    def _keep(self, z, mu):
        return (not self.detect) or np.random.uniform() < _p_det(z, mu)

    def generate_many(self, n, kind, z_range, abs_mag_avg, abs_mag_sig,
                      magnification_range=(2.0, 50.0), mjd_range=None, mjd_high=None,
                      mu_sampler=None):
        out = []
        for _ in range(n):
            z = np.random.uniform(*z_range)
            if kind == 'lensed':
                mu = mu_sampler() if mu_sampler is not None else np.random.uniform(*magnification_range)
            else:
                mu = 1.0
            if self._keep(z, mu):
                out.append(self._to_event(z, mu, 'pilot'))
        return out

    def generate_one(self, z, abs_mag, magnification, times, ra, dec, mjd_high=None):
        if self._keep(z, magnification):
            return self._to_event(z, magnification, 'boost')
        return None


Z_RANGE = (0.0, 1.0)
N = 600


def _rw_fn(n):
    vol = (Z_RANGE[1] - Z_RANGE[0]) * (HI - LO)
    return lambda z, mu: vol / n * _rate(z, mu)


def _run(alpha, seed, pilot_frac=0.5, n=N, gen=None, **kw):
    np.random.seed(seed)
    kw.setdefault('n_bins', 4)
    kw.setdefault('ess_floor_fraction', 0.9)
    return isamp.generate_with_boosting(gen or _FakeGen(), n, 'lensed', Z_RANGE, -19.0, 0.1,
                                        _rw_fn(n), magnification_range=(LO, HI),
                                        pilot_frac=pilot_frac, mu_tilt_alpha=alpha, **kw)


# --------------------------------------------------------------------------- weights / mixture
def t_pilot_only_weight():
    ev, info = _run(1.0, 3, pilot_frac=1.0)
    rw = _rw_fn(N)
    ok = all(np.isclose(e['weight'], rw(e['z'], e['magnification']) *
                        e['magnification'] * np.log(25.0) / 48.0, rtol=1e-12) for e in ev)
    ok = ok and info['mu_tilt_alpha'] == 1.0 and info['n_boost'] == 0
    # the pilot draws really are tilted: median mu of attempted draws ~ sqrt(2*50)=10 under
    # alpha=1 vs 26 under uniform. Use the no-detection generator to see all draws.
    ev_all, _ = _run(1.0, 3, pilot_frac=1.0, n=4000, gen=_FakeGen(detect=False))
    med = float(np.median([e['magnification'] for e in ev_all]))
    ok = ok and 8.5 < med < 11.5
    return ok, f'{len(ev)} events; median mu of all draws = {med:.2f}'
guarded('test_mu_tilt_pilot_only_weight_is_rw_times_ratio', t_pilot_only_weight)


def t_topup():
    # Nothing flagged (ess_floor_fraction=0) -> uniform top-up branch, also tilted.
    ev, info = _run(1.0, 4, pilot_frac=0.5, n=2000, gen=_FakeGen(detect=False),
                    ess_floor_fraction=0.0)
    rw = _rw_fn(2000)
    ok = info['n_uniform_topup'] > 0 and info['n_boost'] == 0 and info['mu_tilt_alpha'] == 1.0
    ok = ok and all(np.isclose(e['weight'], rw(e['z'], e['magnification']) *
                               isamp.mu_tilt_ratio(e['magnification'], 1.0, LO, HI), rtol=1e-12)
                    for e in ev)
    topup_mu = [e['magnification'] for e in ev[1000:]]          # second half = top-up draws
    p = kstest(topup_mu, _tilt_cdf(1.0)).pvalue
    ok = ok and p > 1e-3 and len(ev) == 2000
    return ok, f'top-up {info["n_uniform_topup"]}, KS p(top-up mu ~ mu^-1)={p:.3f}'
guarded('test_mu_tilt_uniform_topup_branch_tilted', t_topup)


def t_boost_density_unchanged():
    # Pin the boost proposal to a known box so the full-mixture weight can be written
    # down by hand: q/p_uniform = f_pilot / r(mu) + f_boost * 1[box] / (|box| * p_uniform).
    box = {'kde': None, 'fallback': 'box', 'z_box': (0.4, 0.9), 'mu_box': (2.0, 8.0)}
    orig = isamp.fit_boost_proposal
    isamp.fit_boost_proposal = lambda *a, **k: dict(box)
    try:
        ev, info = _run(1.0, 7, pilot_frac=0.5, n=N)
        ev0, info0 = _run(0.0, 7, pilot_frac=0.5, n=N)
    finally:
        isamp.fit_boost_proposal = orig
    ok = info['n_boost'] > 0 and len(info['flagged_cells']) > 0
    tot = info['total_attempted']
    f_pilot = info['n_pilot'] / tot
    counts = np.array([c_n for c_n in info['boost_counts']])
    f_boost = counts.sum() / tot          # every cell shares the same box
    p_unif = 1.0 / ((Z_RANGE[1] - Z_RANGE[0]) * (HI - LO))
    p_box = 1.0 / ((0.9 - 0.4) * (8.0 - 2.0))
    rw = _rw_fn(N)
    bad = 0
    for e in ev:
        z, mu = e['z'], e['magnification']
        inbox = (0.4 <= z <= 0.9) and (2.0 <= mu <= 8.0)
        pm = f_pilot / (mu * np.log(25.0) / 48.0) + (f_boost * p_box / p_unif if inbox else 0.0)
        want = rw(z, mu) * info['attempt_correction'] / pm
        bad += not np.isclose(e['weight'], want, rtol=1e-10)
    boost_ev = [e for e in ev if e['origin'] == 'boost']
    pilot_ev = [e for e in ev if e['origin'] == 'pilot']
    # boost draws come from the (untilted) box, not from the mu^-1 pilot proposal
    in_box = all(0.4 <= e['z'] <= 0.9 and 2.0 <= e['magnification'] <= 8.0 for e in boost_ev)
    ok = ok and bad == 0 and len(boost_ev) > 0 and len(pilot_ev) > 0 and in_box
    # same RNG stream for the boost stage at alpha=0 vs 1 is not expected (pilot differs),
    # but the boost term of the mixture density is the same function: check alpha=0 too.
    f0 = info0['n_pilot'] / info0['total_attempted']
    fb0 = np.sum(info0['boost_counts']) / info0['total_attempted']
    bad0 = 0
    for e in ev0:
        z, mu = e['z'], e['magnification']
        inbox = (0.4 <= z <= 0.9) and (2.0 <= mu <= 8.0)
        pm = f0 + (fb0 * p_box / p_unif if inbox else 0.0)
        bad0 += not np.isclose(e['weight'], rw(z, mu) * info0['attempt_correction'] / pm, rtol=1e-10)
    ok = ok and bad0 == 0
    return ok, (f'{len(pilot_ev)} pilot + {len(boost_ev)} boost events, '
                f'{bad} / {bad0} weight mismatches (alpha=1 / alpha=0)')
guarded('test_mu_tilt_boost_density_unchanged', t_boost_density_unchanged)


def t_diag_weights():
    # The weights handed to diagnose_sparse_cells and fit_boost_proposal include r(mu).
    seen = {}
    orig_d, orig_f = isamp.diagnose_sparse_cells, isamp.fit_boost_proposal
    def spy_d(events, weights, *a, **k):
        seen['d'] = (list(events), np.array(weights)); return orig_d(events, weights, *a, **k)
    def spy_f(events, weights, *a, **k):
        seen['f'] = np.array(weights); return orig_f(events, weights, *a, **k)
    isamp.diagnose_sparse_cells, isamp.fit_boost_proposal = spy_d, spy_f
    try:
        _run(1.0, 8)
    finally:
        isamp.diagnose_sparse_cells, isamp.fit_boost_proposal = orig_d, orig_f
    evs, w = seen['d']
    rw = _rw_fn(N)
    want = np.array([rw(e['z'], e['magnification']) *
                     e['magnification'] * np.log(25.0) / 48.0 for e in evs])
    ok = np.allclose(w, want, rtol=1e-12) and 'f' in seen and np.allclose(seen['f'], want, rtol=1e-12)
    return ok, f'{len(evs)} pilot weights checked'
guarded('test_mu_tilt_diagnose_and_fit_weights_corrected', t_diag_weights)


def t_unlensed():
    np.random.seed(2)
    ev, info = isamp.generate_with_boosting(_FakeGen(detect=False), 200, 'unlensed', Z_RANGE,
                                            -19.0, 0.1, lambda z, mu: 1.0, pilot_frac=1.0,
                                            mu_tilt_alpha=1.0)
    ok = all(e['magnification'] == 1.0 and e['weight'] == 1.0 for e in ev)
    ok = ok and info['mu_tilt_alpha'] == 0.0
    return ok, f'{len(ev)} unlensed events, recorded alpha={info["mu_tilt_alpha"]}'
guarded('test_mu_tilt_unlensed_never_tilted', t_unlensed)


# --------------------------------------------------------------------------- unbiasedness / variance
SEEDS = range(20)
N_UNB = 4000                     # attempts per run for the unbiasedness / variance checks
_cache = {}
def _sums(alpha, pilot_frac=0.5):
    key = (alpha, pilot_frac)
    if key not in _cache:
        tot, low, nboost = [], [], 0
        for s in SEEDS:
            ev, info = _run(alpha, 100 + s, pilot_frac=pilot_frac, n=N_UNB)
            w = np.array([e['weight'] for e in ev])
            mu = np.array([e['magnification'] for e in ev])
            tot.append(w.sum()); low.append(w[mu < 5.0].sum())
            nboost += info['n_boost'] > 0
        _cache[key] = (np.array(tot), np.array(low), nboost)
    return _cache[key]


def t_unbiased():
    det, ok = [], True
    for alpha in (1.0, 0.0):
        tot, _, nboost = _sums(alpha)
        est, se = tot.mean(), tot.std(ddof=1) / np.sqrt(len(tot))
        z = (est - ANALYTIC) / se
        det.append(f'a={alpha}: est={est:.4f} analytic={ANALYTIC:.4f} SE={se:.4f} '
                   f'({z:+.2f} SE), boost fired in {nboost}/20')
        if alpha == 1.0:
            ok = abs(z) < 3.0 and nboost >= 5
    return ok, ' | '.join(det)
guarded('test_mu_tilt_unbiased_fakegen', t_unbiased)


def t_variance():
    det, ok = [], True
    for pf in (1.0, 0.5):
        _, low1, _ = _sums(1.0, pf)
        _, low0, _ = _sums(0.0, pf)
        v1, v0 = low1.var(ddof=1), low0.var(ddof=1)
        det.append(f'pilot_frac={pf}: var(mu<5) a=1 {v1:.3e} vs a=0 {v0:.3e} ({v0 / v1:.1f}x)')
        ok = ok and v1 < v0
    return ok, ' | '.join(det)
guarded('test_mu_tilt_lowmu_variance_reduced', t_variance)


# --------------------------------------------------------------------------- alpha=0 identical to HEAD
def t_alpha0_golden():
    from _equivalence import assert_matches_golden
    from make_golden import CASES
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.supernovae import redshift_limits
    det = []
    for name, kind, src, n, seed in CASES:
        z_range = redshift_limits(src, 'lsstr', 'lsstr')
        abs_mag, sigma = (-19.3, 0.5) if src == 'salt3' else (-17.9, 0.9)
        np.random.seed(seed)
        gen = MultiColourGenerator(src)
        if kind == 'generate_many':
            feats = gen.generate_many(n, 'lensed', z_range, abs_mag, sigma, mu_sampler=None)
        else:
            feats, info = isamp.generate_with_boosting(
                gen, n, 'lensed', z_range, abs_mag, sigma,
                rate_weight_fn=lambda z, mu: 1.0 / (1.0 + z), pilot_frac=0.85, mu_tilt_alpha=0.0)
            assert info['mu_tilt_alpha'] == 0.0
        assert_matches_golden(name, feats, np.random.get_state())
        det.append(f'{name} ({len(feats)})')
    return True, ', '.join(det)
guarded('test_mu_tilt_alpha0_identical', t_alpha0_golden)


# --------------------------------------------------------------------------- CLI / config
def t_cli():
    sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
    import run_dual_schema as rds
    cfg = lambda *a: rds.resolve_config(rds.build_parser().parse_args(list(a)))
    ok = cfg()['mu_tilt'] == 0.0 and all(cfg('--preset', p)['mu_tilt'] == 0.0 for p in rds.PRESETS)
    ok = ok and cfg('--mu-tilt', '1')['mu_tilt'] == 1.0
    ok = ok and cfg('--preset', 'v19_base', '--mu-tilt', '1.0')['mu_tilt'] == 1.0
    m = rds.build_manifest(rds.build_parser().parse_args(['--preset', 'v19_base', '--mu-tilt', '1']), 'S')
    ok = ok and m['config']['mu_tilt'] == 1.0
    # run_class threads it to generate_with_boosting as mu_tilt_alpha
    seen = {}
    saved = (rds.generate_with_boosting, rds.DualSchemaGenerator, rds.class_z_range)
    rds.generate_with_boosting = lambda *a, **k: (seen.update(k) or ([], {}))
    rds.DualSchemaGenerator = lambda *a, **k: None
    rds.class_z_range = lambda *a, **k: (0.1, 1.0)
    try:
        rds.run_class(rds.CLASSES[0], 10, 1, mu_tilt=1.0)
    finally:
        rds.generate_with_boosting, rds.DualSchemaGenerator, rds.class_z_range = saved
    ok = ok and seen.get('mu_tilt_alpha') == 1.0
    return ok, f"manifest mu_tilt={m['config']['mu_tilt']}, run_class -> mu_tilt_alpha={seen.get('mu_tilt_alpha')}"
guarded('test_mu_tilt_cli_preset_manifest', t_cli)


print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
if FAIL:
    print('FAILED:', FAIL)
    sys.exit(1)
