"""Reusable generator-equivalence harness.

Later tasks add physics switches that must leave default behaviour unchanged; they
prove it by generating the same events under two configurations and comparing.

    run_generation(source, n, seed, kind='lensed', **generator_kwargs)
        -> (features_list, rng_state)
    assert_equivalent(a, b)       NaN-aware per-key comparison, rtol=1e-12

Needs a real OpSim DB (set CMSNE_OPSIM_DB).
"""
import numpy as np


def run_generation(source, n, seed, kind='lensed', **generator_kwargs):
    """Generate ``n`` attempts of ``source`` under ``np.random.seed(seed)``.

    Returns ``(features_list, rng_state)`` where ``rng_state`` is
    ``np.random.get_state()`` after generation (to compare RNG consumption).
    ``generator_kwargs`` go to :class:`MultiColourGenerator`."""
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.supernovae import redshift_limits
    z_range = redshift_limits(source, 'lsstr', 'lsstr')
    abs_mag, sigma = (-19.3, 0.5) if source == 'salt3' else (-17.9, 0.9)
    np.random.seed(seed)
    gen = MultiColourGenerator(source, **generator_kwargs)
    feats = gen.generate_many(n, kind, z_range, abs_mag, sigma)
    return feats, np.random.get_state()


def assert_equivalent(a, b, rtol=1e-12):
    """Assert two ``(features_list, rng_state)`` results are equivalent."""
    fa, sa = a
    fb, sb = b
    assert len(fa) == len(fb), f'event counts differ: {len(fa)} vs {len(fb)}'
    for i, (ea, eb) in enumerate(zip(fa, fb)):
        assert set(ea) == set(eb), f'event {i}: keys differ'
        for k in ea:
            va, vb = np.asarray(ea[k], dtype=float), np.asarray(eb[k], dtype=float)
            np.testing.assert_allclose(va, vb, rtol=rtol, equal_nan=True,
                                       err_msg=f'event {i} key {k}')
    assert sa[0] == sb[0] and np.array_equal(sa[1], sb[1]) and sa[2:] == sb[2:], \
        'RNG state differs after generation'
