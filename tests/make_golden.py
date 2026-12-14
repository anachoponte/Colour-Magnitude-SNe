"""Generate the golden fixture tests/fixtures/golden_cf79e32.pkl.

The fixture freezes generator output from the PRE-plan code (commit cf79e32, before
the Task 2 speed-ups), so later switches (IGM, z-range, ...) can be shown to leave
default behaviour unchanged against an independent reference, not against themselves.

It must be run against the OLD code, not the working tree:

    D=<scratch>/golden_cf79e32
    git archive -o <scratch>/g.tar cf79e32 && mkdir -p $D && tar -xf <scratch>/g.tar -C $D
    CMSNE_OPSIM_DB=~/opsim_data/baseline_v5.3.5_10yrs.db PYTHONPATH=$D \\
        conda run -n cmsne-env python tests/make_golden.py tests/fixtures/golden_cf79e32.pkl

(``cmsne`` is imported from PYTHONPATH; this file's own directory is on sys.path but
contains no ``cmsne``.) The script prints the cmsne module path it used.

Contents: {name: {'features': [...], 'rng_sha256': str}} for each case in CASES.
RNG hash: see ``rng_hash`` (shared with tests/_equivalence.assert_matches_golden).
"""
import hashlib, os, pickle, sys
import numpy as np

CASES = []                                     # (name, kind, source, n, seed)
for _src in ('salt3', 'nugent-sn2p'):
    CASES.append((f'generate_many/{_src}', 'generate_many', _src, 120, 3))
    CASES.append((f'boosting/{_src}', 'boosting', _src, 150, 4))


def rng_hash(state):
    """sha256 over the numpy legacy RNG state tuple (name, keys, pos, has_gauss, gauss)."""
    h = hashlib.sha256()
    h.update(str(state[0]).encode())
    h.update(np.asarray(state[1]).tobytes())
    h.update(repr(tuple(int(x) if i != 4 else float(x) for i, x in enumerate(state[2:]))).encode())
    return h.hexdigest()


def run_case(kind, source, n, seed, **generator_kwargs):
    """Run one case with whatever ``cmsne`` is importable. Returns (features, rng_state)."""
    from cmsne.multicolour import MultiColourGenerator
    from cmsne.supernovae import redshift_limits
    z_range = redshift_limits(source, 'lsstr', 'lsstr')
    abs_mag, sigma = (-19.3, 0.5) if source == 'salt3' else (-17.9, 0.9)
    np.random.seed(seed)
    gen = MultiColourGenerator(source, **generator_kwargs)
    if kind == 'generate_many':
        feats = gen.generate_many(n, 'lensed', z_range, abs_mag, sigma)
    else:
        from cmsne.importance_sampling import generate_with_boosting
        feats, _ = generate_with_boosting(
            gen, n, 'lensed', z_range, abs_mag, sigma,
            rate_weight_fn=lambda z, mu: 1.0 / (1.0 + z), pilot_frac=0.85)
    return feats, np.random.get_state()


if __name__ == '__main__':
    out = sys.argv[1]
    import cmsne
    print('cmsne from', os.path.dirname(cmsne.__file__))
    golden = {}
    for name, kind, src, n, seed in CASES:
        feats, state = run_case(kind, src, n, seed)
        golden[name] = {'features': feats, 'rng_sha256': rng_hash(state)}
        print(f'{name}: {len(feats)} events')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(golden, f, protocol=4)
    print('wrote', out, os.path.getsize(out), 'bytes')
