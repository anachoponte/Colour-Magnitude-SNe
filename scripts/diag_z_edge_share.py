"""How much rate-weighted detected population piles up near each class's z cap?

The generator draws z in [0, z_cap] with z_cap = redshift_limits(source,
'lsstr', 'lsstr')[1]. If a large share of the detected, rate-weighted
population sits just below that cap, the cap truncates the population. This
is the "before" measurement for widening the z range.

Per class (one pickle loaded at a time, freed before the next) it records:
  * z_cap and where it came from (manifest/summary z_range if recorded, else
    the pickle's own z_range, else redshift_limits);
  * rate-weighted share of detected weight with z > 0.9 z_cap
    (share_top10pct) and z > 0.75 z_cap (share_top25pct), each with a
    bootstrap 68% interval (1000 event resamples, seed 0);
  * weighted z quantiles 0.5 / 0.9 / 0.99 (importance_sampling.weighted_quantile);
  * n and ESS of each slice and of the full class.

The OpSim DB path is read from the run's manifest.json and recorded.
Writes z_edge_<class>.json to --out-dir.
"""
import argparse, json, os, pickle, sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, '..'))

from cmsne.importance_sampling import effective_sample_size, weighted_quantile
from cmsne.supernovae import redshift_limits

QUANTILES = (0.5, 0.9, 0.99)
SLICES = (('share_top10pct', 0.9), ('share_top25pct', 0.75))
N_BOOT = 1000


def weighted_share(z, w, thr):
    """Share of total weight carried by events with z > thr."""
    tot = float(np.sum(w))
    return float(np.sum(w[z > thr]) / tot) if tot > 0 else float('nan')


def bootstrap_share(z, w, thr, n_boot=N_BOOT, seed=0, level=0.68):
    """(lo, hi) bootstrap interval of weighted_share, resampling events."""
    rng = np.random.default_rng(seed)
    n = len(z)
    vals = np.empty(n_boot)
    hit = (z > thr)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        wb = w[idx]
        tot = wb.sum()
        vals[b] = wb[hit[idx]].sum() / tot if tot > 0 else np.nan
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(vals, [a, 100 - a])
    return float(lo), float(hi)


def resolve_z_cap(name, source, manifest, summary, pkl_meta):
    """z_cap and its provenance. Preference: manifest/summary z_range, then the
    pickle's recorded z_range, then redshift_limits."""
    for label, d in (('manifest', manifest), ('summary', summary)):
        zr = (d or {}).get('z_range')
        if isinstance(zr, dict):
            zr = zr.get(name)
        if zr is not None:
            return float(zr[1]), label
    zr = (pkl_meta or {}).get('z_range')
    if zr is not None:
        return float(zr[1]), 'pickle_z_range'
    return float(redshift_limits(source, 'lsstr', 'lsstr')[1]), 'redshift_limits'


def analyse_class(name, source, manifest, summary, pkl):
    events = pkl['events']
    z = np.array([e['z'] for e in events], float)
    w = np.array([e['weight'] for e in events], float)
    z_cap, cap_src = resolve_z_cap(name, source, manifest, summary, pkl)
    out = {
        'class': name, 'source': source, 'z_cap': z_cap, 'z_cap_source': cap_src,
        'n': int(len(z)), 'ess': float(effective_sample_size(w)),
        'z_max_observed': float(z.max()) if len(z) else None,
        'z_quantiles': {f'{q:g}': float(weighted_quantile(z, w, q)) for q in QUANTILES},
    }
    for key, frac in SLICES:
        thr = frac * z_cap
        m = z > thr
        lo, hi = bootstrap_share(z, w, thr)
        out[key] = {
            'threshold_z': float(thr), 'z_frac_of_cap': frac,
            'share': weighted_share(z, w, thr),
            'ci68': [lo, hi],
            'n': int(m.sum()), 'ess': float(effective_sample_size(w[m])),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', required=True, help='run dir with <class>.pkl and manifest.json')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    from run_dual_schema import CLASSES
    src_of = {c['name']: c['source'] for c in CLASSES}

    with open(os.path.join(args.data_dir, 'manifest.json')) as f:
        manifest = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    for name in manifest.get('classes', list(src_of)):
        summ_path = os.path.join(args.data_dir, f'{name}.summary.json')
        summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
        with open(os.path.join(args.data_dir, f'{name}.pkl'), 'rb') as f:
            pkl = pickle.load(f)
        res = analyse_class(name, src_of[name], manifest, summary, pkl)
        del pkl
        res['opsim_db'] = manifest.get('opsim_db')
        res['data_dir'] = args.data_dir
        with open(os.path.join(args.out_dir, f'z_edge_{name}.json'), 'w') as f:
            json.dump(res, f, indent=2)
        print(f"{name:16s} z_cap={res['z_cap']:.3f} ({res['z_cap_source']})  "
              f"top10%={res['share_top10pct']['share']:.4f} "
              f"[{res['share_top10pct']['ci68'][0]:.4f},{res['share_top10pct']['ci68'][1]:.4f}]  "
              f"top25%={res['share_top25pct']['share']:.4f}", flush=True)


if __name__ == '__main__':
    main()
