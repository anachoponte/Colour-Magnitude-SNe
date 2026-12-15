"""Local smoke run of every preset x class (Task 9): n attempts each, no exceptions.

Records n_attempted, n_detected, the annual-rate sum (sum of weights), ESS, max detected z,
z_range used, boost_info, and the attempted/detected counts above candidate z caps.
Also runs ``--preset v19_base --mu-tilt 1`` on the lensed classes (the mu-tilt on the real
generator) and compares each lensed class's rate with the alpha=0 run.

    CMSNE_OPSIM_DB=... python scripts/smoke_presets.py --n 2000 --out docs/figures/population_model/smoke/
"""
import argparse, json, os, sys, time, traceback
import numpy as np
from multiprocessing import Pool

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'scripts'))
import run_dual_schema as rds

ROUND_CAPS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
#: A z_cap is acceptable only if the rate-weighted share of the detected rate above it is below this
#: (in every source: each detectable preset at mu_tilt=0, plus the mu-tilted run for lensed classes).
CAP_TOLERANCE = 0.01


def _job(spec):
    preset, idx, tilt, n, seed = spec
    from cmsne.importance_sampling import effective_sample_size
    from cmsne.trajectory import DualSchemaGenerator
    argv = ['--preset', preset] + (['--mu-tilt', str(tilt)] if tilt is not None else [])
    cfg = rds.resolve_config(rds.build_parser().parse_args(argv))
    cls = rds.CLASSES[idx]
    attempted_z = []
    orig = DualSchemaGenerator.generate_one

    def spy(self, z, *a, **k):
        attempted_z.append(float(z))
        return orig(self, z, *a, **k)
    DualSchemaGenerator.generate_one = spy
    row = dict(preset=preset, mu_tilt=cfg['mu_tilt'], class_index=idx, cls=cls['name'])
    t0 = time.time()
    try:
        pop, zr, bi = rds.run_class(cls, n, seed + idx, z_range_mode=cfg['z_range_mode'],
                                    z_cap=cfg['z_cap'], igm=cfg['igm'], host_dust=cfg['host_dust'],
                                    template_set=cfg['template_set'], iin_model=cfg['iin_model'],
                                    mu_tilt=cfg['mu_tilt'])
    except Exception as e:
        row['error'] = repr(e)
        row['traceback'] = traceback.format_exc()
        return row
    finally:
        DualSchemaGenerator.generate_one = orig
    w = np.array([e['weight'] for e in pop], dtype=float)
    z = np.array([e['z'] for e in pop], dtype=float)
    az = np.array(attempted_z)
    boost_fired = bool(bi.get('n_boost', 0) > 0)
    row.update(detected_w=[float(x) for x in w])
    row.update(n_attempted=int(bi['total_attempted']), n_detected=len(pop),
               rate=float(w.sum()), ess=float(effective_sample_size(w)) if len(w) else 0.0,
               rate_sigma=float(np.sqrt(np.sum(w ** 2))),
               max_z=float(z.max()) if len(z) else None, z_range=[float(zr[0]), float(zr[1])],
               boost_fired=boost_fired, boost_info={k: v for k, v in bi.items() if k != 'flagged_cells'},
               n_flagged_cells=len(bi.get('flagged_cells', [])),
               attempted_z=[float(x) for x in np.round(az, 4)], detected_z=[float(x) for x in np.round(z, 4)],
               minutes=round((time.time() - t0) / 60, 2))
    return row


def share_above(z, w, cap):
    """Rate-weighted share of the detected rate at z > cap (cmsne.importance_sampling helper)."""
    from cmsne.importance_sampling import weighted_composition
    if len(z) == 0:
        return None
    return weighted_composition(np.asarray(z) > cap, w).get('True', 0.0)


def propose_caps(rows):
    """Advisory per-class z_cap, from the RATE-WEIGHTED detected redshift distribution.

    Sources per class: every detectable preset at mu_tilt=0, plus (lensed classes) the mu-tilted
    run. A candidate cap is acceptable only if, in every source, the weighted share of the
    detected rate above it is < CAP_TOLERANCE. The proposal is the smallest acceptable round
    value, never above the uncapped detectable limit. The unweighted max detected z (support) is
    reported and flagged only: with ESS of ~2-30 it is a noisy extreme, not a criterion."""
    from cmsne.importance_sampling import weighted_quantile
    out = {}
    for c in rds.CLASSES:
        rs = [r for r in rows if r['cls'] == c['name'] and r.get('max_z') is not None
              and r['preset'] != 'legacy']
        if not rs:
            continue
        unc = max(r['z_range'][1] for r in rs)
        cands = [v for v in ROUND_CAPS if v < unc] + [unc]
        table = []
        for cap in cands:
            shares = [share_above(r['detected_z'], r['detected_w'], cap) for r in rs]
            table.append(dict(cap=cap, max_weighted_share_above=max(shares),
                              per_source={('%s@a=%g' % (r['preset'], r['mu_tilt'])): sh
                                          for r, sh in zip(rs, shares)}))
        ok = [t['cap'] for t in table if t['max_weighted_share_above'] < CAP_TOLERANCE]
        cap = ok[0] if ok else unc
        mz = max(r['max_z'] for r in rs)
        q99 = {('%s@a=%g' % (r['preset'], r['mu_tilt'])): float(weighted_quantile(r['detected_z'], r['detected_w'], 0.99))
               for r in rs}
        out[c['name']] = dict(
            proposed_cap=cap, tolerance=CAP_TOLERANCE, uncapped_limit=unc,
            weighted_q99_z_max_over_sources=max(q99.values()), weighted_q99_z=q99,
            candidate_table=table,
            support_check=dict(max_detected_z_unweighted=mz, cap_below_max_detected_z=bool(cap < mz),
                               min_ess=min(r['ess'] for r in rs)),
            attempts_above_cap=sum(int(np.sum(np.array(r['attempted_z']) > cap)) for r in rs),
            total_attempts=sum(r['n_attempted'] for r in rs),
            detected_above_cap=sum(int(np.sum(np.array(r['detected_z']) > cap)) for r in rs),
            n_sources=len(rs))
    return out


def prefetch_templates():
    """Load every template of every preset serially before the pool starts, so parallel
    workers never race on sncosmo's first download of a file. sncosmo's DataMirror.abspath checks
    os.path.exists and then writes the file in place (open(...,'wb'), no temp file + rename), so a
    concurrent worker can read a half-written file. Precaution only: that is a plausible but
    unconfirmed explanation of the one first-run v19-2006t failure (traceback was not captured).
    Covers every source any worker can load (salt3, nugent-*, V19, the bb_supp UV-suppressed IIn
    source, via TemplateLibrary.sources for every preset x class) and the six LSST bandpasses."""
    from cmsne.templates import TemplateLibrary, load_source
    names = set()
    for cfg in rds.PRESETS.values():
        lib = TemplateLibrary(cfg['template_set'], iin_model=cfg['iin_model'])
        for c in rds.CLASSES:
            names.update(lib.sources(c['source']))
    import sncosmo
    for n in sorted(names):
        load_source(n)
    for b in ('lsstu', 'lsstg', 'lsstr', 'lssti', 'lsstz', 'lssty'):
        sncosmo.get_bandpass(b)
    print(f'prefetched {len(names)} templates', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--out', default='docs/figures/population_model/smoke/')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    specs = [(p, i, None, a.n, a.seed) for p in rds.PRESETS for i in range(len(rds.CLASSES))]
    specs += [('v19_base', i, 1.0, a.n, a.seed) for i, c in enumerate(rds.CLASSES) if c['kind'] == 'lensed']
    prefetch_templates()
    with Pool(a.procs) as pool:
        rows = []
        for r in pool.imap_unordered(_job, specs):
            print(r['preset'], r['mu_tilt'], r['cls'], r.get('error') or
                  f"det={r['n_detected']} rate={r['rate']:.3g} ess={r['ess']:.1f} maxz={r['max_z']}", flush=True)
            rows.append(r)
    rows.sort(key=lambda r: (r['preset'], r['mu_tilt'], r['class_index']))
    cmp_ = []
    for r in rows:
        if r['mu_tilt'] == 1.0 and 'error' not in r:
            b = next(x for x in rows if x['preset'] == 'v19_base' and x['mu_tilt'] == 0 and x['cls'] == r['cls'])
            sig = np.hypot(r['rate_sigma'], b['rate_sigma'])
            cmp_.append(dict(cls=r['cls'], rate_alpha0=b['rate'], rate_alpha1=r['rate'],
                             sigma_comb=float(sig),
                             z_score=float((r['rate'] - b['rate']) / sig) if sig > 0 else None,
                             ess_alpha0=b['ess'], ess_alpha1=r['ess']))
    summary = dict(n=a.n, seed=a.seed,
                   rows=[{k: v for k, v in r.items() if k not in ('attempted_z', 'detected_z', 'detected_w')} for r in rows],
                   mu_tilt_comparison=dict(note='z-scores are INDICATIVE only: sigma=sqrt(sum w^2) is unreliable at ESS 3-30, and both arms use the same seeds (seed+class index), so they are correlated, not independent', rows=cmp_), z_cap_proposal=propose_caps(rows))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'smoke_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    errs = [r for r in rows if 'error' in r]
    print(f'{len(rows)} runs, {len(errs)} errors')
    for r in errs:
        print('ERR', r['preset'], r['cls'], r['error'])
        print(r.get('traceback', ''))
    sys.exit(1 if errs else 0)


if __name__ == '__main__':
    main()
