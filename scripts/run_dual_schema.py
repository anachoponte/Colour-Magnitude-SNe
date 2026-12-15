"""Dual-schema production run for the sequential CMD classifier design.

Runs each transient class through a real OpSim cadence and records BOTH the
static two-point colour vector (cmsne.multicolour.event_multicolour) and the
full N-point trajectory (cmsne.trajectory.event_trajectory) for every event,
via cmsne.trajectory.DualSchemaGenerator -- see
docs/superpowers/specs/2026-10-22-sequential-cmd-classifier-design.md.

This is the production data source cmsne.comparison.compare_classifiers needs
to run on real, simulated-at-scale data instead of only its synthetic test
fixture: every event carries both schemas, so a fitted static ColourClassifier
and a fitted TrajectoryClassifier can score the same events directly.

Classes (10): lensed SN Ia (signal); unlensed SN Ia; and every core-collapse
template, lensed and unlensed -- identical class table to
scripts/run_multicolour.py and scripts/run_trajectory.py, so results from all
three productions are directly comparable.

    python scripts/run_dual_schema.py --n 100000              # all classes, serial
    python scripts/run_dual_schema.py --class-index 0 --n 100000 --out results/dual
"""
import argparse, json, os, pickle, platform, subprocess, sys, time, traceback
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from cmsne.lsst import contaminant_info
from cmsne.supernovae import redshift_limits, detectable_redshift_range
from cmsne.trajectory import DualSchemaGenerator
from cmsne.multicolour import rate_weight
from cmsne.importance_sampling import generate_with_boosting

# Class table: (name, sncosmo source, 'lensed'/'unlensed', rate-kind, abs_mag, sigma)
# Identical to scripts/run_multicolour.py's and scripts/run_trajectory.py's
# CLASSES, so all three productions cover the same population and are
# directly comparable.
CLASSES = [
    dict(name='lensed_Ia',   source='salt3', kind='lensed',   rate='sig', am=-19.23, sd=0.10),
    dict(name='unlensed_Ia', source='salt3', kind='unlensed', rate='uIa', am=-19.23, sd=0.10),
]
for _am, _sd, _src in contaminant_info:
    _short = _src.replace('nugent-', '')
    CLASSES.append(dict(name=f'unlensed_{_short}', source=_src, kind='unlensed', rate='uCC', am=_am, sd=_sd))
    CLASSES.append(dict(name=f'lensed_{_short}',   source=_src, kind='lensed',   rate='lCC', am=_am, sd=_sd))


def _git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=_ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        # No .git (e.g. code rsynced to a cluster): CMSNE_GIT_COMMIT carries the local sha.
        return os.environ.get('CMSNE_GIT_COMMIT', 'unknown')


# Named configurations. Each preset fixes every overridable physics flag; an explicit flag
# on the command line wins over the preset, and with no preset the DEFAULTS apply.
# z_cap is None everywhere (set per run with --z-cap). SN Ia stays salt3 / no host dust.
# mu_tilt is 0 (uniform pilot magnification) everywhere; production sets --mu-tilt 1.
_R14 = 'r14_vincenzi21'
PRESETS = {
    'legacy':        dict(template_set='nugent',  z_range_mode='rband',      igm=False, host_dust=None, iin_model='bb', mu_tilt=0.0),
    'nugent_ext':    dict(template_set='nugent',  z_range_mode='detectable', igm=True,  host_dust=_R14, iin_model='bb', mu_tilt=0.0),
    'v19_base':      dict(template_set='v19',     z_range_mode='detectable', igm=True,  host_dust=_R14, iin_model='bb', mu_tilt=0.0),
    'v19_base_supp': dict(template_set='v19',     z_range_mode='detectable', igm=True,  host_dust=_R14, iin_model='bb_supp', mu_tilt=0.0),
    'v19_iin':       dict(template_set='v19',     z_range_mode='detectable', igm=True,  host_dust=_R14, iin_model='v19', mu_tilt=0.0),
    'v19_raw':       dict(template_set='v19_raw', z_range_mode='detectable', igm=True,  host_dust=None, iin_model='bb', mu_tilt=0.0),
}
DEFAULTS = dict(template_set='nugent', z_range_mode='rband', z_cap=None, igm=False,
                host_dust=None, iin_model='bb', mu_tilt=0.0)


TEMPLATE_SETS = ('nugent', 'v19', 'v19_raw')
IIN_MODELS = ('v19', 'bb', 'bb_supp')
Z_RANGE_MODES = ('rband', 'detectable')


def resolve_config(args):
    """Resolved physics configuration: DEFAULTS, then the preset, then explicit flags.

    ``args`` is a parsed namespace in which every overridable flag defaults to None
    ("not given"). ``--host-dust none`` explicitly turns host dust off over a preset."""
    cfg = dict(DEFAULTS)
    if getattr(args, 'preset', None):
        cfg.update(PRESETS[args.preset])
    for k in DEFAULTS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    if isinstance(cfg['host_dust'], str) and cfg['host_dust'].lower() == 'none':
        cfg['host_dust'] = None
    _validate_config(cfg)
    return cfg


def _validate_config(cfg):
    """Raise ValueError for any invalid resolved value, before any generation starts
    (main() otherwise swallows per-class exceptions, so a typo would silently skip classes)."""
    from cmsne.dust import HOST_DUST_PRIORS
    if cfg['host_dust'] is not None and cfg['host_dust'] not in HOST_DUST_PRIORS:
        raise ValueError('unknown host_dust %r; choose from %s or none'
                         % (cfg['host_dust'], sorted(HOST_DUST_PRIORS)))
    if cfg['template_set'] not in TEMPLATE_SETS:
        raise ValueError('unknown template_set %r; choose from %s' % (cfg['template_set'], TEMPLATE_SETS))
    if cfg['iin_model'] not in IIN_MODELS:
        raise ValueError('unknown iin_model %r; choose from %s' % (cfg['iin_model'], IIN_MODELS))
    if cfg['template_set'] == 'nugent' and cfg['iin_model'] != 'bb':
        raise ValueError("iin_model %r needs a V19 template_set; with template_set 'nugent' "
                         "it must be 'bb'" % (cfg['iin_model'],))
    if cfg['z_range_mode'] not in Z_RANGE_MODES:
        raise ValueError('unknown z_range_mode %r; choose from %s' % (cfg['z_range_mode'], Z_RANGE_MODES))
    if cfg['z_cap'] is not None and not cfg['z_cap'] > 0:
        raise ValueError('z_cap must be > 0, got %r' % (cfg['z_cap'],))
    if not cfg['mu_tilt'] >= 0:
        raise ValueError('mu_tilt must be >= 0, got %r' % (cfg['mu_tilt'],))


def build_manifest(args, stamp):
    """Run manifest: resolved config, preset name, provenance (git commit, OpSim DB, sncosmo)."""
    import sncosmo
    from cmsne.config import MY_OPSIM_DB
    return {'started_utc': stamp, 'git_commit': _git_commit(),
            'host': platform.node(), 'python': platform.python_version(),
            'sncosmo_version': sncosmo.__version__,
            'opsim_db': MY_OPSIM_DB,
            'preset': getattr(args, 'preset', None), 'config': resolve_config(args),
            'n_per_class': args.n, 'min_detections': args.min_detections,
            'classes': [c['name'] for c in CLASSES]}


def class_z_range(source, z_range_mode='rband', z_cap=None, template_set='nugent',
                  iin_model='bb'):
    """Redshift sampling range for one class.

    With a multi-template ``template_set`` the range is the union over the class's
    templates (``z_max`` from the bluest-covering one), so no template is truncated.

    ``'rband'``: where the template covers observed r (the historical range).
    ``'detectable'``: where the event is detectable in any LSST band
    (:func:`cmsne.supernovae.detectable_redshift_range`), optionally capped by
    ``z_cap``. The SN Ia rate comes from an interpolated DTD grid, so the Ia range
    is also capped at that grid's maximum redshift.
    """
    from cmsne.templates import TemplateLibrary, load_source
    lib = TemplateLibrary(template_set, iin_model=iin_model)
    multi = lib.is_multi(source) and source != 'salt3'
    if z_range_mode == 'rband':
        if not multi:
            return redshift_limits(source, 'lsstr', 'lsstr')
        rngs = [redshift_limits(load_source(s), 'lsstr', 'lsstr') for s in lib.sources(source)]
        return min(r[0] for r in rngs), max(r[1] for r in rngs)
    if z_range_mode != 'detectable':
        raise ValueError(f'unknown z_range_mode {z_range_mode!r}')
    if source == 'salt3':
        from cmsne.sn_rates import rate_grid
        grid_max = float(np.max(rate_grid()[0]))
        z_cap = grid_max if z_cap is None else min(float(z_cap), grid_max)
    if multi:
        return detectable_redshift_range([load_source(s) for s in lib.sources(source)],
                                         z_cap=z_cap)
    return detectable_redshift_range(source, z_cap=z_cap)


def run_class(cls, n, seed, min_detections=5, pilot_frac=0.85,
              z_range_mode='rband', z_cap=None, igm=False, host_dust=None,
              template_set='nugent', iin_model='bb', mu_tilt=0.0):
    np.random.seed(seed)
    z_range = class_z_range(cls['source'], z_range_mode, z_cap, template_set=template_set,
                            iin_model=iin_model)
    # cls['source'] stays the Nugent name: it keys CC_FRACTIONS and the rate weight.
    # With a V19 template_set each event's own template is recorded as 'template'.
    gen = DualSchemaGenerator(cls['source'], min_detections=min_detections, igm=igm,
                             host_dust=host_dust, template_set=template_set,
                             iin_model=iin_model)
    pop, boost_info = generate_with_boosting(
        gen, n, cls['kind'], z_range, cls['am'], cls['sd'],
        rate_weight_fn=lambda z, mu: rate_weight(
            cls['rate'], z, mu, source=cls['source'],
            z_range=z_range, magnification_range=(2.0, 50.0),
            n_attempted=n
        ),
        pilot_frac=pilot_frac, mu_tilt_alpha=mu_tilt)
    for e in pop:
        e['class'] = cls['name']
    return pop, z_range, boost_info


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=100000, help='attempts per class')
    ap.add_argument('--class-index', type=int, default=None, help='run one class (array mode)')
    ap.add_argument('--min-detections', type=int, default=5,
                    help='minimum detected visits (SNR > 5) required for event detection (default: 5, Ponte Perez et al. 2025)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--preset', choices=sorted(PRESETS), default=None,
                    help='named physics configuration (see PRESETS); explicit flags below override it. '
                         'No preset = the flag defaults (identical to --preset legacy)')
    ap.add_argument('--z-range-mode', choices=['rband', 'detectable'], default=None,
                    help="redshift sampling range: 'rband' = template covers observed r (default); "
                         "'detectable' = detectable in any LSST band")
    ap.add_argument('--z-cap', type=float, default=None, help='upper bound on the sampled redshift')
    ap.add_argument('--igm', action=argparse.BooleanOptionalAction, default=None,
                    help='apply Inoue+2014 IGM absorption (default: off); --no-igm overrides a preset')
    ap.add_argument('--host-dust', default=None, metavar='PRIOR',
                    help='host-galaxy dust prior for core-collapse events, a key of '
                         'cmsne.dust.HOST_DUST_PRIORS (default: none; "none" overrides a preset)')
    ap.add_argument('--template-set', choices=['nugent', 'v19', 'v19_raw'], default=None,
                    help="per-event SED templates for core-collapse classes: 'nugent' = one "
                         "Nugent template per class (default); 'v19' = Vincenzi+2019 -corr; "
                         "'v19_raw' = Vincenzi+2019 non-corrected (cmsne.templates)")
    ap.add_argument('--iin-model', choices=['v19', 'bb', 'bb_supp'], default=None,
                    help="SN IIn template under --template-set v19/v19_raw: 'bb' = nugent-sn2n, "
                         "a pure blackbody (default 'bb'); 'bb_supp' = blackbody with the Ponte Perez+2025 "
                         "Eq. 10 UV suppression (cmsne.uv_suppression); 'v19' = V19 IIn templates. "
                         "Must be 'bb' with --template-set nugent (rejected otherwise)")
    ap.add_argument('--mu-tilt', type=float, default=None, metavar='ALPHA',
                    help='draw the pilot magnification of lensed classes from p ~ mu^-ALPHA on '
                         '[2, 50] instead of uniformly, with exact importance-weight correction '
                         '(cmsne.importance_sampling.generate_with_boosting). Default 0 = uniform; '
                         'production uses 1')
    ap.add_argument('--no-boost', action='store_true', help='disable sparse-corner boosting (pilot_frac=1.0)')
    return ap


def main():
    args = build_parser().parse_args()
    config = resolve_config(args)

    which = [args.class_index] if args.class_index is not None else list(range(len(CLASSES)))

    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    out = args.out or os.path.join(_ROOT, 'results', f'dual_{stamp}')
    os.makedirs(out, exist_ok=True)
    if args.class_index is None or args.class_index == 0:
        with open(os.path.join(out, 'manifest.json'), 'w') as f:
            json.dump(build_manifest(args, stamp), f, indent=2)
    print(f'output dir : {out}\ncommit     : {_git_commit()}\nmin det    : {args.min_detections}\n'
          f'preset     : {args.preset}\nconfig     : {config}\n', flush=True)

    run_start = time.time()
    failed = []
    for i in which:
        cls = CLASSES[i]
        t0 = time.time()
        print(f'[{i}] {cls["name"]} ...', flush=True)
        try:
            pop, zr, boost_info = run_class(cls, args.n, args.seed + i,
                                            min_detections=args.min_detections,
                                            pilot_frac=1.0 if args.no_boost else 0.85,
                                            z_range_mode=config['z_range_mode'], z_cap=config['z_cap'],
                                            igm=config['igm'], host_dust=config['host_dust'],
                                            template_set=config['template_set'],
                                            iin_model=config['iin_model'],
                                            mu_tilt=config['mu_tilt'])
        except Exception as e:
            print(f'  FAILED {cls["name"]}: {e!r}', flush=True)
            failed.append((cls['name'], repr(e), traceback.format_exc()))
            print(failed[-1][2], flush=True)
            continue
        with open(os.path.join(out, f'{cls["name"]}.pkl'), 'wb') as f:
            pickle.dump({'class': cls['name'], 'rate': cls['rate'], 'z_range': zr,
                         'n_attempted': args.n, 'events': pop, 'boost_info': boost_info},
                        f, protocol=pickle.HIGHEST_PROTOCOL)
        tot_rate = float(np.sum([e['weight'] for e in pop])) if pop else 0.0
        row = {'class': cls['name'], 'kept': len(pop), 'n_attempted': args.n,
               'min_detections': args.min_detections,
               'annual_detection_rate': tot_rate,
               'minutes': round((time.time() - t0) / 60, 2)}
        json.dump(row, open(os.path.join(out, f'{cls["name"]}.summary.json'), 'w'), indent=2)
        print(f'  kept {row["kept"]}/{args.n}  annual_rate={tot_rate:.4e}/yr  [{row["minutes"]:.1f} min]', flush=True)

    print(f'\ntotal {(time.time() - run_start) / 3600:.2f} h  ->  {out}', flush=True)
    if failed:
        print(f'\n!!! {len(failed)} CLASS(ES) FAILED:', flush=True)
        for name, err, _tb in failed:
            print(f'!!!   {name}: {err}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
