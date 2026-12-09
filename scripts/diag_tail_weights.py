"""Diagnose WHY signal ESS at the strict 0.1% FPR budget does not grow with N.

Finding 7: the ESS-targeted run generated 3.6-5.2x more lensed_sn2n /
lensed_sn2l events than the 15x run, yet signal ESS above the 0.1% threshold
stayed thin at +0d..+14d, and fell at several points. The working hypothesis
is that a handful of very heavily weighted events dominate the strictest
tier, so its ESS is set by where those few events fall relative to a
threshold that moves from run to run -- not by N.

This script tests that. It rebuilds EXACTLY the split, classifier and
thresholds rank_candidates.py uses (same seed, same code path), then, per
decision epoch, for signal val events scoring above each budget's threshold:

  * weight concentration: n, ESS, ESS/n, share of weight carried by the
    heaviest 1/3/10 events, number of events holding 50% of the weight, and
    ESS with the heaviest 1/3 removed;
  * where the heaviest events sit in the FULL val-signal weight distribution
    (are they globally extreme weights, or ordinary ones?);
  * threshold sensitivity: signal ESS at thresholds set to calib FPRs from
    0.07% to 0.13% -- if ESS swings by a large factor across that narrow
    range, the 0.1% ESS is a lottery on threshold placement;
  * the latent (z, magnification) of the heaviest tail events, against the
    val-signal population, to show which part of the proposal under-samples
    the tail.

Only signal val events and calib events are scored (val background is not
needed), so it is cheaper than rank_candidates.py. Writes
diag_tail_weights<suffix>.json to --out-dir.
"""
import argparse, json, os, sys

import numpy as np
from sklearn.metrics import roc_curve as _sklearn_roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from cmsne.trajectory import TrajectoryClassifier, reveal_up_to, TRAJECTORY_GRID
from cmsne.importance_sampling import effective_sample_size
from investigate_contaminant_properties import (
    TARGET_SIGNAL_CLASSES, TARGET_LABELS, TABLE_POINTS, load_data_tagged)
from validate_zcut_outofsample import split3
from rank_candidates import score_grouped_by_pattern, calibrate_thresholds

SWEEP_FPRS = [0.0007, 0.0008, 0.0009, 0.0010, 0.0011, 0.0012, 0.0013]
BUDGETS = ['1% FPR (Low Contamination)', '0.1% FPR (Strict Filter)']


def sweep_thresholds(s_cs, s_cb, w_cs, w_cb, fprs):
    """Thresholds at each calib FPR in ``fprs``, by the SAME rule as
    rank_candidates.calibrate_thresholds (weighted sklearn ROC, nearest ROC
    point to the target), so the 0.10% entry reproduces the production
    threshold exactly. Returns [(threshold, achieved_fpr), ...]."""
    y = np.r_[np.ones(len(s_cs)), np.zeros(len(s_cb))]
    fpr_c, _t, thr_c = _sklearn_roc_curve(y, np.r_[s_cs, s_cb],
                                          sample_weight=np.r_[w_cs, w_cb])
    # Same (non-stable) reordering as production: with tied FPRs it decides
    # which of several thresholds argmin returns.
    order = np.argsort(fpr_c)
    fpr_c, thr_c = fpr_c[order], thr_c[order]
    out = []
    for f in fprs:
        i = int(np.argmin(np.abs(fpr_c - f)))
        out.append((float(thr_c[i]), float(fpr_c[i])))
    return out


def concentration(w):
    w = np.sort(np.asarray(w, float))[::-1]
    n = w.size
    if n == 0:
        return {'n': 0}
    tot = w.sum()
    cum = np.cumsum(w) / tot
    out = {
        'n': int(n),
        'ess': float(effective_sample_size(w)),
        'ess_over_n': float(effective_sample_size(w) / n),
        'share_top1': float(cum[0]),
        'share_top3': float(cum[min(2, n - 1)]),
        'share_top10': float(cum[min(9, n - 1)]),
        'n_for_half_weight': int(np.searchsorted(cum, 0.5) + 1),
        'ess_without_top1': float(effective_sample_size(w[1:])) if n > 1 else 0.0,
        'ess_without_top3': float(effective_sample_size(w[3:])) if n > 3 else 0.0,
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--target', choices=sorted(TARGET_SIGNAL_CLASSES), required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-heaviest', type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    signal_label, file_suffix = TARGET_LABELS[args.target]
    print(f'Loading {args.data_dir} for {signal_label}...', flush=True)
    signal, background, _ = load_data_tagged(args.data_dir, TARGET_SIGNAL_CLASSES[args.target])

    # Identical RNG use to rank_candidates.main(), so split and fit match it.
    rng = np.random.default_rng(args.seed)
    train_sig, calib_sig, val_sig = split3(signal, rng)
    train_bg, calib_bg, _val_bg = split3(background, rng)
    del signal, background, _val_bg
    ws_tr = [e['weight'] for e in train_sig]
    wb_tr = [e['weight'] for e in train_bg]
    w_calib_sig = np.array([e['weight'] for e in calib_sig])
    w_calib_bg = np.array([e['weight'] for e in calib_bg])
    w_val_sig = np.array([e['weight'] for e in val_sig])
    z_val = np.array([e['z'] for e in val_sig])
    mu_val = np.array([e['magnification'] for e in val_sig])

    print(f'Fitting on {len(train_sig)}/{len(train_bg)}...', flush=True)
    clf = TrajectoryClassifier(target_fpr=0.10).fit(train_sig, train_bg, ws_tr, wb_tr)
    del train_sig, train_bg

    # Global context: the val-signal weight distribution as a whole.
    w_sorted = np.sort(w_val_sig)
    glob = {
        'n_val_sig': int(w_val_sig.size),
        'ess_val_sig': float(effective_sample_size(w_val_sig)),
        'weight_quantiles': {q: float(np.quantile(w_val_sig, q))
                             for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
        'share_of_weight_in_top_1pct': float(
            w_sorted[-max(1, w_sorted.size // 100):].sum() / w_sorted.sum()),
        'mu_quantiles': {q: float(np.quantile(mu_val, q)) for q in (0.1, 0.5, 0.9)},
        'z_quantiles': {q: float(np.quantile(z_val, q)) for q in (0.1, 0.5, 0.9)},
    }
    # Weight vs magnification: median and max weight per mu bin.
    mu_edges = np.array([2, 3, 5, 10, 20, 50.0001])
    glob['weight_by_mu_bin'] = []
    for lo, hi in zip(mu_edges[:-1], mu_edges[1:]):
        m = (mu_val >= lo) & (mu_val < hi)
        if m.any():
            glob['weight_by_mu_bin'].append({
                'mu_lo': float(lo), 'mu_hi': float(hi), 'n': int(m.sum()),
                'share_of_weight': float(w_val_sig[m].sum() / w_val_sig.sum()),
                'median_w': float(np.median(w_val_sig[m])), 'max_w': float(w_val_sig[m].max())})
    print(json.dumps(glob, indent=1), flush=True)

    result = {'target': args.target, 'data_dir': args.data_dir, 'global': glob, 'by_epoch': {}}
    for k, day in enumerate(TRAJECTORY_GRID):
        calib_sig_k = [reveal_up_to(e, k, TRAJECTORY_GRID) for e in calib_sig]
        calib_bg_k = [reveal_up_to(e, k, TRAJECTORY_GRID) for e in calib_bg]
        s_cs = score_grouped_by_pattern(clf, calib_sig_k)
        s_cb = score_grouped_by_pattern(clf, calib_bg_k)
        thresholds, achieved, _res = calibrate_thresholds(s_cs, s_cb, w_calib_sig, w_calib_bg)
        val_k = [reveal_up_to(e, k, TRAJECTORY_GRID) for e in val_sig]
        s_val = score_grouped_by_pattern(clf, val_k)
        del calib_sig_k, calib_bg_k, val_k

        ep = {'thresholds': {b: float(thresholds[b]) for b in BUDGETS}, 'budgets': {}}
        for b in BUDGETS:
            sel = s_val >= thresholds[b]
            w_sel = w_val_sig[sel]
            c = concentration(w_sel)
            if w_sel.size:
                c['heaviest_weight_quantile_in_val_sig'] = float(
                    np.searchsorted(w_sorted, w_sel.max(), side='right') / w_sorted.size)
                idx = np.where(sel)[0][np.argsort(w_sel)[::-1][:args.n_heaviest]]
                c['heaviest'] = [{'weight': float(w_val_sig[i]),
                                  'share': float(w_val_sig[i] / w_sel.sum()),
                                  'score': float(s_val[i]), 'z': float(z_val[i]),
                                  'mu': float(mu_val[i])} for i in idx]
                c['mu_quantiles_selected'] = {q: float(np.quantile(mu_val[sel], q))
                                              for q in (0.1, 0.5, 0.9)}
            ep['budgets'][b] = c

        # Threshold sensitivity around 0.1%.
        ep['sweep'] = []
        for f, (t, got) in zip(SWEEP_FPRS, sweep_thresholds(s_cs, s_cb, w_calib_sig,
                                                            w_calib_bg, SWEEP_FPRS)):
            sel = s_val >= t
            ep['sweep'].append({'calib_fpr_target': f, 'calib_fpr_achieved': got,
                                'threshold': t, 'n': int(sel.sum()),
                                'ess': float(effective_sample_size(w_val_sig[sel]))})
        ep['sweep_matches_production'] = bool(
            ep['sweep'][SWEEP_FPRS.index(0.0010)]['threshold'] == thresholds[BUDGETS[1]])
        result['by_epoch'][f'{day:.0f}d'] = ep

        b = ep['budgets'][BUDGETS[1]]
        print(f'\n+{day:.0f}d 0.1%: n={b.get("n")} ESS={b.get("ess", 0):.1f} '
              f'top1={b.get("share_top1", 0):.2f} top3={b.get("share_top3", 0):.2f} '
              f'half-weight in {b.get("n_for_half_weight")} events; '
              f'ESS w/o top1={b.get("ess_without_top1", 0):.1f} w/o top3={b.get("ess_without_top3", 0):.1f}',
              flush=True)
        print(f'  sweep (matches production: {ep["sweep_matches_production"]}): ' + ', '.join(f'{s["calib_fpr_target"]:.2%}->{s["ess"]:.1f}' for s in ep['sweep']),
              flush=True)
        for h in b.get('heaviest', [])[:5]:
            print(f'  heavy: w_share={h["share"]:.2f} z={h["z"]:.2f} mu={h["mu"]:.2f} '
                  f'score={h["score"]:.4f}', flush=True)

    out = os.path.join(args.out_dir, f'diag_tail_weights{file_suffix}.json')
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
