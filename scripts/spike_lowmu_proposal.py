"""THROWAWAY SPIKE: would tilting the magnification draw toward low mu fix the
thin 0.1% FPR signal tail?

diag_tail_weights.py found that the thin lensed_sn2n / lensed_sn2l points at
the 0.1% budget are dominated by 1-3 events carrying 38-70% of the tail
weight, and that those events are low-magnification (mu ~ 3-7): the proposal
draws mu uniformly on [2, 50] against a rate falling roughly as mu^-3, so the
rare low-mu draws carry enormous weights.

Candidate fix: keep the production proposal p (pilot + boost) and tilt only
its mu draw, q(x) = p(x) h(mu) / C, with C = E_p[h(mu)] the normaliser over
ATTEMPTS. Every event's weight then becomes w' = w * C / h(mu) and draws are
redistributed accordingly. No new events are needed to estimate the effect:
for any selected set S (e.g. signal val events above the 0.1% threshold), at
fixed attempt count,

    E[sum_S w'] = sum_S w                         (unbiased either way)
    E[sum_S w'^2] ~= sum_S w^2 * p/q = sum_S w^2 * C / h(mu)

so   gain(S) = ESS_q / ESS_p ~= sum_S w^2 / sum_S w^2 * (C / h(mu)).

The tilt costs ESS wherever it thins the draws (high mu); the formula charges
that automatically. Undetected attempts are accounted for through C, which is
taken over the full attempt range, not over detected events.

Approximation: C is computed for a uniform mu draw on [2, 50]. That is exact
for the pilot (85% of attempts) and approximate for the boost draws, whose mu
marginal is concentrated in flagged cells. The estimate is also only as good as
the events actually drawn: it cannot see a heavier event that has not been
drawn yet. Both make this a screening number, not a guarantee.

Reported per target, epoch and budget (10%, 1%, 0.1%) plus the whole val
signal pool, for h(mu) = mu^-alpha over a range of alpha and for a simple
"oversample mu < 5 by a factor m" step.

Throwaway: no tests, not part of any production path.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from cmsne.trajectory import TrajectoryClassifier, reveal_up_to, TRAJECTORY_GRID
from cmsne.importance_sampling import effective_sample_size
from investigate_contaminant_properties import (
    TARGET_SIGNAL_CLASSES, TARGET_LABELS, load_data_tagged)
from validate_zcut_outofsample import split3
from rank_candidates import score_grouped_by_pattern, calibrate_thresholds

MU_RANGE = (2.0, 50.0)
BUDGETS = ['10% FPR (Standard Broker)', '1% FPR (Low Contamination)',
           '0.1% FPR (Strict Filter)']


def tilts():
    """name -> h(mu). Each is normalised by C over a uniform mu draw."""
    out = {f'mu^-{a:g}': (lambda a: (lambda mu: mu ** (-a)))(a)
           for a in (0.5, 1.0, 1.5, 2.0, 3.0)}
    for m in (2.0, 4.0, 8.0):
        out[f'x{m:g} below mu=5'] = (lambda m: (lambda mu: np.where(mu < 5.0, m, 1.0)))(m)
    return out


def normaliser(h):
    grid = np.linspace(*MU_RANGE, 200001)
    return float(np.mean(h(grid)))


def gain(w, mu, h, C):
    w = np.asarray(w, float)
    if w.size == 0:
        return float('nan')
    den = np.sum(w ** 2 * C / h(mu))
    return float(np.sum(w ** 2) / den) if den > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--target', choices=sorted(TARGET_SIGNAL_CLASSES), required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    signal_label, file_suffix = TARGET_LABELS[args.target]
    print(f'Loading {args.data_dir} for {signal_label}...', flush=True)
    signal, background, _ = load_data_tagged(args.data_dir, TARGET_SIGNAL_CLASSES[args.target])
    rng = np.random.default_rng(args.seed)          # same RNG use as rank_candidates
    train_sig, calib_sig, val_sig = split3(signal, rng)
    train_bg, calib_bg, _val_bg = split3(background, rng)
    del signal, background, _val_bg
    w_calib_sig = np.array([e['weight'] for e in calib_sig])
    w_calib_bg = np.array([e['weight'] for e in calib_bg])
    w_val = np.array([e['weight'] for e in val_sig])
    mu_val = np.array([e['magnification'] for e in val_sig])

    print(f'Fitting on {len(train_sig)}/{len(train_bg)}...', flush=True)
    clf = TrajectoryClassifier(target_fpr=0.10).fit(
        train_sig, train_bg, [e['weight'] for e in train_sig], [e['weight'] for e in train_bg])
    del train_sig, train_bg

    H = tilts()
    Cs = {name: normaliser(h) for name, h in H.items()}
    result = {'target': args.target, 'data_dir': args.data_dir, 'mu_range': MU_RANGE,
              'normalisers': Cs, 'whole_val_signal': {}, 'by_epoch': {}}
    result['whole_val_signal'] = {
        'ess': float(effective_sample_size(w_val)),
        'gain': {n: gain(w_val, mu_val, h, Cs[n]) for n, h in H.items()}}
    print('whole val signal: ESS=%.0f  ' % result['whole_val_signal']['ess'] +
          '  '.join(f'{n}:{g:.2f}x' for n, g in result['whole_val_signal']['gain'].items()),
          flush=True)

    for k, day in enumerate(TRAJECTORY_GRID):
        s_cs = score_grouped_by_pattern(clf, [reveal_up_to(e, k, TRAJECTORY_GRID) for e in calib_sig])
        s_cb = score_grouped_by_pattern(clf, [reveal_up_to(e, k, TRAJECTORY_GRID) for e in calib_bg])
        thresholds, _a, _r = calibrate_thresholds(s_cs, s_cb, w_calib_sig, w_calib_bg)
        s_val = score_grouped_by_pattern(clf, [reveal_up_to(e, k, TRAJECTORY_GRID) for e in val_sig])
        ep = {}
        for b in BUDGETS:
            sel = s_val >= thresholds[b]
            ess = float(effective_sample_size(w_val[sel]))
            g = {n: gain(w_val[sel], mu_val[sel], h, Cs[n]) for n, h in H.items()}
            ep[b] = {'n': int(sel.sum()), 'ess': ess, 'gain': g,
                     'projected_ess': {n: ess * v for n, v in g.items()}}
        result['by_epoch'][f'{day:.0f}d'] = ep
        b = ep[BUDGETS[2]]
        print(f'+{day:.0f}d 0.1%: n={b["n"]} ESS={b["ess"]:.1f} | ' +
              '  '.join(f'{n}:{v:.2f}x' for n, v in b['gain'].items()), flush=True)
        for bb in BUDGETS[:2]:
            print(f'   {bb[:4]:>4}: ESS={ep[bb]["ess"]:.1f} | ' +
                  '  '.join(f'{n}:{v:.2f}x' for n, v in ep[bb]['gain'].items()), flush=True)

    out = os.path.join(args.out_dir, f'spike_lowmu{file_suffix}.json')
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
