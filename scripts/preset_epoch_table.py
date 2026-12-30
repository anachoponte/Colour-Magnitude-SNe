"""Per-epoch TPR/purity across population-model presets (Task 10, phase C2).

compare_presets.py reports a single reference epoch. The production-preset choice needs every
decision epoch, because purity varies strongly with it -- on brute15 the lensed_ia 0.1% purity
peaks at +14d (1.98%) and is ~5x lower by +60d (0.36%), so ranking presets at 60d alone can pick
the wrong one.

Reads results/<sens dir>/<preset>/rank/rank_candidates*.json and writes a compact CSV + markdown
of TPR, purity and ESS at every (preset, target, epoch, FPR budget). TPR is rate-weighted:
annual_tp / annual_tp_total, both from the validation split.

    python scripts/preset_epoch_table.py --run-dir results/sens_64909327 \
        --out-dir docs/figures/population_model/sensitivity
"""
import argparse, csv, json, os, sys

PRESET_ORDER = ('legacy', 'nugent_ext', 'v19_base', 'v19_base_supp', 'v19_iin', 'v19_raw')
TARGETS = {'lensed_ia': '', 'all_lensed': '_alllensed', 'lensed_sn1bc': '_snibc',
           'lensed_sn2l': '_sn2l', 'lensed_sn2n': '_sn2n', 'lensed_sn2p': '_sn2p'}
# operating_points keys carry a descriptive suffix; match on the budget prefix only.
BUDGETS = (('10%', '10%'), ('1%', '1%'), ('0.1%', '0.1%'))


def _op_for(ops, budget):
    for k, v in ops.items():
        if k.split()[0] == budget:
            return v
    return None


def collect(run_dir, presets):
    rows = []
    for preset in presets:
        rank_dir = os.path.join(run_dir, preset, 'rank')
        for target, suffix in TARGETS.items():
            path = os.path.join(rank_dir, 'rank_candidates%s.json' % suffix)
            if not os.path.exists(path):
                print('MISSING %s' % path, file=sys.stderr)
                continue
            with open(path) as fh:
                doc = json.load(fh)
            for epoch, ed in doc.get('by_decision_epoch', {}).items():
                tp_total = ed.get('annual_tp_total')
                ops = ed.get('operating_points', {})
                for budget, _ in BUDGETS:
                    op = _op_for(ops, budget)
                    if op is None:
                        continue
                    tpr = (op['annual_tp'] / tp_total) if tp_total else float('nan')
                    rows.append(dict(
                        preset=preset, target=target, epoch=epoch, fpr_budget=budget,
                        tpr=round(tpr, 6), purity_pct=round(op['purity_pct'], 4),
                        annual_tp=round(op['annual_tp'], 4),
                        annual_fp=round(op['annual_fp'], 2),
                        tp_ess=round(op['tp_ess'], 2),
                        fp_ess=round(op.get('fp_ess', float('nan')), 2),
                        calib_n_bg=ed.get('calib_n_bg'),
                        resolvable=op.get('resolvable'),
                        thin=bool(op.get('thin_sample'))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--presets', nargs='*', default=list(PRESET_ORDER))
    args = ap.parse_args()

    rows = collect(args.run_dir, args.presets)
    if not rows:
        print('no rows collected', file=sys.stderr)
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    cols = ['preset', 'target', 'epoch', 'fpr_budget', 'tpr', 'purity_pct',
            'annual_tp', 'annual_fp', 'tp_ess', 'fp_ess', 'calib_n_bg', 'resolvable', 'thin']
    csv_path = os.path.join(args.out_dir, 'epoch_table.csv')
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Markdown: purity at each epoch, one block per (target, budget).
    epochs = []
    for r in rows:
        if r['epoch'] not in epochs:
            epochs.append(r['epoch'])
    epochs.sort(key=lambda e: float(e.rstrip('d')))
    lines = ['# Per-epoch TPR / purity by preset', '',
             'Cells are `TPR / purity%`; `*` marks tp_ess < 10 (unresolved).', '']
    for target in TARGETS:
        for budget, _ in BUDGETS:
            lines += ['## %s @ %s FPR' % (target, budget), '',
                      '| preset | ' + ' | '.join(epochs) + ' |',
                      '|---' * (len(epochs) + 1) + '|']
            for preset in args.presets:
                cells = []
                for e in epochs:
                    m = [r for r in rows if r['preset'] == preset and r['target'] == target
                         and r['epoch'] == e and r['fpr_budget'] == budget]
                    if not m:
                        cells.append('-')
                    else:
                        r = m[0]
                        cells.append('%.3f / %.2f%%%s'
                                     % (r['tpr'], r['purity_pct'], '*' if r['thin'] else ''))
                lines.append('| %s | %s |' % (preset, ' | '.join(cells)))
            lines.append('')
    md_path = os.path.join(args.out_dir, 'epoch_table.md')
    with open(md_path, 'w') as fh:
        fh.write('\n'.join(lines))
    print('wrote %s (%d rows) and %s' % (csv_path, len(rows), md_path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
