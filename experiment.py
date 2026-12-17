"""Evaluate complete/incomplete MetaQA. Python 3.10+, standard library only."""
import csv
from statistics import mean

from engine import calibrate, examples, f1, features, graph, learn, tie, walk
from fetch import ROOT, check

OUT = ROOT / 'results'
SEEDS = (17, 43, 97)


def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def measure(index, rules, hops, drop, seed):
    cal, cuts = calibrate(index, rules, hops)
    records = []
    for i, (template, start, gold) in enumerate(examples(hops, 'test'), 1):
        path = rules[template]
        pred, gaps, count = walk(index, start, path)
        key = features(path, pred, gaps, count)
        row = dict(line=i, gold=len(gold), found=len(pred), extra=len(pred.keys()-gold),
                   exact=int(pred.keys() == gold), f1=f1(pred, gold), tie=tie(template, start))
        for name, depth in [('size', 1), ('full', 5)]:
            row[name] = cal.score(key[:depth]) if pred else 0.0
        records.append(row)
    if seed == SEEDS[0] and drop == 10:
        save(f'rows{hops}.csv', records)
    eligible = [r for r in records if r['found']]
    common = dict(hops=hops, drop=drop, seed=seed, facts=sum(map(len, index.values()))//2,
                  total=len(records), nonempty=len(eligible), extra=sum(r['extra'] > 0 for r in records))
    summary, curve = [], []

    def result(name, selected, threshold=''):
        n = len(selected)
        exact = sum(r['exact'] for r in selected)
        return dict(common, policy=name, threshold=threshold,
                    cutoff_hash=cuts[name][1] if threshold != '' else '', answered=n, correct=exact,
                    coverage=n/len(records), em=exact/n if n else '',
                    mean_f1=mean(r['f1'] for r in selected) if n else '',
                    total_em=exact/len(records), total_f1=sum(r['f1'] for r in selected)/len(records),
                    brier=mean((r[name]-r['exact'])**2 for r in eligible) if name in cuts else '')

    summary.append(result('nonempty', eligible))
    for name in cuts:
        def rank(row):
            return row[name], row['tie']
        ranked = sorted(eligible, key=rank, reverse=True)
        summary.append(result(name, [r for r in ranked if rank(r) >= cuts[name]], cuts[name][0]))
        # Retrospective ranking comparison with exactly the same number of answers.
        for pct in (10, 25, 50, 75, 90, 100):
            row = result(name, ranked[:len(eligible)*pct//100])
            curve.append(dict(row, fraction=pct))
    return summary, curve


def main():
    check()
    OUT.mkdir(exist_ok=True)
    clean = graph()
    baseline, summary, curves = [], [], []
    models = {}
    for hops in (2, 3):
        for shots in (1, 2, 5):
            rules = learn(clean, hops, shots)
            exact, sums, n = 0, 0, 0
            for template, start, gold in examples(hops, 'test'):
                answer = walk(clean, start, rules[template])[0]
                exact += answer.keys() == gold
                sums += f1(answer, gold)
                n += 1
            baseline.append(dict(hops=hops, shots=shots, examples=len(rules)*shots,
                                 templates=len(rules), total=n, correct=exact, em=exact/n, mean_f1=sums/n))
            if shots == 5:
                models[hops] = rules
    save('shots.csv', baseline)
    for drop in (0, 5, 10, 20):
        for seed in (SEEDS[:1] if drop == 0 else SEEDS):
            index = graph(drop, seed) if drop else clean
            for hops, rules in models.items():
                block, curve = measure(index, rules, hops, drop, seed)
                summary.extend(block)
                curves.extend(curve)
                print(f'hops={hops} drop={drop:2d}% seed={seed}  EM(nonempty)={block[0]["em"]:.4f}', flush=True)
    save('metrics.csv', summary)
    save('curve.csv', curves)


if __name__ == '__main__':
    main()
