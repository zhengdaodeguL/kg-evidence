"""Run a MetaQA query or display results of the reproducible experiment."""
import argparse
import csv
from statistics import mean

from engine import calibrate, features, graph, learn, split, tie, walk
from fetch import ROOT, check


def ask(hops, question, drop, seed, all_answers):
    check()
    template, start = split(question)
    clean = graph()
    rules = learn(clean, hops, 5)
    if template not in rules:
        print('拒答  未识别问句模板，请使用 MetaQA vanilla 句式并核对跳数。')
        return
    index = graph(drop, seed) if drop else clean
    path = rules[template]
    witnesses, gaps, count = walk(index, start, path)
    print(f'{hops} 跳查询   删边率 {drop}%   种子 {seed}   找到 {len(witnesses)} 个候选')
    print('关系   ' + '  /  '.join(path))
    if not witnesses:
        print('拒答   图中没有从该实体出发的完整证据链。')
        return
    if drop and not all_answers:
        cal, cuts = calibrate(index, rules, hops)
        score = cal.score(features(path, witnesses, gaps, count))
        print(f'集合完整性估计 {score:.3f}    开发集阈值 {cuts["full"][0]:.3f}')
        if (score, tie(template, start)) < cuts['full']:
            print('拒答   已找到部分证据，仍有较高的漏答风险。')
            return
    print('答案   ' + ' | '.join(sorted(witnesses)))
    for answer in sorted(witnesses):
        print('证据   ' + ' -> '.join(witnesses[answer]))


def report():
    with (ROOT / 'results' / 'metrics.csv').open(encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream) if r['drop'] == '10']
    print('MetaQA 测试集   删边率 10%   3 个随机种子的均值')
    print('跳数    策略              覆盖率    作答完全匹配率')
    for h in ('2', '3'):
        for name, label in [('nonempty', '非空即答'), ('full', '路径校准')]:
            group = [r for r in rows if r['hops'] == h and r['policy'] == name]
            cov = mean(float(r['coverage']) for r in group)
            em = mean(float(r['em']) for r in group)
            print(f' {h}      {label}            {cov:6.2%}       {em:6.2%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('report', help='读取 results/metrics.csv 的实测摘要')
    query = sub.add_parser('ask', help='使用带方括号的 MetaQA 英文问句')
    query.add_argument('--hops', type=int, required=True, choices=(2, 3))
    query.add_argument('--drop', type=int, default=0, choices=(0, 5, 10, 20))
    query.add_argument('--seed', type=int, default=17)
    query.add_argument('--all', action='store_true', help='关闭非空结果的拒答筛选')
    query.add_argument('question')
    args = parser.parse_args()
    try:
        if args.mode == 'ask':
            ask(args.hops, args.question, args.drop, args.seed, args.all)
        else:
            report()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
