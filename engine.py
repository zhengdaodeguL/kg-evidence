"""MetaQA: weak supervision from answer sets, directed traversal and selective QA."""
from collections import defaultdict
from hashlib import sha256
import re

from fetch import DATA

ROLES = ('directed_by', 'starred_actors', 'written_by')
ENDS = ROLES + ('has_genre', 'in_language', 'release_year')
PATHS = {
    2: [('^' + r, s) for r in ROLES for s in ENDS] + [(r, '^' + r) for r in ROLES],
    3: [(r, '^' + r, s) for r in ROLES for s in ENDS if r != s],
}


def split(question):
    match = re.fullmatch(r'([^\[\]]*)\[(.+)\]([^\[\]]*)', question.strip())
    if not match:
        raise ValueError('请用一对方括号标出主题实体')
    before, entity, after = match.groups()
    return before + '@' + after, entity


def examples(hops, part):
    with (DATA / f'{hops}_{part}.txt').open(encoding='utf-8') as stream:
        for row in stream:
            q, a = row.rstrip('\r\n').split('\t')
            template, start = split(q)
            yield template, start, set(a.split('|'))


def graph(drop=0, seed=17):
    """One mask per original fact. Never keep a deleted edge in reverse."""
    index = defaultdict(set)
    with (DATA / 'kb.txt').open(encoding='utf-8') as stream:
        for row in stream:
            fact = row.rstrip('\r\n')
            head, rel, tail = fact.split('|')
            if rel not in ENDS:
                continue
            if drop and int.from_bytes(sha256(f'{seed}|{fact}'.encode()).digest()[:8], 'big') % 100 < drop:
                continue
            index[head, rel].add(tail)
            index[tail, '^' + rel].add(head)
    return {k: tuple(sorted(v)) for k, v in index.items()}


def walk(index, start, path):
    """Return one witness per unique answer plus path diagnostics before any label lookup."""
    frontier = [(start,)]
    gaps = []
    for rel in path:
        following = []
        blocked = 0
        for trail in frontier:
            n = len(following)
            for tail in index.get((trail[-1], rel), ()):
                # People and films may share a name. Only hop two returns to the start type.
                if len(trail) != 2 or tail != start:
                    following.append(trail + (tail,))
            blocked += len(following) == n
        gaps.append(blocked / len(frontier) if frontier else 1.0)
        frontier = following
    return {trail[-1]: trail for trail in frontier}, gaps, len(frontier)


def f1(predicted, gold):
    return 2 * len(gold.intersection(predicted)) / (len(predicted) + len(gold))


def learn(index, hops, shots):
    groups = defaultdict(list)
    for template, start, gold in examples(hops, 'train'):
        if len(groups[template]) < shots:
            groups[template].append((start, gold))
    rules = {}
    for template, sample in groups.items():
        def score(path):
            return sum(f1(walk(index, start, path)[0], gold) for start, gold in sample)
        rules[template] = max(PATHS[hops], key=score)
    return rules


def features(path, witnesses, gaps, count):
    """Nested groups from broad to specific. Number of answers binned as 1, 2–3, 4–7, 8–15, 16+."""
    n = len(witnesses)
    size = min(5, n.bit_length())
    return (size, path[-1], int(any(gaps)), int(count > n), path[0])


class Calibrator:
    """Smoothed empirical estimate of exact-set accuracy among non-empty predictions."""
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def update(self, key, correct):
        for level in range(len(key) + 1):
            group = self.counts[key[:level]]
            group[0] += int(correct)
            group[1] += 1

    def score(self, key):
        p = 0.5
        for level in range(len(key) + 1):
            hits, n = self.counts.get(key[:level], (0, 0))
            p = (hits + 20 * p) / (n + 20)
        return p


def tie(template, start):
    return sha256((template + '\n' + start).encode()).hexdigest()


def calibrate(index, rules, hops):
    cal = Calibrator()
    pool = []
    for i, (template, start, gold) in enumerate(examples(hops, 'dev')):
        path = rules[template]
        answer, gaps, count = walk(index, start, path)
        if not answer:
            continue
        key = features(path, answer, gaps, count)
        if i % 2 == 0:
            cal.update(key, answer.keys() == gold)
        else:
            pool.append((key, tie(template, start)))
    # Thresholds are fixed before reading any test answers.
    cuts = {}
    for name, depth in [('size', 1), ('full', 5)]:
        ranked = sorted((cal.score(k[:depth]), t) for k, t in pool)
        cuts[name] = ranked[len(ranked) // 2]
    return cal, cuts
