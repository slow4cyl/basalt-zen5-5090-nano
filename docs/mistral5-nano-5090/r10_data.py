"""Reproduce the R10 summary from the recorded HTTP calls and native tasks."""

import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ('r9', 'r10')


def check(test, message):
    if not test:
        raise ValueError(message)


def same(a, b, tolerance=.00051):
    check(isclose(a, b, abs_tol=tolerance), f'{a} != {b}')


def load():
    data = json.loads((HERE / 'r10-comparison.json').read_text())
    results = json.loads((HERE / 'r10-checks.json').read_text())
    for key in ('baseline', 'native', 'server'):
        check(results[key] == data[key], f'check {key} revision')
    path = HERE / 'r10-requests.csv'
    check(sha256(path.read_bytes()).hexdigest() == data['requests_sha256'], 'request file changed')
    with path.open(newline='') as f:
        raw = list(csv.DictReader(f))
    check(len(raw) == 84 and [r['arm'] for r in raw] == ['r9'] * 42 + ['r10'] * 42, 'request order')
    rows = {arm: {r['name']: r for r in raw if r['arm'] == arm} for arm in ARMS}
    check(len(rows['r9']) == 42 and list(rows['r9']) == list(rows['r10']), 'request sequence')
    for name, left in rows['r9'].items():
        right = rows['r10'][name]
        check(left['request'] == right['request'] and left['status'] == right['status'], name)
        expected = '400' if name in ('badflag', 'scope', 'badcrop') else '200'
        check(left['status'] == expected, name)
    for item in data['charts']:
        check(sha256((HERE / item['image']).read_bytes()).hexdigest() == item['sha256'], item['image'])
        for arm in ARMS:
            request = rows[arm][item['name']]
            same(float(request['first_ms']), item[arm + '_ms'])
    groups = {
        'Charts': ('page-',),
        'Logo and follow-ups': ('image-', 'cold-image-'),
        'Documents': ('prefill-', 'root-', 'park-'),
        'Short chat': ('short-',)
    }
    summary = {}
    for arm in ARMS:
        calls = rows[arm]
        totals = data['http'][arm]['total']
        def total(field, prefix=''):
            return round(sum(float(r[field]) for name, r in calls.items() if name.startswith(prefix)), 3)
        same(total('first_ms', 'page-'), totals['pages'])
        same(total('wall_ms', 'page-'), totals['wall_pages'])
        same(total('wall_ms'), totals['panel'])
        same(total('prompt_ms', 'prefill-'), totals['long_prompt'])
        same(total('prompt_ms', 'root-'), totals['edits'])
        rate = 1000 * total('predicted_n', 'short-') / total('predicted_ms', 'short-')
        same(rate, data['http'][arm]['groups']['short']['tok_s'])
        wall = {label: total('wall_ms', prefixes) for label, prefixes in groups.items()}
        rest = tuple(x for prefixes in groups.values() for x in prefixes)
        other = [r for n, r in calls.items() if not n.startswith(rest)]
        wall['Other calls'] = round(sum(float(r['wall_ms']) for r in other), 3)
        same(sum(wall.values()), totals['panel'])
        native = data['native_results'][arm]
        pool = {}
        for key, which in [('interactive', ['tg conv', 'tg prose']), ('decode', ['tg conv', 'tg prose', 'tg struct'])]:
            part = [r for r in native['results'] if r['test'] in which]
            check(len(part) == len(which), key)
            tokens = sum(r['tokens'] for r in part)
            ms = sum(r['decode_ms'] for r in part)
            pool[key] = round(1000 * tokens / ms, 3)
            same(pool[key], native['metrics'][key]['tps'])
        reads = [r for r in native['results'] if r['test'].startswith('pp')]
        check(len(reads) == 5 and not any(r['reused_tokens'] for r in reads), 'native reads')
        same(sum(r['prompt_ms'] for r in reads), native['metrics']['read_ms'])
        cases = data['forced'][arm]['cases']
        check(len(cases) == 13 and sum(x['rows'] for x in cases) == 3328, 'replay size')
        same(sum(x['forced_ms'] for x in cases), data['forced'][arm]['total'])
        summary[arm] = dict(wall_ms=wall, total_ms=totals['panel'], charts_first_ms=totals['pages'],
                            short_tok_s=round(rate, 3), native_tok_s=pool, replay_ms=data['forced'][arm]['total'])
    for left, right in zip(*(data['forced'][arm]['cases'] for arm in ARMS), strict=True):
        check({**left, 'forced_ms': right['forced_ms']} == right, 'replay geometry, requests or lookup counts')
    check(data['forced']['r9']['scores'] == data['forced']['r10']['scores'], 'replay score digests')
    check(results['text']['r9']['score_sha256'] == results['text']['r10']['score_sha256'], 'quality digest')
    return data['charts'], summary


if __name__ == '__main__':
    print(json.dumps(load()[1], indent=2))
