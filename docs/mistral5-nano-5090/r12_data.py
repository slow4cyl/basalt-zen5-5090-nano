"""Verify R12 request records and recompute the four suite aggregates.

Run with Python 3.10+ in the source tree. No model, external modules or network needed.
"""
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
ARMS = ('r11', 'r12')
ARM = dict(zip('AB', ARMS))
SUITES = ('http', 'sampled', 'native', 'narrow')
REVISIONS = {
    'baseline': 'e95c038854a9653f67b2a09159c59d209c1694db',
    'native': '3bc61a76caafc61e1def71fd396fa6a9125477d7',
    'server': 'bcc9e4ccb13a9d2408130dd94b0da4e8fe561143',
}
SOURCE = {
    'measured_tree': 'a0404a7c4b89675f04b6d42d0eba928476652578',
    'public_code_tree': 'af181126d1e75f4b10786db7efa405f75e799b8c',
    'code_diff_sha256': 'fe6a397e527c2012eb402923caf22375f487e38c2eefb61a356aed5b6dfe518d',
    'measured_code_diff_sha256': '85b4c2a529f2fbb94798d75faee9fcb7459b0f998450d31f5ab5791c94b64c6b',
    'public_code_base': '0af4eba13fce5c3b8c3ed8be74cb843fcedbf4ea',
}
# The input fingerprints cover ordered (fixture, body digest, byte count, HTTP status) tuples.
FIXTURES = {
    'http': '26ff637586fb128b49884fc5c2a76faa39d8741a93381d29c80dc10acab53123',
    'sampled': '6f96828dfbcb25eb05b7640a99e6ec80308721897b6fe12374a2f15f1d6b6ed9',
    'narrow': '6d5835505c052c051437a6edab4e374a659b49c326661cedef0b7c4e8bbea700',
}
COLUMNS = (
    'suite order arm name bytes status streaming request wall_ms headers_ms first_ms first_visible_ms '
    'finish answer visible_sha256 count live chunks error_bytes error_sha raw_sha cache_n prompt_n '
    'prompt_ms read_ms predicted_n predicted_ms decode_windows decode_window_tokens draft_n '
    'draft_n_accepted reasoning_tokens schema_ok'
).split()
TG = ('tg conv', 'tg struct', 'tg prose')
READS = {'pp1024': 958, 'pp2048': 1884, 'pp10240': 9297, 'pp16384': 14856, 'pp65536': 59331}
CHARTS = [f'{kind}-{shape}' for shape in ('web', 'phone') for kind in ('cache', 'context', 'service')]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def ratio(a, b):
    return round(a / b, 6) if b else None


def total(rows, key):
    values = [x[key] for x in rows if x.get(key) is not None]
    return round(sum(values), 6) if values else None


def middle(rows, key):
    values = [x[key] for x in rows if x.get(key) is not None]
    return round(median(values), 6) if values else None


def decode(n, ms, windows):
    return dict(tokens=n, decode_ms=ms, windows=windows, tok_s=ratio(1000 * n, ms) if n else None,
                ms_per_window=ratio(ms, windows), tokens_per_window=ratio(n, windows),
                passes_per_s=ratio(1000 * windows, ms) if windows else None)


def requests(rows):
    # The three deliberate 400s contribute their wall time. Only completed generations have token counts.
    values = decode(total(rows, 'predicted_n'), total(rows, 'predicted_ms'), total(rows, 'decode_windows'))
    return dict(n=len(rows), wall_ms=total(rows, 'wall_ms'), first_ms=total(rows, 'first_ms'),
                first_median_ms=middle(rows, 'first_ms'), first_visible_median_ms=middle(rows, 'first_visible_ms'),
                first_n=sum(x['first_ms'] is not None for x in rows),
                visible_n=sum(x['first_visible_ms'] is not None for x in rows),
                prompt_ms=total(rows, 'prompt_ms'), read=total(rows, 'prompt_n'), reused=total(rows, 'cache_n'),
                draft=total(rows, 'draft_n'), accepted=total(rows, 'draft_n_accepted'),
                window_tokens=total(rows, 'decode_window_tokens'),
                n_200=sum(x['status'] == 200 for x in rows), n_400=sum(x['status'] == 400 for x in rows),
                stopped=sum(x['finish'] == 'stop' for x in rows), capped=sum(x['finish'] == 'length' for x in rows),
                reasoning_tokens=total(rows, 'reasoning_tokens'), **values)


def http_groups(rows, sampled):
    if sampled:
        filters = dict(sampled='short-', chat='short-chat', prose='short-prose', guard='guard-', warmup='warmup')
    else:
        filters = dict(short='short-', cold_read='prefill-', edits='root-', park='park-', logo='image-',
                       cold_logo='cold-image-', charts='page-', schema='schema', warmup='warmup',
                       documents=('prefill-', 'root-', 'park-'), logos=('image-', 'cold-image-'))
    out = {'panel': requests(rows)}
    for group, prefix in filters.items():
        out[group] = requests([x for x in rows if x['name'].startswith(prefix)])
    if not sampled:
        main = ('short-', 'prefill-', 'root-', 'park-', 'image-', 'cold-image-', 'page-')
        out['other'] = requests([x for x in rows if not x['name'].startswith(main)])
    return out


def native_groups(rows):
    out = {}
    for name, tasks in [('interactive', TG[::2]), ('decode', TG)] + [(task[3:], [task]) for task in TG]:
        part = [r for r in rows if r['test'] in tasks]
        info = decode(total(part, 'tokens'), total(part, 'decode_ms'), total(part, 'windows'))
        out[name] = dict(n=len(part), hits=total(part, 'hits'), lookups=total(part, 'lookups'),
                         accepted=total(part, 'accepted'), draft=total(part, 'drafted'), **info)
    for key in ['read_total', *READS]:
        part = [r for r in rows if r['test'] in READS and (key == 'read_total' or r['test'] == key)]
        ms = total(part, 'prompt_ms')
        count = total(part, 'prompt_tokens')
        out[key] = dict(n=len(part), prompt_ms=ms, read=count, tok_s=ratio(1000 * count, ms),
                        wall_ms=round(1000 * total(part, 'wall_s'), 6),
                        first_ms=round(1000 * total(part, 'first_token_s'), 6))
    return out


def forced_groups(rows):
    groups = {'forced': rows, 'forced_after_first': [r for i, r in enumerate(rows) if i % 13]}
    for w in (2, 3, 4):
        groups[f'width_{w}'] = [r for r in rows if r['width'] == w]
    out = {}
    for name, part in groups.items():
        info = decode(total(part, 'rows'), total(part, 'forced_ms'), total(part, 'windows'))
        out[name] = dict(n=len(part), prompt_ms=total(part, 'read_ms'), hits=total(part, 'hits'),
                         lookups=total(part, 'lookups'), offloaded=total(part, 'offloaded'), **info)
    return out


def aggregate(data):
    """Recompute each order and pool raw counts and times across both orders."""
    summary, changes = {}, {}
    for suite in SUITES:
        summary[suite], changes[suite] = {}, {}
        for label in [*data['order'][suite], 'pooled']:
            directions = data['order'][suite] if label == 'pooled' else [label]
            pair = {}
            for arm in ARMS:
                rows = [x for direction in directions for x in data['runs'][suite][direction][arm]['results']]
                if suite == 'native':
                    pair[arm] = native_groups(rows)
                elif suite == 'narrow':
                    pair[arm] = forced_groups(rows)
                else:
                    pair[arm] = http_groups(rows, suite == 'sampled')
            summary[suite][label] = pair
            left, right = pair['r11'], pair['r12']
            changes[suite][label] = {
                name: {key: round(100 * (right[name][key] / old - 1), 6)
                       if old and right[name][key] is not None else None for key, old in row.items()}
                for name, row in left.items()
            }
    return summary, changes


def csv_rows(data):
    for suite in ('http', 'sampled'):
        for order in data['order'][suite]:
            for letter in order:
                arm = ARM[letter]
                for row in data['runs'][suite][order][arm]['results']:
                    yield dict(suite=suite, order=order, arm=arm, **row)


def check_requests(suite, rows):
    fields = [[r[k] for k in ('name', 'request', 'bytes', 'status')] for r in rows]
    check(digest(fields) == FIXTURES[suite], f'{suite} fixture fingerprint')
    for r in rows:
        check(set(r) == set(COLUMNS[3:]), 'unexpected request fields')
        name = r['name']
        check(0 <= r['headers_ms'] <= r['wall_ms'], name)
        if r['status'] == 400:
            check(r['error_bytes'] > 0 and is_hash(r['error_sha']) and r['predicted_n'] is None, name)
            continue
        if name == 'count':
            check(r['count'] > 0 and is_hash(r['raw_sha']) and r['predicted_n'] is None, name)
            continue
        check(r['predicted_n'] > 0 and r['predicted_ms'] > 0 and r['prompt_ms'] >= 0, name)
        check(0 <= r['decode_windows'] <= r['predicted_n'] and 0 <= r['draft_n_accepted'] <= r['draft_n'], name)
        if name == 'responses':
            check(not r['streaming'] and is_hash(r['raw_sha']), name)
            continue
        check(r['streaming'] and r['finish'] in ('stop', 'length') and is_hash(r['answer']), name)
        check(0 < r['first_ms'] <= r['wall_ms'], name)
        if r['first_visible_ms'] is not None:
            check(r['first_ms'] <= r['first_visible_ms'] <= r['wall_ms'] and is_hash(r['visible_sha256']), name)
        if r['reasoning_tokens'] is not None:
            check(0 <= r['reasoning_tokens'] <= r['predicted_n'], name)
        if name == 'schema' or name.startswith('guard-'):
            check(r['schema_ok'] is True, name)
    if suite == 'http':
        by_name = {r['name']: r for r in rows}
        check(by_name['upload']['answer'] == by_name['reference']['answer'], 'image reuse')


def check_native(rows):
    check([r['test'] for r in rows] == [*TG, *READS], 'native test sequence')
    for r in rows:
        test = r['test']
        if test in TG:
            check(0 < r['tokens'] <= (8192 if test == 'tg struct' else 1200), test)
            check(r['finish'] in ('length', 'stop') and r['windows'] and r['accepted'] <= r['drafted'], test)
            check(isclose(r['tok_s'], 1000 * r['tokens'] / r['decode_ms'], rel_tol=.00002), test)
            check(isclose(r['ms_per_window'], r['decode_ms'] / r['windows'], rel_tol=.00002), test)
            check(isclose(r['passes_per_s'], 1000 * r['windows'] / r['decode_ms'], rel_tol=.00002), test)
            check(0 <= r['hits'] <= r['lookups'] and 0 <= r['accepted'] <= r['drafted'], test)
            offered = r['tokens_per_window'] * r['windows']
            check(r['tokens'] - 0.1 <= offered <= r['tokens'] + 31.1, test)
        else:
            check(not r['reused_tokens'] and r['prompt_tokens'] == READS[test], test)
            check(isclose(r['engine_tok_s'], 1000 * READS[test] / r['prompt_ms'], rel_tol=.00002), test)


def check_runs(data):
    builds = data['builds']
    for arm, role in zip(ARMS, ('baseline', 'native')):
        info = builds[arm]
        check(info['revision'] == data[role] and is_hash(info['engine_sha256']), arm)
        check(info['pgo'] is True and info['bolt'] is True, arm)
        helpers = info['native_helpers_sha256']
        check(set(helpers) == {'basalt-device', 'basalt-bench', 'basalt-vision'}, arm)
        check(all(is_hash(pin) for pin in helpers.values()), arm)
    check(builds['r12']['tree'] == data['source']['measured_tree'], 'R12 tree')
    staged = data['helpers']['http_and_sampled']['sha256']
    check(staged == {k: builds['r11']['native_helpers_sha256'][k] for k in ('basalt-device', 'basalt-vision')},
          'HTTP helpers')
    ref = None
    for suite in SUITES:
        order = data['order'][suite]
        check(sorted(order) == ['AB', 'BA'] and set(data['runs'][suite]) == set(order), suite)
        for direction in order:
            check(set(data['runs'][suite][direction]) == set(ARMS), direction)
            for arm in ARMS:
                item = data['runs'][suite][direction][arm]
                rows = item['results']
                p = item['placement']
                check((p['expert_slots_primary'], p['ram_experts_mib'], p['context'], p['batch_slots'],
                       p['kv'], p['spec'], p['spill_experts']) == (5394, 32353, 1048576, 1, 'fp8', 4, 0), suite)
                check(p['expert_slots'] == (6372 if suite in ('sampled', 'http') else 5394), suite)
                if suite in ('http', 'sampled'):
                    check_requests(suite, rows)
                elif suite == 'native':
                    check_native(rows)
                else:
                    check(digest([x['request'] for x in rows]) == FIXTURES['narrow'], 'replay fingerprint')
                    check(sum(x['rows'] for x in rows) == 3328 and sum(x['windows'] for x in rows) == 1220, 'replay counts')
                    fixed = [{k: v for k, v in x.items() if k not in ('read_ms', 'forced_ms')} for x in rows]
                    signature = [fixed, item['scores_sha256'], item['logo_tensor_sha256'], item['tier_totals']]
                    if ref is None:
                        ref = signature
                    check(signature == ref, 'replay scores, geometry or lookup counts differ')


def load(directory=HERE, *, images=None, require_checks=True):
    """Return the comparison and recomputed summary. Errors surface before printing any rates."""
    directory = Path(directory)
    images = Path(images or directory)
    data = json.loads((directory / 'r12-comparison.json').read_bytes())
    for key, rev in REVISIONS.items():
        check(data[key] == rev, key)
    for key, value in SOURCE.items():
        check(data['source'][key] == value, key)
    if require_checks:
        tests = json.loads((directory / 'r12-checks.json').read_bytes())
        check(all(tests[k] == v for k, v in REVISIONS.items()), 'cross-check revisions')
    check_runs(data)
    csv_file = directory / 'r12-requests.csv'
    check(sha256(csv_file.read_bytes()).hexdigest() == data['requests_sha256'], 'request digest')
    with csv_file.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        check(reader.fieldnames == COLUMNS and len(rows) == 204, 'request table')
    for expected, actual in zip(csv_rows(data), rows, strict=True):
        check(actual == {k: str(v) if v is not None else '' for k, v in expected.items()}, 'request row')
    check([c['name'] for c in data['charts']] == ['page-' + s for s in CHARTS], 'chart order')
    for chart, stem in zip(data['charts'], CHARTS, strict=True):
        check(chart['image'] == f'images/{stem}.png', stem)
        check(sha256((images / chart['image']).read_bytes()).hexdigest() == chart['sha256'], stem)
        for direction in data['order']['http']:
            for arm in ARMS:
                row, = [r for r in data['runs']['http'][direction][arm]['results'] if r['name'] == chart['name']]
                check(chart['first_ms'][direction][arm] == row['first_ms'], stem)
    summary, changes = aggregate(data)
    check(summary == data['summary'] and changes == data['change_pct'], 'aggregate mismatch')
    return data, summary


if __name__ == '__main__':
    report, tables = load()
    print(json.dumps({key: tables[key]['pooled'] for key in SUITES}, indent=2, allow_nan=False))
