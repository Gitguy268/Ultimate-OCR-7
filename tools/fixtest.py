"""What Autocorrect does to the character errors of a finished reading. python -m tools.fixtest READING.json CROPS"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from benchmark import measure
from compare import plain
from page_eval import final71
from spelling import fix

if __name__ == '__main__':
    got = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['predictions']
    rows = [(group, name, text) for group, name, _, text in final71(Path(sys.argv[2]))]
    with ThreadPoolExecutor(4) as pool:
        fixed = list(pool.map(lambda r: fix(got[r[1]]), rows))
    total, edits = defaultdict(lambda: [0, 0, 0, 0]), defaultdict(list)
    for (group, name, ref), (new, changes) in zip(rows, fixed):
        a, b = measure(plain(ref), plain(got[name])), measure(plain(ref), plain(new))
        for i, v in enumerate((a['char_errors'], b['char_errors'], a['chars'], len(changes))):
            total[group][i] += v
        edits[group] += [(b['char_errors']-a['char_errors'], str(c)) for c in changes]
    for group, (before, after, chars, n) in total.items():
        print(f'{group:9} {before/chars:.2%} -> {after/chars:.2%}  ({(after-before)/chars:+.3%}), {n} words changed in {chars} characters')
        print('   ', *[f'{d:+} {c}' for d, c in sorted(edits[group], reverse=True)[:6]], sep='\n    ')
