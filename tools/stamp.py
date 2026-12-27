"""Development scores without the archive's printed stamp under the Dutch scans. It is on the image but not in the reference.

python -m tools.stamp eval/dev/*.json
"""
import json
from pathlib import Path
import re
import sys

from compare import against, score
from page_eval import pages

STAMP = re.compile(r'\s*NIOD\W+Amsterdam\W+Archief\W+247\W+Collectie\W+Correspondentie\W*', re.I)

if __name__ == '__main__':
    samples = list(pages(Path('data/gnhk/test.parquet'), Path('data/warlet/Examples_HTR_Model.zip')))
    if any(STAMP.search(s[3]) for s in samples):
        raise SystemExit('The stamp is part of a reference')
    result = {}
    for f in map(Path, sys.argv[1:]):
        texts = json.loads(f.read_text())['predictions']
        found = sum(bool(STAMP.search(t)) for t in texts.values())
        result[f.stem] = r = score(samples, [STAMP.sub('\n', texts[s[1]]) for s in samples])
        g = r['groups']
        print(f"{f.stem:20} stamp read {found}x  nl {g['nl-plain']['cer']:.2%} / {g['nl-plain']['wer']:.1%}  en {g['en-plain']['cer']:.2%} / {g['en-plain']['wer']:.1%}")
    first = next(iter(result))
    for other in list(result)[1:]:
        print(f'{first} against {other}:', *(f"{l} {d['low']:+.2%} to {d['high']:+.2%}" for l in ('nl', 'en') for d in [against(result[first], result[other], (l,))]))
