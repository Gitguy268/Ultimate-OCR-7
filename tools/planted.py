"""Checker test set: lines PenGPT wrote with one misspelled word, labelled with the right word, and the same lines written right.

PENGPT=~/PenGPT-local OCRHAND=~/ultimate-ocr-handwriting python tools/planted.py --weights clone.npz --texts DIR --out DIR
"""
import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
for name in ('PENGPT', 'OCRHAND'):
    sys.path.insert(0, os.path.expanduser(os.environ[name]))
import dataset as d

def make(job):
    kind, i, lang, words, at, slip, hand = job
    said = words[:at]+[slip]+words[at+1:] if slip else words
    ink = d.write((' '.join(map(d.bare, said)), hand, .3, 9000+i))
    if len(ink) != len(said) or any(len(p) < 2 for p in ink):
        return None
    ink = [p if d.bare(w) == w else d.dot(p, f'{i}-{k}') for k, (w, p) in enumerate(zip(said, ink))]
    try:
        raw, _, _ = d.render([(said, ink)], f'planted-{i}', False)
    except ValueError:
        return None
    return raw, dict(file_name=f'{kind}-{lang}-{i:03}.jpg', kind=kind, language=lang, text=' '.join(words), written=' '.join(said), word=words[at] if slip else None, slip=slip)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--texts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=100, help='slips and right lines for each language')
    args = p.parse_args()
    args.out.mkdir(parents=True)
    r, jobs = random.Random(77), []
    hands = json.loads((d.HERE/'hands.json').read_text())['splits']['train']
    for lang in ('nl', 'en'):
        lines = d.sentences(args.texts/f'{lang}.txt')
        lines = r.sample([s for s in lines if len(s) < 50], 2*args.count)
        for i, line in enumerate(lines):
            words, hand = line.split(), r.choice(hands)
            if i % 2:
                jobs.append(('right', i, lang, words, 0, None, hand))
                continue
            at = max(range(len(words)), key=lambda k: len(d.bare(words[k]))+r.random())
            core = d.bare(words[at]).rstrip(',!?')
            near = [x for x in d.near(core) if x.isalnum() and x.lower() != core.lower()]
            jobs.append(('slip', i, lang, words, at, r.choice(near)+words[at][len(core):], hand))
    with get_context('spawn').Pool(6, d.start_pen, (os.path.expanduser(os.environ['PENGPT']), args.weights)) as pool, (args.out/'metadata.jsonl').open('w') as out:
        for made in pool.imap(make, jobs):
            if made:
                (args.out/made[1]['file_name']).write_bytes(made[0])
                print(json.dumps(made[1], ensure_ascii=False), file=out)
