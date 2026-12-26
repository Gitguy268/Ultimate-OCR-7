"""Training lines with deliberate misspellings, so a reader learns to copy what is there. PenGPT writes them and checks its own ink.

PENGPT=~/PenGPT-local OCRHAND=~/ultimate-ocr-handwriting python tools/misspelled.py --weights DIR --texts DIR --avoid X.jsonl [Y.jsonl ...] --out DIR --count 2000
"""
import argparse
import hashlib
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

LETTERS = 'eeeeennnaaatttiiorrddsslgvhkmubpwjzcf'

def slip(r, word):
    core = d.bare(word).rstrip(',!?')
    end, k = word[len(core):], r.randrange(len(core))
    c, roll = core[k], r.random()
    if not c.isalpha() or len(core) < 2:
        return word
    if roll < .45:
        new = r.choice(sorted(x for x in d.near(core) if x.isalnum()))
    elif roll < .6 and k:  # two letters swapped
        new = core[:k-1]+c.lower()+core[k-1]+core[k+1:]
    elif roll < .85:  # any letter instead, or one more
        new = core[:k]+r.choice(LETTERS)+core[k+(roll < .75):]
    else:  # no word at all
        new = ''.join(r.choice(LETTERS) for _ in core)
    return new+end

def misspell(r, line):
    words = line.split()
    for k in r.sample(range(len(words)), min(len(words), r.choice([1, 1, 2, 2, 3]))):
        words[k] = slip(r, words[k])
    return words

def write(job):
    words, hand, seed = job
    ink = d.write((' '.join(map(d.bare, words)), hand, .3, seed))
    return ink if len(ink) == len(words) and all(len(p) > 1 for p in ink) else None

def draw(job):
    try:
        return d.render(*job)
    except ValueError:
        return None

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', type=Path, required=True, help='folder with clone.npz and clone.pt')
    p.add_argument('--texts', type=Path, required=True)
    p.add_argument('--avoid', type=Path, nargs='+', required=True, help='manifests whose lines must not come back here')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=2000)
    p.add_argument('--seed', type=int, default=71)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    used = ' '.join(' '.join(json.loads(line)['text'].lower().split()) for f in args.avoid for line in f.read_text(encoding='utf-8').splitlines())
    r = random.Random(args.seed)
    hands = json.loads((d.HERE/'hands.json').read_text())['splits']['train']
    pool = [(lang, s) for lang in ('nl', 'en') for s in r.sample([s for s in d.sentences(args.texts/f'{lang}.txt') if len(s) < 42 and s.lower() not in used], 4*args.count)]
    r.shuffle(pool)
    judge, kept, tried, rows = d.Judge(args.weights/'clone.pt', 'mps'), {}, 0, 0
    with get_context('spawn').Pool(7, d.start_pen, (os.path.expanduser(os.environ['PENGPT']), args.weights/'clone.npz')) as workers, (args.out/'metadata.jsonl').open('w', encoding='utf-8') as out:
        while rows < args.count:
            batch, pool = pool[:400], pool[400:]
            if not batch:
                break
            jobs = [(misspell(r, s), r.choice(hands), args.seed*100000+tried+i) for i, (_, s) in enumerate(batch)]
            tried += len(batch)
            inks = workers.map(write, jobs, chunksize=8)
            items = [(i, k, d.bare(w), p) for i, ink in enumerate(inks) if ink for k, (w, p) in enumerate(zip(jobs[i][0], ink))]
            good = judge.wins([x[2:] for x in items], d.near)  # not every other letter as for test images: that is five times slower
            bad = {i for (i, k, _, p), ok in zip(items, good) if not (ok and d.tidy(jobs[i][0][k], p))}
            for i, ink in enumerate(inks):
                if ink and i not in bad:
                    words, hand, seed = jobs[i]
                    kept.setdefault((batch[i][0], hand), []).append((words, [q if d.bare(w) == w else d.dot(q, f'{seed}-{k}') for k, (w, q) in enumerate(zip(words, ink))]))
            tasks = []
            for (lang, hand), lines in kept.items():  # lines of one hand share a page
                while lines:
                    part, lines[:] = lines[:4], lines[4:]
                    tasks.append((lang, hand, (part, f'mis-{args.seed}-{rows+len(tasks)}', len(part) > 1)))
            for (lang, hand, _), made in zip(tasks, workers.map(draw, [t[2] for t in tasks], chunksize=4)):
                if made:
                    raw, text, _ = made
                    name = f'{rows:05}.jpg'
                    (args.out/name).write_bytes(raw)
                    print(json.dumps(dict(file_name=name, text=text, language=lang, writer=hand, source='PenGPT', license='CC0-1.0', sha256=hashlib.sha256(raw).hexdigest()), ensure_ascii=False), file=out)
                    rows += 1
            out.flush()
            print(f'{tried} lines tried, {rows} images', flush=True)
