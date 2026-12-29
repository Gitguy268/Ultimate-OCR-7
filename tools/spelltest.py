"""Word counts for spelling.py and a test of it: common misspellings from Wikipedia put into Common Voice sentences.

python tools/spelltest.py counts --texts DIR                       # writes wordcounts.json from 8 in 10 sentences
python tools/spelltest.py dev|test --texts DIR --lists DIR         # DIR with en.wiki and nl.wiki
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus import FIXES
import spelling

part = lambda text, n: int(hashlib.sha256(text.lower().encode()).hexdigest(), 16) % n
lines = lambda folder, lang: sorted({' '.join(s.split()) for s in (folder/f'{lang}.txt').read_text(encoding='utf-8').splitlines() if s.strip()})

def pairs(folder, lang):
    text = (folder/f'{lang}.wiki').read_text(encoding='utf-8')
    found = re.findall(r'(?m)^ ?(\S+)->([^,\n]+)$', text) if lang == 'en' else re.findall(r'(?m)^\* (\S+) \(([^()]+)\)', text)
    return [(a, b) for a, b in found if a.isalpha() and b.isalpha() and a.islower() and b.islower() and a != b]

def cases(args, lang):
    """(sentence with a slip, the slip, the right word). Sentences and words of dev and test do not overlap, nor with the counts."""
    side = {'test': 0, 'dev': 1}[args.what]
    at = defaultdict(list)
    for s in lines(args.texts, lang):
        if part(s, 10) == side:
            for w in set(re.findall(r'\w+', s)):
                at[w].append(s)
    out = [(re.sub(rf'\b{b}\b', a, r.choice(at[b]), count=1), a, b) for r in [random.Random(5)] for a, b in pairs(args.lists, lang) if part(b, 2) == side and at[b]]
    return random.Random(6).sample(out, min(len(out), args.count)), [s for s in random.Random(8).sample([s for s in lines(args.texts, lang) if part(s, 10) == side], 2*args.count)]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['counts', 'dev', 'test'])
    p.add_argument('--texts', type=Path, required=True)
    p.add_argument('--lists', type=Path)
    p.add_argument('--count', type=int, default=500)
    p.add_argument('--lang', nargs='+', default=['nl', 'en'])
    p.add_argument('--show', type=int, default=0)
    args = p.parse_args()
    if args.what == 'counts':
        out = {}
        for lang in ('nl', 'en'):
            c = Counter(w for s in lines(args.texts, lang) if part(s, 10) > 1 for w in re.findall(r'[^\W\d_]+', s) if w.islower())
            out[lang] = {w: n for w, n in sorted(c.items()) if n > 1}
        (spelling.ROOT/'wordcounts.json').write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':'))+'\n', encoding='utf-8')
        print({k: len(v) for k, v in out.items()})
        raise SystemExit
    for lang in args.lang:
        slips, right = cases(args, lang)
        pages = [(slips[i:i+2], right[i:i+3]) for i in range(0, len(slips), 2)]  # five lines a page, two of them with a slip
        with ThreadPoolExecutor(4) as pool:
            fixed = list(pool.map(lambda page: spelling.fix('\n'.join([s for s, _, _ in page[0]]+page[1])), pages))
        total, odd = Counter(), []
        for (wrong, clean), (new, done) in zip(pages, fixed):
            got = new.split('\n')
            for (s, a, b), line in zip(wrong, got):
                good = re.sub(rf'\b{a}\b', b, s, count=1)
                kind = 'repaired' if line == good else 'left' if line == s else 'wrong'
                total[kind] += 1
                total['version 6'] += FIXES.get(a) == b
                if kind != 'repaired':
                    odd.append(f'   {kind} {a} -> {b} | {line}')
            before, after = ([w for line in some for w in line.split()] for some in (clean, got[len(wrong):]))
            total['words'] += len(before)
            total['changed'] += sum(x != y for x, y in zip(before, after))
            odd += [f'   changed {x} -> {y}' for x, y in zip(before, after) if x != y]
        print(*sorted(odd, key=lambda s: s.startswith('   left'))[:args.show], sep='\n')
        n = len(slips)
        print(f"{lang}: {n} slips, repaired {total['repaired']/n:.1%}, left {total['left']/n:.1%}, made wrong {total['wrong']/n:.1%}, version 6 {total['version 6']/n:.1%}; {total['changed']} of {total['words']} right words changed ({total['changed']/total['words']:.3%})")
