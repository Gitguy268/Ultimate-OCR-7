"""Proofread a reading without a second model: Harper for English, Hunspell with the OpenTaal dictionary for Dutch.

python spelling.py note.txt            # prints the corrected text, and every change on stderr

A word is changed only if no dictionary knows it, it is written in small letters, and one common word is a single slip away.
Names, codes, numbers and old spelling stay as they are.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata

from rapidfuzz.distance import DamerauLevenshtein

ROOT = Path(__file__).resolve().parent
DUTCH = Path(os.getenv('OCR_DUTCH', ROOT/'build/spelling/nl'))  # nl.aff and nl.dic, from fetch.py --autocorrect
WORD = re.compile(r"(?<![\w@./:#-])[^\W\d_]+(?:['’][^\W\d_]+)*(?![\w@/:#-]|\.\w)")
CLEAR = 8        # how many times more common the best word must be than the next
MANY = .4        # share of unknown words from which a page is a bad reading or another language, and is left alone
OLD = re.compile(r"eene[nrs]?|zoo\w+|\w*mensch\w*|deezen?|\w*teeken\w*|\w*kooper\w*|\w*y[zn]\w*|uuren|gemelden?|\w+sche[nr]?|\w+lyk\w*|voorsz\w*|dewelken?")  # one is enough
OLDISH = re.compile(r"\w*(?:oo[bdgklmnprt]|ee[bdgklmnprt]|aa[bdgklmnprt])(?:en?|er)|\w*gh[aeio]\w*|\w*ae[lnr]\w*|\w+ss?ch|\w+dt|[hwz]y")  # these can be slips too, so it takes two

@dataclass
class Edit:
    start: int
    end: int
    old: str
    options: list = field(default_factory=list)
    new: str = ''     # set when the change is safe enough to make
    note: str = ''

def missing():
    """What has to be installed first, if anything."""
    need = [f'{tool} (brew install {formula})' for tool, formula in (('harper-cli', 'harper'), ('hunspell', 'hunspell')) if not shutil.which(tool)]
    return need+([] if DUTCH.with_suffix('.dic').is_file() else ['the Dutch dictionary (python fetch.py --autocorrect)'])

@lru_cache(1)
def counts():
    return json.loads((ROOT/'wordcounts.json').read_text(encoding='utf-8'))

def english(text, dialect):
    """Harper's remarks as (start, end, rule, options, message)."""
    out = subprocess.run(['harper-cli', 'lint', '--format', 'json', '--dialect', dialect, '--keep-overlapping-lints', '--quiet', '--no-color'], input=text, capture_output=True, encoding='utf-8', timeout=120).stdout
    found = json.loads(out[out.index('['):]) if '[' in out else []
    return [(m['span']['char_start'], m['span']['char_end'], m['rule'], re.findall(r'“(.+?)”', ' '.join(m['suggestions'])), m['message']) for f in found for m in f['lints']]

def dutch(words):
    """{unknown word: Hunspell's options}"""
    words = sorted(set(words))
    done = subprocess.run(['hunspell', '-a', '-i', 'utf-8', '-d', str(DUTCH)], input=''.join(f'^{w}\n' for w in words), capture_output=True, encoding='utf-8', timeout=120)
    if done.returncode:
        raise RuntimeError(done.stderr[-300:])
    out = {}
    for line in done.stdout.splitlines()[1:]:
        if line[:2] in ('& ', '# '):
            head, _, tail = line.partition(': ')
            out[head.split()[1]] = tail.split(', ') if tail else []
    return out

def skeleton(word):
    """Without marks and double letters: geisoleerd is geïsoleerd, agression is aggression."""
    return re.sub(r'(.)\1+', r'\1', ''.join(c for c in unicodedata.normalize('NFD', word) if not unicodedata.combining(c)))

def pick(word, options, common):
    """The one word that is clearly meant, or ''."""
    far = {o: DamerauLevenshtein.distance(word, o) for o in options if o.islower() and o.isalpha() and word not in (o+'n', o+'s')}  # lastigen, jaars: old endings
    same = [o for o in far if skeleton(o) == skeleton(word)]
    if len(same) == 1 and len(word) > 3:
        return same[0]
    near = [o for o, d in far.items() if d == 1 and (len(word) > 3 or sorted(word) == sorted(o))]
    if not near:
        near = [o for o, d in far.items() if d == 2 and len(word) > 6 and o[:2] == word[:2] and common.get(o, 0)]
    rank = sorted(near, key=lambda o: -common.get(o, 0))
    if len(rank) == 1:
        return rank[0] if common.get(rank[0], 0) or len(word) > 6 else ''
    return rank[0] if rank and common.get(rank[0], 0) > CLEAR*common.get(rank[1], 0) else ''

def proofread(text):
    """(edits, remarks): unknown words with their options, and Harper's grammar remarks on English lines."""
    words = [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]
    if not words:
        return [], []
    with ThreadPoolExecutor(3) as pool:
        remarks, british, nl = pool.submit(english, text, 'us'), pool.submit(english, text, 'gb'), pool.submit(dutch, [w for _, _, w in words])
        remarks, british, nl = remarks.result(), {(m[0], m[1]) for m in british.result()}, nl.result()
    strange = {(a, b): options for a, b, rule, options, _ in remarks if rule == 'SpellCheck' and (a, b) in british}  # colour and color are both right
    known = {'nl': [w not in nl for _, _, w in words], 'en': [(a, b) not in strange for a, b, _ in words]}
    page = 'nl' if sum(known['nl']) >= sum(known['en']) else 'en'
    lines, edits = {}, []
    for i, (a, _, _) in enumerate(words):
        lines.setdefault(text.count('\n', 0, a), []).append(i)
    unknown = [i for i in range(len(words)) if not known['nl'][i] and not known['en'][i]]
    small = [i for i, (_, _, w) in enumerate(words) if w.islower()]
    odd = [w for i in unknown for w in [words[i][2]] if w.islower()]
    quiet = len(odd) > max(3, MANY*len(small)) or any(OLD.fullmatch(w) for w in odd) or len({w for w in odd if OLDISH.fullmatch(w)}) >= 2
    speech = {}
    for row in lines.values():
        score = {lang: sum(known[lang][i] for i in row) for lang in known}
        lang = page if score['nl'] == score['en'] else max(score, key=score.get)
        speech.update(dict.fromkeys(row, lang))
    for i in unknown:
        a, b, word = words[i]
        lang = speech[i]
        options = (nl[word] if lang == 'nl' else strange[a, b])[:5]
        new = pick(word, options, counts()[lang]) if word.islower() and word.isalpha() and not quiet else ''
        edits.append(Edit(a, b, word, options, new, 'old spelling or many unknown words, not changed' if quiet else ''))
    in_english = [(words[r[0]][0], words[r[-1]][1]) for r in lines.values() if speech[r[0]] == 'en']
    return edits, [(a, b, message, options) for a, b, rule, options, message in remarks if rule != 'SpellCheck' and any(s <= a < e for s, e in in_english)]

def fix(text):
    """The corrected text and a list of what was changed. Line breaks, spaces and marks stay the same."""
    edits, _ = proofread(text)
    done = []
    for e in reversed(edits):
        if e.new:
            text = text[:e.start]+e.new+text[e.end:]
            done.append(f'Autocorrect changed “{e.old}” to “{e.new}”.')
    return text, done[::-1]

if __name__ == '__main__':
    if missing():
        raise SystemExit('Install first: '+', '.join(missing()))
    result, changes = fix(Path(sys.argv[1]).read_text(encoding='utf-8') if len(sys.argv) > 1 else sys.stdin.read())
    print(result, end='')
    print(*changes, sep='\n', file=sys.stderr)
