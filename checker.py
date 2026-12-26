"""Does the ink say what its label says? An OCR model reads the image; the label passes if the reading is the same and every token was sure.

python checker.py read NAME MODELS.json FOLDER/metadata.jsonl --out readings.jsonl     # resumes
python checker.py test DIR                                                             # planted slips against good images
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re

from PIL import Image

from compare import Server, plain

def same(label, reading, case=True):
    """Layout and quote style don't count. case=False for hands whose small letters look like capitals."""
    a, b = plain(label), plain(reading)
    return a == b if case else a.lower() == b.lower()

def sureness(tokens):
    """The lowest probability of any token that writes something."""
    return min((math.exp(p) for t, p in tokens if t.strip() and not re.fullmatch(r'<.*>', t)), default=0.)

def accept(row, sure, case=True):
    return same(row['text'], row['reading'], case) and row['sure'] >= sure

def rows(manifest):
    for line in Path(manifest).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        yield dict(r, path=str(Path(manifest).parent/(r.get('file_name') or r['image'])))

def read(model, todo, out, slots=4):
    """Append one reading per image to `out`; images already in it are skipped."""
    done = {json.loads(line)['path'] for line in out.read_text(encoding='utf-8').splitlines()} if out.exists() else set()
    todo = [r for r in todo if r['path'] not in done]
    if not todo:
        return
    def one(r):
        with Image.open(r['path']) as im:
            text, tokens = server.read(im.convert('RGB'), model['prompt'], 60+2*len(r['text']), sure=True)
        return dict(path=r['path'], text=r['text'], reading=text, sure=round(sureness(tokens), 4))
    with Server(model['model'], model['mmproj'], slots) as server, ThreadPoolExecutor(slots) as pool, out.open('a', encoding='utf-8') as f:
        for row in pool.map(one, todo):
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('read')
    a.add_argument('name')
    a.add_argument('models', type=Path)
    a.add_argument('manifest', type=Path)
    a.add_argument('--out', type=Path, required=True)
    b = sub.add_parser('test')
    b.add_argument('readings', type=Path, nargs='+', help='slips.jsonl good.jsonl [real.jsonl ...]: the first should fail, the others pass')
    args = p.parse_args()
    if args.command == 'read':
        read(json.loads(args.models.read_text())[args.name], list(rows(args.manifest)), args.out)
    else:
        sets = {f.stem: [json.loads(line) for line in f.read_text(encoding='utf-8').splitlines()] for f in args.readings}
        for sure in (0, .3, .5, .7, .8, .9, .95):
            print(f'sure {sure:4}', '  '.join(f'{k} {sum(accept(r, sure) for r in v)/len(v):.1%}' for k, v in sets.items()))
