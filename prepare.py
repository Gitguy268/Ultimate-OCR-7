"""Turn the outside sources into one folder of images and a train.jsonl with source, licence and credit on every row.

python prepare.py gnhk train0.parquet train1.parquet --out DIR
python prepare.py haarlem GT_DIR IMAGE_DIR --out DIR
python prepare.py colonies GT_DIR IMAGE_DIR --out DIR
python prepare.py ministries GT_DIR IMAGE_DIR --out DIR --final
python prepare.py columns DIR/gnhk --out DIR
python prepare.py crossouts train.parquet --out DIR
python prepare.py synth shard.parquet ... --out DIR
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

STRUCK = '[doorgehaald]'
CREDIT = {
    'GNHK': ('CC-BY-4.0', 'A. W. C. Lee, J. Chung and M. Lee, GNHK, ICDAR 2021', 'https://github.com/GoodNotes/GNHK-dataset'),
    'Haarlem notarial deeds': ('CC-BY-4.0', 'Noord-Hollands Archief and Nationaal Archief', 'https://doi.org/10.5281/zenodo.3906480'),
    'Ministry of Colonies': ('CC-BY-4.0', 'Nationaal Archief, L. Keijser and others', 'https://doi.org/10.5281/zenodo.19549948'),
    'Other ministries': ('CC-BY-4.0', 'Nationaal Archief', 'https://doi.org/10.5281/zenodo.19450810'),  # test only
    'Cross-outs': ('CC-BY-4.0', 'G. H. Pathirage and others, IJDAR 2026', 'https://doi.org/10.1007/s10032-026-00603-8'),
    'SYNTH-OCR': ('Apache-2.0', 'PleIAs', 'https://huggingface.co/datasets/PleIAs/SYNTH-OCR'),
}

def volume(page):
    return page.rsplit('_', 1)[0]

HELD = set(json.loads(Path(__file__).with_name('haarlem-held-out.json').read_text()))  # the volumes of the archive's own validation pages

def held(page):
    """Volumes that only a test may use: a fixed 1 in 20 of the Ministry of Colonies and all other volumes of the Nationaal Archief."""
    v = volume(page)
    return v in HELD or v.startswith('NL-HaNA_') and (not re.match(r'NL-HaNA_2\.10\.0[12]_', v) or int(hashlib.sha256(v.encode()).hexdigest(), 16) % 20 == 0)

class Writer:
    def __init__(self, out, source, folder=None):
        self.folder, self.source, self.count = out/(folder or source.lower().replace(' ', '-')), source, Counter()
        self.folder.mkdir(parents=True)
        self.manifest = (self.folder/'train.jsonl').open('w', encoding='utf-8')

    def add(self, image, text, language, writer, page, kind, edge=1400, split='train'):
        image = image.convert('RGB')
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        if min(image.size) < 16 or not text.strip():
            return
        buf = io.BytesIO()
        image.save(buf, 'JPEG', quality=88)
        raw, name = buf.getvalue(), f'{sum(self.count.values()):05}.jpg'
        (self.folder/name).write_bytes(raw)
        license, credit, origin = CREDIT[self.source]
        print(json.dumps(dict(image=name, text=text, corrected=text, language=language, writer=writer, page=page, category=kind, split=split, source=self.source,
                              license=license, attribution=credit, origin=origin, writing_type='printed' if self.source == 'SYNTH-OCR' else 'handwritten', transforms=['crop', f'max edge {edge}'],
                              verified=True, training_rights_verified=True, sha256=hashlib.sha256(raw).hexdigest()), ensure_ascii=False), file=self.manifest)
        self.count[kind] += 1

def rows(files):
    import pyarrow.parquet as pq
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=4):
            yield from batch.to_pylist()

def blocks(r, lines, most):
    """Split lines (box, text or None) into runs of 1 to `most` usable neighbours."""
    run = []
    for line in [*lines, (None, None)]:
        if line[1] is None:
            while run:
                n = min(len(run), r.choice([1, 1, *range(2, most+1)]))
                yield run[:n]
                run = run[n:]
        else:
            run.append(line)

def around(boxes):
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)

def cut(image, part, every):
    """Crop a run of lines with a margin. None if much of another line would be in the picture."""
    box = around([b for b, _ in part])
    height = sum(b[3]-b[1] for b, _ in part)/len(part)
    m = .18*height
    box = max(0, box[0]-2*m), max(0, box[1]-m), min(image.width, box[2]+2*m), min(image.height, box[3]+m)
    mine = {id(b) for b, _ in part}
    for b, _ in every:
        if id(b) not in mine:
            seen = min(b[3], box[3])-max(b[1], box[1])
            if seen > .35*(b[3]-b[1]) and min(b[2], box[2])-max(b[0], box[0]) > 0:
                return None
    return image.crop(tuple(round(v) for v in box))

def gnhk(args):
    w, r = Writer(args.out, 'GNHK'), random.Random(7)
    if args.final:
        from page_eval import notes
        used = {name for _, name, _, _ in notes(args.input[0])}  # version 7 was chosen and tested on these
    for row in rows(args.input):
        if args.final and row['filename'] in used:
            continue
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(row['image']['bytes']))).convert('RGB')  # the word boxes belong to the turned photo
        found = defaultdict(list)
        for word in json.loads(row['annotations']):
            p = word['polygon']
            xs, ys = [p[f'x{i}'] for i in range(4)], [p[f'y{i}'] for i in range(4)]
            text = word['text'].strip()
            text = STRUCK if text == '%SC%' else None if not text or re.fullmatch(r'[%#]\w+[%#]', text) else text
            found[word['line_idx']].append((min(xs), (min(xs), min(ys), max(xs), max(ys)), text, word['type']))
        lines = []
        for k in sorted(found):
            words = sorted(found[k], key=lambda v: v[0])
            fine = all(t for _, _, t, _ in words)
            lines.append((around([b for _, b, _, _ in words]), ' '.join(t for _, _, t, _ in words) if fine else None))
        name = row['filename']
        if not args.final and all(t for _, t in lines) and len(lines) > 1 and sum(len(t) for _, t in lines) < 1500:
            w.add(image, '\n'.join(t for _, t in lines), 'en', name, name, 'page')
        for part in blocks(r, lines, 6):
            crop = cut(image, part, lines)
            if crop:
                w.add(crop, '\n'.join(t for _, t in part), 'en', name, name, 'line' if len(part) == 1 else 'block', split='test' if args.final else 'train')
    return w

def columns(args):
    """Two GNHK crops of one height side by side. The label reads the left column to its end first."""
    w, r = Writer(args.out, 'GNHK', 'gnhk-columns'), random.Random(7)
    folder = args.input[0]
    some = [json.loads(line) for line in (folder/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    some = [s for s in some if 3 <= len(s['text'].splitlines()) <= 12 and STRUCK not in s['text']]
    while sum(w.count.values()) < args.limit:
        pair = r.sample(some, 2)
        left, right = (Image.open(folder/s['image']).convert('RGB') for s in pair)
        rows = [len(s['text'].splitlines()) for s in pair]
        k = left.height/rows[0]/(right.height/rows[1])  # the same line height in both
        right = right.resize((max(1, round(right.width*k)), max(1, round(right.height*k))))
        if not .5 < right.width/left.width < 2 or left.width+right.width > 3*max(left.height, right.height):
            continue
        paper = [[sorted(c.resize((32, 32)).tobytes())[512] for c in im.split()] for im in (left, right)]
        right = Image.merge('RGB', [c.point(lambda v, k=a/max(1, b): min(255, round(v*k))) for c, a, b in zip(right.split(), *paper)])
        gap = round(left.height/rows[0]*r.uniform(.4, 1.5))
        page = Image.new('RGB', (left.width+gap+right.width, max(left.height, right.height)), tuple(paper[0]))
        page.paste(left, (0, 0))
        page.paste(right, (left.width+gap, 0))
        w.add(page, pair[0]['text']+'\n'+pair[1]['text'], 'en', pair[0]['writer'], pair[0]['page'], 'columns')
    return w

def lonely(box, mine, every, step):
    """No line outside `mine` has its baseline inside the crop. Baselines are (left, y, right)."""
    return not any(b not in mine and box[1]+.12*step < b[1] < box[3] and min(b[2], box[2])-max(b[0], box[0]) > 0 for b in every)

def colonies(args):
    return haarlem(args, 'Ministry of Colonies')

def ministries(args):
    return haarlem(args, 'Other ministries')

def downward(heights, step):
    """Every line is below the one before, or beside it. Margin notes are often listed in another order than they are read."""
    return all(b > a-.3*step for a, b in zip(heights, heights[1:]))

def drawn(line):
    """Some lines have a baseline without a single point."""
    base = line.find('{*}Baseline')
    return base is not None and bool(base.get('points'))

def haarlem(args, source='Haarlem notarial deeds'):
    w, r = Writer(args.out, source), random.Random(7)
    ground, folder = args.input
    images = {p.name: p for p in folder.rglob('*.jpg') if not p.name.startswith('.')}
    files = sorted(f for f in ground.glob('*.xml') if not f.name.startswith('.'))
    r.shuffle(files)
    for file in files:
        if sum(w.count.values()) >= args.limit:
            break
        if held(file.stem) != args.final:
            continue
        page = ET.parse(file).getroot().find('{*}Page')
        path = images.get(page.get('imageFilename'))
        if path is None:
            continue
        image, crops = Image.open(path).convert('RGB'), []
        k = image.width/int(page.get('imageWidth'))
        def line_at(line):
            shape = line.find('{*}Baseline') if drawn(line) else line.find('{*}Coords')
            return [tuple(float(v)*k for v in p.split(',')) for p in shape.get('points').split()]
        def flat(b):
            return min(x for x, _ in b), sum(y for _, y in b)/len(b), max(x for x, _ in b)
        for region in page.findall('.//{*}TextRegion'):
            for line in region.findall('{*}TextLine'):
                if not drawn(line) and (line.find('{*}Coords') is None or not line.find('{*}Coords').get('points')):
                    region.remove(line)  # it has no place on the page
        every = [flat(line_at(line)) for line in page.findall('.//{*}TextLine')]
        for region in page.findall('.//{*}TextRegion'):
            lines = []
            for line in region.findall('{*}TextLine'):
                base = line_at(line)
                text = (line.findtext('{*}TextEquiv/{*}Unicode') or '').strip()
                custom = line.get('custom', '')
                bad = not text or not drawn(line) or 'unclear' in custom or 'gap' in custom or 'abbrev' in custom or 'strikethrough' in custom or re.search(r'[^\w\s.,:;!?()/"\'&+*%€ƒ£°½¼¾’‘–-]', text)
                lines.append((base, None if bad else text))
            middle = sorted((sum(y for _, y in b)/len(b)) for b, _ in lines)
            gaps = sorted(b-a for a, b in zip(middle, middle[1:]) if b-a > 8)
            if not gaps:
                continue
            step = gaps[len(gaps)//2]  # the usual distance between two baselines
            lines = [((min(x for x, _ in b), min(y for _, y in b)-.95*step, max(x for x, _ in b), max(y for _, y in b)+.38*step), t, flat(b)) for b, t in lines]
            own = {id(b): f for b, _, f in lines}
            for part in blocks(r, [(b, t) for b, t, _ in lines], 6):
                box = around([b for b, _ in part])
                if max(b[3]-b[1] for b, _ in part) < 1.9*step and sum(len(t) for _, t in part) > 8 and downward([own[id(b)][1] for b, _ in part], step) and lonely(box, [own[id(b)] for b, _ in part], every, step):
                    crops.append(((max(0, box[0]-.3*step), max(0, box[1]), min(image.width, box[2]+.3*step), min(image.height, box[3])), part))
        for box, part in r.sample(crops, min(len(crops), args.per_page)):  # from the whole page, not only its top
            w.add(image.crop(tuple(round(v) for v in box)), '\n'.join(t for _, t in part), 'nl', file.stem, file.stem, 'line' if len(part) == 1 else 'block', split='test' if args.final else 'train')
    return w

def crossouts(args):
    w, r = Writer(args.out, 'Cross-outs'), random.Random(7)
    pool = list(rows(args.input))
    r.shuffle(pool)
    want = Counter(clean=args.limit*3//4, struck=args.limit//4)
    for row in pool:
        kind = 'clean' if row['label'] == 'clean' else 'struck'
        if row['label'] != 'mix' and w.count[kind] < want[kind]:
            w.add(Image.open(io.BytesIO(row['image']['bytes'])), row['text'] if kind == 'clean' else STRUCK, 'en', 'unknown', 'word', kind)
    return w

def synth(args):
    w = Writer(args.out, 'SYNTH-OCR')
    for row in rows(args.input):
        if row['language'] not in ('nl', 'en') or w.count[row['language']] >= args.limit//2:
            continue
        lines = [v['text'].strip() for v in json.loads(row['lines']) if v['text'].strip()]
        text = '\n'.join(lines)
        if 40 < len(text) < 2200:
            w.add(Image.open(io.BytesIO(row['image']['bytes'])), text, row['language'], 'print', row['page_id'], row['language'])
    return w

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', choices=['gnhk', 'columns', 'haarlem', 'colonies', 'ministries', 'crossouts', 'synth'])
    p.add_argument('input', type=Path, nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=3000)
    p.add_argument('--per-page', type=int, default=3)
    p.add_argument('--final', action='store_true', help='haarlem, colonies, ministries: cut the held-out volumes for the final test instead; gnhk: the test pages version 7 never used')
    args = p.parse_args()
    print(args.source, dict(globals()[args.source](args).count))
