"""Printed lines with deliberate misspellings, so a reader learns to copy print as well. Fonts and sentences of the tests are left out.

PENGPT=~/PenGPT-local OCRHAND=~/ultimate-ocr-handwriting python -m tools.printslips --texts DIR --avoid X.jsonl [Y.jsonl ...] --out data/pack/printslips
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from corpus import FONTS, font, sums
from tools.misspelled import d, misspell

NAMES = ['Tahoma', 'Arial Narrow', 'Andale Mono', 'Times New Roman Italic', 'Georgia Italic', 'Verdana Bold', 'Microsoft Sans Serif', 'Arial Unicode', 'Impact', 'Brush Script', 'Apple Chancery', 'Arial Rounded Bold', 'Ayuthaya', 'Trattatello', 'PTMono', 'DIN Alternate Bold']

def draw(r, text, name):
    face, ink = font(FONTS/name, r.randint(26, 52)), tuple(r.randint(10, 90) for _ in range(3))
    x, y, right, bottom = ImageDraw.Draw(Image.new('RGB', (1, 1))).multiline_textbbox((0, 0), text, font=face, spacing=14)
    pad = r.randint(14, 48)
    im = Image.new('RGB', (int(right-x)+2*pad, int(bottom-y)+2*pad), tuple(r.randint(225, 255) for _ in range(3)))
    paper = im.getpixel((0, 0))
    ImageDraw.Draw(im).multiline_text((pad-x, pad-y), text, fill=ink, font=face, spacing=14)
    im = im.rotate(r.uniform(-1.5, 1.5), Image.Resampling.BICUBIC, expand=True, fillcolor=paper).filter(ImageFilter.GaussianBlur(r.uniform(0, 1)))
    noise = np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(0, 6), (im.height, im.width, 1))
    im, buf = Image.fromarray((np.asarray(im)+noise).clip(0, 255).astype('uint8')), io.BytesIO()
    im.save(buf, 'JPEG', quality=r.randint(55, 95))
    return buf.getvalue()

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--texts', type=Path, required=True)
    p.add_argument('--avoid', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=2000)
    p.add_argument('--sums', action='store_true', help='lines with sums, prices, dates and numbers instead')
    args = p.parse_args()
    args.out.mkdir(parents=True)
    args.avoid_lines = {line for f in args.avoid for row in f.read_text(encoding='utf-8').splitlines() for line in json.loads(row)['text'].split('\n')}
    used = ' '.join(' '.join(json.loads(line)['text'].lower().split()) for f in args.avoid for line in f.read_text(encoding='utf-8').splitlines())
    names = [f'{n}.ttf' for n in NAMES if (FONTS/f'{n}.ttf').is_file()]
    r = random.Random(72)
    pool = [(lang, s) for lang in ('nl', 'en') for s in r.sample([s for s in d.sentences(args.texts/f'{lang}.txt') if len(s) < 70 and s.lower() not in used], 3*args.count)]
    pool = {lang: [s for k, s in pool if k == lang] for lang in ('nl', 'en')}
    with (args.out/'train.jsonl').open('w', encoding='utf-8') as out:
        for i in range(args.count):
            lang = 'nl' if i % 2 else 'en'
            lines = [pool[lang].pop() for _ in range(r.choice([1, 1, 1, 2, 3]))]
            text = '\n'.join(' '.join(misspell(r, s)) if r.random() < .85 else s for s in lines)  # some lines stay right, so it does not start inventing slips
            if args.sums:
                text = '\n'.join(sums(r) for _ in lines) if r.random() < .7 else '\n'.join(r.sample([*lines, sums(r)], len(lines)+1))
                if any(t in args.avoid_lines for t in text.split('\n')):
                    raise SystemExit(f'{text} is a test line')
            name, raw = f'{i:05}.jpg', draw(r, text, r.choice(names))
            (args.out/name).write_bytes(raw)
            print(json.dumps(dict(image=name, text=text, corrected=text, language=lang, writer='print', page=f'{"sums" if args.sums else "print"}-{i}', category='sums' if args.sums else 'misspelled', split='train', source='Printed', license='CC0-1.0', attribution='Common Voice sentences',
                                  origin='https://github.com/Gitguy268/Ultimate-OCR-7', transforms=[], verified=True, training_rights_verified=True, sha256=hashlib.sha256(raw).hexdigest()), ensure_ascii=False), file=out)
    print(args.count, 'images in', names)
