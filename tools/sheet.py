"""Images next to their labels, to compare by eye. python tools/sheet.py MANIFEST OUT.png [COUNT] [SEED]"""
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont

manifest, out = Path(sys.argv[1]), sys.argv[2]
count, seed = int((sys.argv[3:4] or [20])[0]), int((sys.argv[4:5] or [1])[0])
rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()]
rows = random.Random(seed).sample(rows, min(count, len(rows)))
font, w, h = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', 17), 860, 230
sheet = Image.new('RGB', (2*w, h*((len(rows)+1)//2)), 'white')
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    im = Image.open(manifest.parent/(r.get('file_name') or r['image'])).convert('RGB')
    im.thumbnail((w*3//5, h-30))
    x, y = i % 2*w, i//2*h
    sheet.paste(im, (x, y+22))
    d.text((x, y), Path(r.get('file_name') or r['image']).stem, fill='red', font=font)
    d.multiline_text((x+w*3//5+8, y+22), r['text'][:330], fill='black', font=font)
sheet.save(out)
