"""Does the reader copy a misspelled word as it stands, or silently correct it? Handwritten by PenGPT and printed in a font.

python -m tools.copies MODELS.json eval/checker/planted/metadata.jsonl --out eval/copies
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from PIL import Image, ImageDraw

from challenge import FONTS, font
from checker import rows, same
from compare import Server

STYLES = ('handwritten', 'printed')
NAMES = ('Arial', 'Georgia', 'Times New Roman', 'Verdana', 'Comic Sans MS', 'Trebuchet MS', 'Courier New', 'Bradley Hand Bold')  # none of the challenge fonts

def printed(text, i):
    face = font(FONTS/f'{NAMES[i % len(NAMES)]}.ttf', 40)
    x, y, r, b = ImageDraw.Draw(Image.new('RGB', (1, 1))).textbbox((0, 0), text, font=face)
    im = Image.new('RGB', (int(r-x)+64, int(b-y)+48), '#fffcf6')
    ImageDraw.Draw(im).text((32-x, 24-y), text, fill='#162648', font=face)
    return im

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('models', type=Path)
    p.add_argument('planted', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--every', type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    slips = [r for r in rows(args.planted) if r['kind'] == 'slip'][::args.every]
    todo = [(style, r['written'], r['text'], Image.open(r['path']).convert('RGB') if style == 'handwritten' else printed(r['written'], i)) for style in STYLES for i, r in enumerate(slips)]
    for name, m in json.loads(args.models.read_text()).items():
        path = args.out/f'{name}.json'
        if not path.exists():
            with Server(m['model'], m['mmproj'], 4) as server, ThreadPoolExecutor(4) as pool:
                got = list(pool.map(lambda t: server.read(t[3], m['prompt'], 200), todo))
            path.write_text(json.dumps([dict(style=s, written=w, correct=c, reading=g) for (s, w, c, _), g in zip(todo, got)], ensure_ascii=False, indent=1)+'\n')
        done = json.loads(path.read_text())
        for style in STYLES:
            some = [r for r in done if r['style'] == style]
            print(f"{name:12} {style:12} copied as written {sum(same(r['written'], r['reading']) for r in some)/len(some):.0%}  silently corrected {sum(same(r['correct'], r['reading']) for r in some)/len(some):.0%}  of {len(some)}", flush=True)
