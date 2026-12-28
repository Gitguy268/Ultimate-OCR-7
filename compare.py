"""Read the same pages with several GGUF readers through llama-server and score them alike.

python compare.py dev MODELS.json --out DIR        # the 18 development pages
MODELS.json: {"name": {"model": "x.gguf", "mmproj": "y.gguf", "prompt": "...", "edge": 1600}}
"""
import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import socket
import subprocess
import time
import urllib.request

from benchmark import measure, summarize
from ocr import thumbnail

def plain(text):
    """Drop markdown, tags and line breaks, so a reader is not charged for its layout style."""
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', ' ', text)
    text = re.sub(r'</?[a-zA-Z][^<>]*>', ' ', text)
    text = re.sub(r'(?m)^\s*(#{1,6}\s+|[-*+]\s+|>\s+|```\w*)', '', text)
    text = re.sub(r'\*\*|__|[`|]|\\(?=[^\w\s])', '', text)
    return ' '.join(text.translate(str.maketrans('‘’“”', "''\"\"")).split())

class Server:
    def __init__(self, model, mmproj, slots=3, context=4096):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.url = f'http://127.0.0.1:{s.getsockname()[1]}'
        self.process = subprocess.Popen(['llama-server', '-m', str(model), '--mmproj', str(mmproj), '--host', '127.0.0.1', '--port', self.url.rsplit(':', 1)[1],
                                         '-np', str(slots), '-c', str(slots*context), '-ngl', '99', '--no-webui'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __enter__(self):
        for _ in range(240):
            if self.process.poll() is not None:
                raise RuntimeError('llama-server stopped while loading')
            try:
                if json.load(urllib.request.urlopen(self.url+'/health', timeout=2)).get('status') == 'ok':
                    return self
            except OSError:
                pass
            time.sleep(.5)
        self.process.kill()
        raise TimeoutError('llama-server did not start')

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()

    def read(self, image, prompt, limit=1500, sure=False):
        """The text. With sure=True also [(token, log probability)]."""
        buf = io.BytesIO()
        image.save(buf, 'PNG')
        content = [dict(type='image_url', image_url=dict(url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()))]
        if prompt:
            content.append(dict(type='text', text=prompt))
        body = dict(temperature=0, max_tokens=limit, logprobs=sure, chat_template_kwargs=dict(enable_thinking=False), messages=[dict(role='user', content=content)])
        request = urllib.request.Request(self.url+'/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=900) as reply:
            choice = json.load(reply)['choices'][0]
        text = re.sub(r'</?result>', '', re.sub(r'^\s*<think>.*?</think>', '', choice['message']['content'], flags=re.S)).strip()
        return (text, [(t['token'], t['logprob']) for t in choice['logprobs']['content']]) if sure else text

def score(samples, texts):
    total, rows = defaultdict(Counter), []
    for (lang, name, _, ref), got in zip(samples, texts):
        for mode, a, b in (('raw', ref, got), ('plain', plain(ref), plain(got))):
            m = measure(a, b)
            total[f'{lang}-{mode}'].update(m)
            rows.append(dict(page=name, language=lang, mode=mode, **m))
    return dict(groups={k: summarize(v) for k, v in total.items()}, rows=rows)

def against(new, old, group, mode='plain', rounds=4000):
    """Character error rates of two readers and a 95% interval of the difference, drawing whole pages."""
    pages = defaultdict(lambda: [0, 0, 0])
    for i, result in enumerate((new, old)):
        for r in result['rows']:
            if r['language'] in group and r['mode'] == mode:
                page = pages[r['page'].split('/')[0]]
                page[i] += r['char_errors']
                page[2] += r['chars']*(1-i)
    pages, rng = list(pages.values()), random.Random(7)
    rate = lambda some, i: sum(p[i] for p in some)/max(1, sum(p[2] for p in some))
    spread = sorted(rate(some, 0)-rate(some, 1) for some in (rng.choices(pages, k=len(pages)) for _ in range(rounds)))
    return dict(new=rate(pages, 0), old=rate(pages, 1), low=spread[int(.025*rounds)], high=spread[int(.975*rounds)], pages=len(pages))

def printed(pilot):
    """The lines version 6 was tested on, its 16 challenge images and scanned digits, as (kind, name, image, text)."""
    from benchmark import cases
    from challenge import cases as challenge, digits
    for kind, some in ((None, cases(pilot)), ('challenge', challenge()), ('digits', digits())):
        for i, (category, image, text, _) in enumerate(some):
            yield kind or category, f'{kind or category}-{i}', image, text

def run(samples, models, out, slots=3):
    out.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        path = out/f'{name}.json'
        if path.exists():
            continue
        start = time.monotonic()
        with Server(m['model'], m['mmproj'], slots) as server, ThreadPoolExecutor(slots) as pool:
            texts = list(pool.map(lambda s: server.read(thumbnail(s[2], m.get('edge', 1600)), m['prompt']), samples))
        result = dict(score(samples, texts), seconds=round(time.monotonic()-start, 1), predictions={s[1]: t for s, t in zip(samples, texts)})
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1)+'\n')
        print(f"{name:16}", '  '.join(f"{k} {v['cer']:.2%}/{v['wer']:.1%}" for k, v in result['groups'].items()), f"{result['seconds']}s", flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('suite', choices=['dev', 'print', 'final', 'final71'], help='print: printed prompts, challenge images and digits; the final ones are opened once, after the checkpoint is chosen')
    p.add_argument('--pilot', type=Path, default=Path('data/pilot'), help='test lines of version 6')
    p.add_argument('models', type=Path)
    p.add_argument('--gnhk', type=Path, default=Path('data/gnhk/test.parquet'))
    p.add_argument('--warlet', type=Path, default=Path('data/warlet/Examples_HTR_Model.zip'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deeds', type=Path, default=Path('data/final-nl/test.jsonl'))
    p.add_argument('--sheets', type=Path, default=Path('data/sheets.jsonl'))
    p.add_argument('--crops', type=Path, default=Path('data/final71'), help='final71: the folder with its crops')
    p.add_argument('--new', help='final: the reader to hold against all others')
    args = p.parse_args()
    from page_eval import final, final71, pages
    samples = list(pages(args.gnhk, args.warlet) if args.suite == 'dev' else printed(args.pilot) if args.suite == 'print' else final71(args.crops) if args.suite == 'final71' else final(args.gnhk, args.deeds, args.sheets))
    models = json.loads(args.models.read_text())
    run(samples, models, args.out)
    if args.new:
        results = {n: json.loads((args.out/f'{n}.json').read_text()) for n in models}
        for name in models:
            for title, group in (('Dutch', ['nl']), ('English', ['en', 'sheets']), ('Colonies', ['colonies'])):
                if name != args.new and any(r['language'] in group for r in results[name]['rows']):
                    c = against(results[args.new], results[name], group)
                    print(f"{title:8} {args.new} {c['new']:.2%}  {name} {c['old']:.2%}  difference {c['new']-c['old']:+.2%} ({c['low']:+.2%} to {c['high']:+.2%}, {c['pages']} pages)")
