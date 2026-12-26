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
    p.add_argument('suite', choices=['dev'])
    p.add_argument('models', type=Path)
    p.add_argument('--gnhk', type=Path, default=Path('data/gnhk/test.parquet'))
    p.add_argument('--warlet', type=Path, default=Path('data/warlet/Examples_HTR_Model.zip'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    from page_eval import pages
    run(list(pages(args.gnhk, args.warlet)), json.loads(args.models.read_text()), args.out)
