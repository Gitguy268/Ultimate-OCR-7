"""Fine-tune a Qwen3.5 0.8B reader on the prepared folders, for a fixed number of minutes.

python train7.py BASE OUT --data DIR [DIR ...] --dev dev.jsonl --minutes 240
Every folder holds a train.jsonl. Rows must pass sources.approved().
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from PIL import Image
from safetensors.torch import save_file
import torch

from model import EXTRACT, adapt_all, inputs
from prepare import held
from sources import approved

SHARE = {'GNHK': .22, 'GNHK columns': .04, 'Haarlem notarial deeds': .16, 'Ministry of Colonies': .19, 'PenGPT': .07, 'PenGPT 2.1': .08, 'PenGPT misspelled': .11, 'Printed misspelled': .07, 'Printed sums': .08, 'Cross-outs': .02, 'SYNTH-OCR': .04}

def load_rows(folders):
    groups = {}
    for manifest in sorted({m for f in folders for m in Path(f).rglob('train.jsonl')}):
        for line in manifest.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['split'] != 'train' or not approved(r):
                raise ValueError(f"{manifest}: {r.get('image')} is not approved for training")
            if held(r['page']):
                continue
            kind = r['source']+(' '+r['category'] if r['category'] in ('misspelled', 'columns', '2.1', 'sums') else '')
            if kind == 'GNHK columns' and re.search(r'\d[+=]\d', r['text']):  # sums without spaces, repeated by the pairing: print lost its spaces too
                continue
            if kind not in SHARE:  # LvW-Handwriting copies the hands of the final test
                raise ValueError(f'{manifest}: {kind} is not part of this training')
            groups.setdefault(kind, []).append(dict(r, path=manifest.parent/r['image']))
    return groups

def stream(groups, seed):
    """Sources in fixed shares; each source is reshuffled when it runs out."""
    r, names = random.Random(seed), [n for n in SHARE if n in groups]
    left = {n: [] for n in names}
    while True:
        n = r.choices(names, [SHARE[k] for k in names])[0]
        if not left[n]:
            left[n] = r.sample(groups[n], len(groups[n]))
        yield left[n].pop(), r

def picture(row, r=None, edge=1280):
    im = Image.open(row['path']).convert('RGB')
    if r:
        edge *= r.uniform(.6, 1)
    im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    k = 64/min(im.size)
    return im.resize((max(64, round(im.width*k)), max(64, round(im.height*k)))) if k > 1 else im

def old_units(tokenizer_json, limit=151643):
    """An encoder that spells with the units below `limit` only. Xiaomi-OCR-0 never learned the later ones, which hold most Dutch words."""
    from tokenizers import Tokenizer
    spec = json.loads(Path(tokenizer_json).read_text(encoding='utf-8'))
    ids = spec['model']['vocab']
    spec['model']['merges'] = [m for m in spec['model']['merges'] if ids[''.join(m) if isinstance(m, list) else m.replace(' ', '', 1)] < limit]
    small = Tokenizer.from_str(json.dumps(spec))
    return lambda text: small.encode(text, add_special_tokens=False).ids

def collate(proc, images, texts):
    """Right-padded batch. Returns the inputs and a mask of the positions that predict an answer token."""
    one = [inputs(proc, im, EXTRACT, text) for im, text in zip(images, texts)]
    size, pad = max(x['input_ids'].size(1) for x, _ in one), proc.tokenizer.pad_token_id
    x = {k: torch.cat([v[k] for v, _ in one]) for k in ('pixel_values', 'image_grid_thw')}
    for k in one[0][0]:
        if k not in x:
            x[k] = torch.cat([torch.nn.functional.pad(v[k], (0, size-v[k].size(1)), value=pad if k == 'input_ids' else 0) for v, _ in one])
    asks = torch.zeros_like(x['input_ids'], dtype=torch.bool)
    for i, (v, y) in enumerate(one):
        n = v['input_ids'].size(1)
        asks[i, n-y.size(1)-1:n-1] = True
    return x, asks

def groups_of(images, tokens):
    """Indices of similar-sized images whose padded batch stays under `tokens` image tokens."""
    size = [im.width*im.height/1024 for im in images]
    part = []
    for i in sorted(range(len(images)), key=size.__getitem__):
        if part and size[i]*(len(part)+1) > tokens:
            yield part
            part = []
        part.append(i)
    yield part

def batches(proc, groups, args, encode):
    """Prepared steps of `accumulate` examples, made in the background so the GPU does not wait."""
    feed = stream(groups, args.seed)
    def make(rows):
        images = [picture(row, random.Random(seed), args.edge) for row, seed in rows]
        return [collate(proc, [images[i] for i in g], [encode(rows[i][0]['text']) for i in g]) for g in groups_of(images, args.tokens)]
    with ThreadPoolExecutor(3) as pool:
        waiting = []
        while True:
            while len(waiting) < 8:
                waiting.append(pool.submit(make, [(row, r.random()) for row, r in (next(feed) for _ in range(args.accumulate))]))
            yield waiting.pop(0).result()

def losses(net, x, asks, device, half):
    """Mean loss of each example."""
    x = {k: v.to(device, half if k == 'pixel_values' else None) for k, v in x.items()}
    asks = asks.to(device)
    with torch.autocast(device, half, enabled=half != torch.float32):
        hidden = net.model(**x, use_cache=False).last_hidden_state
        logits = net.lm_head(hidden[asks])
    each = torch.nn.functional.cross_entropy(logits.float(), x['input_ids'][:, 1:][asks[:, :-1]], reduction='none')
    owner = asks.nonzero()[:, 0]
    total = torch.zeros(len(asks), device=device).index_add_(0, owner, each)
    return total/asks.sum(1)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--data', type=Path, nargs='+', required=True)
    p.add_argument('--dev', type=Path, required=True)
    p.add_argument('--minutes', type=float, default=240)
    p.add_argument('--examples', type=int, default=24000)
    p.add_argument('--accumulate', type=int, default=8)
    p.add_argument('--tokens', type=int, default=2600, help='image tokens on the GPU at once')
    p.add_argument('--edge', type=int, default=1280, help='longest side of a training image')
    p.add_argument('--old-units', action='store_true', help='spell the labels with the older vocabulary: needed for Xiaomi-OCR-0')
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--every', type=int, default=2000, help='examples between checks')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--start', type=Path, help='go on from this adapter')
    args = p.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    device = 'cuda' if torch.cuda.is_available() else 'mps'
    half = torch.float16 if device == 'cuda' else torch.bfloat16
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)
    with (args.base/'model.safetensors').open('rb') as f:
        base_sha = hashlib.file_digest(f, 'sha256').hexdigest()
    proc = AutoProcessor.from_pretrained(args.base)
    net = AutoModelForImageTextToText.from_pretrained(args.base, dtype=half).requires_grad_(False)
    params = adapt_all(net, args.rank)
    if args.start:
        from safetensors import safe_open
        with safe_open(args.start, 'pt') as f:
            if f.metadata()['base_sha256'] != base_sha or set(f.keys()) != set(params):
                raise ValueError('This adapter belongs to another model')
            for k, v in params.items():
                v.data = f.get_tensor(k)
    for v in params.values():
        v.data = v.data.float()
    net.to(device)
    net.gradient_checkpointing_enable()
    net.train()
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=.01)
    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda')
    encode = old_units(args.base/'tokenizer.json') if args.old_units else str
    groups = load_rows(args.data)
    print({k: len(v) for k, v in groups.items()}, sum(v.numel() for v in params.values()), 'parameters', flush=True)
    dev = [json.loads(line) for line in args.dev.read_text(encoding='utf-8').splitlines()]
    @torch.no_grad()
    def check():
        net.eval()
        out = {}
        for lang in ('nl', 'en'):
            part = [losses(net, *collate(proc, [picture(dict(path=args.dev.parent/d['image']), edge=args.edge)], [encode(d['text'])]), device, half).item() for d in dev if d['language'] == lang]
            out[lang] = round(sum(part)/len(part), 4)
        net.train()
        return out
    history, start, feed = [dict(examples=0, dev=check())], time.monotonic(), batches(proc, groups, args, encode)
    print(history[-1], flush=True)
    seen, running, skipped = 0, [], 0
    while seen < args.examples:
        spent = (time.monotonic()-start)/60/args.minutes
        progress = max(spent, seen/args.examples)
        if progress >= 1:
            break
        opt.param_groups[0]['lr'] = args.lr*min(1, (seen+args.accumulate)/800)*(.05+.95*.5*(1+math.cos(math.pi*progress)))
        for x, asks in next(feed):
            try:
                value = losses(net, x, asks, device, half)
                if not torch.isfinite(value).all():
                    skipped += len(value)
                    continue
                scaler.scale(value.sum()/args.accumulate).backward()
                running += value.tolist()
            except torch.OutOfMemoryError:
                skipped += len(asks)
                value = None
                torch.cuda.empty_cache()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if device == 'mps':
            torch.mps.empty_cache()  # it keeps a buffer for every new image size: 25 GB after 700 examples
        seen += args.accumulate
        if seen % 200 == 0:
            print(seen, round(sum(running[-200:])/max(1, len(running[-200:])), 4), f'{(time.monotonic()-start)/seen:.2f} s each', 'skipped', skipped, flush=True)
        if seen % args.every == 0:
            history.append(dict(examples=seen, dev=check(), minutes=round((time.monotonic()-start)/60, 1)))
            print(history[-1], flush=True)
            save(params, args, history, base_sha, f'adapter-{seen:05}')
    history.append(dict(examples=seen, dev=check(), minutes=round((time.monotonic()-start)/60, 1)))
    print(history[-1], flush=True)
    save(params, args, history, base_sha, 'adapter')

def save(params, args, history, base_sha, name):
    save_file({k: v.detach().half().cpu() for k, v in params.items()}, args.out/f'{name}.safetensors',
              metadata={'model': 'Ultimate-OCR-7', 'examples': str(history[-1]['examples']), 'base_sha256': base_sha})
    (args.out/'training.json').write_text(json.dumps(dict(model='Ultimate-OCR-7', base_sha256=base_sha, rank=args.rank, lr=args.lr, seed=args.seed, old_units=args.old_units, edge=args.edge, share=SHARE, start=str(args.start.name) if args.start else None,
                                                          parameters=sum(v.numel() for v in params.values()), history=history), indent=2)+'\n')

if __name__ == '__main__':
    main()
