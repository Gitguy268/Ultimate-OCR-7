"""Fine-tune a Qwen3.5 0.8B reader on the prepared folders, for a fixed number of minutes.

python train7.py BASE OUT --data DIR [DIR ...] --dev dev.jsonl --minutes 240
Every folder holds a train.jsonl. Rows must pass sources.approved().
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

from PIL import Image
from safetensors.torch import save_file
import torch

from model import EXTRACT, adapt_all, inputs
from prepare import HELD, volume
from sources import approved

SHARE = {'GNHK': .34, 'Haarlem notarial deeds': .2, 'PenGPT': .2, 'PenGPT misspelled': .12, 'Cross-outs': .06, 'SYNTH-OCR': .08}

def load_rows(folders):
    groups = {}
    for manifest in sorted({m for f in folders for m in Path(f).rglob('train.jsonl')}):
        for line in manifest.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['split'] != 'train' or not approved(r):
                raise ValueError(f"{manifest}: {r.get('image')} is not approved for training")
            if volume(r['page']) in HELD:
                continue
            kind = r['source']+(' misspelled' if r['category'] == 'misspelled' else '')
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

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--data', type=Path, nargs='+', required=True)
    p.add_argument('--dev', type=Path, required=True)
    p.add_argument('--minutes', type=float, default=240)
    p.add_argument('--examples', type=int, default=24000)
    p.add_argument('--accumulate', type=int, default=8)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--every', type=int, default=2000, help='examples between checks')
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    device = 'cuda' if torch.cuda.is_available() else 'mps'
    half = torch.float16 if device == 'cuda' else torch.float32
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)
    with (args.base/'model.safetensors').open('rb') as f:
        base_sha = hashlib.file_digest(f, 'sha256').hexdigest()
    proc = AutoProcessor.from_pretrained(args.base)
    net = AutoModelForImageTextToText.from_pretrained(args.base, dtype=half).requires_grad_(False)
    params = adapt_all(net, args.rank)
    for v in params.values():
        v.data = v.data.float()
    net.to(device)
    net.model.language_model.gradient_checkpointing_enable()
    net.train()
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=.01)
    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda')
    groups = load_rows(args.data)
    print({k: len(v) for k, v in groups.items()}, sum(v.numel() for v in params.values()), 'parameters', flush=True)
    dev = [json.loads(line) for line in args.dev.read_text(encoding='utf-8').splitlines()]
    def loss(im, text):
        x, y = inputs(proc, im, EXTRACT, text)
        x = x.to(device)
        x['pixel_values'] = x['pixel_values'].to(half)
        with torch.autocast(device, half, enabled=device == 'cuda'):
            logits = net(**x, use_cache=False, logits_to_keep=y.size(1)+1).logits
        return torch.nn.functional.cross_entropy(logits[0, :-1].float(), y[0].to(device))
    @torch.no_grad()
    def check():
        net.eval()
        out = {}
        for lang in ('nl', 'en'):
            part = [loss(picture(dict(path=args.dev.parent/d['image'])), d['text']).item() for d in dev if d['language'] == lang]
            out[lang] = round(sum(part)/len(part), 4)
        net.train()
        return out
    history, start, feed = [dict(examples=0, dev=check())], time.monotonic(), stream(groups, args.seed)
    print(history[-1], flush=True)
    seen, running, skipped = 0, [], 0
    while seen < args.examples:
        spent = (time.monotonic()-start)/60/args.minutes
        progress = max(spent, seen/args.examples)
        if progress >= 1:
            break
        opt.param_groups[0]['lr'] = args.lr*min(1, (seen+args.accumulate)/800)*(.05+.95*.5*(1+math.cos(math.pi*progress)))
        for _ in range(args.accumulate):
            row, r = next(feed)
            value = loss(picture(row, r), row['text'])
            if not torch.isfinite(value):
                skipped += 1
                continue
            scaler.scale(value/args.accumulate).backward()
            running.append(value.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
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
    (args.out/'training.json').write_text(json.dumps(dict(model='Ultimate-OCR-7', base_sha256=base_sha, rank=args.rank, lr=args.lr, seed=args.seed, share=SHARE,
                                                          parameters=sum(v.numel() for v in params.values()), history=history), indent=2)+'\n')

if __name__ == '__main__':
    main()
