"""Is the ink likelier for its label than for every label one slip away?

A reader prefers words that exist, so it silently corrects a slip in the ink. Here every spelling is scored twice, with the image and with an
empty page, and the second score is taken off: what is left comes from the ink.

python ink.py BASE ADAPTER metadata.jsonl --out scores.jsonl [--old-units]     # resumes
"""
import argparse
import copy
from functools import partial
import json
import math
from pathlib import Path
import re

from PIL import Image
import torch

from checker import rows, same
from model import EXTRACT, adapt_all, inputs
from train7 import old_units

ALPHABET = 'abcdefghijklmnopqrstuvwxyz'
SWAPS = {'a': 'oue', 'b': 'hl', 'c': 'eo', 'd': 'ab', 'e': 'cilo', 'f': 'tl', 'g': 'yqj', 'h': 'nbk', 'i': 'eljt', 'j': 'giy', 'k': 'hl', 'l': 'eitb', 'm': 'nw', 'n': 'mruhv', 'o': 'aceu',
         'p': 'ng', 'q': 'gy', 'r': 'nvsi', 's': 'rez', 't': 'fli', 'u': 'nvaw', 'v': 'urnw', 'w': 'muv', 'x': 'k', 'y': 'gj', 'z': 's'}

def near(word):
    """One letter lost, doubled, mistaken or swapped with its neighbour, or a syllable written twice."""
    out = set()
    for i, c in enumerate(word):
        if c.isalnum():
            other = [d for d in '0123456789' if d != c] if c.isdigit() else SWAPS.get(c.lower(), '')
            out.update(word[:i]+(x.upper() if c.isupper() else x)+word[i+1:] for x in ['', c+c, *other])
            if i+1 < len(word) and word[i+1].isalnum():
                out.add(word[:i]+word[i+1]+c+word[i+2:])
    out.update(word[:i+n]+word[i:] for n in (2, 3) for i in range(len(word)-n+1) if word[i:i+n].isalpha())
    return {w for w in out if re.search(r'\w', w)}-{word}

class Ink:
    def __init__(self, base, adapter=None, older=False, device='mps', blank=(512, 96), kind=torch.bfloat16):
        from safetensors.torch import load_file
        from transformers import AutoModelForImageTextToText, AutoProcessor
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
        if 'chunk_size' not in getattr(qwen.torch_chunk_gated_delta_rule, 'keywords', {}):  # words are short: blocks of 64 tokens are mostly padding
            qwen.torch_chunk_gated_delta_rule = partial(qwen.torch_chunk_gated_delta_rule, chunk_size=16)
        self.device, self.kind, self.proc = device, kind, AutoProcessor.from_pretrained(base)
        self.net = AutoModelForImageTextToText.from_pretrained(base, dtype=kind).requires_grad_(False)
        if adapter:
            params, weights = adapt_all(self.net, 32), load_file(adapter)
            if set(params) != set(weights):
                raise ValueError('This adapter belongs to another model')
            for name, value in params.items():
                value.data = weights[name].to(kind)
        self.net.to(device).eval().requires_grad_(False)
        self.encode = old_units(Path(base)/'tokenizer.json') if older else lambda t: self.proc.tokenizer.encode(t, add_special_tokens=False)
        self.end = self.proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.empty = self.look(Image.new('RGB', blank, 'white'))

    @torch.no_grad()
    def look(self, image):
        """Everything that all spellings share: the cache after the prompt, its last state and the next position."""
        x = {k: v.to(self.device, self.kind if k == 'pixel_values' else None) for k, v in inputs(self.proc, image, EXTRACT).items()}
        out = self.net.model(**x, use_cache=True)
        grid = x['image_grid_thw'][0]
        return out.past_key_values, out.last_hidden_state[:, -1:], self.after(x['input_ids'][0], grid), x['input_ids'].size(1)

    def after(self, ids, grid):
        """Text positions go on after the longest side of the image, not after its number of tokens."""
        pads = int((ids == self.net.config.image_token_id).sum())
        return len(ids)-pads+int(max(grid[1], grid[2]))//2

    def step(self, cache, place, y):
        """Hidden states after the tokens y, all rows at the same place."""
        at = torch.arange(place, place+y.size(1), device=self.device).expand(3, y.size(0), -1)
        return self.net.model.language_model(input_ids=y, position_ids=at, past_key_values=cache, use_cache=True).last_hidden_state

    @torch.no_grad()
    def rows(self, cache, last, place, part):
        """Likelihood of each token row of `part` after the shared cache."""
        n = max(map(len, part))
        y = torch.tensor([s+[0]*(n-len(s)) for s in part], device=self.device)
        mask = torch.tensor([[1.]*len(s)+[0.]*(n-len(s)) for s in part], device=self.device)
        own = copy.deepcopy(cache)
        own.reorder_cache(torch.zeros(len(part), dtype=torch.long, device=self.device))
        h = torch.cat([last.expand(len(part), -1, -1), self.step(own, place, y[:, :-1])], 1)
        p = self.net.lm_head(h[mask.bool()]).float()
        return torch.zeros_like(mask).masked_scatter(mask.bool(), p.gather(-1, y[mask.bool()][:, None])[:, 0]-p.logsumexp(-1)).sum(1).tolist()

    @torch.no_grad()
    def score(self, image, text, trust=.4, most=8, stop=-math.inf):
        """Per word: the label's spelling first, then its strongest near ones, with their likelihood given the image and given an empty page.

        One pass over the label tells how likely every first wrong token is; only the `most` likeliest rivals are worked out.
        Stops after a word that trails its best rival by more than `stop`."""
        words = [[w, *(w[:len(w)-len(w.lstrip())]+v for v in sorted(near(w.strip())))] for w in re.findall(r'\s*\S+', text)]
        codes = [[self.encode(s) for s in options] for options in words]
        sides = [[copy.deepcopy(c), last, place] for c, last, place, _ in (self.look(image), self.empty)]
        spelled, scores = [], ([], [])
        for i, options in enumerate(codes):
            follow = codes[i+1][0][:1] if i+1 < len(codes) else [self.end]
            label = options[0]+follow
            heads, ahead = [], []
            for cache, last, place in sides:
                own = copy.deepcopy(cache)
                h = torch.cat([last, self.step(own, place, torch.tensor([options[0]], device=self.device))], 1)
                heads.append(self.net.lm_head(h[0]).float().log_softmax(-1))
                ahead.append([own, h[:, -1:], place+len(options[0])])
            first = [next((j for j, (x, y) in enumerate(zip(s+follow, label)) if x != y), min(len(s), len(label)-1)) for s in options[1:]]
            token = [(s+follow)[j] if j < len(s)+1 else follow[0] for s, j in zip(options[1:], first)]
            chosen = []
            if token:
                at, t = torch.tensor(first, device=self.device), torch.tensor(token, device=self.device)
                hope = heads[0][at, t]-trust*heads[1][at, t]
                chosen = [1+j for j in hope.topk(min(most, len(token))).indices.tolist()]
            keep = [0, *chosen]
            for (cache, last, place), out in zip(sides, scores):
                out.append(self.rows(cache, last, place, [options[j]+follow for j in keep]))
            spelled.append([words[i][j] for j in keep])
            sides = ahead
            if judge(dict(ink=scores[0][-1:], guess=scores[1][-1:]), trust) < stop:
                break
        return spelled, *scores

    @torch.no_grad()
    def heads(self, side, ids):
        """Log likelihoods at every token of `ids`, which follow the prompt."""
        cache, last, place, _ = side
        return self.net.lm_head(torch.cat([last, self.step(copy.deepcopy(cache), place, torch.tensor([ids[:-1]], device=self.device))], 1)[0]).float().log_softmax(-1)

    def reads(self, side, whole, told=None):
        """Would it write exactly these tokens? The same word in other pieces is no other reading."""
        told = self.heads(side, whole) if told is None else told
        best, top = told.max(-1)[0].tolist(), told.argmax(-1).tolist()
        mine, spell = told[torch.arange(len(whole), device=self.device), torch.tensor(whole, device=self.device)].tolist(), self.proc.tokenizer.decode
        return all(x == t or (mine[j] > best[j]-2 and x != self.end and spell(whole[j:-1]).startswith(spell([x]))) for j, (t, x) in enumerate(zip(whole, top)))

    @torch.no_grad()
    def quick(self, image, text, trust=.4, most=8, margin=8., all_words=False):
        """The verdict of `score` and of a reading for a fraction of the work: (would it read exactly this, smallest lead, [(gap, lead)] of the words worked out).

        One pass over the label shows whether every token is the likeliest one, and per word how far the first wrong token of its best rival stays behind.
        shortcut: words whose rivals stay `margin` behind there are not worked out, measure again before using another reader."""
        words = [[w, *(w[:len(w)-len(w.lstrip())]+v for v in sorted(near(w.strip())))] for w in re.findall(r'\s*\S+', text)]
        codes = [[self.encode(s) for s in options] for options in words]
        label, sides = [t for options in codes for t in options[0]]+[self.end], (self.look(image), self.empty)
        whole, seen = self.encode(text)+[self.end], self.heads(sides[0], label)
        if not self.reads(sides[0], whole, seen if whole == label else None):
            return False, None, []
        lead = seen-trust*self.heads(sides[1], label)
        own = lead[torch.arange(len(label), device=self.device), torch.tensor(label, device=self.device)]
        doubt, start = [], 0
        for i, options in enumerate(codes):
            follow = codes[i+1][0][:1] if i+1 < len(codes) else [self.end]
            mine = options[0]+follow
            first = [next((j for j, (x, y) in enumerate(zip(s+follow, mine)) if x != y), min(len(s), len(mine)-1)) for s in options[1:]]
            token = [(s+follow)[j] for s, j in zip(options[1:], first)]
            if token:
                at = torch.tensor(first, device=self.device)
                hope = lead[start+at, torch.tensor(token, device=self.device)]
                left = own[start:start+len(mine)].flip(0).cumsum(0).flip(0)
                doubt.append((start, options, follow, hope, (left[at]-hope).min()))
            start += len(options[0])
        gaps = torch.stack([d[-1] for d in doubt]).tolist() if doubt else []
        worst, worked = math.inf, []
        for gap, (start, options, follow, hope, _) in sorted(zip(gaps, doubt), key=lambda x: x[0]):
            if gap > margin:
                break
            part = [options[j]+follow for j in [0, *(1+j for j in hope.topk(min(most, len(hope))).indices.tolist())]]
            scores = []
            for cache, last, place, _ in sides:
                cache = copy.deepcopy(cache)
                if start:
                    last = self.step(cache, place, torch.tensor([label[:start]], device=self.device))[:, -1:]
                scores.append(self.rows(cache, last, place+start, part))
            here = judge(dict(ink=scores[:1], guess=scores[1:]), trust)
            worst = min(worst, here)
            worked.append((round(gap, 2), round(here, 2)))
            if worst <= 0 and not all_words:
                break
        return True, worst, worked

def judge(row, trust=.4):
    """The smallest lead of any word of the label over its best rival, when `trust` of the empty-page score is taken off."""
    worst = math.inf
    for ink, guess in zip(row['ink'], row['guess']):
        lead = [a-trust*b for a, b in zip(ink, guess)]
        worst = min(worst, lead[0]-max(lead[1:], default=-math.inf))
    return worst

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('base', type=Path)
    p.add_argument('adapter', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--old-units', action='store_true')
    p.add_argument('--read', type=Path, help='readings from checker.py: score only labels that were read the same')
    p.add_argument('--seconds', type=float, default=math.inf)
    p.add_argument('--stop', type=float, default=-math.inf, help='stop at the first word that trails this far')
    p.add_argument('--every', type=int, default=1)
    p.add_argument('--quick', action='store_true', help='only the verdict: is the label read, and does it lead (above 0)')
    args = p.parse_args()
    import time
    done = {json.loads(line)['path'] for line in args.out.read_text(encoding='utf-8').splitlines()} if args.out.exists() else set()
    todo = list(rows(args.manifest))[::args.every]
    if args.read:
        good = {r['path'] for r in map(json.loads, args.read.read_text(encoding='utf-8').splitlines()) if same(r['text'], r['reading'])}
        todo = [r for r in todo if r['path'] in good]
    ink, start = Ink(args.base, args.adapter, args.old_units), time.monotonic()
    with args.out.open('a', encoding='utf-8') as out:
        for row in todo:
            if row['path'] in done:
                continue
            if time.monotonic()-start > args.seconds:
                break
            with Image.open(row['path']) as image:
                image = image.convert('RGB')
            image.thumbnail((1024, 1024))
            if args.quick:
                read, lead, _ = ink.quick(image, row['text'])
                print(json.dumps(dict(path=row['path'], text=row['text'], read=read, lead=lead and round(min(lead, 99), 2)), ensure_ascii=False), file=out, flush=True)
                continue
            spelled, seen, guess = ink.score(image, row['text'], stop=args.stop)
            print(json.dumps(dict(path=row['path'], text=row['text'], ink=[[round(v, 2) for v in w] for w in seen], guess=[[round(v, 2) for v in w] for w in guess], words=[w[0].strip() for w in spelled]), ensure_ascii=False), file=out, flush=True)
