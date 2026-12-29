"""One adapter that applies a weighted sum of several training runs on the same base.

python -m tools.average OUT.safetensors RUN_A/adapter.safetensors .175 RUN_B/adapter.safetensors .175 RUN_C/adapter.safetensors .35
"""
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch

def average(parts):
    """parts: [(tensors, weight)]. The down projections are stacked, the weights go into the up projections."""
    if len({tuple(sorted(t)) for t, _ in parts}) != 1:
        raise ValueError('These adapters change different layers')
    return {k: torch.cat([t[k].float() for t, _ in parts], 0) if k.endswith('.a.weight') else torch.cat([t[k].float()*w for t, w in parts], 1) for k in parts[0][0]}

if __name__ == '__main__':
    out, rest = Path(sys.argv[1]), sys.argv[2:]
    parts, metas = [], []
    for file, weight in zip(rest[::2], rest[1::2]):
        with safe_open(file, 'pt') as f:
            metas.append(f.metadata())
            parts.append(({k: f.get_tensor(k) for k in f.keys()}, float(weight)))
    if len({m['base_sha256'] for m in metas}) != 1:
        raise SystemExit('These adapters belong to different base models')
    save_file(average(parts), out, metadata=metas[0])
