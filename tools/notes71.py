"""The Dutch PenGPT 2.1 notes in the layout of train7.py. python tools/notes71.py DATASET_FOLDER OUT"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack

if __name__ == '__main__':
    pack.WRONG = set()  # those page numbers belong to the older notes
    out = Path(sys.argv[2])
    pack.pengpt(Path(sys.argv[1]), out, False)
    rows = [json.loads(line) for line in (out/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    (out/'train.jsonl').write_text(''.join(json.dumps(dict(r, category='2.1', page=r['page'].replace('pen-train', 'pen21')), ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
