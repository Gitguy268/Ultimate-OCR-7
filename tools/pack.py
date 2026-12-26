"""Put the local training sets and the 18 development pages in one folder for the training job. python tools/pack.py OUT"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr import thumbnail
from page_eval import pages

D, H = Path('/Volumes/SDrive/ml-lab/ultimate-ocr-7/data'), Path('/Volumes/SDrive/ml-lab/ultimate-ocr-handwriting/data/pengpt/train')
WRONG = {f'pen-train-{n}' for n in (1631, 1681, 616, 2703, 2683, 1835, 2659, 1859, 898)}  # found by eye on 23 December

def pengpt(folder, out, misspelled):
    out.mkdir(parents=True)
    with (out/'train.jsonl').open('w', encoding='utf-8') as f:
        for i, line in enumerate((folder/'metadata.jsonl').read_text(encoding='utf-8').splitlines()):
            r = json.loads(line)
            if r.get('page') in WRONG:
                continue
            shutil.copyfile(folder/r['file_name'], out/r['file_name'])
            row = dict(image=r['file_name'], text=r['text'], corrected=r['text'], language=r['language'], writer=r['writer'], page=r.get('page', f'mis-{i}'),
                       category='misspelled' if misspelled else r['category'], split='train', source='PenGPT', license='CC0-1.0', attribution='Lucas Van De Weerd',
                       origin='https://github.com/Gitguy268/PenGPT-Local', transforms=r.get('transforms', []), verified=True, training_rights_verified=True, sha256=r['sha256'])
            print(json.dumps(row, ensure_ascii=False), file=f)

def dev(out):
    out.mkdir(parents=True)
    with (out/'dev.jsonl').open('w', encoding='utf-8') as f:
        for lang, name, im, ref in pages(D/'gnhk/test.parquet', D/'warlet/Examples_HTR_Model.zip'):
            file = re.sub(r'\W', '_', name)+'.jpg'
            thumbnail(im, 1600).save(out/file, quality=92)
            print(json.dumps(dict(image=file, text=ref, language=lang, sha256=hashlib.sha256((out/file).read_bytes()).hexdigest()), ensure_ascii=False), file=f)

if __name__ == '__main__':
    out = Path(sys.argv[1])
    pengpt(H, out/'pengpt', False)
    pengpt(D/'misspelled', out/'misspelled', True)
    for i in '01':
        shutil.copytree(D/f'prep-gnhk/{i}/gnhk', out/f'gnhk{i}')
    dev(out/'dev')
