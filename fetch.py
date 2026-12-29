"""Install GGUF model pairs for the local runner."""
import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parent

VISION={'VisionPsy2-850M-q8_0.gguf': '202c1545886ccfa8526d7c9ebe83db48cd56d9ff00a9b2b70edad3399eeebb4d', 'mmproj-VisionPsy2-850M-q8.gguf': 'fb80f1cd24bc14b359cc19e5507bcd27b002b52bf82efe9e2810fed435cbc5d8'}

# The Dutch dictionary of OpenTaal, Revised BSD License or CC BY 3.0, fixed at one version
OPENTAAL='https://raw.githubusercontent.com/OpenTaal/opentaal-hunspell/ad0351b7c1a862f05d88131046a054f1cc84944a/'
DUTCH={'nl.aff':'1a042dc6b6580afd4588679c894f5fc41e99567159c09e0d262708c3f33ac41e',
       'nl.dic':'33aa357194e7e90e2e4791aeca925a6ad29dbf20e2291bfbbb3ff77ffe4cf0be',
       'LICENSE.txt':'fd9e95c360245eab3c388885062820754785faa4123964994cfdecb950b71948'}

def get(repo, filename, directory, expected=None):
    dst=directory/filename
    directory.mkdir(exist_ok=True,parents=True)
    if dst.exists():
        with dst.open('rb') as f:
            if expected and hashlib.file_digest(f,'sha256').hexdigest()==expected:
                return
        raise FileExistsError(f'Check existing file before replacing {dst}')
    url=repo+filename if repo.startswith('https://') else f'https://huggingface.co/{repo}/resolve/main/{filename}'
    tmp=dst.with_suffix(dst.suffix+'.part')
    print(f'Downloading {repo}/{filename}',flush=True)
    urllib.request.urlretrieve(url,tmp)
    with tmp.open('rb') as f:
        if expected and hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError(f'Hash mismatch for {tmp}')
    tmp.replace(dst)

def setup(quant):
    model='Ultimate-OCR-7'
    repo='Lucasgitguy-co/'+model
    with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/main/SHA256SUMS',timeout=40) as r:
        hashes={line.split()[1]:line.split()[0] for line in r.read().decode().splitlines() if line}
    for f in [f'{model}-{quant}.gguf','mmproj.gguf']:
        get(repo,f,ROOT/'build'/model,hashes[f])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--autocorrect',action='store_true',help='Also download the Dutch dictionary')
    p.add_argument('--no-vision',action='store_true',help='Skip semantic caption weights')
    p.add_argument('--quant',choices=['Q8_0','Q5_K_M'],default='Q8_0')
    args=p.parse_args()
    if args.autocorrect:
        for filename,digest in DUTCH.items():
            get(OPENTAAL,filename,ROOT/'build/spelling',digest)
        from spelling import missing
        if missing():
            print('Autocorrect still needs '+', '.join(missing()),file=sys.stderr)
    setup(args.quant)
    if not args.no_vision:
        for filename,digest in VISION.items():
            get('qvac/VisionPsy2-850M-GGUF',filename,ROOT/'vision',digest)
