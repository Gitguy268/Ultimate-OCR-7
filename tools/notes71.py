"""The Dutch PenGPT 2.1 notes in the layout of train7.py. python tools/notes71.py DATASET_FOLDER OUT"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack

if __name__ == '__main__':
    pack.WRONG = set()  # those page numbers belong to the older notes
    pack.pengpt(Path(sys.argv[1]), Path(sys.argv[2]), False)
