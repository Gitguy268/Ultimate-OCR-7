"""Version 7: what may be trained on, and the label checker. The data tests need the prepared folders in data/."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from checker import accept
from compare import against, score
from ink import judge, near
from page_eval import DEV, notes
from prepare import HELD, blocks, lonely, volume
from train7 import groups_of, load_rows, old_units

ROW = dict(image='a.jpg', text='een', corrected='een', language='nl', writer='w', page='p', category='line', split='train', source='PenGPT', license='CC0-1.0', attribution='x',
           origin='y', transforms=[], verified=True, training_rights_verified=True, sha256='0')
DATA = Path(__file__).with_name('data')

BASE = DATA.resolve().parent/'base/xiaomi/tokenizer.json'

def words(text):
    return ' '.join(re.findall(r'\w+', text.lower()))

class Rules(unittest.TestCase):
    def load(self, **change):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'train.jsonl').write_text(json.dumps(dict(ROW, **change))+'\n')
            return load_rows([d])

    def test_only_listed_sources(self):
        self.assertEqual(len(self.load()['PenGPT']), 1)
        for change in (dict(source='LvW-Handwriting'), dict(source='IAM'), dict(split='test'), dict(license='CC-BY-NC-4.0'), dict(verified=False)):
            with self.assertRaises(ValueError):
                self.load(**change)

    def test_comparison_counts_errors_per_page(self):
        samples = [('nl', f'p{i//2}/{i}', None, 'twaalf woorden') for i in range(8)]
        good, bad = score(samples, ['twaalf woorden']*8), score(samples, ['twaalf woorde']*8)
        c = against(good, bad, ['nl'])
        self.assertEqual((c['new'], c['pages']), (0, 4))
        self.assertAlmostEqual(c['old'], 1/14)
        self.assertLess(c['high'], 0)

    def test_checker(self):
        row = dict(text='toezichthoudende', reading='toezichthoudende', sure=.99)
        self.assertTrue(accept(row, .9))
        self.assertFalse(accept(dict(row, reading='toezichthoudendende'), .9))
        self.assertFalse(accept(dict(row, sure=.5), .9))

    def test_ink_against_near_spellings(self):
        slips = near('toezichthoudende')
        self.assertIn('toezichthoudendende', slips)
        self.assertIn('toezichthoudene', slips)
        self.assertNotIn('toezichthoudende', slips)
        self.assertIn('8761', near('8791'))
        self.assertTrue(near('a') and near('8') and '' not in near('a'))
        sure, doubt = dict(ink=[[-1., -9.]], guess=[[-1., -9.]]), dict(ink=[[-1., -9.], [-3., -4.]], guess=[[-1., -9.], [-1., -12.]])
        self.assertGreater(judge(sure), 0)   # the ink says so more than the language does
        self.assertLess(judge(doubt), 0)     # one word only wins because it is the likelier word
        self.assertGreater(judge(dict(ink=[[-1.]], guess=[[-2.]])), 0)  # a lone punctuation mark has no rivals

    def test_crop_with_an_unlabelled_line_is_refused(self):
        mine, before, inside = (0, 95, 100), (0, 0, 100), (0, 50, 100)
        self.assertTrue(lonely((0, 0, 100, 133), [mine], [mine, before], 100))
        self.assertFalse(lonely((0, 0, 100, 133), [mine], [mine, before, inside], 100))

    def test_groups_hold_every_image_once_within_the_budget(self):
        from PIL import Image
        images = [Image.new('L', (32*w, 32*w)) for w in (30, 4, 10, 11, 40, 5)]
        parts = list(groups_of(images, 1000))
        self.assertEqual(sorted(i for p in parts for i in p), list(range(6)))
        for p in parts:
            self.assertTrue(len(p) == 1 or max(images[i].width for i in p)**2/1024*len(p) <= 1000)

    @unittest.skipUnless(BASE.exists(), 'needs the base model')
    def test_old_units_spell_the_same_text(self):
        from tokenizers import Tokenizer
        whole, encode = Tokenizer.from_file(str(BASE)), old_units(BASE)
        text = 'De dokter vindt het één keer goed,\nmaar jullie hoor ik meteen: € 12,50.'
        self.assertGreaterEqual(max(whole.encode(text, add_special_tokens=False).ids), 151643)
        self.assertLess(max(encode(text)), 151643)
        self.assertEqual(whole.decode(encode(text)), text)

    def test_held_out_volume_is_skipped(self):
        page = sorted(HELD)[0]+'_0001'
        self.assertEqual(volume(page), sorted(HELD)[0])
        self.assertEqual(self.load(source='Haarlem notarial deeds', license='CC-BY-4.0', page=page), {})

    def test_blocks_keep_order_and_stop_at_unreadable_lines(self):
        import random
        lines = [(i, None if i == 3 else str(i)) for i in range(9)]
        runs = list(blocks(random.Random(1), lines, 4))
        self.assertEqual([t for run in runs for _, t in run], [str(i) for i in range(9) if i != 3])
        self.assertFalse(any({'2', '4'} <= {t for _, t in run} for run in runs))

    @unittest.skipUnless((DATA/'gnhk/test.parquet').exists(), 'needs the prepared data')
    def test_no_final_page_or_sentence_in_training(self):
        rows = [json.loads(line) for m in DATA.rglob('*.jsonl') if m.name == 'train.jsonl' for line in m.read_text(encoding='utf-8').splitlines()]
        pages = {r['page'] for r in rows}
        test = [(n, t) for _, n, _, t in notes(DATA/'gnhk/test.parquet')]
        self.assertGreater(len(test), DEV)
        self.assertFalse(pages & {n for n, _ in test})
        lines = {words(line) for _, t in test[DEV:] for line in t.splitlines() if len(line.split()) > 3}
        sheets = Path.home()/'LvW-Handwriting/scans/sentences.jsonl'
        lines |= {words(json.loads(line)['text']) for line in sheets.read_text().splitlines()} if sheets.exists() else set()
        seen = {words(line) for r in rows for line in r['text'].splitlines()}
        self.assertFalse({s for s in lines & seen if len(s.split()) > 3})

if __name__ == '__main__':
    unittest.main()
