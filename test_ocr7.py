"""Version 7: what may be trained on, and the label checker. The data tests need the prepared folders in data/."""
import json
import random
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest

from checker import accept
from compare import against, score
from ink import judge, near
from page_eval import DEV, notes
from prepare import HELD, blocks, colonies, columns, downward, held, lonely, volume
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

    def test_lines_go_down_the_page(self):
        self.assertTrue(downward([100, 95, 200, 300], 100))
        self.assertFalse(downward([200, 100, 300], 100))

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

    def test_only_colonial_volumes_of_the_national_archive_are_trained_on(self):
        self.assertTrue(held('NL-HaNA_2.04.01_4021_0001'))
        pages = [f'NL-HaNA_2.10.0{1+i%2}_{i}_0001' for i in range(2000)]
        self.assertTrue(70 < sum(map(held, pages)) < 130)
        self.assertEqual(held(pages[5]), held(pages[5].replace('_0001', '_0044')))  # whole volumes
        some = next(p for p in pages if held(p))
        self.assertEqual(self.load(source='Ministry of Colonies', license='CC-BY-4.0', page=some), {})
        with self.assertRaises(ValueError):
            self.load(source='Other ministries', license='CC-BY-4.0')

    def test_left_column_is_read_first(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with (d/'train.jsonl').open('w') as f:
                for name, color in (('red', (200, 0, 0)), ('blue', (0, 0, 200))):
                    Image.new('RGB', (300, 240), color).save(d/f'{name}.jpg')
                    print(json.dumps(dict(ROW, image=f'{name}.jpg', text='\n'.join([name]*4))), file=f)
            columns(SimpleNamespace(input=[d], out=d/'out', limit=6))
            made = [json.loads(line) for line in (d/'out/gnhk-columns/train.jsonl').open()]
            self.assertEqual(len(made), 6)
            for row in made:
                r, _, b = Image.open(d/'out/gnhk-columns'/row['image']).getpixel((20, 20))
                self.assertEqual(row['text'].splitlines()[0], 'red' if r > b else 'blue')
                self.assertEqual(len(row['text'].splitlines()), 8)

    def test_lines_without_a_place_do_not_stop_the_page(self):
        from PIL import Image
        line = lambda y, points, text: f'<TextLine><Coords points="{points and f"10,{y-40} 700,{y+10}"}"/><Baseline points="{points}"/><TextEquiv><Unicode>{text}</Unicode></TextEquiv></TextLine>'
        rows = [line(y, f'10,{y} 700,{y}', f'een gewone regel {y}') for y in (100, 160, 220, 280)]
        rows.insert(2, line(0, '', 'zonder plaats'))
        page = f'<PcGts xmlns="x"><Page imageFilename="NL-HaNA_2.10.01_5_0001.jpg" imageWidth="800" imageHeight="400"><TextRegion>{"".join(rows)}</TextRegion></Page></PcGts>'
        self.assertFalse(held('NL-HaNA_2.10.01_5_0001'))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'NL-HaNA_2.10.01_5_0001.xml').write_text(page)
            Image.new('RGB', (800, 400), 'white').save(d/'NL-HaNA_2.10.01_5_0001.jpg')
            made = colonies(SimpleNamespace(input=[d, d], out=d/'out', limit=9, per_page=9, final=False))
            made.manifest.close()
            text = (d/'out/ministry-of-colonies/train.jsonl').read_text()
        self.assertIn('een gewone regel', text)
        self.assertNotIn('zonder plaats', text)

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

    def test_average_of_adapters(self):
        import torch
        from tools.average import average
        one, two = ({'x.a.weight': torch.rand(2, 5), 'x.b.weight': torch.rand(4, 2)} for _ in range(2))
        both = average([(one, .5), (two, .25)])
        want = .5*one['x.b.weight']@one['x.a.weight']+.25*two['x.b.weight']@two['x.a.weight']
        self.assertTrue(torch.allclose(both['x.b.weight']@both['x.a.weight'], want))

    def test_printed_sums_are_right_and_keep_their_spaces(self):
        from corpus import sums
        r = random.Random(1)
        for line in (sums(r) for _ in range(500)):
            self.assertNotRegex(line, r'\d[+=×÷]\d')
            if '=' in line:
                a, b = (eval(side.replace('×', '*').replace('÷', '/')) for side in line.split(' = '))
                self.assertEqual(a, b, line)

    @unittest.skipUnless((DATA/'final71/ministry-of-colonies').exists(), 'needs the prepared data of 7.1')
    def test_nothing_of_the_new_test_in_training(self):
        read = lambda *parts: [json.loads(line) for part in parts for m in (DATA/part).glob('*/train.jsonl') for line in m.read_text(encoding='utf-8').splitlines()]
        train, test = read('open71', 'pack71'), read('final71')
        self.assertFalse({r['page'] for r in train} & {r['page'] for r in test})
        self.assertFalse({volume(r['page']) for r in train if 'NL-' in r['page']} & {volume(r['page']) for r in test})
        self.assertFalse({r['sha256'] for r in train} & {r['sha256'] for r in test})
        lines = lambda rows: {words(line) for r in rows for line in r['text'].splitlines() if len(line.split()) > 5}
        self.assertFalse(lines(train) & lines(test))

if __name__ == '__main__':
    unittest.main()
