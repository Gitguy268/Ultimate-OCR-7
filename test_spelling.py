"""Autocorrect and what Studio does with it. The full tests need harper-cli, hunspell and the Dutch dictionary."""
import unittest
from unittest.mock import patch

from handwriting import Reading, Result
import spelling
from spelling import fix, missing, pick, skeleton
from studio import replace_word, suggest

COMMON = dict(some=493, seem=86, stem=5, verdrag=28, bedrag=16, usually=63, usual=51, lastige=9)

class Pick(unittest.TestCase):
    def test_only_the_clear_choice(self):
        self.assertEqual(pick('usualy', ['usually', 'usual'], COMMON), 'usually')      # only a double letter lost
        self.assertEqual(pick('geisoleerd', ['geïsoleerd', 'gesoleerd'], {}), 'geïsoleerd')
        self.assertEqual(pick('soem', ['seem', 'some', 'stem'], COMMON), '')           # 493 is not 8 times 86
        self.assertEqual(pick('vedrag', ['bedrag', 'verdrag'], COMMON), '')
        self.assertEqual(pick('lastigen', ['lastige'], COMMON), '')                    # an old ending
        self.assertEqual(pick('jan', ['Jan'], COMMON), '')
        self.assertEqual(skeleton('patiënt'), 'patient')

def result(text):
    words, at = [], 0
    for line, row in enumerate(text.split('\n'), 1):
        for token in row.split(' '):
            words.append(Reading(line, at, at+len(token), token, (0, 0, 9, 9), .95))
            at += len(token)+1
    return Result(text, words, [])

class InStudio(unittest.TestCase):
    def test_changes_land_on_the_right_word(self):
        text = 'Hij komt (vandag) thuis,\nzei Thijs.'
        edit = spelling.Edit(10, 16, 'vandag', ['vandaag', 'mandag'], 'vandaag')
        with patch('spelling.proofread', return_value=([edit], [(29, 34, 'A remark.', ['x'])])):
            r = result(text)
            safe = suggest(r)
        self.assertEqual(safe, {2: '(vandaag)'})
        self.assertEqual(r.words[2].alternatives, ['(vandaag)', '(mandag)'])
        self.assertIn('Line 2 · “Thijs”', r.notes[0])
        replace_word(r, 2, safe[2])
        self.assertEqual(r.text, 'Hij komt (vandaag) thuis,\nzei Thijs.')
        self.assertTrue(all(r.text[w.start:w.end] == w.text for w in r.words))

@unittest.skipIf(missing(), 'needs '+', '.join(missing()))
class Whole(unittest.TestCase):
    def test_repairs_and_keeps_everything_else(self):
        self.assertEqual(fix('Ik ga vandag  naar school,\nnatuulijk met de fiets.')[0], 'Ik ga vandaag  naar school,\nnatuurlijk met de fiets.')
        self.assertEqual(fix('I will recieve it tomorow.')[0], 'I will receive it tomorrow.')
        self.assertEqual(len(fix('I will recieve it tomorow.')[1]), 2)

    def test_leaves_alone(self):
        for text in ('', 'My favourite color is grey.', 'Thijs en Noëlle spelen PlayStation.', 'Mail vandag@example.org of https://x.nl/vandag', '@vandag #vandag ID-vandag vandag3',
                     'Totaal € 10,20 op 12-3-2026, code AB932I', 'Wij spelen online op de server', 'De menschen hebben hem geteekend en uitteraard gelezen.', 'Compareerde voor mij de Heer Vandag'):
            self.assertEqual(fix(text), (text, []))

if __name__ == '__main__':
    unittest.main()
