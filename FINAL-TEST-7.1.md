# Final test of 7.1, fixed on 28 December 2026 before any 7.1 data or model existed

The test of version 7 is spent. This one uses pages that no version was trained, chosen or tested on.

- Dutch: one crop per page from other ministries in the Nationaal Archief, 307 crops with 23,691 characters (inventories 2.04, 2.06, 2.10 without 2.10.01 and 2.10.02, 2.12 and 2.13, [10.5281/zenodo.19450810](https://doi.org/10.5281/zenodo.19450810)). Neither version trained on this set. It is a mix of handwriting, filled-in forms, print and typed pages of the 19th and 20th century, with a few lines in other languages.
- English: crops of the GNHK test pages that version 7 did not use, without 5 pages that share a line of text with a training page: 334 crops with 16,273 characters.
- Reported apart, and no release rule: one crop per page from Ministry of Colonies volumes kept out of training. Version 7.1 learns from other volumes of that archive, so this favours it.
- Score and interval are as in [FINAL-TEST.md](FINAL-TEST.md): character errors with layout marks, line breaks and quote style ignored, 95% from 4,000 draws of whole pages.

## The reader

7.1 Q8 is released only if, against version 7 Q8:

1. it has fewer Dutch character errors, with the whole interval below zero;
2. it has no more English character errors;
3. it does no worse on the printed prompts, the 16 challenge images and numbers;
4. it copies at least as many misspellings: 28 in handwriting and 95 in print.

The checkpoint is chosen on the 18 development pages and the print set. The test is opened once.

## Autocorrect

Measured per language on Common Voice sentences with common misspellings from the Dutch and English Wikipedia lists put in, on text alone. It is released only if:

1. it repairs more of the misspelled words than the Autocorrect of version 6;
2. it changes at most 1 in 200 words that were right;
3. it does not raise the character errors on the Dutch and English pages above by more than 0.1 point. These pages hold old spelling and real slips that the reader should copy.

Sentences used while building it are not in this test.

## Studio

Studio is released with whichever reader passes. If 7.1 fails, it stays on version 7.

## Corrected on the same day, before any model had read the test

The first text called the Dutch part 19th-century handwriting. Looking at 40 of the crops showed the mix described above. The Dutch crops and the release rules did not change. The 5 English pages were taken out at the same time: some GNHK writers copied the same text.

## The version that takes the test

Chosen on 29 December 2026, before the test was opened: `avg71-half`, a weighted sum of three training runs (.175, .175 and .35). It was picked from 27 versions on the 18 development pages, the print set and the copied misspellings, so those scores flatter it.

| | Dutch pages | English pages | Printed prompts | Challenge images | Numbers | Copied: handwritten / printed |
|---|---:|---:|---:|---:|---:|---:|
| Version 7 Q8 | 9.85% | 5.48% | 0 | 1 | 0 | 28 / 95 |
| `avg71-half` Q8 | 9.03% | 5.37% | 0 | 1 | 0 | 34 / 95 |

Two versions scored lower on the Dutch pages (8.58%) but read a printed sum without its spaces or made more mistakes in English, so they did not meet the rules above. The files that take the test are built with `build.sh`, as they would be released.
