# Final test, fixed on 26 December 2026 before any version 7 model was read on it

- Dutch: 102 crops from 50 notarial deeds in archive volumes that are not in the training set (8,740 characters).
- English: the 24 suitable GNHK test pages after the 12 development pages (5,523 characters) and the 385 words and sentences of six writers (2,174 characters).
- Score: character errors with layout marks, line breaks and quote style ignored ("plain"). The raw score is reported too.
- Interval: 95%, from 4,000 draws of whole pages.

Version 7 (Q8) is released only if it has fewer character errors than version 5 (Q5), version 6 (Q8) and its own untouched base in both languages, makes no edits on the four printed prompts, and does no worse than version 6 on the 16 challenge images and on numbers.

The checkpoint is chosen on the 18 development pages. The Dutch part is 19th-century handwriting; no unseen modern Dutch pages with an open licence were found.

## The choice, written down on 27 December 2026 before the test was opened

- Reader: Xiaomi-OCR-0 with the residuals of 12,000 examples (learning rate 2e-4) at half strength, SHA-256 of the Q8 file `dc2432b3e31eef35459a28b406e04ba1e9401ac722e832b2b7cb392cdbc8b4c8`.
- 22 trained versions were compared on the 18 development pages. This one has the lowest Dutch error (9.85%) and is within 0.2 points of the best in English (5.48%).
- The 16 challenge images and the number lines also decided: a version on LightOnOCR-3-0.8B read the Dutch development pages as well, but corrected misspellings that should be copied. So the third release condition was partly used to choose, and is no independent proof.
- The untouched base in the second condition is Xiaomi-OCR-0. The other readers are measured for information only.

## Outcome, 27 December 2026

The test ran once. Version 7 Q8 met all conditions, in English by 0.05 points (542 errors against 546 for version 6). See [RESULTS.md](RESULTS.md).
