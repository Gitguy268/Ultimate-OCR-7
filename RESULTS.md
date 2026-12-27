# Results of version 7

Measured on an Apple M4 on 26 and 27 December 2026. Error rates are characters read wrong, with layout marks, line breaks and quote style ignored. Scores per page are in [benchmarks](benchmarks). The results of version 6 are in [its own repository](https://github.com/Gitguy268/Ultimate-OCR-6/blob/main/RESULTS.md).

## Final test

The test and its conditions were fixed in [FINAL-TEST.md](FINAL-TEST.md) first, and it ran once.

| Reader | Dutch deeds | GNHK notes | Words and sentences of six writers | English together |
|---|---:|---:|---:|---:|
| **v7 Q8** | **10.90%** | 6.71% | 8.00% | 7.08% |
| **v7 Q5** | **10.89%** | 3.89% | **7.82%** | **5.00%** |
| v6 Q8 | 24.59% | 6.50% | 8.74% | 7.13% |
| v5 Q5 | 24.24% | 8.30% | 9.75% | 8.71% |
| Xiaomi-OCR-0 | 19.67% | 6.77% | 8.23% | 7.18% |
| PaddleOCR-VL-1.8 | 17.07% | **3.76%** | 10.17% | 5.58% |
| LightOnOCR-3-0.8B | 131.60% | 6.04% | 381.05% | 112.54% |
| LightOnOCR-3-4B | 23.55% | 19.67% | 142.73% | 54.62% |
| LightOnOCR-3-0.8B, trained on the same data | 11.54% | 4.05% | 10.21% | 5.80% |

The LightOn models are made for whole pages. On a crop of one line or word they often keep writing, which gives scores above 100%.

Difference with version 7 Q8 in points, with a 95% range from drawing whole pages. Below zero means that version 7 is better.

| Against | Dutch | English |
|---|---:|---:|
| v6 Q8 | −13.7 (−21.1 to −9.6) | −0.1 (−5.5 to +5.7) |
| v5 Q5 | −13.3 (−17.6 to −10.2) | −1.6 (−6.3 to +2.7) |
| Xiaomi-OCR-0 | −8.8 (−10.2 to −7.6) | −0.1 (−5.3 to +4.5) |
| PaddleOCR-VL-1.8 | −6.2 (−8.9 to −3.8) | +1.5 (−1.6 to +6.3) |

Version 7 Q8 met the conditions for release, but in English by a hair: 0.05 points better than version 6. That is about 4 characters of 7,655. On the GNHK notes alone it is 0.2 points worse. One page with two columns causes 163 of its 368 errors there. Q8 reads across the columns, and Q5 reads them one after the other. Q8 was named as the version to judge before the test, so it stays the one that counts.

## Development pages

Six Dutch letters from 1935 to 1950 and twelve GNHK notes. These 18 pages were used to choose between 22 trained versions, so they flatter the winner.

| Reader | Dutch | English |
|---|---:|---:|
| **v7 Q8** | **9.85%** | 5.48% |
| v7 Q5 | 9.91% | 5.25% |
| v5 Q5 | 14.29% | 7.62% |
| v6 Q8 | 14.72% | 7.65% |
| Xiaomi-OCR-0 | 12.61% | 6.45% |
| LightOnOCR-3-0.8B | 12.62% | 8.11% |
| LightOnOCR-3-0.8B, trained on the same data | 10.26% | 5.44% |
| PaddleOCR-VL-1.8 | 11.84% | 10.13% |
| LightOnOCR-3-4B | 35.81% | 10.02% |

The Dutch scans have a printed archive stamp that is not in the reference text. LightOn and Paddle read it and are charged for it. Without the stamp, LightOnOCR-3-0.8B scores 9.59%, its trained version 8.23% and Paddle 8.94%, against 9.85% for version 7. The trained LightOn model was not chosen because it corrects misspellings more often and made more mistakes on print.

## Print, numbers and digits

Characters wrong in each group. The printed prompts, challenge images and numbers were part of the conditions.

| Group | v5 Q5 | v6 Q8 | v7 Q8 | v7 Q5 |
|---|---:|---:|---:|---:|
| Four printed prompts | 0 | 0 | 0 | 0 |
| 16 challenge images | 2 | 1 | 1 | 1 |
| Numbers | 4 | 0 | 0 | 0 |
| Scanned digits | 49 | 3 | 2 | 3 |
| Mixed Dutch and English | 1 | 0 | 1 | 1 |
| Symbols | 6 | 5 | 4 | 5 |
| Dutch lines | 5 | 20 | 3 | 3 |
| Damaged lines | 2 | 12 | 3 | 3 |
| Crossed out | 0 | 4 | 0 | 0 |
| Paragraph | 5 | 9 | 0 | 0 |
| Page | 2 | 9 | 0 | 0 |

The one mistake left on the challenge images is an O and a 0 swapped in an order number. The challenge images and numbers were also used to choose the version, so they are no independent proof.

## Does it copy or correct?

100 misspelled words, written by PenGPT and printed in a font. A reader should copy the mistake.

| Reader | Handwritten: copied / corrected | Printed: copied / corrected |
|---|---:|---:|
| **v7** | 28 / 25 | 95 / 3 |
| v6 Q8 | 2 / 28 | 86 / 9 |
| LightOnOCR-3-0.8B | 3 / 39 | 67 / 25 |

The remaining handwritten words were read as something else. Version 7 copies more often, but it still corrects a quarter of handwritten misspellings without saying so.

## Training

| Source | Images | Share of training | Licence |
|---|---:|---:|---|
| GNHK, English notes | 1,748 | 34% | CC BY 4.0 |
| Haarlem notarial deeds, Dutch | 2,579 | 20% | CC BY 4.0 |
| Notes written by PenGPT, Dutch and English | 2,925 | 20% | CC0 1.0 |
| Misspelled words written by PenGPT | 1,027 | 12% | CC0 1.0 |
| SYNTH-OCR, printed pages | 585 | 11% | Apache 2.0 |
| Handwritten cross-outs | 827 | 3% | CC BY 4.0 |

12,000 examples, rank 32 on 200 projections (25.5M trained numbers), learning rate 2e-4. Half of the trained change is applied: on the development pages that was better than all of it. No answers of another model were used as labels.

About 8 in 100 of the PenGPT notes have a wrong label.

## Could these help?

The question that started this version was whether two newer models and a list of open datasets could improve it.

| Candidate | Verdict |
|---|---|
| LightOnOCR-3-0.8B | A good second reader for checking labels. Trained the same way it came close, but it corrects more |
| LightOnOCR-3-4B | No. It drops and repeats text on these pages and is five times as large |
| PaddleOCR-VL-1.8 | Best on English notes, clearly worse on Dutch. Not used for training |
| SYNTH-OCR | Used, for print |
| NIST SD19 | Not needed, numbers did not get worse |
| Library of Congress sets | Not used: old English, and image rights differ per collection |
| olmOCR-mix | Not used: its labels come from GPT-4 and carry OpenAI's terms |
| Medieval, Japanese, receipt, table and street sets | Not useful for Dutch and English notes |

The list has no photos of modern handwriting and no Dutch. GNHK, the Haarlem deeds and the cross-outs came from elsewhere.

## Do the files read alike?

| Compared with BF16 | 18 development pages, exactly the same text | 62 printed lines and pages, exactly the same text |
|---|---:|---:|
| Q8 | 15 | 61 |
| Q5 | 9 | 61 |

BF16 scores 10.01% in Dutch and 5.48% in English on the development pages, about the same as both. Q8 and Q5 also read a test line without mistakes in Webia's own engine, on the CPU and without a browser.

## Not tested

- Photos of modern Dutch notes.
- Studio on Windows or Linux.
- Webia in a browser, or on its GPU engine.
