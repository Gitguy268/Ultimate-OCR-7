# Ultimate-OCR-7

Reads handwriting and print in Dutch and English on your own computer. Version 7.1 reads Dutch archive pages better than version 7 and has a new Autocorrect and Studio.

[Model](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-7) · [Results](RESULTS.md) · [Test rules](FINAL-TEST-7.1.md) · [Version 6](https://github.com/Gitguy268/Ultimate-OCR-6)

## Accuracy

Characters read wrong, on pages that were kept out of training. The rules were [written down](FINAL-TEST-7.1.md) before training, and the test ran once.

| Reader | Dutch, 307 pieces of archive pages | English, 334 pieces of notes |
|---|---:|---:|
| **7.1 Q8** | **6.51%** | **9.03%** |
| **7.1 Q5** | **6.61%** | **9.03%** |
| 7 Q8 | 7.05% | 9.30% |
| Xiaomi-OCR-0, the model it starts from | 9.86% | 10.92% |

- The Dutch gain is small but proven: the 95% range of the difference with version 7 is −0.96 to −0.15 points. The English gain is not proven (−0.64 to +0.13).
- The Dutch pages are handwriting, forms, print and typed pages from the 19th and 20th century. No open photos of modern Dutch notes were found to test on.
- On an [earlier test](RESULTS.md#results-of-version-7) with only old Dutch handwriting, version 7 made less than half the mistakes of version 6.
- Difficult handwriting still goes wrong often. Check names, dates and numbers against the page.

## Read an image

You need [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp`) and two files from the [model page](https://huggingface.co/Lucasgitguy-co/Ultimate-OCR-7).

```sh
llama-mtmd-cli -m Ultimate-OCR-7-Q8_0.gguf --mmproj mmproj.gguf --image page.png --temp 0 -c 8192 -n 2048 -p "Extract the text in the image."
```

A word that is crossed out so heavily that it can't be read becomes `[doorgehaald]`.

## Studio for macOS

Studio shows the reading next to the page, marks uncertain words and lets you correct them. Words that no dictionary knows are red, and **Fix spelling** repairs the clear ones in one go. You need Python 3.12 with Tk and a few tools. With Homebrew that is `brew install python-tk@3.12 llama.cpp tesseract poppler harper hunspell`.

```sh
git clone https://github.com/Gitguy268/Ultimate-OCR-7.git && cd Ultimate-OCR-7
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch.py --autocorrect --no-vision
python studio.py page.png --autocorrect
```

`fetch.py` checks every file against its SHA-256. Add `--quant Q5_K_M` for the smaller files. After this you can also double-click **Run Studio.command**.

For files and folders of text there is a command line:

```sh
python ocr.py scan.jpg report.pdf --caption off --out reports
python ocr.py note.png --handwriting --caption off --out note
```

## Autocorrect

The reader copies what is written, slips included. `--autocorrect` repairs them afterwards, on your own computer and without a second model: [Harper](https://github.com/Automattic/harper) checks English, and [Hunspell](https://hunspell.github.io) with the [OpenTaal](https://www.opentaal.org) dictionary checks Dutch.

```sh
python ocr.py note.png --handwriting --autocorrect --caption off --out note
python spelling.py text.txt
```

A word changes only if neither language knows it, it is in small letters and one common word is clearly meant. Names, numbers, codes and most old spelling, such as "menschen", stay as they are. Every change is listed in `description.md`.

In a test it repaired 73% of common Dutch and 83% of common English misspellings, and turned 4 to 6% of them into another wrong word. It still modernises some old spelling, so leave it off for old documents.

<details>
<summary>Modes for handwriting</summary>

| Mode | What it does |
|---|---|
| `fast` | reads the page once |
| `balanced` | the default, also reads suspicious lines and up to eight words again |
| `accurate` | adds other contrasts, overlapping paragraphs and checks per word and character |
| `maximum` | adds every other reader you have installed, can be very slow |

`--profile NAME` learns from your own corrections. It stays on your computer and needs a drive named SDrive. The colours for certain and uncertain words are estimates.

</details>

<details>
<summary>Train and build it yourself</summary>

`prepare.py` turns the sources in [NOTICE-notes](NOTICE-notes) into training images, `train7.py` trains, and `build.sh` merges the result with Xiaomi-OCR-0 and makes the GGUF files. Version 7.1 is the weighted sum of [three training runs](RESULTS.md#training), about eight hours in total on a Kaggle T4 and an Apple M4.

```sh
python train7.py --help
python -m tools.average RUN/adapter.safetensors A.safetensors .175 B.safetensors .175 C.safetensors .35
LLAMA_CPP=/path/to/llama.cpp bash build.sh BASE RUN build
python compare.py dev MODELS.json --out eval/dev
python -m unittest -v
```

The training code and all tests also need `requirements-training.txt`.

`ink.py` checks labels: it compares how likely the ink is for a label and for spellings close to it.

</details>

## Licence

[Apache 2.0](LICENSE) for the code and the model. [NOTICE-notes](NOTICE-notes) names every training source and its licence, and [NOTICE](NOTICE) covers the earlier versions. The training images are not included.
