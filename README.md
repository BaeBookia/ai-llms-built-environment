# AI and Large Language Models for the Built Environment: companion code

Every code listing from the book *AI and Large Language Models for the Built Environment: From First Principles to Frontier* by Bello Abdullahi (BaeBookia Built Environment AI Series, Book 1), organised the way Appendix A of the book sets up your project folder.

The code is the book's code, taken verbatim from the final text. Each notebook runs one module's listings in book order. Files the book asks you to create (such as `gpt.py`) are provided as files.

## Quick start

1. Install Python 3.10 or newer, and clone or download this repository.
2. Create a virtual environment in the repository folder and activate it (Appendix A, step 4):
   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
3. Install PyTorch with the command for your machine from [pytorch.org](https://pytorch.org) (for a laptop without an NVIDIA GPU, `pip install torch`), then the rest:
   ```
   pip install -r requirements.txt
   ```
4. Open the folder in VS Code or Jupyter, choose the `.venv` kernel, and open the notebook for the module you are reading.

`requirements-tested.txt` lists the exact versions used to test the repository, if a newer release of a library breaks something.

## What is where

| Folder | Book | Contents |
| --- | --- | --- |
| `part1/` | Part I, Modules 2 to 7 and Capstone I | One notebook per module |
| `part2/` | Part II, Modules 8 to 11 and Capstone II | Notebooks, `gpt.py` (Module 10), `bpe.py` (Capstone II) |
| `part3/` | Part III, Modules 12 to 15 and Capstone III | Notebooks and the command-line scripts the book runs (`scaling.py`, `finetune.py`, `grpo_toy.py`, `tasks.py`, `common.py`, `sft3.py`, `grpo3.py`) |
| `part4/` | Part IV, Modules 16 to 18 and Capstone IV | Notebooks, `gptkv.py`, `kvcache.py`, `speculative.py`, `gpt_big.py`, `retrieval.py`, `evalset.py`, `assistant.py`, `spec.md` |
| `part5/` | Part V, Modules 19 and 20 | Notebooks |
| `part6/` | Part VI, Module 24 | `slab_check.py` |
| `appendix_a/` | Appendix A | Checks that your setup works |
| `data/` | | Instructions for the data you download yourself |
| `tests/` | | A smoke test that runs every notebook |

Modules 1, 21, 22 and 23 and Capstones V to VII have no code listings.

## Run things in this order

Some later code uses files made by earlier code:

1. **Module 10:** run `gpt.py` (about 2 minutes on a laptop processor, less on a GPU). It downloads Tiny Shakespeare as `input.txt` and saves the trained model as `gpt_shakespeare.pt`. Modules 12 to 18 and Capstone III use both files.
2. **Capstone II:** needs your copy of the book's EPUB edition (see `data/README.md`). It makes `corpus.txt` and the models `best_char_s0.pt` and `best_bpe_s0.pt`, which Capstone III uses.
3. **Module 16, Section 16.5:** run `gpt_big.py` once (about 20 minutes on a laptop processor) to make `gpt_shakespeare_big.pt` for speculative decoding.

The notebooks in `part3/` and `part4/` start with a setup cell that copies these files from `part2/` if they are missing.

## Cell tags

Each notebook cell that needs something extra carries a tag, and a note above it says what:

| Tag | Meaning |
| --- | --- |
| `long` | Trains a model; takes minutes to an hour on a laptop processor |
| `needs-model` | Needs a model trained earlier (see the order above) |
| `needs-input` | Needs `input.txt` (run `gpt.py` once) |
| `needs-ebook` | Needs your copy of the book's EPUB edition |
| `needs-data` | Needs a dataset you download yourself |
| `network` | Downloads data or a model on first run |
| `api` | Needs an API key in a `.env` file (Appendix A, Section A.6); optional |
| `fragment` | Shows how a few lines fit into a larger script; does not run on its own |

## Your numbers will differ a little

Results depend on the processor, the library versions and, for GPUs, on non-deterministic kernels. Expect small differences from the numbers printed in the book, and report the numbers you measure. If a result differs a lot, or a listing fails, please report it (below).

## How this repository differs from the printed book

- Each file starts with two comment lines naming the book and the listing.
- Where the book saves a listing as a file, the notebook runs that file with `%run` instead of repeating the code.
- A few files were used to produce the book's results but are not printed in full: `bpe.py` (Capstone II), the complete `finetune.py` (the book prints a shortened version, kept here as `finetune_as_printed.py`) and `gpt_big.py` (Module 16). `retrieval.py`, `kvcache.py` and `speculative.py` are assembled from the listings exactly as the book describes.
- `part4/spec.md` is the illustrative specification printed in Capstone IV, saved as the capstone asks.

## Testing

```
pip install nbclient ipykernel
python tests/run_notebooks.py
```

The test runs every notebook offline, skipping the cells tagged above; it takes a few minutes. `python tests/run_notebooks.py --all` runs everything, including training, once the files in "Run things in this order" exist.

## Corrections

Please report errors in the book or the code to **baebookia@outlook.com**, or open an issue in this repository. Corrections will be made in later printings and listed here.

## How this code was made

Like the book, the code was generated with AI tools (Claude and ChatGPT) under the author's direction. Every listing was run, and the results in the book are the outputs of those runs. The author reviewed the book in full and is responsible for it.

## Licence

The code is released under the MIT licence (see `LICENSE`). The book's text and figures, and the specification in `part4/spec.md`, remain the author's copyright.
