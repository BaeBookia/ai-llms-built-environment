# Data you download yourself

Nothing large or licensed is stored in this repository. Three things are fetched or supplied by you:

| File | Used by | How to get it |
| --- | --- | --- |
| `input.txt` (Tiny Shakespeare, 1.1 MB) | Modules 8, 10, 12 to 18, Capstone III | `part2/gpt.py` downloads it on first run from Andrej Karpathy's char-rnn repository and saves it in `part2/`. Copy it to any other folder that needs it, or let the setup cells do so. |
| `AI_LLMs_for_the_Built_Environment.epub` | Capstone II | Your own copy of the book's EPUB edition. Save it in `part2/` under this name. Your corpus will be the published text, so your numbers will differ from those in the book (Capstone II, Step 2). |
| `concrete.csv` | Module 20 | The Concrete Compressive Strength dataset of I-Cheng Yeh, from the UCI Machine Learning Repository (licence CC BY 4.0). Download it, save it as `part5/concrete.csv` with the columns named cement, slag, ash, water, superplastic, coarseagg, fineagg, age and strength (Section 20.4), and cite the dataset in any work you publish. |

Keep confidential or personal data in `data/private/`, which `.gitignore` keeps out of Git (Appendix A, Section A.6).
