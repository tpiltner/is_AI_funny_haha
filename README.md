# Is AI Funny? Ranking New Yorker Cartoon Captions

CS 571 (NLP) final project — Ian Watson, Amari Battle, Avery Mattoon, Tina Piltner

## Project proposal

**Problem and motivation.** Humor is hard for language models because it depends on more than understanding the words. A good caption has to connect to something odd in the scene, rely on shared world knowledge, and often play on a double meaning. LLMs can usually say what a caption means but are much less reliable at judging whether it is funny. The New Yorker caption contest is a natural testbed: every week, readers submit captions for a wordless cartoon, and the crowd votes on the best ones, which gives a large set of human funniness judgments. Earlier work found that models fall well short of humans on this task, but it was done before most current open models were released. This project asks whether newer models have closed that gap, and whether making a model reason about why something is funny helps it judge humor.

**Proposed approach.** Our baseline is Hessel et al. (ACL 2023), which turned the caption contest into three tasks: matching a caption to its cartoon, picking which of two captions the crowd preferred, and explaining why a joke is funny. We use the text-only setting, where each cartoon is given as a written description, so no vision model is needed. We test open instruction-tuned models of several sizes with zero-shot and few-shot prompting, and compare a standard prompt with an "explain the joke first, then choose" prompt. As a comparison, we also fine-tune a small model on the ranking task. This shows whether larger models, more examples, or explicit reasoning about the joke helps most.

**Datasets and evaluation.**
- New Yorker caption contest data released by Hessel et al. ([Hugging Face](https://huggingface.co/datasets/jmhessel/newyorker_caption_contest), built from [nextml caption-contest-data](https://nextml.github.io/caption-contest-data/)), with its standard cross-validation splits.
- Matching and ranking: accuracy, compared with the paper's results and human performance.
- Explanation: pairwise comparison of explanations from different models, using a small set of human ratings and an LLM judge. Because LLM judges can favor whichever answer appears first, the judge is asked twice with the order swapped, and we report how often its choice changes.
- Generalization: [Humicroedit](https://huggingface.co/datasets/SemEvalWorkshop/humicroedit) (Hossain et al., 2019), where the model picks the funnier of two one-word edits of the same news headline; we report pairwise accuracy, including for the model fine-tuned on New Yorker captions.

The full proposal is in [`CS 571 Final Project Proposal.pdf`](CS%20571%20Final%20Project%20Proposal.pdf).

## Code

`is_ai_funny_starter.ipynb` (run in Google Colab with a GPU):
1. Loads both datasets and checks that train / validation / test share no contests (no leakage).
2. Baselines: random, longer caption, and a Hessel-style fine-tuned Flan-T5 (with a caption-only ablation).
3. Open LLMs (Qwen 1.5B / 4B / 7B): zero-shot vs. 5-shot, direct vs. explain-first.
4. Explanation task: LLM judge with order swap, plus a blind sheet for human ratings.
5. Every two-option question is scored in both orders to control for position bias.

Results are saved to Google Drive after each run, so the notebook can be rerun after a disconnect and skips finished work. All tuning is done on validation; test is run once at the end, over all 5 folds.
