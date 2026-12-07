# Is AI Funny? Ranking New Yorker Cartoon Captions

CS 571 (NLP) final project — Ian Watson, Amari Battle, Avery Mattoon, Tina Piltner

## Project

**Problem and motivation.** Humor is hard for language models because it depends on more than understanding the words. A good caption has to connect to something odd in the scene, rely on shared world knowledge, and often play on a double meaning. LLMs can usually say what a caption means but are much less reliable at judging whether it is funny. The New Yorker caption contest is a natural testbed: every week, readers submit captions for a wordless cartoon, and editors and crowd votes select the best ones, which gives a large set of human funniness judgments. Earlier work found that models fall well short of humans on this task, but it was done before most current open models were released. This project asks whether newer open models have closed that gap, and what helps most.

**Approach.** Our baseline is Hessel et al. (ACL 2023), which turned the caption contest into three tasks: matching a caption to its cartoon, picking which of two captions was the top one, and explaining why a joke is funny. We use the text-only setting, where each cartoon is given as a written description. We test Qwen models from 1.5B to 8B parameters with zero-shot and five-shot prompting, an "explain the joke first, then choose" prompt, and base vs. instruction-tuned models. We also fine-tune Qwen3-8B with QLoRA and compare it with a Hessel-style fine-tuned Flan-T5 baseline.

**Datasets and evaluation.**
- New Yorker caption contest data released by Hessel et al. ([Hugging Face](https://huggingface.co/datasets/jmhessel/newyorker_caption_contest)), with its 5 standard cross-validation splits.
- Matching and ranking: accuracy, compared with the paper's results and human performance. Every two-option question is scored in both orders to remove position bias.
- Explanation: model explanations compared pairwise by two LLM judges (Llama-3.1-8B and Qwen2.5-7B), with and without the expert explanation as a reference.
- Generalization: [Humicroedit](https://huggingface.co/datasets/SemEvalWorkshop/humicroedit) (Hossain et al., 2019), where the model picks the funnier of two one-word edits of the same news headline, including for the models fine-tuned on New Yorker captions.

**Main finding.** Fine-tuning is the only thing that reliably helps. QLoRA-tuned Qwen3-8B comes close to Hessel et al.'s fine-tuned GPT-3 175B on matching, but judging which caption is funnier remains largely unsolved.

The full write-up is in the final report; the proposal is in [`CS 571 Final Project Proposal.pdf`](CS%20571%20Final%20Project%20Proposal.pdf).

## Code

`is_ai_funny_final.ipynb` (run in Google Colab with a GPU) produces every result in the report:
1. Loads both datasets and checks that train / validation / test share no contests (no leakage).
2. Baselines: random, longer caption, and a Hessel-style fine-tuned Flan-T5 (with a caption-only ablation).
3. Open LLMs (Qwen 1.5B / 4B / 7B / 8B): zero-shot vs. 5-shot, direct vs. explain-first, base vs. instruct.
4. QLoRA fine-tuning of Qwen3-8B, plus controls with the scene removed or swapped.
5. Explanation task: model explanations compared by two LLM judges, with order swap.
6. Results, paired significance tests, error analysis, and a short live demo.

Results and per-item predictions are in `results/is_ai_funny/`. All tuning is done on validation; test is run once at the end, over all 5 folds. Earlier versions of the notebook (`is_ai_funny_starter.ipynb`, `is_ai_funny_updated.ipynb`) are kept for reference.

