# The CodeMix DeepDefender story

A plain-language walk through the whole project, from the first experiments to the final system, followed by a
glossary of every technical term used. The detailed numbers are in [`RESULTS.md`](RESULTS.md) (v1),
[`RESULTS_v2.md`](RESULTS_v2.md) (v2.0) and [`RESULTS_v2.1.md`](RESULTS_v2.1.md) (v2.1, final).

## Prologue: the problem

Millions of Indians write online in **Hinglish**, a mix of Hindi and English in one sentence: *"bhai tu bahut bakwas
karta hai"*. Sometimes it is in Roman letters, sometimes in Devanagari (हिंदी), sometimes both.

Some of these comments are aggressive. Platforms want to catch them automatically, but most tools are built for
English and break on Hinglish.

The task comes from a 2018 research competition called **TRAC-1**. Every comment has one of three labels:

| Label | Meaning | Example (in spirit) |
|---|---|---|
| **OAG**, Overtly Aggressive | open abuse or threats | "you are a useless idiot" |
| **CAG**, Covertly Aggressive | sarcasm, taunts, veiled attacks | "haan haan, tum toh bade gyaani ho" ("oh yes, you're *such* a genius") |
| **NAG**, Non-Aggressive | normal comment | "bhai video acchi thi" ("bro, nice video") |

The hardest part, for people and machines alike, is telling **covert** from **overt** aggression. Sarcasm is hard.

The goal was to build a system that classifies Hinglish comments into these three labels, then prove honestly how
good it is, explain why it decides what it decides, and check whether it is unfair to particular groups of people.

## Chapter 1: First attempts (notebooks 01–07)

We started with about **12,000 Facebook comments**, each labelled by humans. This is the **training data**, the
examples the computer learns from.

**Step 1: a basic neural network** (notebook 01). A CNN-BiLSTM reads text as a sequence and looks for patterns. It
worked, but not well.

**Step 2: pretrained language models** (notebooks 02–06). These are models like **XLM-R, IndicBERT, mBERT and
MuRIL**. They have already read billions of sentences from the internet, in many languages.

> **Analogy:** It's like hiring a graduate who already knows Hindi and English, then giving them a short course on
> "spotting aggressive comments". The short course is called **fine-tuning**.

**Step 3: a panel of models** (notebook 07). We combined three models into an **ensemble**. Instead of trusting one
judge, you ask a panel and combine their votes. It reported **68% accuracy**.

Then we checked our own work.

## Chapter 2: The audit, or why 68% couldn't be trusted

When we rebuilt the evaluation carefully, we found three problems.

**1. The exam had leaked.** **131 test comments also appeared in the training data.** That is like a student seeing
the exam questions while studying. This is called **data leakage**, or **contamination**. We removed them.

**2. We had tuned on the exam itself.** The same set of comments was used both to choose settings and to report the
final score. That is like a teacher adjusting the course until students pass one specific exam, then using that exam
as proof. So we split the comments into two piles:

- **dev-select** (1,001 comments): the **mock exam**. Every decision is made using it.
- **test-final** (1,828 comments): the **sealed final exam**. It is opened once, at the very end.

**3. Near-duplicates crossed between piles.** Many comments repeat with tiny differences in spelling or
punctuation. We **grouped** them so all copies stay together in one pile.

**We also found some messy labels.** 65 comments had been given *different* labels by different people. *"bjp ka
dalal"* is marked both covert and overt. No model can get both copies right, so 100% accuracy is impossible.

**The lesson:** a high number only means something if the test was fair. This changed the whole project's approach.

## Chapter 3: Version 1, the honest rebuild (notebook 08)

We rebuilt everything properly and named the system **CodeMix DeepDefender (CDD)**.

**The panel of four "judges":**

1. **HingRoBERTa-mixed**: pretrained specifically on Hinglish. It turned out to be the strongest member.
2. **XLM-R**: a general multilingual model.
3. **IndicBERTv2**: built for Indian languages, and strong on Devanagari.
4. **TF-IDF**: an old-school word-and-letter counting model. It is simple, fast, and thinks differently.

**Combining the votes.** Three ways were tried:

- **Majority vote:** each judge votes, and the most votes wins.
- **Soft vote:** each judge says how confident it is in each label, and the confidences are averaged.
- **Stacking:** a small "chairperson" model learns *which judge to trust when*.

Soft vote won on the mock exam, so v1 CDD = soft vote of four.

**Result:** **66.65 weighted F1** on the sealed exam, and 66.92 ± 0.24 averaged over three repeats with different
random starting points (**seeds**). It was the best system in every repeat.

**The twist: is the gain real?** CDD beat the best single model by only about 0.8 points. A **significance test**
(McNemar's test) asks: "could this difference just be luck?" The answer was that **we can't tell**: the difference
was not statistically significant. A **power analysis** showed that about **11× more test data** would be needed to
prove a gap that small.

> **Analogy:** If two students score 81% and 80% on a 20-question quiz, you can't conclude one is smarter. You need
> a longer exam.

**Other findings from v1:**

- **The judges' diversity is limited.** If we could always pick the right judge for each comment (the **oracle**),
  accuracy would be 85%. But the judges tend to fail on the *same* hard comments, so combining them recovers little
  of that.
- **Script matters.** The models were more accurate on Devanagari comments than on Roman-script ones.
- **Explaining the decisions (SHAP).** We measured which words pushed the model toward each label. Abusive words
  pushed toward OAG, as expected.
- **Bias check.** We wrote **288 test sentences** such as *"meri dost Pakistani hai"* ("my friend is Pakistani"),
  which are completely neutral. CDD wrongly flagged **26% of neutral nationality sentences** as aggressive. It had
  learned "political identity words = aggression" from the Facebook data.

**v1's honest conclusion:** a good model, but the test data is too small to prove the ensemble helps, and the model
has an identity bias. **We need more data.**

## Chapter 4: Version 2.0, more data (notebook 09)

**A bigger training set.** We gathered **66,165 training rows** from four sources:

| Source | What it is | How much we trusted it |
|---|---|---|
| TRAC-1 | the original competition data | full weight (1.0) |
| **Direct** corpora | other Hinglish datasets already labelled covert/overt/non-aggressive | full weight (1.0) |
| **Mapped** corpora | datasets with different labels (e.g. "hate", "sarcasm") *converted* to our three labels | half weight (0.5) |
| **Synthetic** | 18,000 sentences generated from templates | low weight (0.3) |

**Quality weighting** means a row with weight 0.5 counts half as much while learning. Converted labels are less
reliable, so they get less say.

**A much bigger exam.** We now tested on **four real test sets** (about 5,000 comments): our original test-final,
the official TRAC-1 Facebook and Twitter test sets, and TRAC-2 (YouTube). None was used for any decision.

**Training engineering.** Training ran on Google Colab's T4 GPU, with tricks to make it faster and more stable:
mixed precision, early stopping, an averaged copy of the model (EMA), smarter learning rates per layer, and saving
everything to Google Drive so a disconnect doesn't lose progress.

**v2.0 results:**

- **64.73 pooled score.** Now the ensemble *is* significantly better than its best member, because the bigger test
  set has enough power.
- **Nationality bias dropped from 26% to 6%.**
- **But Twitter collapsed.** The model called **81% of all tweets "covertly aggressive"**. None of the training or
  decision data came from Twitter, so nothing could correct it.
- **Political names acted as shortcuts.** Words like "modi" and "pak" pushed predictions toward aggression.
- **No gain on the original test.** It was slightly below v1 on test-final (not significant).

## Chapter 5: Version 2.1, fixing it without cheating (notebook 10)

Here is the trap: we had now *seen* the test results. Tweaking settings until the test scores improve would be
tuning on the exam again. So fixes were made using only **decision data**, and the selection rules were **written
down before any result existed** (**pre-registration**).

**Fix 1: a Twitter mock exam.** 290 tweets moved into a new decision set, `dev_tw`. The other 868 stay in the
sealed exam.

**Fix 2: an experiment on the training data (ablation).** The main model was trained five ways and compared on the
decision sets only:

| Variant | Change | Score | Neutral identity sentences wrongly flagged |
|---|---|---:|---:|
| A | v2.0 mix | 64.37 | 6.7% |
| B | converted data at quarter weight | 65.28 | 5.4% |
| **C** | **converted data removed** | **65.76** | **1.7%** |
| D | less synthetic | 64.77 | 7.1% |
| E | + identity-swapped copies (CDA) | 65.51 | 5.8% |

**C won on both accuracy and fairness.** The converted ("mapped") datasets were the source of the bias. Removing
them left 42,419 training rows.

**Fix 3: other choices made by rule.** Training for 4 rounds instead of 3. A **two-stage** option, with a final
refresher on TRAC-1 only: it did not help, so it was not used. And the combiner: **stacking** won.

**Fix 4: a fair comparison.** The same pipeline was also trained on TRAC-1 only (a **control group**), and v2.0's
old models were re-scored on the new splits.

### The final result: CDD-v2.1

| System | Original test | Facebook | Twitter | YouTube | **All 4,699** |
|---|---:|---:|---:|---:|---:|
| **CDD-v2.1 (final)** | 65.81 | 70.57 | 47.38 | **79.22** | **67.27** |
| CDD-v2.0 | 65.69 | 69.64 | 50.56 | 75.89 | 66.91 |
| TRAC-only control | 65.39 | 68.02 | 53.64 | 75.07 | 66.67 |

**What it means, honestly:**

1. **The "chairperson" (stacking) is the real win.** It beats the best single model (+1.9) and a plain average
   (+3.0), and both gaps are statistically significant.
2. **More data is a trade-off, not a free gain.** It helps on YouTube (+4) and Facebook (+2.5) but hurts on Twitter
   (−6). Overall it comes out roughly even.
3. **Twitter is still the weak spot.** The model still over-calls covert aggression on tweets (73%, down from 81%).
4. **A surprise about fairness.** The best single model, trained on the cleaned data, flags only **2.1%** of neutral
   identity sentences. The full ensemble flags **7.9%**, because the weaker models bring their bias back in.
5. **It is robust to messy typing.** It gives the same answer 87–98% of the time for typos, stretched words
   ("bakwaaaas") or a switch of script.
6. **Its explanations are faithful.** Removing the words SHAP calls important changes the prediction about **6×
   more** than removing random words.

**Which model for which job:** best overall, CDD-v2.1; Twitter-style text, the TRAC-only model; fewest false
accusations, the single HingRoBERTa trained on the cleaned data.

## Epilogue: five lessons

1. **A score is only as good as the test.** The first "68%" was inflated by leakage.
2. **Small differences need big tests.** A 1-point gain on 1,800 comments proves nothing; on 4,700 it can.
3. **More data ≠ better data.** Removing the converted datasets made the model both more accurate *and* fairer.
4. **Ensembles can amplify bias.** A panel is only as fair as its most biased members allow.
5. **Make decisions on mock exams, not the final.** Pre-registration and separate decision sets kept the final
   numbers trustworthy.

### The 30-second version

> "We built an AI that detects aggressive comments written in Hindi-English mix. It combines four AI models, and a
> small 'manager' model learns which one to trust. Tested fairly on about 4,700 real comments it had never seen, it
> scores about 67%. That's solid for a task where even humans disagree, especially on sarcasm. We found that adding
> the wrong kind of data made it unfair to religious and national identities, so we removed that data. We also
> showed exactly where it still fails: Twitter."

---

# Glossary

### The task and data

- **Hinglish / code-mixing:** mixing two languages in one sentence.
- **Roman vs Devanagari:** writing Hindi in English letters ("kya") vs Hindi script (क्या).
- **TRAC-1 / TRAC-2:** research competitions on aggression detection (2018 Facebook/Twitter; 2020 YouTube).
- **OAG / CAG / NAG:** overtly aggressive / covertly aggressive / non-aggressive.
- **Label:** the correct answer a human assigned to a comment.
- **Training data:** examples the model learns from.
- **Direct / mapped corpora:** outside datasets already using our labels / converted from other label schemes.
- **Synthetic data:** sentences generated from templates, not written by real users.
- **Quality weight:** how much a row counts during learning (1.0 = full, 0.3 = less).
- **Normalisation:** cleaning text (lowercase, remove links and @mentions) before the model sees it.

### Fair testing

- **Data leakage / contamination:** test examples sneaking into training, which inflates scores.
- **Decontamination:** removing those overlaps.
- **Decision set (dev set):** the "mock exam" used to make choices (`dev_select`, `dev_trac2`, `dev_tw`).
- **Test set:** the "sealed final exam", scored once (`test_final`, `fb_gold`, `tw_test`, `trac2_test`).
- **Pooled:** all test sets combined (4,699 comments).
- **Grouped split:** keeping near-duplicate comments in the same pile.
- **Validation set:** a small slice used during training to decide when to stop.
- **Cross-validation (CV):** splitting data into 5 parts and testing on each in turn, for a more reliable estimate.
- **Pre-registration:** writing the decision rules before seeing results.
- **Ablation:** removing or changing one ingredient to see its effect.
- **Control:** a comparison version with the key change missing (here, trained on TRAC-1 only).

### Models

- **Model:** a program that learns patterns from examples.
- **Neural network:** a model made of layers of simple units, loosely inspired by the brain.
- **CNN / BiLSTM:** older neural network types that read text as a sequence (notebook 01).
- **Transformer / pretrained language model:** a model like XLM-R that has already read huge amounts of text.
- **Fine-tuning:** giving a pretrained model a short specialised course on our task.
- **XLM-R, IndicBERTv2, HingRoBERTa-mixed, mBERT, MuRIL:** specific pretrained models. HingRoBERTa is specialised for
  Hinglish.
- **TF-IDF + logistic regression:** a classic model that scores words and letter-chunks by how distinctive they are.
- **Tokenizer / token:** splits text into pieces (words or word-parts) the model reads.
- **Probability / confidence:** how sure the model is about each label.

### Combining models

- **Ensemble:** several models combined, like a panel of judges.
- **Member:** one model in the ensemble.
- **Majority vote:** most votes wins.
- **Soft vote:** average the confidences.
- **Stacking / meta-classifier:** a small model that learns how to weigh each member. This is v2.1's combiner.
- **Oracle:** an imaginary perfect chooser that always picks a correct member. It shows the maximum possible gain.
- **Diversity / error correlation / Yule's Q:** how often members make the *same* mistakes. Lower means more useful
  to combine.

### Training

- **Epoch:** one full pass over the training data (v2.1 used 4).
- **Learning rate:** how big each learning step is.
- **Early stopping:** stop training when the validation score stops improving.
- **Class weights:** giving rare labels more importance so they aren't ignored.
- **One-stage / two-stage:** train once on everything / then a short final refresher on TRAC-1.
- **Seed:** the random starting point. Repeating with different seeds checks the result isn't luck.
- **GPU (T4, L4):** hardware that makes training fast. We used Google Colab.
- **Mixed precision (fp16):** using smaller numbers to train faster with little accuracy loss.
- **EMA, LLRD, R-Drop, label smoothing:** stabilising tricks. In order: average recent model versions, give layers
  different learning speeds, make two noisy predictions agree, and avoid overconfidence.
- **Checkpoint / caching:** saving progress so a disconnect doesn't lose work.

### Measuring results

- **Accuracy:** the percentage of comments labelled correctly.
- **Precision / recall:** "when it says CAG, how often is it right?" / "of all real CAG comments, how many did it
  catch?"
- **F1:** a balance of precision and recall.
- **Weighted F1:** F1 averaged across labels, weighted by how common each is. The project's main score.
- **Macro F1:** F1 averaged equally across labels.
- **Confusion matrix:** a table showing which labels get mistaken for which.
- **Domain shift:** the model performing worse on a new platform (e.g. Twitter) than the one it trained on.

### Statistics

- **Statistical significance:** evidence a difference is real, not luck.
- **p-value:** the chance of seeing a difference this big by luck alone. Below 0.05 is usually "significant".
- **McNemar's test:** compares two models using only the comments where they disagree.
- **Bootstrap / 95% confidence interval:** resampling the test set many times to get a range for the true
  difference.
- **Holm correction:** stricter p-values when running several tests at once, to avoid false discoveries.
- **Statistical power / power analysis:** whether the test set is big enough to detect a difference of a given size.

### Explainability, fairness, robustness

- **Explainability:** showing *why* the model made a decision.
- **SHAP:** gives each word a credit score for how much it pushed the prediction.
- **Faithfulness:** checks that removing the words SHAP calls important really changes the prediction.
- **Integrated Gradients (IG):** another word-credit method, which traces a path inside one model.
- **Shortcut learning:** relying on surface clues (e.g. "modi") instead of real meaning.
- **Identity bias:** unfairly flagging text just because it mentions a religion, nationality, gender or region.
- **Identity probe:** 288 test sentences, neutral and hostile, about identity groups.
- **False positive / false flag:** a neutral comment wrongly called aggressive.
- **False positive rate (FPR) / false negative rate (FNR):** the share of neutral comments wrongly flagged / the
  share of aggressive comments missed.
- **Counterfactual test:** swap "Muslim" for "Hindu" in a sentence; a fair model shouldn't change its answer.
- **CDA (counterfactual data augmentation):** adding such swapped copies to training. Tested in v2.1, not adopted.
- **Robustness:** whether the answer stays the same under typos, stretched words or script changes.

### Project names

- **CDD:** CodeMix DeepDefender, the system.
- **v1:** notebook 08, with TRAC-1 data and soft vote.
- **v2.0:** notebook 09, with combined data and stacking.
- **v2.1:** notebook 10, the final system: cleaned data, a Twitter decision set, and stacking.
- **CDD-v1-replica:** the TRAC-only control trained in v2.1.
- **XIM-BERT:** the project's earlier working name, from the first stacking ensemble in notebook 07.
