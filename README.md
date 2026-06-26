# TakeMeter — Classifying Discourse Quality in NBA Communities

A fine-tuned text classifier that sorts comments from NBA fan communities into three discourse-quality categories — **analysis**, **hot_take**, and **reaction** — built around the 2026 Knicks championship and Jalen Brunson's Finals MVP run.

**TL;DR result:** On a held-out test set of 31 examples, a zero-shot Groq LLaMA 3.3 70B baseline scored **74.2%** accuracy and a fine-tuned DistilBERT (66M params) scored **71.0%** — a one-prediction gap. On macro-F1 the two are effectively tied (**0.72 vs 0.71**), and the fine-tuned model actually **beats** the 70B baseline on the hardest class (`hot_take`). The honest finding: a tiny model trained on 140 examples matched a model ~1,000× its size on a subtle, subjective task — and both fail on the same boundary, which turns out to be genuinely ambiguous for humans too.

---

## Community

**Choice:** r/nba and r/nyknicks, focused on threads from the 2026 Finals, the championship aftermath, and the Brunson Finals-MVP announcement.

**Why it fits a classification task.** NBA discourse is high-volume, text-heavy, and varies enormously in quality — a single thread mixes tactical film breakdowns, confident unsupported rankings, and pure emotional venting. The 2026 title sharpened this: an unexpected champion and a player who wasn't in the preseason MVP conversation produced a flood of strong opinions, raw reactions, and post-hoc analysis. Crucially, these categories often share the same vocabulary ("Brunson," "MVP," "Finals," "FMVP") but differ in *structure and evidence*, which makes the task non-trivial — a bag-of-words approach can't separate them, so the distinction has to come from how the comment argues (or doesn't).

---

## Label Taxonomy

Three mutually exclusive labels; every example gets exactly one.

### `analysis`
The comment does the reasoning work. It backs its point with **either** concrete, checkable evidence (statistics, ages, ring counts, shooting splits, specific plays) **or** a specific basketball mechanism that explains a *why* (role analysis, cause-and-effect, a pointed comparison). The test: it argues its case rather than asserting a conclusion.

- *"Look he's won a ring, and I'm ecstatic, but this is one finals compared to 4 for Curry and 6 for Jordan… it's not a like-for-like comparison for overall body of work."*
- *"To be fair this needs time to develop. Curry was 27 when he won his first title, Jordan 28. Brunson is 29, so he has time left to write his story."*

### `hot_take`
A bold opinion or conclusion **asserted** with no worked reasoning — confident rankings, one-line standards ("he needs more rings"), generic hand-waving ("he just needs time"), or appeals to authority. The claim may be true, but the comment states a *what* without explaining a specific *why*.

- *"Not even top 10."*
- *"His father said Ewing is still the best Knick. I agree with Walt, Reed was number one, but Brunson is knocking."* (appeal to authority — not evidence)

### `reaction`
An immediate emotional response to an event; little or no argument. **Includes** emotional defiance with a thrown-in superlative — the superlative is venting, not a claim being argued.

- *"Nah fuck that. Brunson and this whole team are the best ever. Fuck what anyone else says."*
- *"We all love the guy so much and he's a New York icon forever but my goodness man, it's okay to tap the brakes on the hyperbole a bit and just keep basking in the glow."*

---

## Dataset

**Source.** Public comments and post bodies from 22 threads across r/nba and r/nyknicks (Finals game threads, post-game threads, ranking/HOF/FMVP debate threads, and the championship reaction megathread). Raw threads were exported to a single markdown file (~47,000 lines) by copy-paste; only public content was used.

**Labeling process.**
1. A parser stripped Reddit boilerplate (usernames, timestamps, vote counts, `Upvote/Downvote/Reply/Award/Share`), dropped `[removed]`/`[deleted]`/bot posts and one-/two-word low-information comments, and de-duplicated — yielding **2,346 clean candidates**.
2. Labels were applied under decision rules locked *before* mass annotation (see `planning.md`), using a hybrid workflow: an LLM pre-labeled candidates under those rules, and every label was then reviewed and corrected against the definitions. (Disclosed in **AI Usage** below.)
3. Candidates were selected for **balance** across the three classes — `analysis` is the binding constraint (rarest in the wild), so it was sourced deliberately from stat/efficiency threads, with `hot_take` and `reaction` matched down to the same count.
4. A second cleaning pass removed leftover user-flair artifacts (`emoji:nyk-4:` codes, `[TEAM] PlayerName` prefixes) that affected **106 of 201 rows** — these are label-irrelevant noise that a small model can spuriously key on (see fine-tuning experiment).

**Final label distribution (perfectly balanced):**

| Label | Count | Share |
|---|---|---|
| analysis | 67 | 33.3% |
| hot_take | 67 | 33.3% |
| reaction | 67 | 33.3% |
| **Total** | **201** | **100%** |

The notebook performs the 70/15/15 train/validation/test split automatically (≈140 train / ≈30 val / 31 test).

**Three genuinely difficult examples and how they were decided:**

1. **The analysis floor — "He needs more rings and some MVPs. Just the truth."**
   This *states a standard* but never argues it, so it sits right on the `analysis`/`hot_take` line. Decision rule: reasoned-sounding opinion is **not** analysis unless it cites concrete evidence or explains a specific mechanism. → **hot_take.** (Contrast with the Curry/Jordan-age example, which cites checkable facts → `analysis`.)

2. **Emotional defiance + a superlative — "Nah fuck that. Brunson and this whole team are the best ever."**
   The "best ever" reads like a ranking claim (`hot_take`), but the dominant register is emotional venting. Decision rule: emotional defiance with a thrown-in superlative → **reaction.** This was a deliberate override of the surface signal.

3. **Qualitative tactical argument — "He's a great scorer… but I don't think he's a great PG. A PG should involve their teammates, initiate the offense… Jalen will dribble the air out of the ball while everyone else stands around."**
   This has *no statistics*, which initially pushed it toward `hot_take` under a strict "concrete evidence only" rule. But it explains a specific basketball mechanism (defines the PG role and shows how Brunson falls short). The analysis definition was **loosened** to admit mechanism-based reasoning, and this was reclassified → **analysis.** (This back-and-forth is documented as a spec divergence below.)

---

## Baseline (zero-shot LLaMA 3.3 70B via Groq)

The baseline is `llama-3.3-70b-versatile`, prompted with an **instruction-only** prompt (no labeled examples — a true zero-shot baseline). The prompt encodes the same label definitions and decision rules the dataset uses, so both models are judged on the same boundary. The model was instructed to output only a bare label token; responses were parsed by lowercasing/stripping and checking membership. Decoding was run at temperature 0 for reproducibility. **All 31/31 test responses were parseable** (no format failures). Full prompt in **Appendix A**.

---

## Fine-Tuning

**Base model:** `distilbert-base-uncased` (66M parameters) with a sequence-classification head (3 classes), loaded via HuggingFace `transformers` and trained on Google Colab's free T4 GPU.

**Training setup:** learning rate `2e-5`, batch size `16`, on ~140 training examples; ~5–15 min per run.

**Key hyperparameter decision — epochs 3 → 6.** The first fine-tuning run (3 epochs, on the *uncleaned* data) underfit badly: accuracy was **0.613** (below the baseline) and — the giveaway — **every** prediction's confidence clustered at **0.34–0.37**, barely above the 0.33 random floor on a 3-class softmax. The model wasn't separating the classes; it was guessing. Two changes followed: (1) the flair-token cleaning described above, and (2) raising epochs to **6** to give the model more passes to converge. Both were necessary; see the experiment below.

---

## Evaluation Report

### Headline

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Zero-shot LLaMA 3.3 70B (baseline) | **0.742** | 0.72 |
| Fine-tuned DistilBERT (6 epochs, cleaned) | **0.710** | 0.71 |
| Difference | **−0.032** | −0.01 |

The −0.032 "regression" is **a single prediction** (baseline 23/31, fine-tuned 22/31). On a 31-example test set, one flip ≈ 3.2%, so this gap is inside the noise. The more stable macro-F1 numbers are effectively tied.

### Per-class metrics

**Baseline (zero-shot):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.83 | 1.00 | 0.91 | 10 |
| hot_take | 0.67 | 0.40 | 0.50 | 10 |
| reaction | 0.69 | 0.82 | 0.75 | 11 |

**Fine-tuned DistilBERT:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.82 | 0.90 | 0.86 | 10 |
| hot_take | 0.60 | 0.60 | **0.60** | 10 |
| reaction | 0.70 | 0.64 | 0.67 | 11 |

**Reading the split:** the baseline's overall edge comes **entirely from the easy class** — it nails `analysis` at a perfect 1.00 recall. On the *hard* class, the fine-tuned model **wins** (`hot_take` F1 0.60 vs 0.50; recall 0.60 vs 0.40 — it catches 6/10 hard takes vs the baseline's 4/10). The fine-tuned model is the more *balanced* of the two; the 70B model is lopsided toward the class that's easiest to detect from surface features.

### Confusion matrix — fine-tuned model (test set)

| True ↓ / Pred → | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | **9** | 1 | 0 |
| **hot_take** | 1 | **6** | 3 |
| **reaction** | 1 | 3 | **7** |

The error structure is a clean, **symmetric `hot_take ↔ reaction` confusion** (3 each direction). `analysis` is nearly solved (9/10). This is a meaningful improvement over the first run, where the failure was a *one-directional collapse* (5 of 10 hot_takes swallowed by `reaction`).

### Fine-tuning experiment: data cleaning + epochs

The most informative comparison is the fine-tuned model against *itself* across the two changes:

| | Run 1 (noisy data, 3 epochs) | Run 2 (cleaned data, 6 epochs) |
|---|---|---|
| Accuracy | 0.613 | **0.710** |
| Macro-F1 | 0.60 | **0.71** |
| `hot_take` F1 | 0.47 | **0.60** |
| Wrong-pred confidence | ~0.34 (≈ random) | 0.39–0.50 |

Every class improved, and — most importantly — the **confidence scores climbed off the random floor**. That shift is the real evidence the model learned an actual decision boundary the second time, rather than guessing. Removing the 106 rows of flair noise and doubling the epochs were both necessary.

### Three wrong predictions analyzed

**1. `hot_take` → `reaction`** — *"What gravity? KAT isn't getting doubled like Brunson."* (conf 0.44)
A short, punchy, rhetorical-question comment that's actually **asserting a basketball claim** (KAT doesn't command defensive attention the way Brunson does). The model read brevity + combative tone as emotion. This same example was wrong in *both* runs — the model uses **length and tone as a proxy** for `reaction` instead of parsing the claim. *Fix direction:* more short, claim-bearing `hot_take` examples so length stops being a class signal.

**2. `reaction` → `hot_take`** — *"Brunson is one of the most likeable NBA players of all time."* (conf 0.50)
This is an emotional statement, but the **"most ___ of all time" superlative structurally looks like a ranking claim**, so the model called it `hot_take`. This directly contradicts the rule set during annotation (emotional + superlative = `reaction`). It's a labeling-vs-learning gap, not an annotation error — the boundary was labeled consistently; 140 examples just weren't enough to teach a rule that fights the surface form.

**3. `analysis` → `hot_take`** — *"All of them are carry jobs… except the Kobe one where Gasol was just as good… I think he's top 10… but that wasn't his best series."* (conf 0.48)
`analysis`'s lone error. It's a worked comparison, but it **contains embedded ranking phrases** ("top 10," "carry jobs"); the model latched onto those assertions and missed the surrounding argument. *Is this labeling or data?* The label is defensible (it reasons through specific cases), so this is a data-distribution issue — too few `analysis` examples that *contain* ranking language for the model to learn that an argument can wrap a ranking.

### Sample classifications

Real outputs from the held-out test set. Rows marked † are correct predictions whose confidence you should fill via the snippet in **Appendix B** (the notebook only printed confidences for wrong predictions).

| Comment (truncated) | Predicted | Confidence | True | Correct? |
|---|---|---|---|---|
| "To be fair this needs time… Curry was 27, Jordan 28, Brunson is 29…" | analysis | †`__` | analysis | ✅ |
| "Nah fuck that. Brunson and this whole team are the best ever…" | reaction | †`__` | reaction | ✅ |
| "What gravity? KAT isn't getting doubled like Brunson." | reaction | 0.44 | hot_take | ❌ |
| "Brunson is one of the most likeable NBA players of all time." | hot_take | 0.50 | reaction | ❌ |
| "All of them are carry jobs… I think he's top 10… not his best series." | hot_take | 0.48 | analysis | ❌ |

**Why the first row is a reasonable prediction:** the comment cites concrete, checkable facts (the ages at which Curry and Jordan won their first titles) and uses them to support a specific argument (Brunson still has time). That's exactly the "rests on verifiable evidence" signal the `analysis` class was defined around, so the model classifying it `analysis` is well-founded.

---

## Reflection: what the model learned vs. what I intended

I intended the model to learn a **register** distinction — is a comment *argued* (analysis), *asserted* (hot_take), or *felt* (reaction)? What it actually learned was a set of **surface proxies**: long + stat-heavy → analysis, short + punchy → reaction, ranking phrase → hot_take. Those proxies are *mostly* right for `analysis` (hence it's nearly solved at 9/10), because real analysis genuinely tends to be longer and evidence-laden. But the proxies break exactly where they diverge from register: a short *claim* gets mislabeled `reaction` (error #1), an emotional *superlative* gets mislabeled `hot_take` (error #2), and an argument *containing* a ranking gets mislabeled `hot_take` (error #3).

The most interesting observation: the model's residual errors cluster on the **`hot_take ↔ reaction` boundary** — the same line I personally went back and forth on while annotating (the "best ever, fuck everyone" call) and the same place I had to revise my own definitions mid-project. The model isn't failing randomly; it's failing where the human boundary is genuinely fuzzy. A 66M-parameter model trained on 140 examples can capture the clean distinction (analysis vs. the rest) but not the subjective one, which would need either many more examples on that specific boundary or a label scheme that doesn't lean on a register judgment that even annotators dispute.

---

## Spec reflection

**One way the spec helped.** Requiring `planning.md` — with locked label definitions and explicit edge-case decision rules — *before* annotating forced me to settle the hard boundaries up front. When I later hit ambiguous comments at scale, I had a written rule to apply rather than re-deciding case by case, which kept 201 labels consistent and produced ready-made hard-case documentation. The "no class above 70%" guidance also pushed me to deliberately balance the set instead of drowning in `hot_take`, which the raw data heavily over-produces.

**One way the implementation diverged.** The spec frames label definitions as something you fix before collecting data. In practice I **revised the `analysis` definition mid-annotation**: I first set a strict "concrete evidence only" rule, but real data showed that starved the `analysis` class (well-argued-but-numberless comments are common, and they were all falling into `hot_take`). I loosened the definition to admit mechanism-based qualitative reasoning. The divergence was driven by the data itself — you can't fully know whether your labels apply cleanly until you meet the real distribution — and it's exactly the kind of revision the project's "read 30–40 posts first" hint anticipates, just discovered slightly later than intended.

---

## AI Usage

I used an AI assistant (Claude) substantially across this project. Specific instances, with what I directed it to do and what I reviewed or overrode:

1. **Label design / stress-testing.** I worked through the three-label taxonomy with the assistant and had it pressure-test my definitions on a calibration batch of real comments. It proposed labels for borderline cases; **I made the final calls** and, in one case, **reversed its strict reading** of the `analysis` boundary (the qualitative-tactical example), which led me to loosen the definition.

2. **Annotation assistance (disclosed pre-labeling).** I directed the assistant to parse the ~47k-line raw export into clean candidates and **pre-label all 201 selected examples** under my locked decision rules, writing its rationale into a `notes` column. I reviewed the labels against my definitions, focusing on the flagged borderline rows, and corrected where needed. This is a hybrid LLM-pre-label / human-review workflow — the model's judgment shaped the first pass, and the `notes` column serves as the audit trail.

3. **Data cleaning.** After diagnosing that user-flair tokens were noise the small model keyed on, I had the assistant write the regex pass that stripped them from 106 rows; I verified the before/after on sample rows.

4. **Failure analysis.** I pasted the lists of wrong predictions into the assistant and asked it to surface patterns. It identified the `hot_take ↔ reaction` confusion and the length/tone-proxy hypothesis; I **verified these myself by re-reading the misclassified comments** before writing them into this report.

---

## Repository structure

```
ai201-project3-takemeter/
├── planning.md                  # design decisions, label rules, edge cases
├── takemeter_dataset_clean.csv  # final labeled dataset (201 rows, balanced)
├── README.md                    # this file
├── evaluation_results.json      # baseline vs fine-tuned metrics
├── confusion_matrix.png         # fine-tuned confusion matrix (image)
└── (Colab notebook link in submission)
```

## How to reproduce

1. Open the Colab notebook, set runtime to **T4 GPU**.
2. Run Section 1 and upload `takemeter_dataset_clean.csv`; confirm `LABEL_MAP = {"analysis":0,"hot_take":1,"reaction":2}` and a 201 / 67-67-67 distribution.
3. Run Section 2 (split + tokenize).
4. Section 5: add Groq API key via Colab Secrets, paste the prompt (Appendix A), run the zero-shot baseline.
5. Section 3: set **epochs = 6**, fine-tune. Section 4: evaluate + generate `confusion_matrix.png`. Section 6: side-by-side + `evaluation_results.json`.

## Demo video

[**Link to 3–5 min demo**](https://www.loom.com/share/7e135e74b30044a184f2d6191fc5d5bf) — walks through 3–5 test-set classifications with label + confidence, narrates one correct and one incorrect prediction, and tours this evaluation report.

---

## Appendix A — Baseline prompt

```
You are classifying comments from NBA fan communities (r/nba, r/nyknicks) about Jalen
Brunson and the Knicks' championship. Assign each comment to exactly ONE of three labels
based on the QUALITY OF DISCOURSE, not the opinion itself.

LABELS:
analysis — The comment does the reasoning work. It backs its point with EITHER concrete,
checkable evidence (statistics, ages, ring counts, shooting splits, specific plays) OR a
specific basketball mechanism that explains a "why" (role analysis, cause-and-effect, a
pointed comparison). The key test: it argues its case rather than asserting a conclusion.

hot_take — A bold opinion or conclusion ASSERTED with no worked reasoning. Includes
confident rankings, one-line standards ("he needs more rings"), generic hand-waving ("he
just needs time"), and appeals to authority. The claim may be true, but the comment states
a "what" without explaining a specific "why."

reaction — An immediate emotional response to an event. Little or no argument; the comment
is expressing a feeling. This INCLUDES emotional defiance with a thrown-in superlative
("nah he's the best ever, I don't care what anyone says") — the superlative is venting, not
a claim being argued.

DECISION RULES:
- A well-reasoned point with NO concrete evidence still counts as analysis IF it explains a
  specific basketball mechanism. Generic reasoning with no mechanism is hot_take.
- Emotional defiance + a superlative = reaction, not hot_take.
- Citing someone else's opinion ("his dad says...") is an appeal to authority = hot_take.

Respond with ONLY the single label name, lowercase, exactly as written: analysis, hot_take,
or reaction. No punctuation, no quotes, no explanation.

COMMENT:
{post}

LABEL:
```

## Appendix B — Snippet to fill the two † confidence cells

Run this in a new Colab cell after Section 4 (the fine-tuned `model` and `tokenizer` are already loaded). It prints the predicted label and confidence for any comment, so you can fill the two correct-example rows in the Sample Classifications table:

```python
import torch
ID2LABEL = {0: "analysis", 1: "hot_take", 2: "reaction"}

def classify(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding=True).to(model.device)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    pred = int(probs.argmax())
    return ID2LABEL[pred], round(float(probs[pred]), 2)

for t in [
    "To be fair this needs time to develop. Curry was 27 when he won his first title, "
    "Jordan 28. Brunson is 29, so he has some time left to write his story.",
    "Nah fuck that. Brunson and this whole team are the best ever. Fuck what anyone else says.",
]:
    print(classify(t), "->", t[:60])
```
