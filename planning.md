# TakeMeter — Planning

A fine-tuned text classifier that scores the *quality of discourse* in NBA discussion communities, built around the 2026 Knicks championship and Jalen Brunson's MVP run.

---

## 1. Community

**Choice:** r/nba and r/nyknicks (Reddit), focused on threads from the 2026 Finals, the championship aftermath, and the Brunson MVP announcement.

**Why this community is a good fit.** NBA discourse is high-volume, text-heavy, and varies enormously in quality — within a single thread you'll find a tactical film breakdown sitting next to "BRUNSON IS HIM" and a sweeping unsupported claim. The 2026 title run sharpens this: an unexpected champion and a player who wasn't in the preseason MVP conversation produced a flood of strong opinions, raw emotional reactions, and genuine post-hoc analysis trying to explain how it happened. That natural spread across substance levels is exactly what makes the classification task non-trivial — the labels have to separate posts that often share the same vocabulary ("Brunson," "MVP," "Finals") but differ in structure and evidence.

---

## 2. Labels

Three labels. Each post gets exactly one.

### `analysis`
A post that does the reasoning work — *either* concrete evidence (statistics, ages, ring counts, a specific play) *or* a structured qualitative argument that explains a specific *why* (a basketball mechanism, cause-and-effect, role analysis, a pointed comparison). What separates it from `hot_take` is that the post argues its case rather than just asserting a conclusion. A bare opinion, a one-line assertion of a standard ("he needs more rings"), or generic hand-waving ("he just needs time to develop") is `hot_take`. The test: does the post explain a specific **why**, or only state a **what**?

- *Example A:* "Brunson's half-court scoring carried this run — he was top-3 in points per iso possession in the playoffs and the offense ran a full point per possession better with him on the floor. That's why the MVP holds up beyond the narrative."
- *Example B:* "The Knicks won because Thibs finally trusted the bench. Bench minutes net rating went from negative in the regular season to clearly positive in the Finals, which is what kept the starters fresh in fourth quarters."

### `hot_take`
A bold, confident opinion *asserted* rather than *argued*. There may be no evidence, or evidence that's vague, cherry-picked, or decorative — just enough to sound credible without actually reasoning to the conclusion.

- *Example A:* "Brunson is a top-5 point guard of all time now, no debate."
- *Example B:* "This Knicks team would sweep the 90s Bulls, it's not even close."

### `reaction`
An immediate emotional response to an event. Little or no argument — the post is expressing a feeling in the moment.

- *Example A:* "I'M NOT CRYING YOU'RE CRYING. 52 YEARS. LETS GO NEW YORK"
- *Example B:* "still shaking. cannot believe we actually did it."

**Why these distinctions matter to the community.** Regulars in r/nba constantly police this boundary themselves — "source?", "that's a hot take," "actual analysis for once." The difference between a take that's *argued* and one that's merely *asserted* is the core axis people use to judge discourse quality there, so the labels reflect a distinction the community already cares about.

---

## 3. Hard Edge Cases

### Primary edge case: the stat-decorated hot take (`analysis` vs `hot_take`)

> "Brunson averaged 31 in the Finals, he's clearly a top-3 point guard ever."

This *looks* like analysis because it cites a number, but the stat doesn't actually support the conclusion — one Finals average can't establish an all-time ranking. The number is decoration on an overblown claim.

**Decision rule:** If the cited evidence would still support the claim after you strip away the opinion framing, label it `analysis`. If the evidence is vague, cherry-picked, or just dressing on a much bigger assertion, label it `hot_take`. → The example above is **hot_take**.

### Decision rules locked during annotation (calibration batch)

- **Qualitative tactical reasoning → `analysis`.** A basketball argument that explains a specific mechanism or *why* counts as `analysis` even with no stats (e.g. defining what a PG should do and showing how Brunson falls short). It must still be a *worked* argument — generic "needs time" / "needs more rings" one-liners stay `hot_take`. *(Loosened from an earlier stricter "concrete evidence only" version, which left `analysis` too rare. Cost: a fuzzier analysis/hot_take line — watch the borderline "reasoned one-liner" cases below.)*
- **Emotional defiance + a thrown-in superlative → `reaction`.** A post that is mostly raw emotion with a superlative attached ("nah fuck that, best ever, fuck what anyone says") is `reaction`, not `hot_take` — the superlative is venting, not a claim being asserted for debate.
- **Appeals to authority are not evidence.** "His dad says Ewing is best" / citing someone else's opinion → `hot_take`, not `analysis`.
- **Bare lists / enumerations with no prose reasoning → drop** as low-info (e.g. a ranked list of 12 names with no argument). No usable discourse-style signal.
- **Thread OPs are included** as data points alongside comments. Long OPs will be truncated by DistilBERT — acceptable, since the argument structure usually appears early.

### Edge cases =
- **Sarcasm / joke posts** (`reaction` vs `hot_take`): if the main content is an emotional jab with no real claim → `reaction`.
- **Rhetorical-question takes** (`reaction` vs `hot_take`): a question really asserting a position → `hot_take`; pure venting → `reaction`.

3 real edge case  examples

- For any soccer heads, it's very interesting how similar they are. Both are considered small for their sport, both are crafty lefties who are elite scorers, both are stocky and sneaky quick but not considered elite in terms of athletic gifts, both are amazing at changing speeds and getting to their spots, neither of them are floppers, and both are proven winners. I'm curious if anyone else sees the similarities.. Edit: To be clear, I'm not saying Jalen has accomplished at 29 what Messi has accomplished at 38. The manner that the sports work are completely different. Messi got to go to whatever team he wanted, and Jalen had to play second fiddle to Luca before getting a chance to build up a Knicks team. That being said, Jalen won a high school championship, FIBA U19 championship, 2 college championships, NBA Cup Championship and NBA Finals. We'll see what he can accomplish at the end of his career, but they have some fun parallels.

FLAG analysis: extended qualitative playstyle comparison

- Knicks are supremely deserving. 16-3 this run I believe. Legendary performance, biggest â€œlock inâ€ in sports history after being down 2-1 to Atlanta Brunson is a legend man. A genuine legend. Canâ€™t tell the history of the nba without him now.

FLAG reaction: celebratory but contains ranking facts

- emoji:CAN: Canada Jalen Brunson is the greatest Knick of all time. He earned it! The king of New York!!

FLAG reaction: celebratory but contains 'greatest ever' claim
---

## 4. Data Collection Plan

**Source:** Public Reddit threads from r/nba and r/nyknicks — Finals game threads, post-game discussion threads, the Brunson MVP announcement thread, and the championship reaction megathread. Public posts/comments only; no authenticated or private content.

**Method:** Manual copy-paste into a single CSV (`text`, `label`, `notes` columns). Manual collection keeps me close to the data and is fast enough (~1–2 hrs for 200).

**Thread-type strategy** (because label availability differs by thread type):
- Game threads → skew heavily toward `reaction`
- Post-game / film-breakdown threads → richest source of `analysis`
- Announcement and debate threads → best source of `hot_take`

**Target distribution (~200 examples):**

| Label | Target | Where I'll hunt for it |
|---|---|---|
| `reaction` | ~70 | game threads, championship megathread |
| `hot_take` | ~70 | debate threads, MVP/legacy arguments |
| `analysis` | ~60 | post-game and film-breakdown threads |

**If a label is underrepresented after 200:** `analysis` is the likeliest shortfall (it's the rarest in the wild). If any label drops below ~20% of the set, I'll specifically mine post-game breakdown threads and "X explained" posts to top it up before training, rather than letting the model learn to ignore the minority class.

---

## 5. Evaluation Metrics

**Accuracy alone is not enough** for two reasons: (1) the dataset may be mildly imbalanced (analysis is hardest to find), so a model could post a decent accuracy by leaning on the two majority classes while completely failing on `analysis`; (2) I care *which* boundary the model fails on, which a single accuracy number hides.

**Metrics I'll report:**
- **Overall accuracy** — headline number, and the baseline-vs-fine-tuned comparison.
- **Per-class precision / recall / F1** — to catch a class quietly collapsing (e.g. analysis F1 ≈ 0 while accuracy still looks okay).
- **Macro-F1** — averages the three classes equally so the rare `analysis` class counts as much as the common ones.
- **Confusion matrix** — to see the *direction* of errors. My hypothesis is the main confusion will be `analysis → hot_take` (the model leans on topic/keywords and misses the evidence structure).

---

## 6. Definition of Success

*(Proposed thresholds — adjust to whatever you're willing to defend in the report.)*

A genuinely useful classifier here should:
- **Beat the zero-shot LLaMA baseline** on overall accuracy — this is the core "did fine-tuning help" test.
- Reach **≥ 65–70% overall accuracy** on the test set (random = 33% on 3 classes, so this is a meaningful lift on a subjective task).
- Have **every per-class F1 ≥ 0.60** — no class allowed to collapse. The `analysis` class clearing this bar matters most, since it's the hardest and rarest.

**"Good enough for deployment" in a real community tool:** I'd want macro-F1 in the high 0.70s and, specifically, `analysis` precision high enough that flagging a post as "real analysis" is rarely wrong — for a discourse-quality tool, a false "this is analysis" is more damaging than a missed one.

---

## 7. AI Tool Plan

This project has no implementation code to generate, so AI assistance is concentrated in three spots:

**Label stress-testing.** Before annotating, I'll give an LLM my label definitions and the primary edge-case rule and ask it to generate 5–10 posts that sit *on the boundary* between `analysis` and `hot_take`. If it produces posts I can't classify cleanly with my current definitions, that's a signal to tighten the definitions before I commit to 200 annotations. *(I've already started this informally while designing the labels.)*

**Annotation assistance.** Compiled a dataset of redit thread headers and all comments in @data.md and gave it all to claude Opus 4.8 with my 3 classes to annotate, after all annotations I manually checked evey label and reevaluated.

**Failure analysis.** After fine-tuning, I'll paste my list of misclassified test examples into an LLM and ask it to surface patterns (a recurring confused label pair, sarcasm, short/low-info posts, etc.). I'll then **re-read those examples myself to verify** each claimed pattern before writing it into the evaluation report — the tool surfaces candidates, I confirm or discard them.

---


