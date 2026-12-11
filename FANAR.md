# Fanar-2-Oryx-IVU: an Arabic-first backbone

## Motivation

The error analysis of our fine-tuned Qwen2.5-Omni-3B (see [README](README.md)) showed that fine-tuning mainly
taught the model the **answer style** of the references. It added little **cultural knowledge**: many answers are
generic ("a traditional marketplace") or name the wrong place. We therefore test a backbone with more regional
knowledge.

[QCRI/Fanar-2-Oryx-IVU](https://huggingface.co/QCRI/Fanar-2-Oryx-IVU) is a 7B vision-language model from QCRI
(Qatar). It is Qwen2.5-VL-7B-Instruct fine-tuned on 62M bilingual (Arabic/English) examples, including 24M
culturally focused VQA pairs from 22 Arab countries. It is released under Apache 2.0.

## Zero-shot comparison (no fine-tuning)

**Setup.** A teammate ran Fanar without any fine-tuning on **100 random dev questions**
(`resultados_fanar_100.csv`). We compared the answers with our Qwen variants on the same 100 questions and scored
everything locally with the official scorer settings (BERTScore, mmBERT-base, layer 17). For v4 our local scores
reproduce the official per-item scores to within 0.0001. The exact prompt and generation settings of the Fanar run
are not recorded in the CSV. Answers such as "The specific location is not identifiable" suggest that our
instruction was used.

| Variant | BERTScore-F1 | P | R | Mean words |
|---|---|---|---|---|
| Qwen v0: zero-shot baseline | 0.7380 | 0.6922 | 0.7925 | 49.9 |
| Qwen v1: v0 + post-processing | 0.7825 | 0.7788 | 0.7892 | 30.5 |
| **Fanar, zero-shot** | **0.8165** | 0.7889 | **0.8479** | 39.1 |
| Fanar, zero-shot + post-processing | 0.8165 | 0.7939 | 0.8427 | 36.0 |
| Qwen v4: fine-tuned, 9800 items | 0.8515 | 0.8611 | 0.8439 | 24.4 |
| Reference answers | | | | 26.5 |

The 100 questions are representative: v1 and v4 score almost exactly their full-dev values (0.7825 and 0.8533)
on them.

**Fanar vs. Qwen without fine-tuning (v0/v1).**

- Fanar beats v1 by **+0.034 F1** (paired standard error 0.005, so clearly significant) and is better on 78 of
  100 questions. It beats v0 by +0.079 and is better on 94 of 100.
- Unlike Qwen, Fanar answers cleanly out of the box. It produces no invented `Human:` turns and no follow-up
  questions, so post-processing changes nothing (0.8165 before and after).
- Its recall (0.848) is already as high as that of the fine-tuned v4. Its precision (0.79) is low because the answers
  are long: it often repeats the question and adds a third sentence. 18 of 100 answers are cut off mid-sentence.

**Fanar vs. fine-tuned Qwen (v4).** Fanar is 0.035 F1 lower and better on only 24 of 100 questions. The gap is
almost all style: v4 has learned the short reference phrasing, Fanar has not.

### Content: more knowledge, but also confident hallucinations

Fanar names a specific place, name or term that v4 does not in about **34 of 100 answers**. Where the reference
confirms it, this is exactly the knowledge Qwen lacks:

| Question | Qwen v4 | Fanar | Reference |
|---|---|---|---|
| Waterwheel | "water-powered device … Byzantine Empire" | **Norias of Hama**, Syria | noria, Hama |
| Tannery with stone vats | "tanning leather … traditional craft" | **Fez, Morocco** | Fez, Morocco |
| Wooden boats | "traditional wooden boats" | **dhows**, maritime history of Qatar | dhows, Gulf |
| Protest | students "blocked in **Algeria**" (wrong) | Moroccan students stranded abroad | students in Ukraine |
| Rock-cut theatre | "amphitheater in Petra" | **Great Theatre of Petra**, Nabataeans | Petra, Nabataeans |

Other specific names: Al-Khazneh, Meroë, the Roman Theatre of Sabratha, the Cedars of God, Wadi Rum, the Umayyad
Mosque.

But Fanar also **guesses with confidence**:

- It names the "Al Khor Mosque" for the minaret in Souq Waqif. v4 correctly says Fanar Islamic Cultural Center.
- It invents a biography for Walid Daqqa ("medical doctor and poet, killed in 2014").
- It describes the Iraqi flag wrongly and omits the crescent from the Libyan flag.
- It calls a red thermos a "dallah", calls an incense holder a good-luck charm, and calls an amphitheatre the
  "Amman Citadel".
- Several locations cannot be verified from the reference ("Komodo National Park", "Aberystwyth",
  "Chester Cathedral", "Alhambra", "Élysée Palace") and are probably guesses.
- Both models attribute the Nubian pyramids of question 69 to Egypt.

All of these judgements are based on the reference text only. We did not look at the images.

### Conclusion of the zero-shot comparison

- Fanar has noticeably **more cultural knowledge** than Qwen and partly addresses our main weakness. Some of its
  specific names, however, are hallucinated.
- Without fine-tuning it is clearly better than Qwen without fine-tuning (+0.034 over v1). It stays below
  fine-tuned Qwen because BERTScore strongly rewards the reference style and only weakly rewards correct facts.
- The obvious next step is to fine-tune Fanar with the same recipe. That should give it the reference style while
  keeping its knowledge, since LoRA leaves the base weights frozen. Our expectation before running it is
  **about 0.855–0.865** on the first 300 dev questions, i.e. only slightly above Qwen. Two reasons: once both
  models share the same style, only content differs, and content moves BERTScore little. In addition, correct
  answers rarely score above about 0.90 because their wording still differs from the reference.

## Fine-tuning Fanar (QLoRA, 2000 train items)

**Setup.** `notebooks/fanar/finetune_qlora_fanar_kaggle.ipynb` (Kaggle) and
`notebooks/fanar/finetune_qlora_fanar_colab.ipynb` (Colab) follow the Qwen notebook exactly. Shared settings:

- same data split (seed 42, 200 validation items) and the same 2000 train items as Qwen v3
- same instruction, LoRA r16 / α32 / dropout 0.05, LR 1e-4, grad-accum 8, MAX_LEN 1280
- greedy decoding, 64 new tokens, the same stop strings and `clean_answer`, the official scorer
- evaluation on the **first 300 dev questions**, the same as Qwen v2/v3

Differences, all required by the model:

- `Qwen2_5_VLForConditionalGeneration` with `qwen-vl-utils`.
- The system prompt is "You are a helpful assistant." (the Qwen-Omni prompt introduces the model as Qwen).
- LoRA covers the 28 language-model layers (196 modules). The vision encoder is neither quantised nor trained.

**Fair comparison values on the first 300 dev questions:** Qwen v3 = 0.8489, Qwen v4 = 0.8511. Differences below
about ±0.01 are not meaningful on 300 questions.

The run was split across sessions: Colab trained steps 0–100, then Kaggle resumed from the checkpoint and
finished. Validation loss on the same 200 items as for Qwen:

| Step | 0 | 50 | 100 | 150 | 200 | 250 |
|---|---|---|---|---|---|---|
| Fanar | 1.132 | 0.882 | 0.855 | 0.844 | 0.839 | **0.831** |
| Qwen (v3 run, for comparison) | ~1.48 | | | | | 0.930 |

Fanar starts lower, learns faster and ends below even Qwen v4 (0.845 after 9800 items). Both models use the
same tokenizer and the loss covers only the answer tokens, so the values are comparable.

### Results

| Variant (first 300 dev questions) | BERTScore-F1 | P | R | ROUGE-L | BLEU | Mean words |
|---|---|---|---|---|---|---|
| Qwen v3 (2000 items) | 0.8489 | 0.8596 | 0.8402 | 0.4840 | 28.25 | 22.9 |
| Qwen v4 (9800 items) | **0.8511** | 0.8575 | 0.8466 | 0.4904 | 29.87 | 24.1 |
| **Fanar fine-tuned (2000 items)** | 0.8479 | 0.8541 | 0.8435 | 0.4787 | 28.80 | 23.6 |

**Fine-tuned Fanar is not better than fine-tuned Qwen. It is statistically tied with both.**

| Paired comparison (300 questions) | Mean F1 difference | Standard error | Fanar better on |
|---|---|---|---|
| Fanar − Qwen v3 (same 2000 items) | −0.0009 | 0.0028 | 137 / 300 |
| Fanar − Qwen v4 | −0.0032 | 0.0031 | 121 / 300 |

Both differences are well within one standard error. Our prediction of about 0.855–0.865 was too optimistic.

### Why Fanar did not beat Qwen v4

**1. Fine-tuning made both models write the same way.** After fine-tuning, the answers have almost the same
length (23.6 vs 24.1 words) and the same precision/recall balance. Fanar's zero-shot advantage over Qwen v1
(+0.034) came almost entirely from recall, i.e. from complete, descriptive sentences. Qwen learned exactly this
through fine-tuning, so the advantage disappears.

**2. Fine-tuning also made Fanar more cautious, not only shorter.** On the 28 questions that are both in the
zero-shot sample and in the first 300 dev questions, zero-shot Fanar used 68 capitalised names that do not
appear in the question. Fine-tuned Fanar used only 38, about as many as v4 (37). Many references are generic
("a traditional marketplace"), so the model learned to name things less often. This removed hallucinations
(no more "Al Ghuwayra", "Komodo", "Alhambra"), but also some correct specifics. Example: zero-shot "Citadel of
Aleppo" became "likely part of the ancient city of Aleppo" (F1 0.77, v4 0.91).

**3. The remaining knowledge advantage is small and BERTScore barely sees it.** We counted how many of the
capitalised names in the references (excluding names already in the question) appear in the answer:

| | Fanar FT | Qwen v3 | Qwen v4 |
|---|---|---|---|
| Reference names recovered (of 340) | **220 (64.7 %)** | 205 (60.3 %) | 219 (64.4 %) |

With the same 2000 items, Fanar recovers about 4 points more names than Qwen v3, which is the knowledge we hoped
for. Qwen catches up when it is trained on 9800 items. In BERTScore even the v3 gap is invisible (−0.001),
because one correct name changes F1 by only a few hundredths, and only on a few questions.

**4. The wins and losses cancel out.** Fanar is more than 0.05 better on 35 questions and more than 0.05 worse on
44. On 112 questions the difference is below 0.02.

| Fanar clearly better | Fanar clearly worse |
|---|---|
| Burj Al Arab, Dubai (v4: "Ritz-Carlton, Cancún") | Daruma incense holder: good-luck charm (v4 correct) |
| Erbil Citadel (v4: "a large fortress") | lamassu / barjeel: correct description, but without the term v4 uses |
| Marrakech International Film Festival (v4: "International Film Festival") | Souq Waqif: "Al Koot Tower" (v4: Fanar Islamic Cultural Center) |
| complete details (Qatar Masters hole 2, wine names; v4 cut off) | Ctesiphon garbled to "Eteseion" (v4 correct) |
| no instruction echoes; v4 has 3 ("Please provide your answer …") | generic where v4 is specific (Ramses II, Tunis stock exchange) |

**5. Lower loss does not mean higher BERTScore.** As with Qwen v3 → v4, Fanar's clearly lower validation loss
(0.831 vs 0.930 for v3) did not turn into a higher score. The loss measures how well the model predicts the exact
reference tokens, while greedy answers converge to the same short, safe style for both models.

### Knowledge before vs. after fine-tuning

**Question:** did fine-tuning change what Fanar *knows*, or only how it answers?

**Data.** Zero-shot Fanar was run on 100 random dev questions and fine-tuned Fanar on the first 300. Only
**28 questions** are in both sets, so this comparison uses those 28. It is a small sample, and the judgements
are based on the reference text only (we did not look at the images).

**1. Names from the reference.** For each question we listed the capitalised names in the reference that do not
already appear in the question (41 in total) and checked whether each answer contains them.

| | Zero-shot Fanar | Fine-tuned Fanar |
|---|---|---|
| Reference names recovered (of 41) | 28 (68 %) | 29 (71 %) |
| All capitalised names used (not in the question) | 68 | 38 |

Fine-tuning did **not** cost reference names. Fanar still finds the same correct names (Sheikh Zayed Grand
Mosque, Qatar Airways, Palestine Marathon, Bastet …). What it drops are the *extra* names that are not in the
reference.

**2. Manual check: correct or wrong.** We labelled each answer as *correct*, *unverifiable addition* (a specific
claim that the reference does not support and that is probably guessed) or *wrong* (contradicts the reference or
well-known facts).

| Outcome on the 28 questions | Count | Questions |
|---|---|---|
| Both correct | 14 | e.g. micro-mosaic, Sheikh Zayed Grand Mosque, Red Cross, Palestine Marathon |
| **Both wrong** | **5** | Souq Waqif landmark ("Al Khor Mosque" / "Al Koot Tower" instead of the Fanar Islamic Cultural Center), Daruma figure (good-luck charm instead of incense holder), Iraqi flag (both say "green"), Libyan flag (both omit the crescent), Walid Daqqa (both invent a biography: "killed in 2014" / "killed in the 1948 Nakba") |
| Only zero-shot wrong | 1 | Palestinian flag: wrong stripe order. Fine-tuned lists the colours correctly. |
| Only fine-tuned wrong | 0 | |
| Zero-shot adds unverifiable claims, fine-tuned does not | 6 | "Alhambra", "Al Ghuwayra", "Élysée Palace", "Karate1 Casablanca 2024", "tomb of Tutankhamun", "pharaohs" (performer's costume) |
| Fine-tuned vaguer than zero-shot | 1 | "Citadel of Aleppo" became "likely part of the ancient city of Aleppo" |

In the six questions with unverifiable additions, the rest of the zero-shot answer is correct, and the fine-tuned
answer is correct. The remaining question (bronze cat) is correct in both, with fine-tuned Fanar naming more reference terms (Eye of
Horus).

**Result.**

- **Fine-tuning did not change Fanar's knowledge.** Where zero-shot Fanar knows the answer, fine-tuned Fanar knows
  it too, with the same names. Where zero-shot Fanar does not know (Souq Waqif minaret, Daruma, Iraqi flag, Walid
  Daqqa), fine-tuned Fanar is wrong as well, often with a different but equally false answer. These are gaps in
  the base model that 2000 training items do not fill.
- **What fine-tuning changed is the willingness to guess.** Unverifiable additions fell from 6 to none, and
  capitalised names overall from 68 to 38. On only one question did this also remove correct detail (Aleppo).
- Taken together, fine-tuning made Fanar **more reliable but not more knowledgeable**. This matches the BERTScore
  result: the style changed, the knowledge did not.

### Answer length and style: would more training help?

**Question:** is the style of fine-tuned Fanar already close to the references, or is there room that more
training (for example all 9800 items, as for Qwen v4) could fill?

**Length.** Fine-tuned Fanar already matches the reference length distribution almost exactly:

| Words per answer | Mean | 10th pct. | 25th | Median | 75th | 90th | Sentences | Share with 1 sentence |
|---|---|---|---|---|---|---|---|---|
| Reference | 24.9 | 15 | 18 | 24 | 30 | 37 | 1.23 | 78 % |
| Fanar FT | 23.6 | 14 | 18 | 22 | 29 | 36 | 1.20 | 80 % |
| Qwen v3 | 22.9 | 14 | 17 | 22 | 27 | 34 | 1.15 | 86 % |
| Qwen v4 | 24.1 | 15 | 18 | 23 | 29 | 37 | 1.23 | 78 % |

Per question, the median ratio of answer length to reference length is 0.95 (v4: 1.00). The correlation between
answer length and reference length is 0.61, the same as for v3 and v4. So the model adapts its length to the
question as well as Qwen does.

**Style.** The phrasing markers match the references closely:

| Share of answers | Reference | Fanar FT | Qwen v4 |
|---|---|---|---|
| starts with "The image shows/depicts" | 11 % | 11 % | 12 % |
| hedges ("likely", "possibly", "appears", …) | 22 % | 25 % | 24 % |
| "symbolize" | 10 % | 12 % | 9 % |
| "significant/significance" | 7 % | 6 % | 9 % |
| words from the question among the first 10 words | 41 % | 40 % | 43 % |

The most frequent openings are the same as in the references ("The image shows", "The image depicts",
"The person is", "The individuals are", "The flags represent"). Fanar no longer restates the question, and
post-processing changes nothing (raw and cleaned predictions are identical).

**Where length still costs points.** We grouped the questions by the ratio of answer length to reference length:

| Length ratio | Questions | F1 | P | R |
|---|---|---|---|---|
| < 0.7 (too short) | 40 | 0.823 | 0.872 | 0.780 |
| 0.7–1.3 (about right) | 225 | **0.858** | 0.862 | 0.854 |
| > 1.3 (too long) | 35 | 0.813 | 0.780 | 0.848 |

Answers that are too short lose recall and answers that are too long lose precision, as expected. On the 225
questions with matching length, Fanar (0.858) and v4 (0.857) are identical.

**Upper bound for more training.** Suppose more training brought *every* mis-sized answer to the F1 of the
well-sized ones (0.858). The overall score would rise by at most **+0.010**, to about 0.858. That is unrealistic,
because the length of a reference cannot be predicted from the image and the question alone: 37 of the 65
two-sentence references get a one-sentence answer from Fanar, and 35 from v4. For Qwen, five times more data
(v3 → v4) reduced too-short answers only from 46 to 37 and gained +0.002.

**Validation loss.** The loss is still falling, but more and more slowly: −0.011, −0.005 and −0.008 per 50 steps
at the end, partly because the learning rate decays to zero. For Qwen, a loss drop from 0.930 to 0.845 gave only
+0.002 F1.

**Conclusion: more training of the same kind is unlikely to help.** Length and style are already at the level of
the references and of v4. The realistic gain from training on all 9800 items is around +0.002 to +0.005, which is
not measurable on 300 questions. For Fanar that run would also take about 35 GPU hours (975 steps at about
2.1 min each). The remaining gap to the references is content: which facts and names the answer contains. It is
not form, and more examples of the same style do not close it.

### Conclusion

- With identical training (2000 items), **Fanar and Qwen reach the same BERTScore**. The larger, culturally
  trained backbone brings slightly more correct names (+4 points over v3), but BERTScore does not reward them.
- Fanar's practical advantages are cleaner output (no instruction echoes or repetitions, so post-processing
  changes nothing) and a lower loss. Its disadvantages are 2.5× the parameters and much slower training and
  inference.
- For this metric the backbone is not the bottleneck. The fine-tuned answers of both models are already close to
  the reference style. Further BERTScore gains would need answers that match the reference *content* more closely,
  for example by naming exactly what the reference names.
- Whether Fanar is better **in content** can only be decided by manual evaluation. The per-item file below makes
  that possible.
- **Fanar is still useful as an additional candidate.** Fanar and Qwen are equal on average but differ per question
  (Fanar is clearly better on 35 questions and clearly worse on 44). MBR selection over Fanar FT, v4 and v3
  (consensus answer, no reference needed) reaches **0.8548**, +0.0037 over v4 (standard error 0.0019). Always
  picking the best of the three would give 0.874. See [README: MBR selection](README.md#mbr-selection-over-several-models).

## Files

- `results/fanar/fanar_answers_scored.json`: the 100 zero-shot Fanar answers with per-item BERTScore P/R/F1,
  next to the v4 answers and scores and the F1 difference per question.
- `notebooks/fanar/`: the fine-tuning notebooks for Kaggle and Colab.
- `results/fanar/qlora_r16_n2000/`: training history, official scores, predictions (raw and cleaned, identical
  here), the adapter config, and `dev300_fanar_vs_qwen_scored.json`. That file holds Fanar, v3 and v4 answers with
  per-item BERTScore for the first 300 dev questions, plus the F1 difference to v4.
- `scripts/mbr_select.py`, `results/mbr/`: MBR selection over several prediction files and its result.
- `models/fanar_qlora_r16_n2000/adapter_final/`: the trained LoRA adapter (160 MB, base model
  `QCRI/Fanar-2-Oryx-IVU`).
