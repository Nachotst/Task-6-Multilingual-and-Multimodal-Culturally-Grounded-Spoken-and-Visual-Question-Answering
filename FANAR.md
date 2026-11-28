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

**Results:** *pending, the training run has not finished yet.*

| Variant (first 300 dev questions) | BERTScore-F1 | P | R | ROUGE-L | BLEU |
|---|---|---|---|---|---|
| Qwen v3 (2000 items) | 0.8489 | 0.8596 | 0.8402 | 0.4840 | 28.25 |
| Qwen v4 (9800 items) | 0.8511 | 0.8575 | 0.8466 | 0.4904 | 29.87 |
| Fanar fine-tuned (2000 items) | – | – | – | – | – |

## Files

- `results/fanar/fanar_answers_scored.json`: the 100 zero-shot Fanar answers with per-item BERTScore P/R/F1,
  next to the v4 answers and scores and the F1 difference per question.
- `notebooks/fanar/`: the fine-tuning notebooks for Kaggle and Colab.
