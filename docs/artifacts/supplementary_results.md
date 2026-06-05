# Supplementary Evaluation Results and Analysis

This document provides the supplementary experimental results and statistical analyses conducted during the rebuttal phase. These additions serve to further validate our dataset construction pipeline, model evaluation protocols, and task-specific diagnostics.

## 1. Task 2: Additional Baselines (Qwen3-VL-4B & LLaVA)

To establish stronger baselines and verify that the observed modality patterns generalize across different model architectures, we evaluated Qwen3-VL-4B (in both zero-shot and LoRA fine-tuned settings) and LLaVA on the Clip+Observation-to-Commentary task. We tested these models under Video-only, Observation-only (Text-only), and Multimodal (Video + Observation) conditions to isolate the impact of each input modality.

**Qwen3-VL-4B Results**

| Setting | Condition | BLEU-4 | ROUGE-L | BERTScore | TC | SC | CN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | Multimodal | 3.24 | 14.09 | 86.50 | 2.98 | 3.54 | 3.60 |
| Zero-shot | Video-only | 2.77 | 12.42 | 85.98 | 2.00 | 1.76 | 3.28 |
| Zero-shot | Text-only | 2.55 | 10.85 | 85.23 | 2.32 | 2.90 | 3.12 |
| LoRA | Multimodal | 5.63 | 18.51 | 87.88 | 3.40 | 3.00 | 3.64 |
| LoRA | Video-only | 3.09 | 15.12 | 87.38 | 2.78 | 1.54 | 3.16 |
| LoRA | Text-only | 4.51 | 16.16 | 87.09 | 3.10 | 2.34 | 3.40 |

**LLaVA Results**

| Condition | BLEU-4 | ROUGE-L | BERTScore | TC | SC | CN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multimodal | 2.52 | 13.35 | 85.53 | 2.88 | 2.12 | 2.35 |
| Video-only | 0.99 | 13.22 | 85.28 | 1.49 | 1.16 | 1.46 |
| Text-only | 3.60 | 12.79 | 85.89 | 2.69 | 2.04 | 2.17 |

> **Note:** TC (Tag Consistency), SC (Strategic Correctness), and CN (Caster Naturalness) are criterion-wise LLM evaluations.

---

## 2. Evaluator Reliability and Annotation Agreement

### LLM-to-Human Correlation
To assess the reliability of the criterion-wise LLM judge (`gpt-5-mini`), two experienced StarCraft annotators independently scored a stratified sample of 300 instances (100 per condition). Comparing the LLM outputs against the mean human ratings reveals strong and statistically significant correlations across all three metrics ($p < 10^{-4}$, permutation test).

| Metric | Pearson $r$ [95% CI] | Spearman $\rho$ | Inter-annotator QWK |
| :--- | :--- | ---: | ---: |
| Tag Consistency | .968 [.957, .977] | .94 | .88 |
| Strategic Correctness | .953 [.943, .961] | .94 | .82 |
| Caster Naturalness | .824 [.780, .860] | .80 | .49 |

### Quality-Control Inter-Annotator Agreement
From the 6,000 audited instances, we double-coded a stratified subset of 1,000 instances, balanced across matches, discourse tags, and divergence levels. Disagreements were resolved by consensus.

| Quality-Control Item | Agreement | Cohen's $\kappa$ |
| :--- | ---: | ---: |
| Temporal alignment | 96.4% | .82 |
| Viewport accuracy | 95.7% | .79 |
| Commentary fidelity | 97.1% | .74 |
| Final retain-or-exclude decision | 98.2% | .86 |

---

## 3. Commentary Refinement: Divergence and Semantic Preservation

In Stage 2, we applied LLM-based refinement to the raw Whisper transcripts to normalize domain terminology and filter out ASR artifacts. As shown in the segment-level analysis across all 239 matches below, surface-level edits are extensive, yet the core semantic meaning is robustly preserved.

| Aspect | Metric | Result |
| :--- | :--- | :--- |
| **Coverage** | Matches and segments | 239 matches, 28,734 segments |
| **Surface divergence** | Avg. length change | +4.46 words per segment |
| **Normalized edit** | Word and character edit ratio | 0.679 and 0.542 |
| **Semantic** | BERTScore $F_1$ (mean and median) | 0.912 and 0.912 |
| **NLI** | Refined $\rightarrow$ Raw entailment | 79.31% |

---

## 4. Task 1 Diagnostic Breakdown (Clip-to-Observation)

We conducted a failure-mode analysis across the full test set to better characterize the challenges of visual-only structured state recovery. Note that these are strict, matched-group diagnostics that penalize incorrect player affiliations.

| Diagnostic Metric | Range Across Models |
| :--- | ---: |
| Format accuracy | 95.06–99.42% |
| Strict Unit F1 | 0.132–0.185 |
| Type-only F1 | 0.257–0.376 |
| Wrong player slot (given correct type) | 47.2–50.9% |
| Count MAE (matched groups) | 2.07–7.41 |
| Mean L2 error (matched, map units) | 784–1082 |
| Mean tIoU | 0.521–0.613 |

> **Analysis:** While format accuracy remains consistently high across models, performance is primarily bottlenecked by unit hallucinations and failures to detect small or early-game units (e.g., larvae, eggs, workers). Furthermore, player affiliation errors are common on symmetric early-game screens. Together, these factors indicate that the fundamental challenge stems from spatial localization and the inherent ambiguity of partial observability, rather than structured JSON generation.