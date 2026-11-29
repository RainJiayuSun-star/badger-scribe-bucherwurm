# Badger Scribe Team Bücherwurm Research Draft

Repository: [github.com/RainJiayuSun-star/badger-scribe-bucherwurm](https://github.com/RainJiayuSun-star/badger-scribe-bucherwurm)

We built a reproducible, single-GPU system that routes three archival document categories to fine-tuned open-weight vision-language models. Churro-3B handles German letters and survey notes; olmOCR-2-7B handles account books. The public macro character error rate (CER) improved from 0.143 to 0.124. Held-out training-page results are strongest for German. English results remain uncertain because 306 of 324 English training labels, including 34 of 36 account labels, are unreviewed machine drafts.

![Figure 1. Public leaderboard CER for seven complete 208-page submissions. All-data training improved CER from 0.150 to 0.138; routing accounts to olmOCR reduced it to 0.129; German vision LoRA and learning-rate changes reached 0.124. Five-percent account loss truncation changed 31 account predictions but tied at 0.124. The leaderboard provides only the public macro score, not category scores or the public subset size.](figures/leaderboard_progression.png)

## 1. Problem and evaluation

[Badger Scribe](https://www.kaggle.com/competitions/badger-scribe) requires verbatim transcription of archival page images. The official metric caps page CER at 1.0, averages it within each of three categories, and macro-averages the category scores. Whitespace is normalized; spelling, case, punctuation, and reading order are scored.

Initial model screening used a fixed 95-page document-level holdout. Zero-shot Churro-3B scored 0.3189 macro CER, while the best single model, olmOCR-2-7B, scored 0.2956. Fine-tuning used document-level folds: four German letters, nine survey notebooks, and six account groups. This keeps pages from one letter or account group out of its training fold. Public leaderboard CER and held-out training-page CER are reported separately throughout.

## 2. Data

The release contains 619 training and 208 test pages. German letters account for 295 training and 141 test pages, with human labels for every training page. Survey notes contribute 288 training and 31 test pages, but only 16 training labels are human. Account books contribute 36 training and 36 test pages, with two human labels. The metric weights the categories equally despite these differences in page count and label quality.

German pages contain Kurrent handwriting, while the English collections use Latin cursive. Layouts range from prose letters to ledgers and two-page survey spreads. The metric requires text as written, but the competition documentation warns that English silver labels may modernize spelling or add text. Fine-tuning and evaluation against those labels may therefore reward agreement with the drafting model rather than transcription accuracy.

![Figure 2. Matched held-out training-page comparisons. Fine-tuning reduced German CER from 0.2150 to 0.0872 across all 295 pages. On the same 47 pages of survey_011, Churro fell from 0.284 to 0.109. On the same three account groups, switching the fine-tuned base from Churro to olmOCR reduced mean CER from 0.2909 to 0.2452. The German references are human; 45 of 47 survey references and every reference in the three account groups are machine drafts, and the account values select each fold's best epoch on its evaluation pages.](figures/category_cer.png)

## 3. Methods

The pipeline takes a page image and its published category, applies category-specific image sizing and prompting, runs one pinned base model with a LoRA adapter, and writes a validated submission CSV. Greedy decoding includes a deterministic repetition-loop guard. Inference never uses `label_source`.

Fine-tuning uses rank-16 LoRA, bf16 base weights, an effective batch size of eight, three epochs, and a 1e-4 learning rate unless an experiment states otherwise. Loss excludes prompt tokens, image tokens, and illegible `#` reference tokens; human English labels are repeated three times. Images are capped near 1 MP, or 2 MP for survey spreads. The loop guard reduced German zero-shot CER from 0.274 to 0.215.

Model screening found complementary strengths. The selected system uses [stanford-oval/churro-3B](https://huggingface.co/stanford-oval/churro-3B) at revision `ca2150e` for German and surveys, and [allenai/olmOCR-2-7B-1025](https://huggingface.co/allenai/olmOCR-2-7B-1025) at revision `e52d6f0` for accounts. Both are loaded one at a time. German uses a vision-inclusive LoRA trained at 2e-4; the survey adapter uses the standard recipe; the selected account adapter uses 5% loss truncation. Human account-label correction and survey-spread splitting are not part of the reported system.

## 4. Tools and resources

Claude Code, Codex, and Cursor supported code review, tests, run orchestration, documentation, and research synthesis. Closed models were used only in preparation and were prohibited from viewing test images or test predictions. Early experiments accessed Churro through the BadgerBrain gateway; selected runs use local open-weight inference. Training and inference used UW EFabric A5000 24 GB and A100 40 GB workspaces. Resumable jobs and trainable-only checkpoints addressed workspace restarts and storage limits.

## 5. Results

On held-out training pages, Churro fine-tuning reduced German CER from 0.2150 to 0.0872 across four letters. For survey_011, CER fell from 0.284 to 0.109 across 47 pages, but only two references are human. On three account groups, changing the fine-tuned base from Churro to olmOCR reduced mean CER from 0.2909 to 0.2452. These account values use the best epoch for each fold and are therefore slightly optimistic; all references in those groups are machine drafts.

The public leaderboard supplies the more relevant end-to-end comparison. Training category adapters on all 619 pages produced 0.138 macro CER. Changing only the 36 account predictions to olmOCR lowered the score to 0.129. Later German changes reached 0.124. Five-percent account loss truncation improved three draft-label folds by 0.0104 at epoch 3, changed 31 account predictions, and left the public score at 0.124. The mismatch shows why small English fold gains cannot be treated as verified accuracy gains.

Several alternatives did not pass their evaluation gates. Catalog metadata worsened zero-shot macro CER from 0.3189 to 0.3938. Doubling the account image budget changed held-out CER from 0.3265 to 0.3247 and increased loop cuts from two to six. Sampling retries and output voting missed the 0.005 gain threshold. Training olmOCR on accounts alone was worse than training it on accounts and surveys.

Observed held-out failures connect directly to the remaining work. Zero-shot German repeated lines; the loop guard reduced that error, and fine-tuned fold evaluations had no loop cuts. Survey models sometimes reversed the two-page reading order; measured order loss was small and inconsistent, so no splitter was built. Account error remains concentrated on short pages, but almost every account reference is a machine draft, so the records do not establish whether the model or the reference is wrong. The prepared human-review queue compares independent model drafts, but no account label has yet been corrected or marked human.

## 6. Reproducibility and deployment

The locked `uv` environment, pinned model revisions, category-to-adapter mappings, and prediction command are documented in the repository. Runs record the commit, configuration, peak memory, and wall time. Submission 06 processed all 208 test pages on one A5000 in 38.5 minutes, reserved 18.37 GiB at peak, produced no empty outputs, and used no closed model. Reproduction requires the released data, published adapters, one CUDA GPU, and `python -m finetune.predict`.

## 7. Next steps

Before the December 2 final, we will complete human review of the 34 silver account labels. The corrected pages will support separate reporting against human and machine references; the review is currently unfinished. We will then test survey-spread splitting on matched notebooks and retain it only if it improves both scored folds. Final release work includes publishing the selected adapters and predictions, completing `WRITEUP.md`, adding required attribution, verifying model-license compliance, and tagging the exact submission commit.

With more time, we would test licensed external Kurrent data and evaluate cross-model disagreement as a page-level triage signal. Either change would require whole-document validation and a check that it does not increase spelling modernization.

## 8. Borrowed and built

We used the organizers' metric, transcription conventions, starter LoRA lesson, and released labels. Churro-3B and olmOCR-2-7B supplied the base recognizers. Our work added document-level folds, target masking, category-specific image budgets, resumable training, a loop guard, category routing across base models, submission validation, an operations dashboard, and a local human-review queue. The benchmark tables, fold generator, validator, and run-safety tooling are reusable.

## 10. Team contributions

- Ian Gloege: fine-tuning and inference pipeline, experiment design and execution, EFabric automation, validation, compliance checks, and writeup.
- Rain Sun: initial gateway pipeline, benchmark framework and Wave 1 model comparison, first fine-tuning harness, dataset split tooling, and repository setup.

## 11. Challenge-specific requirements

The repository is linked at the top. The reported pipeline uses open-weight Churro-3B and olmOCR-2-7B models, released training data only, and one A5000 with 18.37 GiB peak reserved memory for inference. It does not use `label_source` at inference, modernize predictions, or adapt on test pages. Closed-model preparation is disclosed in Section 4. For the December 2 final, the team must still publish adapters and predictions, verify and document model licenses and required Kurrent attribution, complete the submission card, and create a tagged commit containing `WRITEUP.md`.

### Scaling to unlabelled pages

Cross-model agreement is useful for triage but does not prove that a transcript is correct. A deployment could rank pages by normalized disagreement between independent recognizers, send high-disagreement pages to a human, and audit a sample of low-disagreement pages. Error rates should be reported by document type before any transcription bypasses review. This workflow is proposed; it has not been validated on corrected account labels.

## 12. Questions for reviewers

- Is the separation between public leaderboard evidence and held-out training-page evidence clear?
- Given the uncertainty in the English references, should human review of the 34 account labels remain the first priority before survey-spread splitting?
