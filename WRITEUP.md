# Bücherwurm Research Writeup

Ian Gloege, Rain Sun, Bala Shukla

Repository: [github.com/RainJiayuSun-star/badger-scribe-bucherwurm](https://github.com/RainJiayuSun-star/badger-scribe-bucherwurm)

```yaml
code_url: https://github.com/RainJiayuSun-star/badger-scribe-bucherwurm/tree/8b147094ec71db2883ff89999644e3fdc438d6e8
writeup_url: pending publication at the submission tag
models: 13fragments/kurrent-transcriber-1b + LoRA (Kade); stanford-oval/churro-3B + separate LoRAs (survey, Dominy)
peak_vram: 8.80 GiB reserved
leaderboard_cer: 0.115 (public, submission-08)
external_data: released challenge training set only
hardware: one NVIDIA A100 40 GB for inference
eval_wall_clock: 26.9 min for 238 pages
```

## 1. Summary

Our team, Bücherwurm, built a single-GPU pipeline to transcribe archival page images verbatim. Document-level validation and category-specific adapters mattered most. Submission 08 used Kurrent Transcriber for Kade and Churro-3B for survey notes and Dominy, reaching 0.115 public macro character error rate (CER). The score weights all three collections equally. Dominy remained the hardest to evaluate because results varied across fronts and backs and most references were machine drafts.

![Figure 1. Public leaderboard macro CER across nine submissions. The two segments use different test releases. On the 208-page release, all-data training reached 0.138, account routing reached 0.129, and later German changes reached 0.124. On the 238-page release, the Kurrent Transcriber and Churro route reached 0.115. Swapping only the account route to Qwen reached 0.143. These are aggregate public scores.](writeup/figures/final_leaderboard_progression.png)

## 2. Pipeline architecture

Screening showed that no single model was best across all three categories. We initially routed German letters and survey pages to Churro-3B and account books to olmOCR-2-7B, loading only one model at a time. Submission 08 used Kurrent Transcriber 1B for German and Churro-3B for both English categories, with separate adapters for survey and accounts. The checkpoints were `fin2-kt1b-all` for Kade, `ft12-all-english` for survey notes, and `fin1-churro-all` for Dominy.

The initial MVP sent page images to Churro-3B through the BadgerBrain gateway and wrote a Kaggle-format CSV. The prototype established the page-to-submission interface. We later replaced its hosted endpoint with local open-weight inference for the reproducible system. The repository now runs prediction end to end: it reads page IDs, loads images, routes by category, transcribes, checks repetition, resumes interrupted runs, validates the output, and writes the submission CSV. Training remains separate from inference. The recognizer sees the page image and, where applicable, a verbatim-transcription prompt. The decoder’s repetition guard cuts loops before the text is written. Inference uses no `label_source`, spelling normalization, or adaptation on test pages.

## 3. Data

The original training release contained 619 pages: 295 German letter pages, 288 survey pages, and 36 account-book pages. The November 20 release increased training to 1,070 pages: 295 German letter pages, 291 survey pages, and 484 account-book pages. The test release grew from 208 to 238 pages. All 295 German training pages have human transcriptions. On November 20, only 19 survey pages and two account pages had human labels. The remaining English training labels are machine-generated drafts. These silver labels provide broader coverage, but they also make held-out CER an uncertain measure of transcription quality, especially for accounts.

Document structure shaped our training and routing choices. German pages are handwritten Kurrent letters with reliable labels, so we could measure fine-tuning directly. Survey pages mix handwriting with printed forms and vary by document. Account books use dense columns, ditto marks, arithmetic, and irregular reading order. We therefore kept related pages together in document-level folds and tuned image budgets by category. For the November comparisons, we preserved the selected account folds across releases and verified the scored pages were still in training.

We evaluated development choices on held-out training documents rather than random pages. Related pages stay together, which prevents pages from the same letter, notebook, or account group from appearing in both training and validation. We report these held-out results separately from Kaggle’s public leaderboard score because the evaluations cover different pages and Kaggle reports an aggregate public score.

## 4. What we tried

Fine-tuning used rank-16 LoRA with bf16 base weights, an effective batch size of eight, three epochs, and a 1e-4 learning rate unless an experiment specified otherwise. Loss excluded prompt tokens, image tokens, and illegible # reference tokens. We repeated human English labels three times. Images were capped near 1 megapixel, except survey spreads, which used a 2 megapixel budget. The optional 5% loss truncation skipped the highest-loss target tokens within each batch. We tested it because those tokens may include errors in draft labels.

Our default image augmentation included small rotations, contrast and brightness changes, blur, JPEG recompression, and noise. Inference used greedy decoding and a deterministic repetition guard. We tested higher image budgets, catalog metadata, and retries.

On Kade, vision LoRA helped all three matched folds, while training augmentation made a smaller difference. The Dominy vision comparison was nearly flat. Loss truncation helped the draft-label fold score. Table 2 gives the paired results and their limitations.

Several alternatives failed their evaluation gates. Catalog metadata worsened zero-shot macro CER from 0.3189 to 0.3938. Sampling retries and seed voting missed the 0.005 gain threshold. Full-page agreement among Churro, vision-tuned Churro, and Yale LightOnOCR changed none of 18 held-out Dominy outputs. We did not evaluate aligned word voting. Training olmOCR on accounts alone was worse than training it on accounts and surveys together.

## 5. Results

Held-out training-page results and public leaderboard scores answer different questions and are reported separately. Table 1 gives before-and-after results on the same evaluation pages. The comparisons use each collection’s available recipe and checkpoint.

![Figure 2. Before and after fine-tuning on the same held-out pages within each pair. The Kurrent Transcriber comparison uses all 295 human-labeled German pages. Survey and Dominy use mostly machine drafts. Churro’s early German and Dominy values use the reported fold checkpoints, and the two Kurrent Transcriber evaluations ran on different hardware. Table 1 gives the scope of each pair.](writeup/figures/final_category_cer.png)

Table 1. Held-out CER before and after fine-tuning (lower is better).

| Collection and model | Same held-out pages | Before | After | Checkpoint and references |
| --- | --- | ---: | ---: | --- |
| Kade / Churro-3B | 295, four letters | 0.2150 | 0.0872 | Epoch 2–3, all human |
| Kade / Kurrent Transcriber 1B | 295, four letters | 0.0563 | 0.0435 | Epoch 2, all human |
| Survey / Churro-3B | 47, survey_011 | 0.2841 | 0.1090 | Epoch 3, 2 human |
| Dominy / Churro-3B, original release | 36, six groups | 0.4628 | 0.3265 | Best epoch per fold, 2 human |

The Kade values are page-weighted. Kurrent Transcriber’s zero-shot screen ran on Apple MPS and the fine-tuned jobs ran on CUDA. The original Dominy result selects the best epoch on each evaluation fold and is optimistic. Across three original account groups, switching the fine-tuned base from Churro to olmOCR reduced mean CER from 0.2937 to 0.2587 at fixed epoch 3. Every reference in those three groups is a machine draft.

On the November release, two-epoch Churro scored 0.1770 on 18 held-out account pages across groups 1, 2, and 5. Qwen3.8-27B scored 0.1958 at epoch 2 using a mix of two- and three-epoch schedules. Qwen was better on 14 fronts (0.1141 vs. 0.1300) and worse on four backs (0.4817 vs. 0.3416). An offline front/back router reached 0.1647, with the gain concentrated in group 1. Four Churro seeds ranged from 0.177 to 0.242 across the same groups. These folds have only two human references.

Table 2. Effects of individual strategies in our completed comparisons.

| Strategy | Evaluation | CER before and after | Interpretation |
| --- | --- | --- | --- |
| Vision LoRA | Kade, three folds, epoch 3 | 0.0860 to 0.0727 | Improved all three folds at the same learning rate |
| Vision LoRA | Dominy, six original folds, epoch 3 vision run | 0.3265 to 0.3289 | Similar results; control uses its best fold epochs |
| Training augmentation | Kade, three folds, epoch 3 | 0.0690 to 0.0665 | Modest gain, mostly on kade_128 |
| 5% loss truncation | Dominy, three original folds, epoch 3 | 0.2587 to 0.2483 | Draft-label gain; public score stayed at 0.124 |
| Repetition guard | Kade, zero-shot, 295 pages | 0.274 to 0.215 | Reduced repeated lines |
| Larger image budget | Dominy, six original folds | 0.3265 to 0.3247 | Loop cuts rose from two to six |

Public leaderboard scores measure the end-to-end submission on the public subset. Training category adapters on all 619 pages produced 0.138 macro CER, compared with 0.143 for the initial submission. Routing the 36 account pages to olmOCR lowered the public score to 0.129. Later German changes lowered it to 0.124. On the 238-page release, submission 08 scored 0.115 and submission 09 scored 0.143. The two runs differ only in the account route. The larger training set and the changed evaluation release make the jump from 07 to 08 unsuitable as a single-strategy comparison.

Submission 08 used the following command from the recorded checkout at `8b14709`, with the archived config and adapter directories at the paths shown. The data path is local to the machine.

```bash
export BADGER_SCRIBE_DATA=/path/to/badger-scribe-data-1120
python -m finetune.predict --config finetune/configs/churro-3b-bf16.yaml \
  --run-id submission-08 --base kade_letters=runs/pm/configs/fin2-kt1b-all.yaml \
  --adapter kade_letters=runs/finetune/fin2-kt1b-all/best_adapter \
  --adapter survey_notes=runs/finetune/ft12-all-english/best_adapter \
  --adapter dominy_accounts=runs/finetune/fin1-churro-all/best_adapter
```

## 6. Failure analysis

Kurrent Transcriber improved from 0.0439 to 0.0339 on kade_128, but the shorter kade_112 letter still scored 0.0900 after fine-tuning. On training page survey_003_p0005, a survey reading appended text from the left half after reading the right half. On the November account folds, Qwen improved the held-out document dominy_027 from 0.1244 to 0.0586 but worsened dominy_034 from 0.1835 to 0.3458. Most account references are machine drafts, so these differences can reflect errors in the model or the reference. We did not run a controlled word-frequency analysis to separate spelling modernization from other substitutions.

## 7. Borrowed and built

We used the organizers’ metric, transcription conventions, starter LoRA lesson, and released labels. Churro-3B, olmOCR-2-7B, and Kurrent Transcriber 1B supplied base recognizers. We thank the Max Kade Institute Kurrent Transcription Group for the German transcriptions. Our work added document-level folds, target masking, category-specific image budgets, resumable training, a repetition guard, category routing, and submission validation. We also built a read-only operations dashboard and a local interface for comparing page images with transcriptions side by side. The benchmark tables, fold generator, validator, and run-safety tools are reusable.

Codex and Claude Code supported code review, testing, run orchestration, documentation, and research synthesis. Closed models were used only for preparation and never received test images or test prediction text.

## 8. Deployability

We developed in local editors and terminals, using SSH and command-line Python to run training and inference in UW EFabric workspaces. Jobs used NVIDIA A5000 24 GB or A100 40 GB GPUs, one GPU per run. EFabric let us develop in interactive workspaces and run longer jobs on shared GPUs. Resumable jobs and trainable-only checkpoints limited the cost of workspace restarts and storage constraints.

The repository locks the uv environment and pins model revisions. Each run records the repository commit, resolved configuration, fold manifest, seed, peak memory, and wall time. The matched Kade vision comparison used seed 20261004 and commit `b6d7d47`. The Kurrent Transcriber fold runs used seed 20261003, the remapped loader at `8b14709`, and revision `9193906`. The Churro and Qwen bases used revisions `ca2150e` and `3756181`. Prediction loads one base model at a time and can resume from completed pages.

Submission 08 processed all 238 test pages on one A100 in 26.9 minutes, with 8.80 GiB peak reserved memory, no empty outputs, and no closed model.

At the recorded rate, 1,000 similar pages would take roughly 113 minutes on one A100. This is an extrapolation from 238 pages and includes the run’s model-loading time. At that rate, budget about 1.9 GPU-hours at the deployment site’s rate. An operator needs a CUDA host, the pinned adapters and configs, and a directory of images and page IDs. The pipeline writes a checked CSV and can resume after an interruption.

The operations dashboard is a read-only local monitor for EFabric and BadgerBrain jobs, Kaggle submissions, and run state. It cannot start or modify jobs and does not inspect page images, transcription text, or prediction text. The local review interface places an original page beside its candidate transcription so a reviewer can inspect difficult records, especially account books.

## 9. Scaling to unlabelled pages

We have not validated a threshold for accepting any page unread. Cross-model agreement can support triage. A library could rank pages by normalized disagreement between independently trained recognizers, send high-disagreement pages to a reviewer, and audit a sample of low-disagreement pages. Run the recognizers on the same images, retain page IDs and provenance in the review queue, and report error rates by document type before any transcription bypasses review. Our local review queue used drafts from open recognizers as candidates for training-page review. It did not establish a rule for accepting a transcription automatically.

## 10. Limitations and next steps

Our highest-yield follow-up is human review of difficult machine-generated account labels. The earlier review queue contained 34 pages, of which 26 remain eligible for training-page review in the November 20 release. No account label corrections are part of the reported system. Once reviewed, those pages could support separate reporting against human and machine references and a clearer account error analysis.

With more time, we would test survey-spread splitting on matched notebooks and evaluate aligned word voting on held-out account pages. Before adopting a vote, we would measure how often members share the same errors and whether any gain survives leaving out each document. We would also use word-frequency changes to flag possible modernization for human review, using only held-out human references to estimate how often it occurs.

The November survey_011 comparison favored Churro at epoch 2 (0.1268 versus 0.1399 for Qwen). For account books, the difference between fronts and backs and the spread across seeds limit what we can infer from 18 pages.

The submission card links to the recorded code commit. Final release packaging requires the public adapters, predictions, and a tag containing this writeup with the reproduction configuration. Kurrent Transcriber’s weights are marked CC BY-SA 4.0. The recorded experiment log leaves organizer confirmation of eligibility open.

## 11. Team contributions

Ian Gloege led the fine-tuning and inference pipeline, experiments, EFabric automation, validation, compliance checks, First Steps slide content, and report writing.

Rain Sun built the initial gateway pipeline, benchmark framework and first model comparison, first fine-tuning harness, dataset splits, and repository setup, and delivered the First Steps presentation.
