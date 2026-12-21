# DeBERTa Confidence Calibration Report

## Status: calibrated output disabled (no artifact shipped)

The local SciFact DeBERTa verifier continues to return its raw:
- `label` (`SUPPORT`, `CONTRADICT`, or `NEI`),
- `confidence` (maximum softmax score), and
- `probabilities` (per-class softmax scores).

No calibration artifact is shipped or enabled. `CALIBRATION_ENABLED` defaults
to `false`, and calibrated fields are attached only when calibration is
explicitly enabled and a valid calibration artifact with confirmed held-out
provenance exists at `CALIBRATION_ARTIFACT_PATH`.

The Claim Verification page therefore continues to label displayed scores as
uncalibrated softmax scores. If calibration is requested but unavailable, the
page says so explicitly and shows only the raw scores.

## Held-out data audit

The local diagnostic command:

```powershell
.\.venv\Scripts\python.exe -m ml.fit_calibration diagnose
```

performed a split audit without model inference and without computing
performance metrics. Observed local dataset state:

| Local file | Rows | Unique claim IDs | Labels | Notes |
|---|---:|---:|---|---|
| `data/processed/train_processed.csv` | 919 | 809 | SUPPORT 370, NEI 355, CONTRADICT 194 | Labeled claim-document pairs |
| `data/processed/dev_processed.csv` | 339 | 300 | SUPPORT 138, NEI 130, CONTRADICT 71 | Labeled claim-document pairs |
| `data/processed/test_claims_processed.csv` | 300 | 300 | None | Claims only; no gold labels |
| `data/raw/scifact/claims_train.jsonl` | 809 claims | — | Evidence labels present on 505 claims | SciFact train |
| `data/raw/scifact/claims_dev.jsonl` | 300 claims | — | Evidence labels present on 188 claims | SciFact dev |
| `data/raw/scifact/claims_test.jsonl` | 300 claims | — | No evidence labels | SciFact test |

Additional audit observations:
- Processed train and dev claim IDs are disjoint, but **2 normalized claim
  texts** appear in both train and dev.
- The official SciFact test claims have **no labels**, so they cannot be used
  to fit or evaluate calibration.
- `notebooks/04_SciFact_DeBERTa_NLI.ipynb` shows how the shipped
  `artifacts/models/scifact_deberta` checkpoint was produced:
  1. It builds sentence-level NLI examples from **both** `claims_train.jsonl`
     and `claims_dev.jsonl`.
  2. It makes an 80/20 split grouped by normalized claim text using
     `GroupShuffleSplit(test_size=0.20, random_state=42)`.
  3. It saves the checkpoint with the best validation macro-F1 on that 20%
     validation split, and exports that checkpoint (`deberta_sentence_level`).
- Consequently, every labeled claim is either in the checkpoint's training
  subset (~80%) or in the validation split used for checkpoint selection
  (~20%). Neither portion is an untouched held-out calibration set, and the
  shipped dev file contains claims that were in the training subset.
- Fitting temperature scaling on dev or on the model-selection validation
  split would therefore be leaky or selection-biased. The repository's
  cross-validation fold files are derived from the same underlying SciFact
  train/dev claim universe and do not provide an untouched labeled split for
  this checkpoint.

For these reasons the diagnostic report marks
`properly_heldout_dataset_available: false` and
`calibration_metrics: null`: no calibration or performance metrics were
computed or reported from non-held-out data.

## What was implemented

### `ml/calibration.py`

- Artifact schema and loader/validation for temperature scaling
  (`schema_version: 1`, `method: "temperature_scaling"`, one positive finite
  `temperature`, expected model label order
  `["CONTRADICT", "SUPPORT", "NEI"]`, and `fit.heldout_confirmed: true`).
- Atomic artifact writer.
- Status reporting (`get_calibration_status`) that distinguishes disabled,
  missing, unreadable, invalid, and active states.
- Temperature-scaling helpers and probability metrics (NLL, Brier score,
  accuracy, expected calibration error) implemented without fabricating
  values.
- Temperature-fitting math (`fit_temperature_scaling`) that minimizes
  negative log-likelihood and reports before/after metrics for the supplied
  held-out data.

### `ml/fit_calibration.py`

- `diagnose` subcommand: audits local datasets and calibration state.
- `fit` subcommand: fits temperature scaling from a labeled dataset and writes
  an artifact only when:
  - `--confirm-held-out` is explicitly supplied, and
  - optional `--training-data` overlap checking finds zero claim-ID and zero
    normalized-claim-text overlap.
- `--dry-run` reports fitted parameters without writing an artifact.
- Dataset validation requires explicit claim, evidence, and valid label fields.

### Runtime integration

- `ml/deberta_verifier.py` keeps raw `label`, `confidence`, and `probabilities`
  unchanged. When calibration is enabled and a valid artifact exists, it adds:
  - `calibrated_label`
  - `calibrated_confidence`
  - `calibrated_probabilities`
  - `calibration` (`method`, `temperature`, `schema_version`).
- `app/services/verification.py` validates and preserves additive calibrated
  fields alongside raw fields; malformed calibrated values are rejected, and
  relevance-gated `needs_review` passages remain uncalibrated with no invented
  confidence.
- `app/ui/pages/claim_verification.py` displays raw softmax scores and, only
  when present, calibrated confidence with an explicit caveat. It does not
  present calibrated confidence as scientific truth or relevance certainty.

## How to enable calibration later

Calibration should be enabled only after obtaining a genuinely untouched,
claim-level labeled calibration dataset (for example, labels for the official
test claims or a separate annotated sample never used for training or model
selection):

1. Confirm the calibration claims have zero overlap with all training and
   model-selection claims and claim texts.
2. Run a dry run:

   ```powershell
   .\.venv\Scripts\python.exe -m ml.fit_calibration fit `
     --dataset path\to\heldout_calibration.jsonl `
     --training-data path\to\training_claims.jsonl `
     --dry-run --confirm-held-out --json
   ```

3. Review the reported temperature and before/after metrics. These metrics
   describe the supplied calibration split and must not be presented as
   held-out test generalization if the same split was used to fit the
   temperature.
4. Without `--dry-run`, write the artifact to the configured ignored path
   (default `artifacts/calibration/deberta_temperature.json`) and set
   `CALIBRATION_ENABLED=true`. Keep artifacts out of git.
5. Validate the Claim Verification page shows both raw softmax and calibrated
   confidence, and update this report with the real held-out provenance and
   evaluation results.

## Limitations

- Temperature scaling adjusts confidence calibration only. It cannot change
  the predicted label (positive temperature preserves argmax), fix label bias,
  or repair retrieval/relevance errors.
- Calibration is specific to the data distribution it was fit on and may not
  transfer to other domains or passage lengths.
- Passages marked `needs_review` by the relevance gate never reach the
  verifier and receive no calibrated confidence.
- Displayed confidence values remain passage-level model scores and do not
  establish scientific truth, global claim verdicts, or literature consensus.
