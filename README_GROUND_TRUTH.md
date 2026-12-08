# Medicine Spoilage Detector — repository facts and evaluation

This supplemental file preserves the existing `README.md` and adds implementation and evaluation details supported by the current source tree.

## What is implemented

The Gradio app accepts multiple photos for one medicine and uses an external vision-language model for OCR and structured analysis. `src/engine.py` preprocesses images, sends one OCR request, then runs four structured prompts concurrently through the Modal endpoint. Python helper functions derive additional date, bacteria-growth, color, and expiry visualizations from model-extracted values. The Modal service in `backend.py` is configured for `openbmb/MiniCPM-V-2_6-int4` through vLLM on an L4 GPU.

The UI and inference endpoint are separate components. `app.py` calls the endpoint URL defined in `src/engine.py`; set `MODAL_ENDPOINT_URL` to override the default when deploying another endpoint. The repository does not include medicine-image labels or a held-out evaluation dataset.

## Accuracy and safety

There is no established model accuracy, precision, recall, or F1 score for this project. The app's spoilage-level and bacteria-growth numbers are generated assessments/estimates, not calibrated probabilities or laboratory measurements. A visual model cannot confirm a medicine's chemical condition, safety, potency, or contamination. Do not rely on the app to decide whether to consume or dispense a medicine; consult a pharmacist or manufacturer.

The existing `tests/test_endpoint.py` sends an image and prompt to the remote endpoint. It is an integration request, not a local predictive-quality test. The synthetic image used by that test is not a labeled benchmark.

## Ground-truth metrics utility

`eval/metrics.py` computes accuracy, per-class precision/recall/F1/support, and a confusion matrix from a CSV of independently reviewed labels and model predictions:

```csv
true_label,predicted_label
safe,safe
spoiled,safe
spoiled,spoiled
```

Run it from the repository root:

```bash
python -m eval.metrics path/to/labeled_predictions.csv
```

The file must contain `true_label` and `predicted_label` columns and at least one row. The metric utility validates inputs and does not create labels or call the VLM. Use a held-out, expert-reviewed sample with product/batch separation where possible; only then should the resulting metrics be attributed to the system.

The added offline tests check metric calculations and reject invalid inputs:

```bash
python -m unittest tests.test_metrics
```

The test labels are hand-constructed fixtures, not a medicine-detector score.
