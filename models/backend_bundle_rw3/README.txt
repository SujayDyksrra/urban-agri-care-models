Backend model bundle

gate ON: threshold 0.6, test false reject 1.68%, false accept 0.34%
open-set ON: keep 0.99, test leaves flagged 1.12%, other_leaves_heldout caught 20.22%, negatives caught 79.00%
not-sure threshold 0.45 (<= 3% of validation photos below it)

Run 3 note (23 Dec 2026)
Disease model: run 3 SWA 40%: 0.6*v4 + 0.4*mean(epochs 5,7,9,11,12) of models/runs/disease_rw3_20261223-1749 (final_swa40/).
disease_classifier.tflite has two outputs: probabilities [1,26] and the 1280 pooled features.
sha256: 9b66ca67b3117238957e7079dc84df0778c756b72f0a645b34cbefe386ecd7fa
The app's field head (models/field_head.npz) is keyed to the disease model's sha256 and was trained on v4's
features: it must be retrained for this tflite before it is used, otherwise the head is skipped or wrong.
Test-set results: evaluation_results/v4_accuracy_check/run3_vs_v4_per_class.md
