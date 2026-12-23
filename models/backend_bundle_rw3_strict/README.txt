Backend model bundle

gate ON: threshold 0.6, test false reject 1.68%, false accept 0.34%
open-set ON: keep 0.99, test leaves flagged 1.28%, other_leaves_heldout caught 22.56%, negatives caught 76.97%
not-sure threshold 0.50 (<= 3% of validation photos below it)

Run 3 note (23 Dec 2026)
Disease model: run 3 strict: 0.8*v4 + 0.2*mean(epochs 11,12) of models/runs/disease_rw3_20261223-1749 (final_strict/).
disease_classifier.tflite has two outputs: probabilities [1,26] and the 1280 pooled features.
sha256: 73faf38bdee1580489b46df84fbc0b5a3698e376a4f6c79ff2e96b456f556378
The app's field head (models/field_head.npz) is keyed to the disease model's sha256 and was trained on v4's
features: it must be retrained for this tflite before it is used, otherwise the head is skipped or wrong.
Test-set results: evaluation_results/v4_accuracy_check/run3_vs_v4_per_class.md

LICENCE WARNING (23 Dec 2026): NOT cleared for use as it stands. 2,028 of run 3's 3,980 field training photos
(and 359 of 728 validation photos) are from PlantWild, licensed CC BY-NC-ND 4.0 (evaluation only in the manifest).
Retrain without PlantWild before any use. v4 (backend_bundle_rw2) stays the app model.
