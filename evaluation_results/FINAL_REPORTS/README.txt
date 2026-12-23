FINAL_REPORTS: what each file is

index.html                 the page with everything (open it in a browser); it starts with "Current app (Dec 23)":
                           v4 + plant-first + field add-on, recomputed by Codes/app_now_eval.py
../v4_accuracy_check/      final accuracy check: test_data.html, real_world.html (current app, v4 vs run 3;
                           run 3 not used, not cleared: licence), per-class tables
charts/                    every chart as a PNG, for the written report:
  accuracy_by_test_set.png
  macro_f1_by_test_set.png
  per_crop_accuracy_normal_test.png
  per_crop_accuracy_phone_style.png
  training_curves_run1.png
  training_curves_run2.png
  training_curves_v1.png
  training_curves_v2.png
  training_curves_v3.png
<version>/<test set>/<model>/   evaluate.py output per version (v1 v2 v3 run1 run2) and test set
  (normal_test, phone_style, plantdoc): test_report.txt, test_confusion_matrix.png / .csv
run2/gallery/              photo gallery of run 2 on every test photo (gallery_run2.html) and picture sheets
app_checks/                the backend's own evaluate_model.py results
preprocessing_test/        the photo-editing test (report.txt, results.json)
realworld_comparisons/     the v3-vs-run comparisons (report.txt per run) and per-class tables
run_evaluations.sh         the commands that produced the per-version results
*.log                      output of those commands
