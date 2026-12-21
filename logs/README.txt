Logs of the Urban Agri-Care model work, by stage (moved here from the project folder on 22 Dec 2026; nothing deleted).
The pipeline scripts in Codes/pipeline/ now write their logs into these folders.

01_dataset/                  building and checking the datasets
  prepare.log                  Datasets v2 build (cleaning, de-duplication, splits)
  check_dataset.log            v2 dataset check (READY / problems)
  build_v3.log, check_dataset_v3.log   Datasets_v3 build (+ Mendeley rice) and its check
  smoke*.log                   quick pipeline smoke tests before the overnight run

02_v2_v3_training/           v2 and v3 models (13-14 Dec 2026)
  train_disease.log, train_crop.log, train_gate.log      v2 disease / crop / leaf-gate training
  train_disease_v3.log, train_gate_v3.log                v3 training
  evaluate_disease.log, evaluate_crop.log, compare_v3.log   test-set scores and the v2-vs-v3 comparison
  threshold*.log, openset*.log                           not-sure threshold and open-set check for v2 / v3
  gallery*.log, morning_report.log                       test-photo gallery and summary report
  overnight_status.txt                                   one-line status of every overnight step

03_realworld_run1_run2/      real-world (phone photo) fine-tuning, 21-22 Dec 2026
  realworld_prepare.log        phone-style photos, leaf masks and backgrounds
  realworld_train.log          run 1 (first part), realworld_train_resume.log: run 1 resumed to the end
  realworld_train_run2.log     run 2 (the model now in the app, v4-realworld)
  realworld_compare*.log       v3 vs run 1 / run 2 on clean, phone-style and PlantDoc photos
  per_class_*.log              26-class tables, preprocess_test.log: the photo-editing test
  openset_rw*.log, threshold_rw*.log   open-set check and not-sure threshold for run 1 / run 2
  chain_run*.log               the step-by-step chains that ran the above
  gate_rw_attempt1_train.log, gate_rw_attempt2_train.log   leaf-gate fine-tune attempts (neither installed:
                               both let too many non-leaves / other plants through; see FINAL_REPORTS)
  realworld_run.log, realworld_status.txt   status of the real-world pipeline

04_app_bundles/              building the app's model bundles (backend_bundle_rw1 / rw2)
  build_decision_rw*.log, bundle_rw*.log

Evaluation results (reports, charts, confusion matrices) are in evaluation_results/FINAL_REPORTS/ (open index.html).
