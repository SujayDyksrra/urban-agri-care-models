# Accuracy check: v4 (run 2, the app's model)

| photo set | photos | model top-1 | top-3 | macro F1 | app answered | right of answered | wrong (of all) |
|---|---|---|---|---|---|---|---|
| Normal test | 5634 | 98.2% | 99.8% | 0.982 | 77.8% | 99.8% | 0.2% |
| Normal test without near-copies | 5289 | 98.2% | 99.8% | 0.982 | 77.8% | 99.8% | 0.2% |
| Phone-style test | 2029 | 74.7% | 90.1% | 0.747 | 24.2% | 98.0% | 0.5% |
| Real field photos | 4364 | 23.5% | 46.6% | 0.211 | 11.1% | 47.2% | 5.9% |
| PlantDoc (all; model alone; app field head trained on it) | 1049 | 13.3% | 32.3% | 0.155 | 8.5% | 4.5% | 8.1% |

Per class: per_class.csv. Pages: test_data.html, real_world.html.
