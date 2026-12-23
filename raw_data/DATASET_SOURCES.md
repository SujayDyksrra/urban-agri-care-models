# Dataset sources (downloaded zip files)

Written 21 Dec 2026, just before these seven zip files were deleted from `~/Downloads` to free disk space (owner's decision).
Nothing in the project reads the zips. Training, testing and the app use `~/UrbanAgriCare_local/Datasets_v3`.
The extracted raw photos are still in `raw_data/DATASET/`, so `python Codes/prepare_datasets.py --raw raw_data/DATASET` can rebuild the dataset without them.
To get an original download again, use the links below.

"Photos in Datasets_v3" counts the rows in `~/UrbanAgriCare_local/Datasets_v3/split_manifest.csv` (column `source_dataset`) after cleaning, de-duplication and the train/valid/test split.

| Zip file (in ~/Downloads) | Size | What it is | Where to get it again | Photos in Datasets_v3 |
|---|---|---|---|---|
| `Rice Leaf Disease Classification Dataset.zip` | 8.67 GB | Mendeley Data **zfwkkdj6dk v2**, Rice Leaf Disease Classification Dataset (CC BY 4.0). Rice: Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast, Leaf scald, Sheath Blight | https://data.mendeley.com/datasets/zfwkkdj6dk/2 | 7,219 |
| `Chili Leaf Disease Dataset Annotated Smartphone Im.zip` | 3.25 GB | Chilli leaf photos from Mendeley Data. Most likely **wzc6r6w5w5 v3**, Chili Leaf Disease Dataset (Bangladesh) (CC BY 4.0): anthracnose, leaf curl, Cercospora, fresh leaf. The match is by name only, so check the page before relying on it. | https://data.mendeley.com/datasets/wzc6r6w5w5/3 | 1,515 |
| `Potato Leaf Disease Dataset in Uncontrolled Environment.zip` | 0.75 GB | Mendeley Data **ptz377bwb8 v1**, Potato Leaf Disease Dataset in Uncontrolled Environment (CC BY 4.0). Only Potato___healthy was used. | https://data.mendeley.com/datasets/ptz377bwb8/1 | 200 |
| `archive.zip` | 1.06 GB | Kaggle **Rice_Leaf_AUG** (folders Leaf, Healthy, Brown, Bacterial, Sheath). Licence not recorded. | No URL recorded: search "Rice_Leaf_AUG" on kaggle.com | 867 |
| `archive (1).zip` | 2.42 GB | Kaggle **Chilli Plant Diseases Dataset** (6,755 entries under `Chilli/`). Licence not recorded. | No URL recorded: search "Chilli Plant Diseases Dataset" on kaggle.com | 4,648 |
| `Cercospora_Leaf_Spot.zip` (deleted 21 Dec 2026) | 0.51 GB | Mendeley Data **tm3v4zmh7c v1**, chilli Cercospora leaf spot (CC BY 4.0); 1,899 entries. Photos went into **Chilli__Leaf_Spot** (1,898 extra photos per `extra/STATUS.txt`). | https://data.mendeley.com/datasets/tm3v4zmh7c/1 | 3,265 for tm3v4zmh7c in total, both zips together |
| `Curl_Virus.zip` (deleted 21 Dec 2026) | 0.30 GB | Mendeley Data **tm3v4zmh7c v1**, chilli leaf curl virus (CC BY 4.0); 1,591 entries. Photos went into **Chilli__Leaf_Curl_Virus** (1,590 extra photos per `extra/STATUS.txt`). | https://data.mendeley.com/datasets/tm3v4zmh7c/1 | (counted in the row above) |

The other source in Datasets_v3 was not part of these zips:
- PlantVillage (Hughes and Salathé 2015, arXiv:1511.08060): 20,624 photos. https://github.com/spMohanty/PlantVillage-Dataset (raw copy in `raw_data/DATASET/archive/`).

Sources: `Codes/dataset_sources.json`, `raw_data/README.md`, `raw_data/DATASET/extra/STATUS.txt`.

## Real-world test and run 3 field photos (23 Dec 2026)

These are not in Datasets_v3. They live in `~/UrbanAgriCare_local/realworld/` (test: `field_test/`, run 3 training pool: `field_train/`).
Every photo's source, licence and label evidence is in `evaluation_results/v4_accuracy_check/field_manifest.csv` (test) and
`run3_trainpool.csv` (training). Collection scripts: `Codes/rw_collect.py`, `rw_bdtomato_zip.py`, `rw_bdchilli_zip.py`, `rw_assemble.py`, `rw_trainpool.py`.

| Zip file (in ~/Downloads) | Size | What it is | Where to get it again | Used for |
|---|---|---|---|---|
| `Tomato leaf diseases.zip` (deleted 23 Dec 2026 after extraction) | 0.37 GB | Mendeley Data **93h9p62kg4 v1**, Tomato leaf diseases (CC BY 4.0), field photos from Khagan/Charabag, Bangladesh, iPhone 11; 2,627 files, matching the Mendeley file list | https://data.mendeley.com/datasets/93h9p62kg4/1 | Spider mites, YLCV, bacterial spot, early/late blight, leaf mold, healthy: split by shooting session into test (597 kept after dedupe) and run 3 training (583) |
| `Anthracnose.zip`, `Cercospora Leaf Spot.zip` (deleted 23 Dec 2026) | 0.45 + 0.88 GB | Mendeley Data **wzc6r6w5w5 v3** (sha256 checked) | https://data.mendeley.com/datasets/wzc6r6w5w5/3 | Not used: this dataset is already in Datasets_v3 (files `mdl_wzc6r6w5w5_*`), so it cannot test the model fairly. Extracted copies kept aside in `realworld/_not_independent/` |

The other real-world sources were downloaded straight from Hugging Face, Zenodo, figshare and the web (no zip kept): see the `credit` column of `field_manifest.csv`.
