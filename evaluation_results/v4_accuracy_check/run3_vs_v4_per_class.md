# v4 vs run 3 on the separate test sets

### Clean test

| Class | n | v4 | run3strict | run3 | change vs v4 (photos) |
|---|---|---|---|---|---|
| Bacterial Leaf Blight | 193 | 97.9 | 97.9 | 97.9 | +0 / +0 |
| Brown Spot | 201 | 96.0 | 96.5 | 96.0 | +1 / +0 |
| Chilli__Anthracnos | 97 | 99.0 | 99.0 | 99.0 | +0 / +0 |
| Chilli__Leaf_Curl_Virus | 319 | 98.1 | 98.1 | 98.4 | +0 / +1 |
| Chilli__Leaf_Spot | 335 | 98.2 | 97.6 | 97.6 | -2 / -2 |
| Chilli__Veinal_Mottle_Virus | 257 | 100.0 | 100.0 | 100.0 | +0 / +0 |
| Chilli___healthy | 288 | 97.9 | 97.2 | 96.9 | -2 / -3 |
| Healthy Rice Leaf | 208 | 99.5 | 99.5 | 99.5 | +0 / +0 |
| Leaf Blast | 194 | 98.5 | 98.5 | 98.5 | +0 / +0 |
| Leaf scald | 194 | 99.5 | 99.5 | 99.5 | +0 / +0 |
| Pepper__bell___Bacterial_spot | 150 | 99.3 | 100.0 | 100.0 | +1 / +1 |
| Pepper__bell___healthy | 222 | 100.0 | 99.5 | 99.5 | -1 / -1 |
| Potato___Early_blight | 150 | 100.0 | 100.0 | 100.0 | +0 / +0 |
| Potato___Late_blight | 150 | 98.7 | 98.7 | 98.7 | +0 / +0 |
| Potato___healthy | 53 | 100.0 | 100.0 | 100.0 | +0 / +0 |
| Sheath Blight | 223 | 99.6 | 99.6 | 99.6 | +0 / +0 |
| Tomato_Bacterial_spot | 319 | 98.4 | 98.4 | 98.4 | +0 / +0 |
| Tomato_Early_blight | 150 | 91.3 | 91.3 | 91.3 | +0 / +0 |
| Tomato_Late_blight | 285 | 97.5 | 97.2 | 97.2 | -1 / -1 |
| Tomato_Leaf_Mold | 143 | 98.6 | 98.6 | 98.6 | +0 / +0 |
| Tomato_Septoria_leaf_spot | 266 | 95.9 | 95.5 | 95.1 | -1 / -2 |
| Tomato_Spider_mites_Two_spotted_spider_mite | 251 | 94.8 | 93.6 | 94.0 | -3 / -2 |
| Tomato__Target_Spot | 211 | 98.1 | 98.1 | 97.6 | +0 / -1 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 481 | 99.0 | 98.8 | 99.0 | -1 / +0 |
| Tomato__Tomato_mosaic_virus | 56 | 98.2 | 98.2 | 98.2 | +0 / +0 |
| Tomato_healthy | 238 | 100.0 | 100.0 | 100.0 | +0 / +0 |
| **overall top-1** | | **98.21** | **98.05** | **98.03** | |
| **macro (balanced)** | | **98.23** | **98.13** | **98.10** | |
| **top-3** | | **99.80** | **99.82** | **99.84** | |

### Phone-style test

| Class | n | v4 | run3strict | run3 | change vs v4 (photos) |
|---|---|---|---|---|---|
| Bacterial Leaf Blight | 80 | 58.8 | 57.5 | 58.8 | -1 / +0 |
| Brown Spot | 80 | 67.5 | 68.8 | 67.5 | +1 / +0 |
| Chilli__Anthracnos | 80 | 80.0 | 80.0 | 82.5 | +0 / +2 |
| Chilli__Leaf_Curl_Virus | 80 | 76.2 | 78.8 | 80.0 | +2 / +3 |
| Chilli__Leaf_Spot | 80 | 63.7 | 60.0 | 57.5 | -3 / -5 |
| Chilli__Veinal_Mottle_Virus | 80 | 95.0 | 95.0 | 95.0 | +0 / +0 |
| Chilli___healthy | 80 | 91.2 | 90.0 | 88.8 | -1 / -2 |
| Healthy Rice Leaf | 80 | 83.8 | 81.2 | 81.2 | -2 / -2 |
| Leaf Blast | 80 | 62.5 | 62.5 | 65.0 | +0 / +2 |
| Leaf scald | 80 | 81.2 | 82.5 | 80.0 | +1 / -1 |
| Pepper__bell___Bacterial_spot | 80 | 78.8 | 78.8 | 78.8 | +0 / +0 |
| Pepper__bell___healthy | 80 | 71.2 | 72.5 | 72.5 | +1 / +1 |
| Potato___Early_blight | 80 | 83.8 | 86.2 | 87.5 | +2 / +3 |
| Potato___Late_blight | 80 | 83.8 | 85.0 | 85.0 | +1 / +1 |
| Potato___healthy | 53 | 88.7 | 88.7 | 88.7 | +0 / +0 |
| Sheath Blight | 80 | 96.2 | 96.2 | 96.2 | +0 / +0 |
| Tomato_Bacterial_spot | 80 | 47.5 | 47.5 | 43.8 | +0 / -3 |
| Tomato_Early_blight | 80 | 65.0 | 67.5 | 70.0 | +2 / +4 |
| Tomato_Late_blight | 80 | 63.7 | 63.7 | 61.3 | +0 / -2 |
| Tomato_Leaf_Mold | 80 | 72.5 | 71.2 | 71.2 | -1 / -1 |
| Tomato_Septoria_leaf_spot | 80 | 68.8 | 70.0 | 70.0 | +1 / +1 |
| Tomato_Spider_mites_Two_spotted_spider_mite | 80 | 66.2 | 63.7 | 61.3 | -2 / -4 |
| Tomato__Target_Spot | 80 | 71.2 | 65.0 | 63.7 | -5 / -6 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 80 | 75.0 | 78.8 | 75.0 | +3 / +0 |
| Tomato__Tomato_mosaic_virus | 56 | 91.1 | 89.3 | 89.3 | -1 / -1 |
| Tomato_healthy | 80 | 68.8 | 71.2 | 72.5 | +2 / +3 |
| **overall top-1** | | **74.72** | **74.72** | **74.37** | |
| **macro (balanced)** | | **75.09** | **75.07** | **74.73** | |
| **top-3** | | **90.14** | **90.29** | **90.14** | |

### Real photos (all, plant given)

| Class | n | v4 | run3strict | run3 | change vs v4 (photos) |
|---|---|---|---|---|---|
| Bacterial Leaf Blight | 89 | 30.3 | 30.3 | 29.2 | +0 / -1 |
| Brown Spot | 93 | 84.9 | 84.9 | 83.9 | +0 / -1 |
| Chilli__Anthracnos | 24 | 25.0 | 25.0 | 25.0 | +0 / +0 |
| Chilli__Leaf_Curl_Virus | 95 | 33.7 | 53.7 | 68.4 | +19 / +33 |
| Chilli__Leaf_Spot | 161 | 85.1 | 82.6 | 80.7 | -4 / -7 |
| Chilli__Veinal_Mottle_Virus | 3 | 0.0 | 0.0 | 0.0 | +0 / +0 |
| Chilli___healthy | 201 | 42.8 | 54.2 | 64.2 | +23 / +43 |
| Healthy Rice Leaf | 288 | 64.6 | 66.7 | 67.7 | +6 / +9 |
| Leaf Blast | 278 | 38.1 | 41.4 | 47.1 | +9 / +25 |
| Leaf scald | 94 | 42.6 | 44.7 | 44.7 | +2 / +2 |
| Pepper__bell___Bacterial_spot | 52 | 86.5 | 88.5 | 86.5 | +1 / +0 |
| Pepper__bell___healthy | 99 | 82.8 | 93.9 | 97.0 | +11 / +14 |
| Potato___Early_blight | 67 | 44.8 | 49.3 | 50.7 | +3 / +4 |
| Potato___Late_blight | 174 | 16.1 | 23.6 | 29.3 | +13 / +23 |
| Potato___healthy | 269 | 94.1 | 97.0 | 97.8 | +8 / +10 |
| Sheath Blight | 188 | 31.9 | 34.0 | 33.5 | +4 / +3 |
| Tomato_Bacterial_spot | 428 | 24.1 | 27.8 | 29.0 | +16 / +21 |
| Tomato_Early_blight | 273 | 28.6 | 37.4 | 48.4 | +24 / +54 |
| Tomato_Late_blight | 233 | 36.5 | 45.1 | 46.8 | +20 / +24 |
| Tomato_Leaf_Mold | 126 | 42.9 | 45.2 | 52.4 | +3 / +12 |
| Tomato_Septoria_leaf_spot | 164 | 29.9 | 32.9 | 37.2 | +5 / +12 |
| Tomato_Spider_mites_Two_spotted_spider_mite | 132 | 22.7 | 31.8 | 44.7 | +12 / +29 |
| Tomato__Target_Spot | 9 | 0.0 | 0.0 | 0.0 | +0 / +0 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 203 | 21.7 | 31.0 | 35.0 | +19 / +27 |
| Tomato__Tomato_mosaic_virus | 284 | 29.2 | 40.8 | 59.9 | +33 / +87 |
| Tomato_healthy | 337 | 16.0 | 27.0 | 41.8 | +37 / +87 |
| **overall top-1** | | **40.72** | **46.77** | **52.41** | |
| **macro (balanced)** | | **40.57** | **45.73** | **50.03** | |
| **top-3** | | **71.38** | **77.54** | **81.81** | |

### Real photos (balanced 50, plant given)

| Class | n | v4 | run3strict | run3 | change vs v4 (photos) |
|---|---|---|---|---|---|
| Bacterial Leaf Blight | 50 | 30.0 | 30.0 | 30.0 | +0 / +0 |
| Brown Spot | 50 | 84.0 | 84.0 | 84.0 | +0 / +0 |
| Chilli__Anthracnos | 24 | 25.0 | 25.0 | 25.0 | +0 / +0 |
| Chilli__Leaf_Curl_Virus | 50 | 38.0 | 60.0 | 72.0 | +11 / +17 |
| Chilli__Leaf_Spot | 50 | 88.0 | 86.0 | 84.0 | -1 / -2 |
| Chilli__Veinal_Mottle_Virus | 3 | 0.0 | 0.0 | 0.0 | +0 / +0 |
| Chilli___healthy | 50 | 46.0 | 56.0 | 66.0 | +5 / +10 |
| Healthy Rice Leaf | 50 | 62.0 | 64.0 | 66.0 | +1 / +2 |
| Leaf Blast | 50 | 34.0 | 40.0 | 52.0 | +3 / +9 |
| Leaf scald | 50 | 30.0 | 30.0 | 32.0 | +0 / +1 |
| Pepper__bell___Bacterial_spot | 50 | 88.0 | 90.0 | 88.0 | +1 / +0 |
| Pepper__bell___healthy | 50 | 84.0 | 92.0 | 96.0 | +4 / +6 |
| Potato___Early_blight | 50 | 42.0 | 46.0 | 46.0 | +2 / +2 |
| Potato___Late_blight | 50 | 24.0 | 32.0 | 42.0 | +4 / +9 |
| Potato___healthy | 50 | 98.0 | 98.0 | 98.0 | +0 / +0 |
| Sheath Blight | 50 | 36.0 | 38.0 | 38.0 | +1 / +1 |
| Tomato_Bacterial_spot | 50 | 22.0 | 26.0 | 26.0 | +2 / +2 |
| Tomato_Early_blight | 50 | 24.0 | 28.0 | 42.0 | +2 / +9 |
| Tomato_Late_blight | 50 | 44.0 | 46.0 | 48.0 | +1 / +2 |
| Tomato_Leaf_Mold | 50 | 56.0 | 58.0 | 58.0 | +1 / +1 |
| Tomato_Septoria_leaf_spot | 50 | 38.0 | 42.0 | 46.0 | +2 / +4 |
| Tomato_Spider_mites_Two_spotted_spider_mite | 50 | 24.0 | 34.0 | 32.0 | +5 / +4 |
| Tomato__Target_Spot | 9 | 0.0 | 0.0 | 0.0 | +0 / +0 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 50 | 14.0 | 26.0 | 30.0 | +6 / +8 |
| Tomato__Tomato_mosaic_virus | 50 | 36.0 | 46.0 | 60.0 | +5 / +12 |
| Tomato_healthy | 50 | 18.0 | 38.0 | 56.0 | +10 / +19 |
| **overall top-1** | | **45.19** | **50.67** | **54.97** | |
| **macro (balanced)** | | **41.73** | **46.73** | **50.65** | |
| **top-3** | | **75.38** | **78.84** | **81.28** | |
