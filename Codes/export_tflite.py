"""Convert a Keras model (.keras/.h5) to the .tflite file the backend loads.

train.py already does this for you. Use this for older models, e.g.:

    python Codes/export_tflite.py models/urban_agri_care_finetuned.keras models/export/disease_classifier.tflite

Augmentation layers (in K-Hai's older models) are removed, and the .tflite
output is checked against the Keras model before the script finishes.
"""
import argparse
from pathlib import Path

import model_io

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("keras_model")
ap.add_argument("tflite_out")
args = ap.parse_args()

info = model_io.export_tflite(model_io.load_keras(args.keras_model), Path(args.tflite_out))
print(f"Saved {info['path']} ({info['kb']} KB). Checked with {info['runtime']}: "
      f"max difference from Keras {info['max_diff']:.1e}")
