"""Download the dataset (CC BY 4.0, Masoud Nickparvar, Kaggle) into ./data. No credentials are stored here.
You need your own free Kaggle account. Either set KAGGLE_USERNAME/KAGGLE_KEY (or use kaggle.json),
or download the zip by hand from
  https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
and unzip so that data/Training and data/Testing exist.
We used Version 2 (1,400 training and 400 test images per class, 7,200 in total)."""
import os
import shutil

import kagglehub

src = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
os.makedirs("data", exist_ok=True)
for split in ["Training", "Testing"]:
    shutil.copytree(os.path.join(src, split), os.path.join("data", split), dirs_exist_ok=True)
for split in ["Training", "Testing"]:
    for c in sorted(os.listdir(os.path.join("data", split))):
        print(split, c, len(os.listdir(os.path.join("data", split, c))))
print("Expected for Version 2: 1400 per class in Training, 400 per class in Testing.")
