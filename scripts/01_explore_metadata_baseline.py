"""Report: 'image size alone predicts the class'. CPU only, about 1 minute.
Outputs: results/image_index.csv, results/metadata_baseline.json"""
import json
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from common import CLASSES, base_parser, index_dataset

args = base_parser(__doc__).parse_args()
df = index_dataset(args.data_root)
sizes = []
for p in df.path:
    with Image.open(p) as im:
        sizes.append((im.size[0], im.size[1], im.mode))
df[["width", "height", "mode"]] = pd.DataFrame(sizes)
df.drop(columns="path").to_csv(f"{args.results}/image_index.csv", index=False)

print(df.groupby(["split", "class"]).size())
for (split, c), g in df.groupby(["split", "class"]):
    top = g.groupby(["width", "height"]).size().sort_values(ascending=False).head(3)
    print(split, c, "distinct sizes:", g.groupby(["width", "height"]).ngroups, "| top:", dict(top))

df["aspect"] = df.width / df.height
df["area"] = df.width * df.height
df["is512"] = ((df.width == 512) & (df.height == 512)).astype(int)
feats = ["width", "height", "aspect", "area", "is512"]
tr, te = df[df.split == "Training"], df[df.split == "Testing"]
clf = HistGradientBoostingClassifier(random_state=0).fit(tr[feats], tr["class"])
pred = clf.predict(te[feats])
acc = accuracy_score(te["class"], pred)
cm = confusion_matrix(te["class"], pred, labels=CLASSES)
print("Metadata-only accuracy:", acc, "(chance = 0.25)")
print(CLASSES)
print(cm)
json.dump({"accuracy": acc, "labels": CLASSES, "confusion_matrix_rows_true": cm.tolist(),
           "features": feats}, open(f"{args.results}/metadata_baseline.json", "w"), indent=1)
