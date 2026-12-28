"""
Liver fibrosis from routine blood tests - NHANES 2017-2018 starter.

Run it with:   python3 project.py

What it does:
  1. downloads 5 public NHANES files (about 7 MB) into ./nhanes_data
  2. merges them on the person ID (SEQN)
  3. keeps adults with a valid liver stiffness measurement and complete labs
  4. prints how well FIB-4 and a simple logistic regression predict
     liver stiffness >= 8 kPa (clinically significant fibrosis)
"""

import os
import sys
import urllib.request

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
except ImportError:
    sys.exit("scikit-learn is not installed. Run this first:  pip install scikit-learn")

FOLDER = "nhanes_data"

URLS = {
    "LUX_J.xpt": [
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/LUX_J.xpt",
        "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/LUX_J.XPT",
    ],
    "BIOPRO_J.xpt": [
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.xpt",
        "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/BIOPRO_J.XPT",
    ],
    "CBC_J.xpt": [
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.xpt",
        "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/CBC_J.XPT",
    ],
    "DEMO_J.xpt": [
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt",
        "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT",
    ],
    "BMX_J.xpt": [
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt",
        "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/BMX_J.XPT",
    ],
}

STIFFNESS = "LUXSMED"
EXAM_DONE = "LUAXSTAT"
ALT = "LBXSATSI"
AST = "LBXSASSI"
ALBUMIN = "LBXSAL"
BILIRUBIN = "LBXSTB"
PLATELETS = "LBXPLTSI"
AGE = "RIDAGEYR"
SEX = "RIAGENDR"
BMI = "BMXBMI"

def download(name):
    path = os.path.join(FOLDER, name)
    if os.path.exists(path) and os.path.getsize(path) > 50000:
        print(f"  already downloaded: {name}")
        return path
    for url in URLS[name]:
        print(f"  downloading {name} ...")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
        except Exception as error:
            print(f"    could not get it from {url} ({error})")
            continue
        if not data.startswith(b"HEADER RECORD"):
            print("    that address returned a web page, not the data file")
            continue
        with open(path, "wb") as handle:
            handle.write(data)
        return path
    sys.exit(
        f"\nCould not download {name}.\n"
        f"Check that you are online, then run the script again.\n"
        f"If it keeps failing, open one of these in a browser and save it into {FOLDER}/:\n"
        + "\n".join("  " + u for u in URLS[name])
    )

def load(name, needed):
    df = pd.read_sas(download(name), format="xport")
    df.columns = [c.decode() if isinstance(c, bytes) else c for c in df.columns]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(
            f"{name} does not contain {missing}.\n"
            f"Columns that are in this file: {sorted(df.columns)}"
        )
    return df[needed]

def auc_of(model, X, y):
    probability = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(y, probability)

def main():
    print("Step 1: getting the data")
    os.makedirs(FOLDER, exist_ok=True)
    lux = load("LUX_J.xpt", ["SEQN", EXAM_DONE, STIFFNESS])
    bio = load("BIOPRO_J.xpt", ["SEQN", ALT, AST, ALBUMIN, BILIRUBIN])
    cbc = load("CBC_J.xpt", ["SEQN", PLATELETS])
    demo = load("DEMO_J.xpt", ["SEQN", AGE, SEX])
    bmx = load("BMX_J.xpt", ["SEQN", BMI])
    print(f"  the exam file has {len(lux)} rows")

    print("\nStep 2: merging on SEQN")
    data = lux.merge(bio, on="SEQN", how="inner")
    data = data.merge(cbc, on="SEQN", how="inner")
    data = data.merge(demo, on="SEQN", how="inner")
    data = data.merge(bmx, on="SEQN", how="inner")
    print(f"  {len(data)} rows after the merge")

    print("\nStep 3: keeping usable rows")
    data = data[data[EXAM_DONE] == 1]
    data = data[data[STIFFNESS].notna()]
    data = data[data[AGE] >= 18]
    labs = [ALT, AST, ALBUMIN, BILIRUBIN, PLATELETS]
    data = data.dropna(subset=labs + [AGE, SEX, BMI, STIFFNESS])
    data = data[data[ALT] > 0]
    print(f"  FINAL ROW COUNT: {len(data)} people")

    label = (data[STIFFNESS] >= 8.0).astype(int)
    print(f"  of these, {int(label.sum())} have stiffness >= 8 kPa "
          f"({100 * label.mean():.1f}%)")

    print("\nStep 4: FIB-4 and a simple model")
    data = data.assign(
        FIB4=(data[AGE] * data[AST]) / (data[PLATELETS] * np.sqrt(data[ALT]))
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    auc_fib4 = auc_of(model, data[["FIB4"]], label)
    auc_labs = auc_of(model, data[labs], label)
    auc_all = auc_of(model, data[labs + [AGE, SEX, BMI]], label)

    print(f"  FIB-4 alone:                    AUC {auc_fib4:.3f}")
    print(f"  blood tests only:               AUC {auc_labs:.3f}")
    print(f"  blood tests + age + sex + BMI:  AUC {auc_all:.3f}")
    print("\n  (AUC 0.5 = coin flip, 1.0 = perfect)")
    print(f"  median FIB-4 in this group: {data['FIB4'].median():.2f}")

    print("\nDone. Next things to try: change the label to 12.0 kPa, "
          "or drop BMI, and watch the AUC.")

if __name__ == "__main__":
    main()
