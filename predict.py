"""
predict.py - calculator for the NHANES liver fibrosis project.

Run it with:   python3 predict.py
It needs the nhanes_data folder that project.py downloaded.
"""

import os
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = "nhanes_data"
FILES = ["LUX_J.xpt", "BIOPRO_J.xpt", "CBC_J.xpt", "DEMO_J.xpt", "BMX_J.xpt"]

STIFFNESS = "LUXSMED"
EXAM_DONE = "LUAXSTAT"
FEATURES = ["LBXSATSI", "LBXSASSI", "LBXSAL", "LBXSTB", "LBXPLTSI", "RIDAGEYR", "RIAGENDR", "BMXBMI"]

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

def read_data():
    """Load the five files, or stop with an Arabic message."""
    if not os.path.isdir(FOLDER):
        sys.exit(
            "\nمش لاقي فولدر nhanes_data.\n"
            "شغّل الأول:  python3 project.py\n"
            "وبعدها ارجع شغّل:  python3 predict.py\n"
        )
    missing = [f for f in FILES if not os.path.exists(os.path.join(FOLDER, f))]
    if missing:
        sys.exit(
            f"\nناقص ملفات في فولدر {FOLDER}: {', '.join(missing)}\n"
            "شغّل الأول:  python3 project.py\n"
            "وبعدها ارجع شغّل:  python3 predict.py\n"
        )
    try:
        frames = [pd.read_sas(os.path.join(FOLDER, f), format="xport") for f in FILES]
    except Exception as error:
        sys.exit(f"\nحصلت مشكلة في قراءة الملفات ({error}).\nشغّل project.py تاني وهيتحملوا من جديد.\n")
    for df in frames:
        df.columns = [c.decode() if isinstance(c, bytes) else c for c in df.columns]
    return frames

def build_training_data(frames):
    """Same merge and filters as project.py."""
    lux, bio, cbc, demo, bmx = frames
    data = lux[["SEQN", EXAM_DONE, STIFFNESS]].merge(
        bio[["SEQN", "LBXSATSI", "LBXSASSI", "LBXSAL", "LBXSTB"]], on="SEQN", how="inner"
    )
    data = data.merge(cbc[["SEQN", "LBXPLTSI"]], on="SEQN", how="inner")
    data = data.merge(demo[["SEQN", "RIDAGEYR", "RIAGENDR"]], on="SEQN", how="inner")
    data = data.merge(bmx[["SEQN", "BMXBMI"]], on="SEQN", how="inner")
    data = data[data[EXAM_DONE] == 1]
    data = data[data[STIFFNESS].notna()]
    data = data[data["RIDAGEYR"] >= 18]
    data = data.dropna(subset=FEATURES + [STIFFNESS])
    data = data[data["LBXSATSI"] > 0]
    return data[FEATURES], (data[STIFFNESS] >= 8.0).astype(int)

def ask_number(question, minimum=0.0):
    """Ask until the answer is a number. Returns a float."""
    while True:
        answer = input(question).strip().translate(ARABIC_DIGITS).replace(",", "")
        try:
            value = float(answer)
        except ValueError:
            print("  معلش، اكتب رقم بس. حاول تاني.")
            continue
        if value <= minimum:
            print(f"  لازم يكون الرقم أكبر من {minimum:g}. حاول تاني.")
            continue
        return value

def ask_sex():
    while True:
        answer = input("النوع (1 = ولد، 2 = بنت): ").strip().translate(ARABIC_DIGITS)
        if answer in ("1", "2"):
            return float(answer)
        print("  اكتب 1 للولد أو 2 للبنت.")

def main():
    print("بقرأ البيانات... (ثانية واحدة)")

    frames = read_data()
    X, y = build_training_data(frames)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    print(f"اتدرب على {len(X)} شخص.\n")

    print("هناخد منك شوية بيانات وهقولك نسبة احتمال التليف.\n")
    age = ask_number("العمر بالسنين: ")
    sex = ask_sex()
    height = ask_number("الطول بالسنتيمتر: ")
    if height < 3:
        height = height * 100
    weight = ask_number("الوزن بالكيلو: ")
    alt = ask_number("ALT (U/L): ")
    ast = ask_number("AST (U/L): ")
    albumin = ask_number("الألبيومين (g/dL): ")
    bilirubin = ask_number("البيليروبين (mg/dL): ")
    platelets = ask_number("الصفايح الدموية بالألف (يعني 150 معناها 150 ألف): ")

    bmi = weight / (height / 100) ** 2
    person = pd.DataFrame([{
        "LBXSATSI": alt,
        "LBXSASSI": ast,
        "LBXSAL": albumin,
        "LBXSTB": bilirubin,
        "LBXPLTSI": platelets,
        "RIDAGEYR": age,
        "RIAGENDR": sex,
        "BMXBMI": bmi,
    }])[FEATURES]

    probability = model.predict_proba(person)[0][1]
    percent = round(probability * 100)

    fib4 = (age * ast) / (platelets * np.sqrt(alt))

    print(f"\nالـ BMI بتاعك: {bmi:.1f}")
    print(f"FIB-4 بتاعك: {fib4:.2f}")
    print(f"نسبة احتمال وجود تليف (8 كيلو باسكال أو أكتر): {percent}%")
    if probability >= 0.5:
        print("الاحتمال ده عالي نسبيًا. الأفضل تروح لدكتور باطنة أو كبد، "
              "وتعمل متابعة وتحاليل تاني.")
    elif probability >= 0.25:
        print("الاحتمال مش عالي، بس فيه حاجات في التحاليل محتاجة تتطمن عليها. "
              "الأفضل تسأل دكتور.")
    else:
        print("الاحتمال ده قليل.")
    print("\nخد بالك: ده تقدير إحصائي مبني على بيانات NHANES، "
          "ومش تشخيص طبي ولا بديل عن الدكتور.")

if __name__ == "__main__":
    main()
