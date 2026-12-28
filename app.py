"""
app.py - HepatoScan web app.

Run it with:   python3 -m streamlit run app.py
It needs the nhanes_data folder that project.py downloaded.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="HepatoScan", page_icon="🩺", layout="centered")

FOLDER = "nhanes_data"
FILES = ["LUX_J.xpt", "BIOPRO_J.xpt", "CBC_J.xpt", "DEMO_J.xpt", "BMX_J.xpt"]
FEATURES = ["LBXSATSI", "LBXSASSI", "LBXSAL", "LBXSTB", "LBXPLTSI", "RIDAGEYR", "RIAGENDR", "BMXBMI"]

st.markdown(
    """
    <style>
      .stApp { direction: rtl; }
      [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p,
      [data-testid="stCaptionContainer"], [data-testid="stMetricLabel"] {
        text-align: right; direction: rtl;
      }
      [data-testid="stNumberInput"] input { direction: ltr; text-align: left; }
      h1 { text-align: center; }
      .stButton > button { font-size: 18px; padding: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_model():
    """Read the five files, merge, fit once, and keep the model in memory."""
    missing = [f for f in FILES if not os.path.exists(os.path.join(FOLDER, f))]
    if not os.path.isdir(FOLDER) or missing:
        return None, "missing"

    try:
        frames = {}
        for name in FILES:
            df = pd.read_sas(os.path.join(FOLDER, name), format="xport")
            df.columns = [c.decode() if isinstance(c, bytes) else c for c in df.columns]
            frames[name] = df
    except Exception:
        return None, "broken"

    data = frames["LUX_J.xpt"][["SEQN", "LUAXSTAT", "LUXSMED"]].merge(
        frames["BIOPRO_J.xpt"][["SEQN", "LBXSATSI", "LBXSASSI", "LBXSAL", "LBXSTB"]],
        on="SEQN", how="inner",
    )
    data = data.merge(frames["CBC_J.xpt"][["SEQN", "LBXPLTSI"]], on="SEQN", how="inner")
    data = data.merge(frames["DEMO_J.xpt"][["SEQN", "RIDAGEYR", "RIAGENDR"]], on="SEQN", how="inner")
    data = data.merge(frames["BMX_J.xpt"][["SEQN", "BMXBMI"]], on="SEQN", how="inner")
    data = data[data["LUAXSTAT"] == 1]
    data = data[data["LUXSMED"].notna()]
    data = data[data["RIDAGEYR"] >= 18]
    data = data.dropna(subset=FEATURES + ["LUXSMED"])
    data = data[data["LBXSATSI"] > 0]

    X = data[FEATURES]
    y = (data["LUXSMED"] >= 8.0).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    return model, len(X)

def card(percent):
    """Colour and verdict for a given percentage."""
    if percent >= 50:
        return "#FFEBEE", "#C62828", "الاحتمال ده عالي نسبيًا. الأفضل تروح لدكتور باطنة أو كبد، وتعمل متابعة وتحاليل تاني."
    if percent >= 25:
        return "#FFF8E1", "#F9A825", "الاحتمال مش عالي، بس فيه حاجات في التحاليل محتاجة تتطمن عليها. الأفضل تسأل دكتور."
    return "#E8F5E9", "#2E7D32", "الاحتمال ده قليل."

def fib4_sentence(fib4):
    """The usual published reading of FIB-4."""
    if fib4 < 1.3:
        return "تحليل FIB-4 لوحده بيقول إن الاحتمال قليل."
    if fib4 <= 2.67:
        return "تحليل FIB-4 لوحده بيقول إن النتيجة مش واضحة، ويلزم متابعة."
    return "تحليل FIB-4 لوحده بيقول إن الاحتمال عالي، ويلزم متابعة مع دكتور."

st.title("HepatoScan")
st.markdown(
    "<p style='text-align:center;color:#555;'>بيقدر احتمال إن قياس صلابة الكبد "
    "(FibroScan) يطلع 8 كيلو باسكال أو أكتر، من تحليل دم عادي.</p>",
    unsafe_allow_html=True,
)

model, info = load_model()
if model is None:
    st.error(
        "مش لاقي ملفات البيانات في فولدر `nhanes_data`.\n\n"
        "شغّل الأول في التيرمنال:  `python3 project.py`\n\n"
        "وبعدها ارجع شغّل:  `python3 -m streamlit run app.py`"
    )
    st.stop()

st.caption(f"الموديل اتدرب على {info:,} شخص من بيانات NHANES الأمريكية.")

left, right = st.columns(2)
with left:
    st.subheader("بيانات الشخص")
    age = st.number_input("العمر (سنين)", min_value=18, max_value=90, value=50, step=1)
    sex_label = st.selectbox("النوع", ["ولد", "بنت"])
    height = st.number_input("الطول (سم)", min_value=120, max_value=210, value=170, step=1)
    weight = st.number_input("الوزن (كجم)", min_value=30, max_value=200, value=75, step=1)

with right:
    st.subheader("نتايج التحاليل")
    alt = st.number_input("ALT (U/L)", min_value=1, max_value=500, value=30, step=1)
    ast = st.number_input("AST (U/L)", min_value=1, max_value=500, value=28, step=1)
    albumin = st.number_input("الألبيومين (g/dL)", min_value=1.0, max_value=6.0, value=4.2, step=0.1)
    bilirubin = st.number_input("البيليروبين (mg/dL)", min_value=0.1, max_value=10.0, value=0.8, step=0.1)
    platelets = st.number_input("الصفايح الدموية (بالألف)", min_value=20, max_value=500, value=220, step=5)

if st.button("احسب النسبة", use_container_width=True):
    bmi = weight / (height / 100) ** 2
    person = pd.DataFrame([{
        "LBXSATSI": float(alt),
        "LBXSASSI": float(ast),
        "LBXSAL": float(albumin),
        "LBXSTB": float(bilirubin),
        "LBXPLTSI": float(platelets),
        "RIDAGEYR": float(age),
        "RIAGENDR": 1.0 if sex_label == "ولد" else 2.0,
        "BMXBMI": bmi,
    }])[FEATURES]

    probability = float(model.predict_proba(person)[0][1])
    percent = int(round(probability * 100))
    fib4 = (age * ast) / (platelets * np.sqrt(alt))
    background, colour, verdict = card(percent)

    result_left, result_right = st.columns(2)
    with result_left:
        st.markdown(
            f"""
            <div style="background:{background};border:2px solid {colour};border-radius:16px;
                        padding:22px;text-align:center;direction:rtl;">
              <div style="font-size:15px;color:#444;">احتمال إن تليف الكبد يطلع 8 kPa أو أكتر</div>
              <div style="font-size:56px;font-weight:800;color:{colour};line-height:1.1;">{percent}%</div>
              <div style="font-size:16px;color:#222;margin-top:6px;">{verdict}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(probability, 1.0))

    with result_right:
        st.markdown(
            f"""
            <div style="background:#F5F5F5;border:2px solid #BDBDBD;border-radius:16px;
                        padding:22px;text-align:center;direction:rtl;">
              <div style="font-size:15px;color:#444;">تحليل FIB-4</div>
              <div style="font-size:56px;font-weight:800;color:#424242;line-height:1.1;">{fib4:.2f}</div>
              <div style="font-size:16px;color:#222;margin-top:6px;">{fib4_sentence(fib4)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(f"الـ BMI بتاعك: {bmi:.1f}")

st.divider()
st.caption(
    "ده تقدير إحصائي مبني على بيانات NHANES، ومش تشخيص طبي ولا بديل عن الدكتور."
)
