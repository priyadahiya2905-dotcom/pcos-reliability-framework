"""Clinical-track preprocessing: cleaning, plausibility flags, source mapping (S1-S5).

Kerala PCOS dataset (Kottarathil, Kaggle 2020), sheet 'Full_new', 541 patients.
"""
import numpy as np
import pandas as pd

import os
RAW_PATH = os.environ.get("PCOS_XLSX", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "archive", "PCOS_data_without_infertility.xlsx"))

# ---- Diagnostic sources (Rotterdam-aligned) -------------------------------
SOURCES = {
    "S1 Menstrual/reproductive": [
        "Cycle irregular", "Cycle length(days)", "Marriage (yrs)",
        "Pregnant(Y/N)", "No. of abortions"],
    "S2 Hyperandrogenic signs": [
        "hair growth(Y/N)", "Skin darkening (Y/N)", "Hair loss(Y/N)",
        "Pimples(Y/N)", "Weight gain(Y/N)"],
    "S3 Hormonal laboratory": [
        "FSH(mIU/mL)", "LH(mIU/mL)", "LH/FSH", "AMH(ng/mL)", "TSH (mIU/L)",
        "PRL(ng/mL)", "Vit D3 (ng/mL)", "PRG(ng/mL)",
        "I beta-HCG(mIU/mL)", "II beta-HCG(mIU/mL)"],
    "S4 Metabolic/anthropometric": [
        "Age (yrs)", "Weight (Kg)", "Height(Cm)", "BMI", "Waist(inch)",
        "Hip(inch)", "Waist:Hip Ratio", "RBS(mg/dl)", "BP _Systolic (mmHg)",
        "BP _Diastolic (mmHg)", "Pulse rate(bpm)", "RR (breaths/min)",
        "Hb(g/dl)", "Fast food (Y/N)", "Reg.Exercise(Y/N)"],
    "S5 Ultrasound-derived": [
        "Follicle No. (L)", "Follicle No. (R)", "Avg. F size (L) (mm)",
        "Avg. F size (R) (mm)", "Endometrium (mm)"],
}
# Analysis setting: "full" (S1-S5) or "screening" (S1-S4, no ultrasound-derived features).
# Ultrasound follicle counts are part of the Rotterdam definition used to label PCOS, so the
# screening setting removes that circularity and asks: can PCOS be flagged before a scan?
SETTING = os.environ.get("PCOS_SETTING", "full")
if SETTING == "screening":
    SOURCES.pop("S5 Ultrasound-derived")
if os.environ.get("PCOS_NOCYCLE") == "1":          # sensitivity analysis: drop cycle-regularity features (Rotterdam component)
    SOURCES["S1 Menstrual/reproductive"] = [f for f in SOURCES["S1 Menstrual/reproductive"] if f not in ("Cycle irregular", "Cycle length(days)")]
SHORT = [s.split()[0] for s in SOURCES]

BINARY = {"Cycle irregular", "Pregnant(Y/N)", "hair growth(Y/N)",
          "Skin darkening (Y/N)", "Hair loss(Y/N)", "Pimples(Y/N)",
          "Weight gain(Y/N)", "Fast food (Y/N)", "Reg.Exercise(Y/N)"}

# Physiological plausibility ranges (inclusive). Values outside -> flagged
# implausible and treated as missing. Ranges are deliberately wide: they
# catch data-entry errors (e.g. FSH 5052, pulse 13, BP 12/8), not disease.
RANGES = {
    "Age (yrs)": (15, 55), "Weight (Kg)": (30, 150), "Height(Cm)": (130, 200),
    "BMI": (12, 55), "Pulse rate(bpm)": (40, 140), "RR (breaths/min)": (8, 40),
    "Hb(g/dl)": (5, 20), "Cycle length(days)": (0, 15),
    "Marriage (yrs)": (0, 40), "No. of abortions": (0, 10),
    "I beta-HCG(mIU/mL)": (0, 100000), "II beta-HCG(mIU/mL)": (0, 100000),
    "FSH(mIU/mL)": (0.1, 200), "LH(mIU/mL)": (0.01, 200),
    "TSH (mIU/L)": (0.01, 100), "AMH(ng/mL)": (0.01, 50),
    "PRL(ng/mL)": (0.1, 200), "Vit D3 (ng/mL)": (1, 150),
    "PRG(ng/mL)": (0.01, 100), "RBS(mg/dl)": (40, 400),
    "Waist(inch)": (20, 60), "Hip(inch)": (25, 65),
    "Waist:Hip Ratio": (0.6, 1.2), "BP _Systolic (mmHg)": (70, 200),
    "BP _Diastolic (mmHg)": (40, 130), "Follicle No. (L)": (0, 40),
    "Follicle No. (R)": (0, 40), "Avg. F size (L) (mm)": (0, 35),
    "Avg. F size (R) (mm)": (0, 35), "Endometrium (mm)": (0, 25),
    "LH/FSH": (0, 50),
}

LOG_FEATS = ["FSH(mIU/mL)", "LH(mIU/mL)", "LH/FSH", "AMH(ng/mL)", "TSH (mIU/L)",
             "PRL(ng/mL)", "Vit D3 (ng/mL)", "PRG(ng/mL)", "I beta-HCG(mIU/mL)",
             "II beta-HCG(mIU/mL)"]

FEATURES = [f for s in SOURCES.values() for f in s]
SRC_OF = {f: i for i, s in enumerate(SOURCES.values()) for f in s}


def load_raw(path=RAW_PATH):
    df = pd.read_excel(path, sheet_name="Full_new")
    df.columns = [" ".join(c.split()) for c in df.columns]
    return df


def clean(df):
    """Return (X raw-cleaned DataFrame with NaN for missing, y, audit dict)."""
    d = df.copy()
    audit = {}
    d = d.rename(columns={"Marraige Status (Yrs)": "Marriage (yrs)",
                          "No. of aborptions": "No. of abortions"})
    # text typos
    d["II beta-HCG(mIU/mL)"] = pd.to_numeric(
        d["II beta-HCG(mIU/mL)"].astype(str).str.rstrip("."), errors="coerce")
    d["AMH(ng/mL)"] = pd.to_numeric(d["AMH(ng/mL)"], errors="coerce")
    # Cycle(R/I): 2 = regular, 4 = irregular, 5 = undocumented code -> missing
    audit["cycle_code_5"] = int((d["Cycle(R/I)"] == 5).sum())
    d["Cycle irregular"] = d["Cycle(R/I)"].map({2: 0.0, 4: 1.0})
    X = d[[f for f in FEATURES if f != "LH/FSH"]].astype(float).copy()
    native_missing = X.isna().sum()
    audit["native_missing"] = native_missing[native_missing > 0].to_dict()
    # plausibility flags on raw values (before deriving LH/FSH)
    implaus = pd.DataFrame(False, index=X.index, columns=X.columns)
    for c, (lo, hi) in RANGES.items():
        if c in X:
            implaus[c] = X[c].notna() & ((X[c] < lo) | (X[c] > hi))
    audit["implausible"] = {c: int(v) for c, v in implaus.sum().items() if v > 0}
    audit["implausible_rows"] = {
        c: X.loc[implaus[c], c].tolist() for c in implaus if implaus[c].any()}
    X = X.mask(implaus)
    X["LH/FSH"] = X["LH(mIU/mL)"] / X["FSH(mIU/mL)"]
    for c in LOG_FEATS:              # heavy-tailed laboratory values
        X[c] = np.log1p(X[c])
    X = X[FEATURES]
    implaus["LH/FSH"] = False
    implaus = implaus[FEATURES]
    y = d["PCOS (Y/N)"].astype(int).to_numpy()
    return X, implaus, y, audit


def load():
    X, implaus, y, audit = clean(load_raw())
    return X, implaus, y, audit


if __name__ == "__main__":
    import json
    X, implaus, y, audit = load()
    print(X.shape, "PCOS:", int(y.sum()), "non-PCOS:", int((1 - y).sum()))
    print(json.dumps(audit, indent=1, default=str))
    for s, cols in SOURCES.items():
        print(s, len(cols))
