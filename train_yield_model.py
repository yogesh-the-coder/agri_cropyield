import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import joblib


# STEP 1: LOAD, CLEAN & ENGINEER TARGET CLASSES

def prepare_multiclass_data(filepath="crop_yield.csv"):
    df = pd.read_csv(filepath)
    
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].astype(str).str.strip()
        
    df = df.dropna().copy()
    df = df[df["Area"] > 0].reset_index(drop=True)
    
    # Per-hectare normalized inputs

    df["Fertilizer_per_Ha"] = df["Fertilizer"] / df["Area"]
    df["Pesticide_per_Ha"] = df["Pesticide"] / df["Area"]
    
    # Keep crops with at least 20 records for reliable quantile tiers

    crop_counts = df["Crop"].value_counts()
    valid_crops = crop_counts[crop_counts >= 20].index
    df = df[df["Crop"].isin(valid_crops)].reset_index(drop=True)
    
    # Assign 4 crop-specific yield tiers

    def assign_yield_tier(series):
        q25, q50, q80 = series.quantile([0.25, 0.50, 0.80])
        return pd.cut(
            series,
            bins=[-np.inf, q25, q50, q80, np.inf],
            labels=[0, 1, 2, 3]
        ).astype(int)
        
    df["Yield_Class"] = df.groupby("Crop")["Yield"].transform(assign_yield_tier)
    return df


# STEP 2: TRAIN & EXPORT DIAGNOSTIC ARTIFACTS

def run_training():
    df = prepare_multiclass_data("crop_yield.csv")
    
    cat_cols = ["Crop", "Season", "State"]
    num_cols = ["Area", "Annual_Rainfall", "Fertilizer_per_Ha", "Pesticide_per_Ha"]
    features = cat_cols + num_cols
    target = "Yield_Class"
    
    for c in cat_cols:
        df[c] = df[c].astype("category")
        
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Test Multi-Class Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1:.4f}")
    print(classification_report(
        y_test, y_pred,
        target_names=["0: Low/Risk", "1: Moderate", "2: High Yield", "3: Bumper Harvest"]
    ))
    
    # Package test diagnostics and a 500-row stratified test sample for fast Global SHAP in UI
    
    X_test_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)
    eval_artifacts = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "test_size": len(y_test),
        "X_test_sample": X_test_sample
    }
    
    category_dtypes = {c: df[c].dtype for c in cat_cols}
    joblib.dump(model, "multiclass_yield_model.pkl")
    joblib.dump(category_dtypes, "category_dtypes.pkl")
    joblib.dump(eval_artifacts, "eval_artifacts.pkl")
    df.to_csv("clean_multiclass_agri.csv", index=False)
    print("Saved all model and evaluation artifacts successfully!")

if __name__ == "__main__":
    run_training()
