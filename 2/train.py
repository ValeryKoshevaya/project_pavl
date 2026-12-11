import json
import os
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)


def generate_telco_data(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
  """Генерація синтетичного датасету за структурою Telco Customer Churn."""
  rng = np.random.default_rng(seed)

  tenure = rng.integers(1, 73, size=n_samples)
  contract = rng.choice(
      ["Month-to-month", "One year", "Two year"],
      size=n_samples,
      p=[0.55, 0.24, 0.21],
  )
  internet_service = rng.choice(
      ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22]
  )
  tech_support = np.where(
      internet_service == "No",
      "No internet service",
      rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65]),
  )
  online_security = np.where(
      internet_service == "No",
      "No internet service",
      rng.choice(["Yes", "No"], size=n_samples, p=[0.36, 0.64]),
  )
  payment_method = rng.choice(
      [
          "Electronic check",
          "Mailed check",
          "Bank transfer (automatic)",
          "Credit card (automatic)",
      ],
      size=n_samples,
      p=[0.34, 0.23, 0.22, 0.21],
  )
  senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])

  # Формування щомісячного платежу залежно від послуг
  base_charge = np.where(
      internet_service == "Fiber optic",
      75.0,
      np.where(internet_service == "DSL", 45.0, 20.0),
  )
  monthly_charges = np.clip(
      base_charge
      + (tech_support == "Yes") * 8.0
      + (online_security == "Yes") * 8.0
      + rng.normal(0, 10, size=n_samples),
      18.25,
      118.75,
  ).round(2)
  total_charges = (
      monthly_charges * tenure + rng.normal(0, 25, size=n_samples)
  ).clip(min=monthly_charges)
  total_charges = total_charges.round(2)

  # Логіт-модель імовірності відтоку для реалістичної кореляції ознак
  logits = (
      -1.2
      + (contract == "Month-to-month") * 1.45
      + (contract == "Two year") * (-1.35)
      + (internet_service == "Fiber optic") * 0.75
      + (tech_support == "No") * 0.55
      + (online_security == "No") * 0.45
      + (payment_method == "Electronic check") * 0.50
      + senior_citizen * 0.35
      + (monthly_charges - 65) * 0.015
      - tenure * 0.038
      + rng.normal(0, 0.45, size=n_samples)
  )
  prob = 1 / (1 + np.exp(-logits))
  churn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

  return pd.DataFrame({
      "SeniorCitizen": senior_citizen,
      "tenure": tenure,
      "Contract": contract,
      "InternetService": internet_service,
      "TechSupport": tech_support,
      "OnlineSecurity": online_security,
      "PaymentMethod": payment_method,
      "MonthlyCharges": monthly_charges,
      "TotalCharges": total_charges,
      "Churn": churn,
  })


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
  """Бізнес-орієнтована інженерія ознак для аналізу відтоку."""
  data = df.copy()
  # Середній фактичний платіж за весь період vs поточний тариф (індикатор підвищення ціни)
  data["AvgMonthlySpend"] = data["TotalCharges"] / np.maximum(data["tenure"], 1)
  data["ChargeGrowthRatio"] = data["MonthlyCharges"] / np.maximum(
      data["AvgMonthlySpend"], 1.0
  )
  # Кількість підключених додаткових сервісів захисту/підтримки
  data["SupportServicesCount"] = (data["TechSupport"] == "Yes").astype(int) + (
      data["OnlineSecurity"] == "Yes"
  ).astype(int)
  # Сегментація життєвого циклу клієнта (Tenure Cohort)
  data["TenureGroup"] = pd.cut(
      data["tenure"],
      bins=[0, 12, 24, 48, 72],
      labels=["0-12m", "12-24m", "24-48m", "48-72m"],
  ).astype(str)
  # Прапорець ризикового методу оплати (ручна оплата без автосписання)
  data["IsManualPayment"] = (
      data["PaymentMethod"]
      .isin(["Electronic check", "Mailed check"])
      .astype(int)
  )
  return data


def main():
  # 1. Підготовка даних
  raw_df = generate_telco_data(n_samples=3000, seed=42)
  raw_df.to_csv("models/sample_customers.csv", index=False)

  df = engineer_features(raw_df)
  X = df.drop(columns=["Churn"])
  y = df["Churn"]

  num_cols = [
      "tenure",
      "MonthlyCharges",
      "TotalCharges",
      "AvgMonthlySpend",
      "ChargeGrowthRatio",
      "SupportServicesCount",
      "IsManualPayment",
      "SeniorCitizen",
  ]
  cat_cols = [
      "Contract",
      "InternetService",
      "TechSupport",
      "OnlineSecurity",
      "PaymentMethod",
      "TenureGroup",
  ]

  # 2. Стратифіковане розбиття (зберігає пропорцію класів Churn)
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, stratify=y, random_state=42
  )

  preprocessor = ColumnTransformer(
      transformers=[
          ("num", StandardScaler(), num_cols),
          (
              "cat",
              OneHotEncoder(handle_unknown="ignore", sparse_output=False),
              cat_cols,
          ),
      ]
  )

  # 3. Порівняння моделей із урахуванням дисбалансу класів
  pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

  models = {
      "RandomForest": RandomForestClassifier(
          n_estimators=200,
          max_depth=10,
          min_samples_leaf=4,
          class_weight="balanced",
          random_state=42,
      ),
      "XGBoost": xgb.XGBClassifier(
          n_estimators=300,
          max_depth=4,
          learning_rate=0.05,
          subsample=0.8,
          colsample_bytree=0.8,
          scale_pos_weight=pos_weight,
          eval_metric="logloss",
          random_state=42,
      ),
      "LightGBM": lgb.LGBMClassifier(
          n_estimators=300,
          num_leaves=31,
          learning_rate=0.05,
          class_weight="balanced",
          random_state=42,
          verbose=-1,
      ),
  }

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  results = {}
  best_model_name = None
  best_roc_auc = -1.0
  best_pipeline = None

  for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=cv, scoring="roc_auc"
    )
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc = roc_auc_score(y_test, y_prob)
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(rec, prec)
    f1 = f1_score(y_test, y_pred)

    results[name] = {
        "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
        "test_roc_auc": round(float(roc), 4),
        "test_pr_auc": round(float(pr_auc), 4),
        "test_f1": round(float(f1), 4),
        "y_prob": y_prob,
    }
    print(
        f"[{name}] CV ROC-AUC: {cv_scores.mean():.4f} | Test ROC-AUC:"
        f" {roc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f}"
    )

    if roc > best_roc_auc:
      best_roc_auc = roc
      best_model_name = name
      best_pipeline = pipe

  print(
      f"\nНайкраща модель: {best_model_name} (Test ROC-AUC = {best_roc_auc:.4f})"
  )

  # Збереження найкращого пайплайну та метаданих
  joblib.dump(best_pipeline, "models/churn_pipeline.pkl")

  # Витягування важливості ознак для інтерпретації
  ohe_features = best_pipeline.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols)
  all_feature_names = num_cols + list(ohe_features)
  importances = best_pipeline.named_steps["clf"].feature_importances_
  feat_imp_df = (
      pd.DataFrame({"feature": all_feature_names, "importance": importances})
      .sort_values("importance", ascending=False)
      .reset_index(drop=True)
  )
  feat_imp_df.to_csv("models/feature_importance.csv", index=False)

  summary_metrics = {
      k: {m: v for m, v in vals.items() if m != "y_prob"}
      for k, vals in results.items()
  }
  summary_metrics["best_model"] = best_model_name
  with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary_metrics, f, ensure_ascii=False, indent=2)

  # 4. Побудова діагностичних графіків
  sns.set_theme(style="whitegrid")

  # Графік 1: Порівняння ROC-кривих моделей
  plt.figure(figsize=(8, 6))
  for name, vals in results.items():
    fpr, tpr, _ = roc_curve(y_test, vals["y_prob"])
    plt.plot(
        fpr, tpr, lw=2, label=f"{name} (AUC = {vals['test_roc_auc']:.4f})"
    )
  plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (AUC = 0.50)")
  plt.title("Порівняння ROC-кривих моделей прогнозування відтоку")
  plt.xlabel("False Positive Rate (Хибнопозитивні спрацювання)")
  plt.ylabel("True Positive Rate (Повнота / Recall)")
  plt.legend(loc="lower right")
  plt.tight_layout()
  plt.savefig("plots/roc_curves_comparison.png", dpi=150)
  plt.close()

  # Графік 2: Матриця помилок (Confusion Matrix) найкращої моделі
  best_prob = results[best_model_name]["y_prob"]
  cm = confusion_matrix(y_test, (best_prob >= 0.5).astype(int))
  plt.figure(figsize=(6, 5))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=["Залишився (0)", "Відтік (1)"],
      yticklabels=["Залишився (0)", "Відтік (1)"],
  )
  plt.title(f"Матриця помилок ({best_model_name}, поріг = 0.50)")
  plt.xlabel("Прогноз моделі")
  plt.ylabel("Фактичний статус")
  plt.tight_layout()
  plt.savefig("plots/confusion_matrix.png", dpi=150)
  plt.close()

  # Графік 3: Топ-12 найважливіших ознак (Feature Importance)
  plt.figure(figsize=(9, 6))
  top_feats = feat_imp_df.head(12).sort_values("importance", ascending=True)
  plt.barh(top_feats["feature"], top_feats["importance"], color="#2b5c8f")
  plt.title(f"Топ-12 факторів впливу на відтік клієнтів ({best_model_name})")
  plt.xlabel("Відносна важливість ознаки")
  plt.tight_layout()
  plt.savefig("plots/feature_importance.png", dpi=150)
  plt.close()

  # Графік 4: Бізнес-аналіз — рівень відтоку за типом контракту та строком обслуговування
  plt.figure(figsize=(8, 5))
  churn_by_cohort = (
      df.groupby(["TenureGroup", "Contract"], observed=False)["Churn"]
      .mean()
      .reset_index()
  )
  sns.barplot(
      data=churn_by_cohort,
      x="TenureGroup",
      y="Churn",
      hue="Contract",
      palette="Set2",
  )
  plt.title("Частка відтоку (Churn Rate) за строком клієнта та типом контракту")
  plt.xlabel("Тривалість обслуговування (Tenure Group)")
  plt.ylabel("Частка відтоку (Churn Rate)")
  plt.tight_layout()
  plt.savefig("plots/churn_by_contract_cohort.png", dpi=150)
  plt.close()


if __name__ == "__main__":
  main()