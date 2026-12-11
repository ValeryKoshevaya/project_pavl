import json
import os
import joblib
from lightgbm import LGBMClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)


class CreditScoringEnsemble:
  """Зважений ансамбль дерев рішень для оцінки кредитного ризику."""

  def __init__(self, pos_weight: float = 1.0):
    self.models = {
        "rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        ),
        "lgb": LGBMClassifier(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        ),
        "xgb": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }
    self.weights = {}
    self.cv_scores = {}

  def calculate_weights(self, X: np.ndarray, y: np.ndarray) -> None:
    """Обчислення ваг моделей пропорційно до їхньої якості на крос-валідації."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    raw_scores = {}
    for name, model in self.models.items():
      scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
      mean_auc = float(scores.mean())
      self.cv_scores[name] = round(mean_auc, 4)
      # Підсилення різниці між моделями (відлік від 0.5 випадкового вгадування)
      raw_scores[name] = max(mean_auc - 0.5, 0.01) ** 2

    total = sum(raw_scores.values())
    self.weights = {
        name: round(score / total, 4) for name, score in raw_scores.items()
    }

  def fit(self, X: np.ndarray, y: np.ndarray) -> "CreditScoringEnsemble":
    self.calculate_weights(X, y)
    for name, model in self.models.items():
      model.fit(X, y)
    return self

  def predict_proba(self, X: np.ndarray) -> np.ndarray:
    """Зважене усереднення ймовірностей дефолту."""
    weighted_probs = np.zeros(X.shape[0], dtype=float)
    for name, model in self.models.items():
      pred = model.predict_proba(X)[:, 1]
      weighted_probs += pred * self.weights[name]
    return np.column_stack([1.0 - weighted_probs, weighted_probs])

  def get_feature_importances(self) -> np.ndarray:
    """Зважена важливість ознак по всіх моделях ансамблю."""
    importances = None
    for name, model in self.models.items():
      imp = model.feature_importances_.astype(float)
      imp = imp / np.sum(imp)
      if importances is None:
        importances = imp * self.weights[name]
      else:
        importances += imp * self.weights[name]
    return importances


def generate_credit_data(n_samples: int = 3500, seed: int = 42) -> pd.DataFrame:
  """Генерація реалістичного датасету кредитного скорінгу."""
  rng = np.random.default_rng(seed)

  age = rng.integers(21, 68, size=n_samples)
  annual_income = np.round(
      rng.lognormal(mean=10.8, sigma=0.45, size=n_samples), -2
  ).clip(15000, 250000)
  employment_years = np.minimum(
      age - 18, rng.exponential(scale=5.5, size=n_samples)
  ).round(1)
  home_ownership = rng.choice(
      ["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.45, 0.42, 0.13]
  )
  loan_intent = rng.choice(
      ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION"],
      size=n_samples,
      p=[0.25, 0.20, 0.18, 0.17, 0.20],
  )
  loan_amount = np.round(
      rng.uniform(2000, 40000, size=n_samples), -2
  )
  interest_rate = np.round(rng.uniform(6.5, 22.5, size=n_samples), 2)
  credit_history_length = np.minimum(
      age - 18, rng.integers(0, 25, size=n_samples)
  )
  previous_defaults = rng.choice([0, 1], size=n_samples, p=[0.83, 0.17])
  credit_utilization = np.round(rng.beta(a=2.2, b=3.0, size=n_samples), 3)

  dti = loan_amount / annual_income

  logits = (
      -2.3
      + dti * 3.8
      + (interest_rate - 11.0) * 0.14
      + previous_defaults * 1.45
      + credit_utilization * 1.65
      + (home_ownership == "RENT") * 0.45
      + (loan_intent == "DEBTCONSOLIDATION") * 0.35
      - employment_years * 0.055
      - credit_history_length * 0.03
      + rng.normal(0, 0.45, size=n_samples)
  )
  prob_default = 1.0 / (1.0 + np.exp(-logits))
  default = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)

  return pd.DataFrame({
      "Age": age,
      "AnnualIncome": annual_income,
      "EmploymentYears": employment_years,
      "HomeOwnership": home_ownership,
      "LoanIntent": loan_intent,
      "LoanAmount": loan_amount,
      "InterestRate": interest_rate,
      "CreditHistoryLength": credit_history_length,
      "PreviousDefaults": previous_defaults,
      "CreditUtilization": credit_utilization,
      "Default": default,
  })


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
  """Фінансова інженерія ознак для оцінки платоспроможності."""
  data = df.copy()
  # Відношення суми кредиту до річного доходу (Debt-to-Income proxy)
  data["DebtToIncomeRatio"] = data["LoanAmount"] / np.maximum(
      data["AnnualIncome"], 1.0
  )
  # Орієнтовний щорічний платіж за відсотками відносно доходу (Payment Burden)
  annual_interest_payment = data["LoanAmount"] * (data["InterestRate"] / 100.0)
  data["InterestBurden"] = annual_interest_payment / np.maximum(
      data["AnnualIncome"], 1.0
  )
  # Стабільність зайнятості відносно віку
  data["EmploymentStability"] = data["EmploymentYears"] / np.maximum(
      data["Age"] - 18, 1
  )
  # Композитний індекс фінансового навантаження
  data["FinancialStressIndex"] = (
      data["DebtToIncomeRatio"] * 0.5 + data["CreditUtilization"] * 0.5
  )
  return data


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
  """Розрахунок статистики Колмогорова-Смирнова (KS) для кредитного скорінгу."""
  fpr, tpr, thresholds = roc_curve(y_true, y_prob)
  ks_values = tpr - fpr
  max_idx = int(np.argmax(ks_values))
  return float(ks_values[max_idx]), float(thresholds[max_idx])


def main():
  raw_df = generate_credit_data(n_samples=3500, seed=42)
  raw_df.to_csv("models/sample_applications.csv", index=False)

  df = engineer_credit_features(raw_df)
  X = df.drop(columns=["Default"])
  y = df["Default"].values

  num_cols = [
      "Age",
      "AnnualIncome",
      "EmploymentYears",
      "LoanAmount",
      "InterestRate",
      "CreditHistoryLength",
      "PreviousDefaults",
      "CreditUtilization",
      "DebtToIncomeRatio",
      "InterestBurden",
      "EmploymentStability",
      "FinancialStressIndex",
  ]
  cat_cols = ["HomeOwnership", "LoanIntent"]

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

  X_train_proc = preprocessor.fit_transform(X_train)
  X_test_proc = preprocessor.transform(X_test)

  pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
  ensemble = CreditScoringEnsemble(pos_weight=pos_weight)
  ensemble.fit(X_train_proc, y_train)

  # Оцінка моделей та ансамблю на тестовій вибірці
  metrics_report = {"weights": ensemble.weights, "models": {}}

  for name, model in ensemble.models.items():
    p = model.predict_proba(X_test_proc)[:, 1]
    roc = roc_auc_score(y_test, p)
    ks, _ = compute_ks_statistic(y_test, p)
    metrics_report["models"][name] = {
        "cv_roc_auc": ensemble.cv_scores[name],
        "test_roc_auc": round(float(roc), 4),
        "test_ks": round(ks, 4),
    }

  ens_prob = ensemble.predict_proba(X_test_proc)[:, 1]
  ens_roc = roc_auc_score(y_test, ens_prob)
  prec, rec, _ = precision_recall_curve(y_test, ens_prob)
  ens_pr_auc = auc(rec, prec)
  ens_ks, opt_threshold = compute_ks_statistic(y_test, ens_prob)

  metrics_report["models"]["Weighted_Ensemble"] = {
      "cv_roc_auc": round(
          sum(
              ensemble.cv_scores[k] * ensemble.weights[k]
              for k in ensemble.models
          ),
          4,
      ),
      "test_roc_auc": round(float(ens_roc), 4),
      "test_pr_auc": round(float(ens_pr_auc), 4),
      "test_ks": round(ens_ks, 4),
      "optimal_ks_threshold": round(opt_threshold, 4),
  }

  print(json.dumps(metrics_report, indent=2, ensure_ascii=False))

  # Збереження артефактів
  joblib.dump(preprocessor, "models/preprocessor.pkl")
  joblib.dump(ensemble, "models/credit_ensemble.pkl")

  ohe_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
      cat_cols
  )
  feature_names = num_cols + list(ohe_names)
  feat_imp = pd.DataFrame({
      "feature": feature_names,
      "importance": ensemble.get_feature_importances(),
  }).sort_values("importance", ascending=False)
  feat_imp.to_csv("models/feature_importance.csv", index=False)

  with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_report, f, ensure_ascii=False, indent=2)

  # --- ВІЗУАЛІЗАЦІЯ ---
  sns.set_theme(style="whitegrid")

  # Графік 1: KS-крива (Kolmogorov-Smirnov Statistic)
  fpr, tpr, thresholds = roc_curve(y_test, ens_prob)
  valid = thresholds <= 1.0
  plt.figure(figsize=(8, 5))
  plt.plot(
      thresholds[valid], tpr[valid], label="TPR (Дефолти / Bad Rate)", lw=2
  )
  plt.plot(
      thresholds[valid],
      fpr[valid],
      label="FPR (Надійні / Good Rate)",
      lw=2,
  )
  plt.axvline(
      opt_threshold,
      color="red",
      linestyle="--",
      label=f"Макс. KS = {ens_ks:.3f} (поріг = {opt_threshold:.2f})",
  )
  plt.title("Крива Колмогорова-Смирнова (KS Statistic) для ансамблю")
  plt.xlabel("Поріг імовірності дефолту (Threshold)")
  plt.ylabel("Кумулятивна частка")
  plt.legend()
  plt.tight_layout()
  plt.savefig("plots/ks_curve.png", dpi=150)
  plt.close()

  # Графік 2: Порівняння ROC-кривих моделей та ансамблю
  plt.figure(figsize=(8, 6))
  for name, model in ensemble.models.items():
    p = model.predict_proba(X_test_proc)[:, 1]
    f, t, _ = roc_curve(y_test, p)
    plt.plot(
        f,
        t,
        lw=1.5,
        alpha=0.8,
        label=f"{name.upper()} (AUC = {roc_auc_score(y_test, p):.4f})",
    )
  plt.plot(
      fpr,
      tpr,
      lw=2.5,
      color="black",
      label=f"Weighted Ensemble (AUC = {ens_roc:.4f})",
  )
  plt.plot([0, 1], [0, 1], "k--", lw=1)
  plt.title("Порівняння ROC-кривих базових моделей та ансамблю")
  plt.xlabel("False Positive Rate")
  plt.ylabel("True Positive Rate")
  plt.legend(loc="lower right")
  plt.tight_layout()
  plt.savefig("plots/roc_comparison.png", dpi=150)
  plt.close()

  # Графік 3: Розподіл кредитного скорингового балу (300–850) за класами
  credit_score = np.round(850 - ens_prob * 550).astype(int)
  score_df = pd.DataFrame({
      "CreditScore": credit_score,
      "Статус": np.where(y_test == 1, "Дефолт (1)", "Погашено вчасно (0)"),
  })
  plt.figure(figsize=(8, 5))
  sns.histplot(
      data=score_df,
      x="CreditScore",
      hue="Статус",
      bins=30,
      kde=True,
      palette={"Дефолт (1)": "#d62728", "Погашено вчасно (0)": "#2ca02c"},
  )
  plt.title("Розподіл скорингового балу (300–850) для надійних та проблемних позичальників")
  plt.xlabel("Скоринговий бал (Credit Score)")
  plt.ylabel("Кількість заявок")
  plt.tight_layout()
  plt.savefig("plots/score_distribution.png", dpi=150)
  plt.close()

  # Графік 4: Важливість фінансових ознак
  plt.figure(figsize=(9, 6))
  top_f = feat_imp.head(12).sort_values("importance", ascending=True)
  plt.barh(top_f["feature"], top_f["importance"], color="#1f77b4")
  plt.title("Топ-12 факторів впливу на кредитний ризик (Weighted Ensemble)")
  plt.xlabel("Зважена відносна важливість")
  plt.tight_layout()
  plt.savefig("plots/feature_importance.png", dpi=150)
  plt.close()


if __name__ == "__main__":
  main()