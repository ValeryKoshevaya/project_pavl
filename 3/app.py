import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from train import CreditScoringEnsemble, engineer_credit_features

st.set_page_config(
    page_title="Credit Scoring & Risk Assessment System", layout="wide"
)


@st.cache_resource
def load_scoring_artifacts():
  preprocessor = joblib.load("models/preprocessor.pkl")
  ensemble = joblib.load("models/credit_ensemble.pkl")
  feat_imp = pd.read_csv("models/feature_importance.csv")
  with open("models/metrics.json", "r", encoding="utf-8") as f:
    metrics = json.load(f)
  sample_df = pd.read_csv("models/sample_applications.csv")
  return preprocessor, ensemble, feat_imp, metrics, sample_df


def explain_decision(row: pd.Series, prob_default: float) -> tuple[list[str], list[str]]:
  """Генерація факторів схвалення та факторів ризику для позичальника."""
  positive_factors = []
  risk_factors = []

  dti = row["LoanAmount"] / max(row["AnnualIncome"], 1.0)
  if dti > 0.35:
    risk_factors.append(
        f"Високе боргове навантаження (DTI = {dti:.1%} при нормі до 35%)"
    )
  else:
    positive_factors.append(f"Комфортне боргове навантаження (DTI = {dti:.1%})")

  if row["PreviousDefaults"] == 1:
    risk_factors.append("Наявність зафіксованих дефолтів у кредитній історії")
  else:
    positive_factors.append("Чиста кредитна історія без попередніх дефолтів")

  if row["CreditUtilization"] > 0.65:
    risk_factors.append(
        f"Висока утилізація кредитних лімітів ({row['CreditUtilization']:.0%})"
    )
  elif row["CreditUtilization"] < 0.30:
    positive_factors.append(
        f"Низьке використання кредитного ліміту ({row['CreditUtilization']:.0%})"
    )

  if row["InterestRate"] > 16.0:
    risk_factors.append(f"Підвищена відсоткова ставка ({row['InterestRate']}%)")

  if row["EmploymentYears"] >= 3.0:
    positive_factors.append(
        f"Стабільний стаж роботи ({row['EmploymentYears']} р.)"
    )
  elif row["EmploymentYears"] < 1.0:
    risk_factors.append("Недостатній стаж на поточному місці роботи (< 1 року)")

  if not risk_factors and prob_default >= 0.45:
    risk_factors.append("Сукупний вплив суми позики та терміну кредитної історії")
  if not positive_factors:
    positive_factors.append("Базові параметри відповідають мінімальним вимогам")

  return positive_factors, risk_factors


def main():
  st.title("Інтелектуальна система кредитного скорінгу")
  st.caption(
      "Зважений ансамбль (Random Forest + LightGBM + XGBoost) • Оцінка"
      " ймовірності дефолту (PD) та пояснення рішень"
  )

  preprocessor, ensemble, feat_imp, metrics, sample_df = (
      load_scoring_artifacts()
  )
  opt_thr = metrics["models"]["Weighted_Ensemble"]["optimal_ks_threshold"]

  st.sidebar.header("Політика ризиків банку")
  cutoff_pd = st.sidebar.slider(
      "Поріг відмови (Max PD Cutoff)",
      min_value=0.15,
      max_value=0.80,
      value=float(opt_thr),
      step=0.05,
  )
  lgd = st.sidebar.slider(
      "Рівень втрат при дефолті (LGD, %)", min_value=20, max_value=100, value=60
  ) / 100.0

  tab1, tab2, tab3 = st.tabs([
      "Скоринг кредитної заявки",
      "Аналіз кредитного портфеля (CSV)",
      "Архітектура ансамблю та метрики",
  ])

  # --- ВКЛАДКА 1: ІНДИВІДУАЛЬНИЙ СКОРИНГ ---
  with tab1:
    st.subheader("Параметри заявки позичальника")
    c1, c2, c3 = st.columns(3)
    with c1:
      age = st.number_input("Вік позичальника", 18, 80, 32)
      income = st.number_input("Річний дохід ($)", 10000, 500000, 58000, step=1000)
      emp_years = st.number_input("Стаж роботи (років)", 0.0, 50.0, 4.5, step=0.5)
      home = st.selectbox("Статус житла", ["MORTGAGE", "RENT", "OWN"])
    with c2:
      loan_amt = st.number_input("Сума кредиту ($)", 1000, 100000, 12000, step=500)
      int_rate = st.slider("Відсоткова ставка (%)", 5.0, 25.0, 11.5, step=0.25)
      intent = st.selectbox(
          "Мета кредиту",
          ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION"],
      )
    with c3:
      hist_len = st.slider("Довжина кредитної історії (років)", 0, 30, 7)
      prev_def = st.selectbox(
          "Попередні дефолти", [0, 1], format_func=lambda x: "Ні (0)" if x == 0 else "Так (1)"
      )
      util = st.slider("Утилізація кредитних карток", 0.0, 1.0, 0.28, step=0.02)

    app_df = pd.DataFrame([{
        "Age": age,
        "AnnualIncome": float(income),
        "EmploymentYears": float(emp_years),
        "HomeOwnership": home,
        "LoanIntent": intent,
        "LoanAmount": float(loan_amt),
        "InterestRate": float(int_rate),
        "CreditHistoryLength": hist_len,
        "PreviousDefaults": prev_def,
        "CreditUtilization": float(util),
    }])

    feat_df = engineer_credit_features(app_df)
    X_proc = preprocessor.transform(feat_df)
    pd_prob = float(ensemble.predict_proba(X_proc)[0, 1])
    credit_score = int(round(850 - pd_prob * 550))
    expected_loss = loan_amt * pd_prob * lgd

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Скоринговий бал (300–850)", f"{credit_score}")
    m2.metric("Імовірність дефолту (PD)", f"{pd_prob:.2%}")
    m3.metric("Очікувані збитки (EL)", f"${expected_loss:,.2f}")
    with m4:
      if pd_prob < cutoff_pd * 0.65:
        st.success("РІШЕННЯ: СХВАЛЕНО")
      elif pd_prob < cutoff_pd:
        st.warning("РІШЕННЯ: РУЧНА ПЕРЕВІРКА")
      else:
        st.error("РІШЕННЯ: ВІДМОВА")

    pos_f, risk_f = explain_decision(app_df.iloc[0], pd_prob)
    col_p, col_r = st.columns(2)
    with col_p:
      st.write("**Позитивні фактори платоспроможності:**")
      for item in pos_f:
        st.write(f"- {item}")
    with col_r:
      st.write("**Фактори кредитного ризику:**")
      for item in risk_f:
        st.write(f"- {item}")

  # --- ВКЛАДКА 2: ПОРТФЕЛЬНИЙ АНАЛІЗ ---
  with tab2:
    uploaded = st.file_uploader("Завантажити реєстр заявок (CSV)", type=["csv"])
    port_df = pd.read_csv(uploaded) if uploaded else sample_df.copy()

    port_feat = engineer_credit_features(port_df)
    feature_cols = [c for c in port_feat.columns if c != "Default"]
    probs = ensemble.predict_proba(preprocessor.transform(port_feat[feature_cols]))[:, 1]

    port_df["PD"] = np.round(probs, 4)
    port_df["CreditScore"] = np.round(850 - probs * 550).astype(int)
    port_df["ExpectedLoss"] = np.round(port_df["LoanAmount"] * probs * lgd, 2)
    port_df["Decision"] = np.where(
        probs < cutoff_pd * 0.65,
        "Схвалено",
        np.where(probs < cutoff_pd, "Перевірка", "Відмова"),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Заявок у портфелі", f"{len(port_df):,}")
    k2.metric(
        "Рівень схвалення (Approval Rate)",
        f"{(port_df['Decision'] == 'Схвалено').mean():.1%}",
    )
    k3.metric("Середній Credit Score", f"{port_df['CreditScore'].mean():.0f}")
    k4.metric(
        "Сумарний Expected Loss", f"${port_df['ExpectedLoss'].sum():,.0f}"
    )

    fig_sc = px.histogram(
        port_df,
        x="CreditScore",
        color="Decision",
        nbins=30,
        title="Розподіл заявок за скоринговим балом та рішеннями",
        color_discrete_map={
            "Схвалено": "#2ca02c",
            "Перевірка": "#ff7f0e",
            "Відмова": "#d62728",
        },
    )
    st.plotly_chart(fig_sc, use_container_width=True)
    st.dataframe(port_df.head(20), use_container_width=True)

  # --- ВКЛАДКА 3: МЕТРИКИ ТА ВАГИ АНСАМБЛЮ ---
  with tab3:
    st.subheader("Ваги моделей у фінальному ансамблі")
    w_df = pd.DataFrame(
        list(metrics["weights"].items()), columns=["Модель", "Вага в ансамблі"]
    )
    st.dataframe(w_df, use_container_width=True)

    st.subheader("Метрики якості на крос-валідації та тесті")
    m_df = pd.DataFrame(metrics["models"]).T
    st.dataframe(m_df, use_container_width=True)

    fig_imp = px.bar(
        feat_imp.head(12).sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        title="Важливість ознак ансамблю (Weighted Feature Importance)",
    )
    st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
  main()
