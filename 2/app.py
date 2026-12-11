import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from train import engineer_features

st.set_page_config(
    page_title="Customer Churn Analytics & Retention System",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
  pipeline = joblib.load("models/churn_pipeline.pkl")
  feat_imp = pd.read_csv("models/feature_importance.csv")
  with open("models/metrics.json", "r", encoding="utf-8") as f:
    metrics = json.load(f)
  sample_df = pd.read_csv("models/sample_customers.csv")
  return pipeline, feat_imp, metrics, sample_df


def generate_retention_actions(row: pd.Series) -> list[str]:
  """Персоналізовані бізнес-правила для утримання клієнта."""
  actions = []
  if row["Contract"] == "Month-to-month":
    actions.append("Запропонувати річний контракт зі знижкою 15%")
  if row["TechSupport"] == "No":
    actions.append("Надати безкоштовну техпідтримку на 3 місяці")
  if row["OnlineSecurity"] == "No":
    actions.append("Активувати пакет онлайн-безпеки у подарунок")
  if row["PaymentMethod"] == "Electronic check":
    actions.append("Нарахувати бонус за підключення автооплати карткою")
  if row["MonthlyCharges"] > 80:
    actions.append("Персональний перегляд тарифного плану")
  return actions if actions else ["Програма лояльності / VIP-супровід"]


def main():
  st.title("Система прогнозування відтоку та утримання клієнтів")
  st.caption(
      "Інтелектуальний скоринг ризику відтоку (Churn Prediction) та генератор"
      " стратегій утримання"
  )

  pipeline, feat_imp, metrics, sample_df = load_artifacts()

  # Бічна панель керування
  st.sidebar.header("Налаштування моделі")
  risk_threshold = st.sidebar.slider(
      "Поріг високого ризику (Probability Threshold)",
      min_value=0.30,
      max_value=0.90,
      value=0.65,
      step=0.05,
  )
  uploaded_file = st.sidebar.file_uploader(
      "Завантажити клієнтську базу (CSV)", type=["csv"]
  )

  raw_data = pd.read_csv(uploaded_file) if uploaded_file else sample_df.copy()

  tab1, tab2, tab3 = st.tabs([
      "Аналітика клієнтської бази",
      "Симулятор клієнта (What-If)",
      "Якість та інтерпретація моделі",
  ])

  # --- ВКЛАДКА 1: ПАКЕТНИЙ АНАЛІЗ ---
  with tab1:
    featured_data = engineer_features(raw_data)
    feature_cols = [c for c in featured_data.columns if c != "Churn"]
    probs = pipeline.predict_proba(featured_data[feature_cols])[:, 1]

    scored_df = raw_data.copy()
    scored_df["Churn_Probability"] = np.round(probs, 4)
    scored_df["Risk_Segment"] = np.where(
        probs >= risk_threshold,
        "Високий ризик",
        np.where(probs >= 0.40, "Середній ризик", "Низький ризик"),
    )

    high_risk_df = scored_df[scored_df["Churn_Probability"] >= risk_threshold]
    potential_monthly_loss = high_risk_df["MonthlyCharges"].sum()
    potential_annual_loss = potential_monthly_loss * 12

    # KPI-картки
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всього клієнтів", f"{len(scored_df):,}")
    c2.metric(
        "Середня ймовірність відтоку",
        f"{scored_df['Churn_Probability'].mean():.1%}",
    )
    c3.metric(
        f"Клієнти групи ризику (≥ {risk_threshold:.0%})",
        f"{len(high_risk_df):,}",
        delta=f"{len(high_risk_df)/len(scored_df):.1%} бази",
        delta_color="inverse",
    )
    c4.metric(
        "Річний дохід під ризиком (ARR at Risk)",
        f"${potential_annual_loss:,.0f}",
    )

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
      fig_hist = px.histogram(
          scored_df,
          x="Churn_Probability",
          color="Risk_Segment",
          nbins=25,
          title="Розподіл імовірностей відтоку за сегментами ризику",
          color_discrete_map={
              "Високий ризик": "#d62728",
              "Середній ризик": "#ff7f0e",
              "Низький ризик": "#2ca02c",
          },
      )
      fig_hist.add_vline(x=risk_threshold, line_dash="dash", line_color="black")
      st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
      fig_box = px.box(
          scored_df,
          x="Contract",
          y="Churn_Probability",
          color="Contract",
          title="Залежність ризику відтоку від типу контракту",
      )
      st.plotly_chart(fig_box, use_container_width=True)

    # Блок персоналізованих рекомендацій утримання
    st.subheader(
        f"Пріоритетний список для утримання (Топ-15 із {len(high_risk_df)}"
        " клієнтів)"
    )
    if len(high_risk_df) > 0:
      priority_df = high_risk_df.sort_values(
          "Churn_Probability", ascending=False
      ).head(15).copy()
      priority_df["Рекомендовані дії"] = priority_df.apply(
          lambda r: " | ".join(generate_retention_actions(r)), axis=1
      )
      display_cols = [
          "tenure",
          "Contract",
          "InternetService",
          "MonthlyCharges",
          "Churn_Probability",
          "Рекомендовані дії",
      ]
      st.dataframe(priority_df[display_cols], use_container_width=True)
    else:
      st.success("За обраним порогом клієнтів високого ризику не виявлено.")

  # --- ВКЛАДКА 2: ІНДИВІДУАЛЬНИЙ СИМУЛЯТОР ---
  with tab2:
    st.subheader("Оцінка ризику конкретного клієнта та моделювання утримання")
    s1, s2, s3 = st.columns(3)
    with s1:
      tenure_in = st.slider("Строк обслуговування (місяців)", 1, 72, 6)
      contract_in = st.selectbox(
          "Тип контракту", ["Month-to-month", "One year", "Two year"]
      )
      senior_in = st.selectbox("Пенсійний вік (Senior Citizen)", [0, 1])
    with s2:
      internet_in = st.selectbox(
          "Інтернет-сервіс", ["Fiber optic", "DSL", "No"]
      )
      tech_in = st.selectbox(
          "Технічна підтримка", ["No", "Yes", "No internet service"]
      )
      sec_in = st.selectbox(
          "Онлайн-безпека", ["No", "Yes", "No internet service"]
      )
    with s3:
      pay_in = st.selectbox(
          "Спосіб оплати",
          [
              "Electronic check",
              "Mailed check",
              "Bank transfer (automatic)",
              "Credit card (automatic)",
          ],
      )
      monthly_in = st.number_input("Щомісячний платіж ($)", 18.0, 120.0, 85.0)
      total_in = st.number_input(
          "Сумарні платежі ($)", 18.0, 9000.0, float(monthly_in * tenure_in)
      )

    single_df = pd.DataFrame([{
        "SeniorCitizen": senior_in,
        "tenure": tenure_in,
        "Contract": contract_in,
        "InternetService": internet_in,
        "TechSupport": tech_in,
        "OnlineSecurity": sec_in,
        "PaymentMethod": pay_in,
        "MonthlyCharges": monthly_in,
        "TotalCharges": total_in,
    }])

    single_feat = engineer_features(single_df)
    single_prob = float(pipeline.predict_proba(single_feat)[0, 1])

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
      st.metric("Імовірність відтоку клієнта", f"{single_prob:.1%}")
      if single_prob >= risk_threshold:
        st.error("Статус: ВИСОКИЙ РИЗИК ВІДТОКУ")
      elif single_prob >= 0.40:
        st.warning("Статус: ПОМІРНИЙ РИЗИК")
      else:
        st.success("Статус: ЛОЯЛЬНИЙ КЛІЄНТ")
    with r2:
      st.write("**Рекомендований сценарій утримання:**")
      for action in generate_retention_actions(single_df.iloc[0]):
        st.write(f"- {action}")

  # --- ВКЛАДКА 3: МЕТРИКИ ТА ІНТЕРПРЕТАЦІЯ ---
  with tab3:
    st.subheader(f"Порівняння моделей (Обрана модель: {metrics['best_model']})")
    metrics_table = pd.DataFrame(
        {k: v for k, v in metrics.items() if k != "best_model"}
    ).T
    st.dataframe(metrics_table, use_container_width=True)

    fig_imp = px.bar(
        feat_imp.head(12).sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        title="Важливість ознак моделі (Feature Importance)",
    )
    st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
  main()