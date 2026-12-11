import os
import joblib
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Аналітична система оцінки нерухомості",
    page_icon="🏢",
    layout="wide"
)

st.title("Система аналізу та прогнозування вартості нерухомості")
st.caption("Багатомодельний аналіз (Scikit-learn) • Flask API • Інтерактивний дашборд")

API_BASE = os.getenv("API_URL", "http://127.0.0.1:5000")
API_PREDICT = f"{API_BASE}/predict/price"
API_HEALTH = f"{API_BASE}/health"

# Перевірка статусу API
with st.sidebar:
    st.header("⚙️ Моніторинг сервісів")
    try:
        r = requests.get(API_HEALTH, timeout=2)
        if r.status_code == 200:
            st.success("🟢 Flask API активний")
        else:
            st.warning(f"🟡 API повернув {r.status_code}")
    except Exception:
        st.error("🔴 Flask API не підключений (порт 5000)")

    st.markdown("---")
    st.markdown("**Стек технологій:**")
    st.code("Python 3.11\nScikit-learn\nFlask API\nStreamlit\nPlotly", language="text")

# Верхній блок: інтерактивний розрахунок
col_input, col_pred = st.columns([1, 1], gap="large")

with col_input:
    st.subheader("Вхідні параметри нерухомості")
    med_inc = st.slider("Медіанний дохід у районі ($10k)", 0.5, 15.0, 8.32, 0.1)
    house_age = st.slider("Вік будівлі (років)", 1.0, 60.0, 41.0, 1.0)
    ave_rooms = st.number_input("Середня к-сть кімнат", 1.0, 20.0, 6.98, 0.1)
    ave_bedrms = st.number_input("Середня к-сть спалень", 0.5, 10.0, 1.02, 0.1)
    population = st.number_input("Населення кварталу", 10.0, 5000.0, 322.0, 10.0)
    ave_occup = st.number_input("Осіб на домогосподарство", 1.0, 10.0, 2.55, 0.1)

    c_lat, c_lon = st.columns(2)
    with c_lat:
        latitude = st.number_input("Широта (Lat)", value=37.88, format="%.2f")
    with c_lon:
        longitude = st.number_input("Довгота (Lon)", value=-122.23, format="%.2f")

    calc_btn = st.button("Розрахувати ринкову вартість", use_container_width=True)

with col_pred:
    st.subheader("Результат оцінки API")
    if calc_btn:
        payload = {
            "MedInc": float(med_inc),
            "HouseAge": float(house_age),
            "AveRooms": float(ave_rooms),
            "AveBedrms": float(ave_bedrms),
            "Population": float(population),
            "AveOccup": float(ave_occup),
            "Latitude": float(latitude),
            "Longitude": float(longitude)
        }
        try:
            res = requests.post(API_PREDICT, json=payload, timeout=5)
            if res.status_code == 200:
                data = res.json()
                price = data.get("predicted_price_usd", 0)
                price_min = data.get("price_range_usd", {}).get("min", 0)
                price_max = data.get("price_range_usd", {}).get("max", 0)

                st.success("Розрахунок завершено успішно!")
                st.metric("Прогнозована вартість", f"${price:,.2f}")
                st.info(f"Довірчий інтервал ризику (±5%): **${price_min:,.2f} — ${price_max:,.2f}**")

                # Індикатор ціни
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=price,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Ціновий діапазон ринку ($)"},
                    gauge={
                        'axis': {'range': [0, 600000]},
                        'bar': {'color': "#2563eb"},
                        'steps': [
                            {'range': [0, 200000], 'color': "#e2e8f0"},
                            {'range': [200000, 400000], 'color': "#cbd5e1"},
                            {'range': [400000, 600000], 'color': "#94a3b8"}
                        ]
                    }
                ))
                fig_gauge.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
            else:
                st.error(f"Помилка API ({res.status_code}): {res.text}")
        except Exception as e:
            st.error(f"Не вдалося з'єднатися з API: {e}")
    else:
        st.info("Введіть параметри житла та натисніть кнопку для запиту до API.")

st.divider()

# Нижня аналітична секція з 4 графіками
st.subheader("Дослідницький аналіз (EDA) та бенчмарк моделей")
tab_models, tab_corr, tab_residuals, tab_map = st.tabs([
    "Порівняння моделей",
    "Теплокарта кореляцій",
    "Точність предикту (Residuals)",
    "Геолокація"
])

with tab_models:
    comp_path = os.path.join("models", "models_comparison.pkl")
    if os.path.exists(comp_path):
        comp_df = joblib.load(comp_path)
        col_t1, col_t2 = st.columns([1, 1])
        with col_t1:
            st.write("##### Таблиця результатів на тестовій вибірці")
            st.dataframe(comp_df, use_container_width=True)
        with col_t2:
            fig_comp = px.bar(
                comp_df,
                x="Модель",
                y="R2 Score",
                color="R2 Score",
                text="R2 Score",
                color_continuous_scale="Blues",
                title="Порівняння точності моделей за коефіцієнтом R²"
            )
            fig_comp.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig_comp.update_layout(height=350)
            st.plotly_chart(fig_comp, use_container_width=True)
    else:
        st.warning("Запустіть спочатку `python train.py` для формування бенчмарку моделей.")

with tab_corr:
    corr_path = os.path.join("models", "corr_matrix.pkl")
    if os.path.exists(corr_path):
        corr_matrix = joblib.load(corr_path)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Матриця лінійних кореляцій ознак (Pearson Correlation)"
        )
        fig_corr.update_layout(height=500)
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.warning("Файл кореляцій відсутній. Перенавчіть модель через `python train.py`.")

with tab_residuals:
    res_path = os.path.join("models", "residuals_df.pkl")
    if os.path.exists(res_path):
        res_df = joblib.load(res_path)
        fig_scatter = px.scatter(
            res_df,
            x="Фактична ціна ($)",
            y="Прогнозована ціна ($)",
            opacity=0.6,
            title="Фактичні vs Прогнозовані ціни (Random Forest Regressor)",
            trendline="ols"
        )
        fig_scatter.update_layout(height=450)
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("Файл залишків відсутній. Запустіть `python train.py`.")

with tab_map:
    df_loc = pd.DataFrame({"latitude": [latitude], "longitude": [longitude]})
    st.map(df_loc, zoom=7)