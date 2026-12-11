import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# Завантаження збережених компонентів
MODEL_PATH = os.path.join("models", "house_price_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")
FEATURES_PATH = os.path.join("models", "feature_names.pkl")

model = None
scaler = None
feature_names = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(FEATURES_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURES_PATH)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None
    }), 200


@app.route("/predict/price", methods=["POST"])
def predict_price():
    if model is None or scaler is None or feature_names is None:
        return jsonify({
            "error": "Модель не завантажена. Запустіть спочатку train.py"
        }), 500

    try:
        data = request.get_json(force=True)
        df = pd.DataFrame([data])

        # Розрахунок додаткових ознак (Feature Engineering)
        if "rooms_per_household" not in df.columns:
            df["rooms_per_household"] = df["AveRooms"] / df["AveOccup"]
        if "bedrooms_per_room" not in df.columns:
            df["bedrooms_per_room"] = df["AveBedrms"] / df["AveRooms"]

        # Перевірка наявності всіх потрібних колонок
        missing = [col for col in feature_names if col not in df.columns]
        if missing:
            return jsonify({"error": f"Відсутні обов'язкові параметри: {missing}"}), 400

        # Вирівнювання колонок у правильному порядку та стандартизація
        df_ordered = df[feature_names]
        scaled_features = scaler.transform(df_ordered)

        # Отримання прогнозу (в сотнях тисяч $)
        prediction = model.predict(scaled_features)[0]
        # Перевід в абсолютну доларову суму для зрозумілості бізнес-метрик
        predicted_price_dollars = float(prediction * 100_000)

        return jsonify({
            "predicted_price_usd": round(predicted_price_dollars, 2),
            "price_range_usd": {
                "min": round(predicted_price_dollars * 0.95, 2),
                "max": round(predicted_price_dollars * 1.05, 2)
            },
            "status": "success"
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)