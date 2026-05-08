from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle

# ============================
# 🚀 APP
# ============================

app = Flask(__name__)
CORS(app)

# ============================
# 🤖 CARGAR MODELO
# ============================

with open("modelo.pkl", "rb") as f:
    modelo = pickle.load(f)

# ============================
# 🏠 HOME
# ============================

@app.route("/")
def home():
    return {
        "mensaje": "API Banco ML activa",
        "estado": "OK"
    }

# ============================
# 🔮 PREDICCIÓN
# ============================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        # ========================
        # VALIDACIÓN DE DATOS
        # ========================

        if not data:
            return jsonify({"error": "No se enviaron datos"}), 400

        edad = float(data.get("edad", 0))
        ingresos = float(data.get("ingresos", 0))
        deuda = float(data.get("deuda", 0))

        # ========================
        # INPUT MODELO
        # ========================

        X = np.array([[edad, ingresos, deuda]])

        pred = modelo.predict(X)[0]
        prob = modelo.predict_proba(X)[0][1]

        # ========================
        # RESPUESTA
        # ========================

        if prob < 0.3:
            nivel = "BAJO"
        elif prob < 0.7:
            nivel = "MEDIO"
        else:
            nivel = "ALTO"

        return jsonify({
            "riesgo": int(pred),
            "probabilidad": round(float(prob), 4),
            "nivel_riesgo": nivel
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# ============================
# ▶️ RUN LOCAL
# ============================

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )