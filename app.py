from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
DATA = BASE / "train.csv"
MODEL = BASE / "best_titanic_model.pkl"
RESULTS = BASE / "model_results.csv"

def read_data():
    return pd.read_csv(DATA) if DATA.exists() else pd.DataFrame()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/dashboard")
def dashboard():
    df = read_data()
    if df.empty:
        return jsonify({"error": "train.csv is missing or empty"}), 500
    survived = int(df["Survived"].sum())
    age_bins = pd.cut(df["Age"], [0,12,18,30,45,60,100],
                      labels=["0–12","13–18","19–30","31–45","46–60","60+"])
    return jsonify({
        "total": len(df), "survived": survived,
        "not_survived": len(df)-survived,
        "rate": round(survived/len(df)*100,1),
        "age": round(float(df["Age"].mean()),1),
        "fare": round(float(df["Fare"].mean()),2),
        "gender": (df.groupby("Sex")["Survived"].mean()*100).round(1).to_dict(),
        "class_rate": {str(k):v for k,v in (df.groupby("Pclass")["Survived"].mean()*100).round(1).to_dict().items()},
        "class_count": {str(k):int(v) for k,v in df["Pclass"].value_counts().sort_index().to_dict().items()},
        "age_rate": (df.assign(AgeGroup=age_bins).groupby("AgeGroup", observed=False)["Survived"].mean()*100).fillna(0).round(1).to_dict(),
        "port": df.groupby("Embarked")["Survived"].mean().mul(100).round(1).dropna().to_dict()
    })

@app.route("/api/passengers")
def passengers():
    df = read_data()
    if df.empty:
        return jsonify({"error":"train.csv is missing"}), 500
    cols = ["PassengerId","Pclass","Sex","Age","Fare","Embarked","Survived"]
    return jsonify(df[cols].head(200).astype(object).where(pd.notna(df[cols]), None).to_dict("records"))

@app.route("/api/models")
def models():
    if not RESULTS.exists():
        return jsonify({"error":"model_results.csv is missing"}), 404
    return jsonify(pd.read_csv(RESULTS).fillna("").to_dict("records"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not MODEL.exists():
            return jsonify({"error":"best_titanic_model.pkl is missing"}), 500
        model = joblib.load(MODEL)
        d = request.get_json(force=True)
        pclass, sex = int(d["pclass"]), str(d["sex"]).lower()
        age, sibsp, parch = float(d["age"]), int(d["sibsp"]), int(d["parch"])
        fare, embarked = float(d["fare"]), str(d["embarked"]).upper()
        if pclass not in (1,2,3) or sex not in ("male","female") or embarked not in ("C","Q","S"):
            return jsonify({"error":"Check class, gender and port values."}), 400
        if not (0 <= age <= 100 and sibsp >= 0 and parch >= 0 and fare >= 0):
            return jsonify({"error":"Enter valid non-negative values."}), 400
        family = sibsp + parch + 1
        row = pd.DataFrame([{
            "Pclass":pclass, "Sex":sex, "Age":age, "SibSp":sibsp,
            "Parch":parch, "Fare":fare, "Embarked":embarked,
            "FamilySize":family, "IsAlone":int(family == 1)
        }])
        pred = int(model.predict(row)[0])
        prob = round(float(model.predict_proba(row)[0][1])*100,1) if hasattr(model,"predict_proba") else None
        return jsonify({"prediction":pred, "label":"Survived" if pred else "Not survived", "probability":prob})
    except Exception:
        app.logger.exception("Prediction error")
        return jsonify({"error":"Prediction failed. Confirm model feature names and scikit-learn version."}), 500

if __name__ == "__main__":
    app.run(debug=True)
