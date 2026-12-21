# Titanic Premium Dashboard

Copy your existing `train.csv`, `best_titanic_model.pkl`, and `model_results.csv` into this folder.

Use Python 3.12 and the pinned scikit-learn 1.6.1 version because the saved model was trained with that version.

Run:
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

The dashboard uses Chart.js and Google Fonts CDNs, so charts and fonts need an internet connection.
The prediction pipeline expects nine features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, FamilySize, IsAlone.
Predictions are estimates, not guarantees.
