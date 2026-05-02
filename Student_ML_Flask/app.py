from flask import Flask, render_template, request
import joblib
import os
import plotly.express as px
import pandas as pd

app = Flask(__name__)

# Load trained model from the app directory (if present)
model = None
app_dir = os.path.dirname(__file__)
# Check model inside app directory
model_path = os.path.join(app_dir, 'model.pkl')
if not os.path.exists(model_path):
    # Fallback: check workspace root (parent of app directory)
    parent_model = os.path.abspath(os.path.join(app_dir, '..', 'model.pkl'))
    if os.path.exists(parent_model):
        model_path = parent_model

if os.path.exists(model_path):
    try:
        model = joblib.load(model_path)
        print(f"Loaded model from: {model_path}")
    except Exception:
        # If loading from app dir fails (e.g., placeholder file), try parent path
        parent_model = os.path.abspath(os.path.join(app_dir, '..', 'model.pkl'))
        if os.path.exists(parent_model):
            try:
                model = joblib.load(parent_model)
                print(f"Loaded model from: {parent_model}")
            except Exception:
                model = None
        else:
            model = None
if model is None:
    print('No usable model found at app or parent paths')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    hours = float(request.form['hours'])
    attendance = float(request.form['attendance'])
    marks = float(request.form['marks'])
    if model is None:
        return render_template('index.html', prediction_text='Model not found — run train_model.py to create model.pkl', confidence=None)
    # Get prediction and confidence (probability) when available
    prediction = model.predict([[hours, attendance, marks]])
    result = "Pass 🎉" if prediction[0] == 1 else "Fail ❌"
    confidence = None
    try:
        probs = model.predict_proba([[hours, attendance, marks]])[0]
        confidence = round(float(max(probs)) * 100, 2)
    except Exception:
        try:
            # fallback: use decision_function if available
            df = model.decision_function([[hours, attendance, marks]])
            confidence = round(float(abs(df[0])) * 100, 2)
        except Exception:
            confidence = None

    # Create interactive Plotly graph HTML (load data from project root)
    graph_html = None
    try:
        data_path = os.path.abspath(os.path.join(app_dir, '..', 'student_data.csv'))
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.lower()
        # Filter based on result
        if prediction[0] == 1:
            filtered_df = df[df['result'] == 1]
            color = 'green'
        else:
            filtered_df = df[df['result'] == 0]
            color = 'red'

        fig = px.scatter(
            filtered_df,
            x='hours',
            y='marks',
            title='Student Data Visualization',
            color_discrete_sequence=[color]
        )
        graph_html = fig.to_html(full_html=False)
    except Exception:
        graph_html = None

    return render_template('index.html', prediction_text=result, graph_html=graph_html)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json() or request.json
    if data is None:
        return {"error": "No JSON body provided"}, 400

    try:
        hours = float(data['hours'])
        attendance = float(data['attendance'])
        marks = float(data['marks'])
    except Exception:
        return {"error": "Invalid input data"}, 400

    if model is None:
        return {"error": "Model not loaded"}, 500

    try:
        proba = model.predict_proba([[hours, attendance, marks]])
        prediction = model.predict([[hours, attendance, marks]])
        confidence = round(float(max(proba[0])) * 100, 2)
    except Exception:
        # Fallback if predict_proba isn't available
        prediction = model.predict([[hours, attendance, marks]])
        confidence = None

    return {
        "result": "Pass" if prediction[0] == 1 else "Fail",
        "confidence": confidence
    }

if __name__ == "__main__":
    app.run(debug=True)