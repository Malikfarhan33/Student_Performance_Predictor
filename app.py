from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))
columns = pickle.load(open("model/columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    input_data = {
        "G1": int(request.form["g1"]),
        "G2": int(request.form["g2"]),
        "studytime": int(request.form["studytime"]),
        "failures": int(request.form["failures"]),
        "absences": int(request.form["absences"]),
        "goout": int(request.form["goout"])
    }

    # Convert to dataframe
    df = pd.DataFrame([input_data])

    # Match training columns
    df = df.reindex(columns=columns, fill_value=0)

    # Prediction
    pred = model.predict(df)[0]

    # Result styling
    if pred == 2:
        result = "High Performer 🟢"
        color = "#28a745"

    elif pred == 1:
        result = "Average Performer 🟡"
        color = "#ffc107"

    else:
        result = "Low Performer 🔴"
        color = "#dc3545"

    return render_template(
        "index.html",
        prediction_text=result,
        color=color
    )

if __name__ == "__main__":
    app.run(debug=True)