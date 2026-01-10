from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from app.predictor import predict

app = FastAPI(title="Churn Prediction App")


# ----------------------------
# Home Page (Form UI)
# ----------------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>Churn Prediction</title>
        <style>
            body { font-family: Arial; background-color: #f4f6f8; }
            .container { width: 420px; margin: auto; padding: 20px; background: white; border-radius: 8px; }
            h2 { text-align: center; }
            label { font-weight: bold; }
            input, select { width: 100%; padding: 8px; margin: 6px 0 14px; }
            button { width: 100%; padding: 10px; background: #2563eb; color: white; border: none; border-radius: 5px; }
            .result { margin-top: 20px; padding: 12px; border-radius: 6px; }
            .churn { background-color: #fee2e2; color: #991b1b; }
            .no-churn { background-color: #dcfce7; color: #166534; }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Customer Churn Prediction</h2>
            <form action="/predict-ui" method="post">

                <label>Tenure (months)</label>
                <input type="number" name="tenure" required>

                <label>Monthly Charges</label>
                <input type="number" step="0.01" name="MonthlyCharges" required>

                <label>Total Charges</label>
                <input type="number" step="0.01" name="TotalCharges" required>

                <label>Senior Citizen</label>
                <select name="SeniorCitizen">
                    <option value="0">No</option>
                    <option value="1">Yes</option>
                </select>

                <label>Gender</label>
                <select name="gender">
                    <option value="1">Male</option>
                    <option value="0">Female</option>
                </select>

                <label>Partner</label>
                <select name="Partner">
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>

                <label>Dependents</label>
                <select name="Dependents">
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>

                <label>Phone Service</label>
                <select name="PhoneService">
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>

                <label>Paperless Billing</label>
                <select name="PaperlessBilling">
                    <option value="1">Yes</option>
                    <option value="0">No</option>
                </select>

                <label>Multiple Lines</label>
                <select name="MultipleLines">
                    <option value="No phone service">No phone service</option>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                </select>

                <label>Internet Service</label>
                <select name="InternetService">
                    <option value="DSL">DSL</option>
                    <option value="Fiber optic">Fiber optic</option>
                    <option value="No">No</option>
                </select>

                <label>Contract</label>
                <select name="Contract">
                    <option value="Month-to-month">Month-to-month</option>
                    <option value="One year">One year</option>
                    <option value="Two year">Two year</option>
                </select>

                <label>Payment Method</label>
                <select name="PaymentMethod">
                    <option value="Electronic check">Electronic check</option>
                    <option value="Mailed check">Mailed check</option>
                    <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                    <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>

                <button type="submit">Predict</button>
            </form>
        </div>
    </body>
    </html>
    """


# ----------------------------
# Prediction Handler (UI)
# ----------------------------
@app.post("/predict-ui", response_class=HTMLResponse)
def predict_ui(
    tenure: int = Form(...),
    MonthlyCharges: float = Form(...),
    TotalCharges: float = Form(...),
    SeniorCitizen: int = Form(...),
    gender: int = Form(...),
    Partner: int = Form(...),
    Dependents: int = Form(...),
    PhoneService: int = Form(...),
    PaperlessBilling: int = Form(...)
):
    payload = {
        "tenure": tenure,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
        "SeniorCitizen": SeniorCitizen,
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "PaperlessBilling": PaperlessBilling
    }

    result = predict(payload)

    # Simple business explanation (rule-based)
    reasons = []
    if tenure < 6:
        reasons.append("Very low tenure")
    if MonthlyCharges > 80:
        reasons.append("High monthly charges")
    if PaperlessBilling == 1:
        reasons.append("Paperless billing customers churn more often")

    explanation = ", ".join(reasons) if reasons else "No major churn risk factors detected"

    churn_class = "churn" if result["prediction"] == "Yes" else "no-churn"
    churn_text = "WILL CHURN" if result["prediction"] == "Yes" else "WILL NOT CHURN"

    return f"""
    <html>
    <body style="font-family: Arial; background-color: #f4f6f8;">
        <div class="container" style="width:420px;margin:auto;background:white;padding:20px;border-radius:8px;">
            <h2>Prediction Result</h2>
            <div class="result {churn_class}">
                <strong>Prediction:</strong> {churn_text}<br><br>
                <strong>Churn Probability:</strong> {result["churn_probability"]}<br><br>
                <strong>Reason:</strong> {explanation}
            </div>
            <br>
            <a href="/">← Predict another customer</a>
        </div>
    </body>
    </html>
    """
