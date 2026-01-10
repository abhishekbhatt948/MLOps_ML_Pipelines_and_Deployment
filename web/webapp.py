from fastapi import FastAPI, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
import requests
from fastapi import Body
from web.churn_prediction_service import prediction_service

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI()

app.mount("/static",StaticFiles(directory=BASE_DIR / "web" / "static"),name="static")

templates = Jinja2Templates(directory=BASE_DIR / "web" / "templates")

API_URL = "http://localhost:8000/predict_api"

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )

@app.post("/predict_api")
def predict_api(customer_data: dict = Body(...)):
    """
    JSON-based ML inference endpoint used by AJAX
    """
    return prediction_service.predict(customer_data)

@app.get("/predict")
def predict_form(request: Request):
    return templates.TemplateResponse("predict.html", {"request": request})


@app.get("/about")
def about(request: Request):
    return templates.TemplateResponse(
        "about.html",
        {"request": request}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("webapp:app", host="0.0.0.0", port=8000, reload=True)
