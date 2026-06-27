from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from pathlib import Path
import joblib
app = FastAPI()
SCRIPT_DIR = Path(__file__).resolve().parent
FILE_PATH = SCRIPT_DIR / "adult_pline.pkl"
pipeline = joblib.load(FILE_PATH)
class Adult(BaseModel):
    age:int
    education_num:int
    capital_gain:int
    capital_loss:int
    hours_per_week:int
    workclass: str
    occupation:str
    marital_status:str
    relationship:str
    sex:str
    education:str
@app.get("/")
def home():
    return {"message": "API is running"}    
@app.post("/predict")
def predict(adult: Adult):
    data = pd.DataFrame([adult.model_dump()])
    prediction = pipeline.predict(data)
    return {"prediction": int(prediction[0])}

if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))