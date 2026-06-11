from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
import joblib
from model import HousingPriceANN

app = FastAPI()

# Load trained model
model = HousingPriceANN()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# Load scaler
scaler = joblib.load("scaler.pkl")

# Input schema (8 features)
class HouseInput(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.post("/predict")
def predict(data: HouseInput):
    # Convert input to array in correct order
    features = np.array([[
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]])

    # Apply SAME scaling as training
    features_scaled = scaler.transform(features)

    # Convert to tensor
    x = torch.tensor(features_scaled, dtype=torch.float32)

    with torch.no_grad():
        prediction = model(x)

    return {
        "predicted_house_price": float(prediction.item())
    }
