import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


with open("regression_model.pkl", "rb") as file:
    model = pickle.load(file)


with open("regression_scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


app = FastAPI()

class feature(BaseModel):
    MedInc : float = Field(description="Median income of households in a census block group (in units of $10,000)",ge=0)
    HouseAge : float = Field(description="Median age of houses in that block group (years)",ge=0)
    AveRooms : float = Field(description="Average number of rooms per household",ge=0)
    AveBedrms : float = Field(description="Average number of bedrooms per household",ge=0)

class PredictionResponse(BaseModel):
    predicted_price: int
    model_name: str
    status: str

@app.post("/predict", response_model=PredictionResponse)
def price_predict(input_data : feature):
    input_dict = input_data.model_dump()
    new_house = pd.DataFrame([input_dict])


    # Step 4: Apply the same scaling
    new_house_scaled = scaler.transform(new_house)

    # Step 5: Predict house price
    prediction = model.predict(new_house_scaled)

    # Step 6: Display result
    print("Predicted House Value:", prediction[0])
    print("Predicted House Price: $", prediction[0] * 100000)
    predicted_price = round(prediction[0] * 100000)
    return {
        "predicted_price": predicted_price,
        "model_name": "House Price Model",
        "status": "success"
    }
