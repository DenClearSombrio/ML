import io
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.linear_model import LinearRegression

app = FastAPI(title="Duck AI: Decision Support API")

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_STORAGE = "duck_models.pkl"
CONFIG_STORAGE = "farm_config.pkl"

models = {}
farm_config = {"egg_price": 7.0, "feed_cost": 35.0}


def save_state():
    joblib.dump(models, MODEL_STORAGE)
    joblib.dump(farm_config, CONFIG_STORAGE)


@app.on_event("startup")
def load_state():
    global models, farm_config
    try:
        models = joblib.load(MODEL_STORAGE)
        farm_config = joblib.load(CONFIG_STORAGE)
        print("✅ Models loaded successfully.")
    except:
        print("⚠️ No saved models found. Please upload CSV.")


@app.get("/")
def home():
    return {"message": "Duck Farm Production API is online"}


@app.post("/upload-csv")
async def train_system(file: UploadFile = File(...)):
    global models, farm_config

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        if 'Egg_Price_PHP' in df.columns:
            farm_config["egg_price"] = float(df['Egg_Price_PHP'].iloc[-1])

        X = df[['Duck_Count']]

        targets = {
            'feeds': 'Commercial_Feeds_KG',
            'machine_input': 'Machine_Input_KG',
            'waste': 'Waste_Pellets_KG',
            'restaurants': 'Restaurants_Needed',
            'eggs': 'Lay_Eggs'
        }

        models.clear()

        for key, column in targets.items():
            if column in df.columns:
                model = LinearRegression()
                model.fit(X, df[[column]])
                models[key] = model

        save_state()

        return {
            "status": "Success",
            "trained_targets": list(models.keys()),
            "config": farm_config
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training Error: {str(e)}")


@app.get("/predict")
async def predict_analysis(duck_count: int, money_on_hand: float):
    if not models:
        raise HTTPException(status_code=400, detail="Models not trained.")

    X_input = np.array([[duck_count]])

    try:
        pred_eggs = int(max(0, models['eggs'].predict(X_input)[0][0])) if 'eggs' in models else 0
        pred_feeds = float(models['feeds'].predict(X_input)[0][0]) if 'feeds' in models else 0
        pred_machine = float(models['machine_input'].predict(X_input)[0][0]) if 'machine_input' in models else 0
        pred_waste = float(models['waste'].predict(X_input)[0][0]) if 'waste' in models else 0
        pred_restaurants = int(np.ceil(models['restaurants'].predict(X_input)[0][0])) if 'restaurants' in models else 0

        pred_feeds = round(pred_feeds, 2)
        pred_machine = round(pred_machine, 2)
        pred_waste = round(pred_waste, 2)

        income = pred_eggs * farm_config["egg_price"]
        expenses = pred_feeds * farm_config["feed_cost"]
        net_income = income - expenses
        new_money = money_on_hand + net_income

        return {
            "duck_count": duck_count,
            "operational_forecast": {
                "commercial_feeds_kg": pred_feeds,
                "machine_input_kg": pred_machine,
                "waste_pellets_kg": pred_waste,
                "restaurants_needed": pred_restaurants,
                "predicted_eggs": pred_eggs
            },
            "financial_forecast": {
                "income": round(income, 2),
                "expenses": round(expenses, 2),
                "net_income": round(net_income, 2),
                "starting_balance": round(money_on_hand, 2),
                "ending_balance": round(new_money, 2)
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")


@app.get("/forecast-chart")
async def get_chart_data(start_ducks: int, increase_per_day: int, days: int = 7):
    if 'eggs' not in models:
        raise HTTPException(status_code=400, detail="Egg model not trained.")

    chart_data = []
    current_ducks = start_ducks

    for i in range(days):
        X_val = np.array([[current_ducks]])
        eggs = int(models['eggs'].predict(X_val)[0][0])
        income = eggs * farm_config["egg_price"]

        chart_data.append({
            "day": i + 1,
            "duck_count": current_ducks,
            "predicted_income": round(income, 2)
        })

        current_ducks += increase_per_day

    return chart_data


if __name__ == "__main__":
    import uvicorn

    print("🚀 Server starting...")
    print("👉 Open in browser:")
    print("   Local: http://127.0.0.1:8000")
    print("   Network: http://192.168.123.39:8000")

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)