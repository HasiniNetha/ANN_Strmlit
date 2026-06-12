import pickle
import pandas as pd

from tensorflow.keras.models import load_model

model = load_model(
    "models/ann_model.keras"
)

with open(
    "models/scaler.pkl",
    "rb"
) as f:
    scaler = pickle.load(f)

with open(
    "models/encoders.pkl",
    "rb"
) as f:
    encoders = pickle.load(f)

with open(
    "models/feature_columns.pkl",
    "rb"
) as f:
    feature_columns = pickle.load(f)

def predict_depression(user_data):

    df = pd.DataFrame([user_data])

    for col, encoder in encoders.items():

        df[col] = df[col].astype(str)

        df[col] = encoder.transform(
            df[col]
        )

    df = df[feature_columns]

    scaled = scaler.transform(df)

    prediction = model.predict(
        scaled,
        verbose=0
    )[0][0]

    return float(prediction)