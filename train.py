import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ======================
# LOAD DATA
# ======================

df = pd.read_csv(
    "data/Student Depression Dataset.csv"
)

if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)

# ======================
# HANDLE MISSING VALUES
# ======================

for col in df.columns:

    if df[col].dtype == "object":

        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

    else:

        df[col] = df[col].fillna(
            df[col].median()
        )

# ======================
# TARGET
# ======================

TARGET = "Depression"

X = df.drop(TARGET, axis=1)
y = df[TARGET]

# ======================
# SAVE CATEGORIES
# ======================

categories = {}

for col in X.select_dtypes(include="object").columns:

    categories[col] = sorted(
        X[col].astype(str).unique()
    )

with open(
    "models/categories.pkl",
    "wb"
) as f:
    pickle.dump(categories, f)

# ======================
# LABEL ENCODING
# ======================

encoders = {}

for col in X.select_dtypes(include="object").columns:

    le = LabelEncoder()

    X[col] = le.fit_transform(
        X[col].astype(str)
    )

    encoders[col] = le

with open(
    "models/encoders.pkl",
    "wb"
) as f:
    pickle.dump(encoders, f)

# ======================
# FEATURE LIST
# ======================

feature_columns = X.columns.tolist()

with open(
    "models/feature_columns.pkl",
    "wb"
) as f:
    pickle.dump(feature_columns, f)

# ======================
# SCALE
# ======================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

with open(
    "models/scaler.pkl",
    "wb"
) as f:
    pickle.dump(scaler, f)

# ======================
# SPLIT
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================
# ANN
# ======================

model = Sequential([

    Dense(
        64,
        activation="relu",
        input_shape=(X_train.shape[1],)
    ),

    Dropout(0.3),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.2),

    Dense(
        16,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model.fit(
    X_train,
    y_train,
    validation_split=0.1,
    epochs=30,
    batch_size=64,
    callbacks=[early_stop]
)

loss, acc = model.evaluate(
    X_test,
    y_test
)

print("Accuracy:", round(acc, 4))

model.save(
    "models/ann_model.keras"
)