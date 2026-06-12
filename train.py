import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv(
    "data/Student Depression Dataset.csv"
)

df.drop("id", axis=1, inplace=True)

target = "Depression"

X = df.drop(target, axis=1)
y = df[target]

encoders = {}

for col in X.select_dtypes(include="object").columns:

    le = LabelEncoder()

    X[col] = le.fit_transform(
        X[col].astype(str)
    )

    encoders[col] = le

with open(
    "models/label_encoders.pkl",
    "wb"
) as f:
    pickle.dump(encoders, f)

feature_columns = X.columns.tolist()

with open(
    "models/feature_columns.pkl",
    "wb"
) as f:
    pickle.dump(feature_columns, f)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

with open(
    "models/scaler.pkl",
    "wb"
) as f:
    pickle.dump(scaler, f)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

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

history = model.fit(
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

print(f"Accuracy : {acc:.4f}")

model.save(
    "models/ann_model.keras"
)