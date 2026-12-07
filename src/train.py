
from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "ml_completion_dataset.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "completion_model.pkl"


def train_models():

    print("Loading ML dataset...")

    df = pd.read_csv(DATA_FILE)

    X = df.drop(columns=["completion_rate"])
    y = df["completion_rate"]

    categorical_features = [
        "genre",
        "content_type",
        "region",
        "age_group",
        "device",
        "platform"
    ]

    numerical_features = [
        "content_duration_minutes",
        "is_weekend"
    ]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    # 80:20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTrain records:", len(X_train))
    print("Test records:", len(X_test))

    # Define three models
    models = {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }

    # 5-Fold Cross Validation
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []
    trained_models = {}

    for name, regressor in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor)
            ]
        )

        # Cross Validation
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=kf,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2"
            },
            n_jobs=1
        )

        cv_mae = -cv_results["test_mae"].mean()
        cv_rmse = -cv_results["test_rmse"].mean()
        cv_r2 = cv_results["test_r2"].mean()

        # Train on complete training data
        pipeline.fit(X_train, y_train)

        # Evaluate on untouched test data
        predictions = pipeline.predict(X_test)

        test_mae = mean_absolute_error(
            y_test, predictions
        )

        test_rmse = mean_squared_error(
            y_test, predictions
        ) ** 0.5

        test_r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "CV_MAE": cv_mae,
            "CV_RMSE": cv_rmse,
            "CV_R2": cv_r2,
            "Test_MAE": test_mae,
            "Test_RMSE": test_rmse,
            "Test_R2": test_r2
        })

        trained_models[name] = pipeline

    # Display comparison
    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print("=" * 90)
    print(results_df.to_string(index=False))

    # Select best model using cross-validation R2
    best_index = results_df["CV_R2"].idxmax()
    best_model_name = results_df.loc[best_index, "Model"]

    best_model = trained_models[best_model_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_FILE)

    print("\nBest Model:", best_model_name)
    print("Saved model:", MODEL_FILE)


if __name__ == "__main__":
    train_models()
