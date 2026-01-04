from preprocess import load_and_preprocess_data
from model import train_model
from evaluate import evaluate_model
from sklearn.model_selection import train_test_split

def main():
    X, y = load_and_preprocess_data("dataset/train.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)

    mae, rmse, r2 = evaluate_model(model, X_test, y_test)

    print("Model Evaluation Results")
    print("-------------------------")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R² Score: {r2:.4f}")

if __name__ == "__main__":
    main()
