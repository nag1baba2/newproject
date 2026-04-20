from src.data_loader import load_data
from src.preprocessing import preprocess
from src.train import train_model
from src.evaluate import evaluate
from sklearn.model_selection import train_test_split
import joblib

# Load data
df = load_data("data/train.csv")

# Preprocess
df = preprocess(df)

# Split
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = train_model(X_train, y_train)

# Evaluate
acc = evaluate(model, X_test, y_test)
print("Accuracy:", acc)

# Save model
joblib.dump(model, "models/model.pkl")

# Save results
with open("results/output.txt", "w") as f:
    f.write(f"Accuracy: {acc}")