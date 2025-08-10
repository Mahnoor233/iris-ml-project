# src/model.py

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

def train_model(df):
    # Select features and target
    X = df.drop(columns=["species", "species_encoded"])
    y = df["species_encoded"]

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define parameter grid
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'solver': ['liblinear', 'lbfgs'],
        'max_iter': [100, 200, 500]
    }

    # Initialize GridSearchCV
    grid = GridSearchCV(LogisticRegression(), param_grid, cv=5, scoring='accuracy')
    grid.fit(X_train, y_train)

    print("🔧 Best Parameters Found:", grid.best_params_)

    # Use best estimator
    best_model = grid.best_estimator_

    # Predict on test data
    y_pred = best_model.predict(X_test)

    return best_model, X_test, y_test, y_pred


def evaluate_model(y_test, y_pred):
    print("\n📊 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\n📝 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("✅ Accuracy:", accuracy_score(y_test, y_pred))
    print("✅ Precision (Macro):", precision_score(y_test, y_pred, average='macro'))
    print("✅ Recall (Macro):", recall_score(y_test, y_pred, average='macro'))
    print("✅ F1 Score (Macro):", f1_score(y_test, y_pred, average='macro'))
