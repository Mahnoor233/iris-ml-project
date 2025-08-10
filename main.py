# main.py

from src.data_loader import load_iris_dataset
from src.preprocessing import clean_data
from src.eda import plot_pairplot, plot_correlation, plot_boxplots, plot_countplot
from src.eda_summary import eda_summary
from src.model import train_model, evaluate_model

def main():
    # Step 1: Load the dataset
    df = load_iris_dataset()

    # Step 2: Clean/preprocess the data
    df = clean_data(df)

    # Step 3: Perform EDA
    eda_summary(df)
    plot_pairplot(df)
    plot_correlation(df)
    plot_boxplots(df)
    plot_countplot(df)

    # Step 4: Train the model
    model, X_test, y_test, y_pred = train_model(df)

    # Step 5: Evaluate the model
    evaluate_model(y_test, y_pred)

if __name__ == "__main__":
    main()
