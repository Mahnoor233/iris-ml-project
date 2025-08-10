# src/eda_summary.py
def eda_summary(df):
    print("🔹 Dataset Info:")
    print(df.info())
    print("\n🔹 Statistical Summary:")
    print(df.describe())
    print("\n🔹 Class Distribution:")
    print(df['species'].value_counts())
