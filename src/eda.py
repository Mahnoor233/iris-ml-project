# src/eda.py
import seaborn as sns
import matplotlib.pyplot as plt

def plot_pairplot(df):
    sns.pairplot(df, hue="species", palette="Set1")
    plt.suptitle("🔹 Pairplot of Iris Features", y=1.02)
    plt.show()

def plot_correlation(df):
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("🔹 Correlation Heatmap")
    plt.show()

def plot_boxplots(df):
    for col in df.columns[:-2]:  # Skip 'species' and 'species_encoded'
        plt.figure(figsize=(6, 4))
        sns.boxplot(x="species", y=col, data=df)
        plt.title(f"🔹 Boxplot of {col} by Species")
        plt.show()

def plot_countplot(df):
    sns.countplot(x="species", data=df)
    plt.title("🔹 Count of Each Iris Species")
    plt.show()
