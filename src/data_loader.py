# src/data_loader.py
import pandas as pd
from sklearn.datasets import load_iris

def load_iris_dataset():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({i: species for i, species in enumerate(iris.target_names)})
    return df
