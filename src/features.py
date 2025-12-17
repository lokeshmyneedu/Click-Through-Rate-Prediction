import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class SafeLabelEncoder(BaseEstimator, TransformerMixin):
    """
    Encodes categorical features as integers. 
    Handles unseen categories in production by assigning them a 'cutoff' index.
    """
    def __init__(self, cat_features):
        self.cat_features = cat_features
        self.mapping = {}

    def fit(self, X, y=None):
        for col in self.cat_features:
            # Create a simple map: Category -> Integer ID
            # Keep top 10,000 categories, group rest as "Other" to control cardinality
            counts = X[col].value_counts()
            top_cats = counts.head(10000).index
            self.mapping[col] = {cat: i for i, cat in enumerate(top_cats)}
        return self

    def transform(self, X):
        X_copy = X.copy()
        for col in self.cat_features:
            # Map known categories, fill unknown with -1 (or new ID)
            map_dict = self.mapping.get(col, {})
            X_copy[col] = X_copy[col].map(map_dict).fillna(-1).astype(int)
        return X_copy