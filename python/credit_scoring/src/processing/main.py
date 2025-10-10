import pandas as pd
from typing import Tuple
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

class CreditDataPreprocessor:
    """
    Preprocessor for German Credit Risk dataset
    Handles categorical encoding, numerical scaling, and feature engineering
    """

    def __init__(self):
        self.numerical_features = ['Age', 'Job', 'Credit amount', 'Duration']
        self.categorical_features = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
        self.target_feature = 'Risk'

    def fit_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        """
        Builds a pipeline for processing the data:
          1) Impute + scale numeric
          2) Impute + one-hot categorical
        """

        numeric_tf = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())  # <-- instancia, no la clase
        ])

        categorical_tf = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_tf, self.numerical_features),
                ('cat', categorical_tf, self.categorical_features)
            ],
            remainder='passthrough'
        )

        # Opcional: salida tipo DataFrame si tu versión de sklearn lo soporta
        try:
            preprocessor.set_output(transform="pandas")
        except Exception:
            pass

        X_train = df.drop(columns=[self.target_feature])
        preprocessor.fit(X_train)

        return preprocessor

    def process_data(self, df: pd.DataFrame, preprocessor: ColumnTransformer) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply processing and separate features/target
        """
        df_copy = df.copy()

        # y = objetivo mapeado a 0/1
        y = df_copy[self.target_feature].map({'bad': 0, 'good': 1}).astype('Int64')

        # X = todas las features (sin la columna objetivo)
        X = df_copy.drop(columns=[self.target_feature])

        # Transformar SOLO las features
        X_processed = preprocessor.transform(X)

        return X_processed, y
