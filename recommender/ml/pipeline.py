from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.exceptions import NotFittedError


class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    """
    Minimal transformer that converts semi-structured text columns to a
    multi-hot encoded numpy array compatible with scikit-learn pipelines.
    """

    def __init__(self, separator_pattern: str = r"[;,/]"):
        self.separator_pattern = separator_pattern
        self.classes_: List[str] = []

    def fit(self, X: Iterable, y=None):
        tokens = self._tokenise(X)
        unique_tokens = sorted({token for sample in tokens for token in sample})
        self.classes_ = unique_tokens
        return self

    def transform(self, X: Iterable):
        if not self.classes_:
            raise NotFittedError("MultiLabelBinarizerTransformer has not been fitted yet.")

        tokens = self._tokenise(X)
        class_index = {label: idx for idx, label in enumerate(self.classes_)}
        output = np.zeros((len(tokens), len(self.classes_)), dtype=float)

        for row_idx, sample_tokens in enumerate(tokens):
            for token in sample_tokens:
                if token in class_index:
                    output[row_idx, class_index[token]] = 1.0
        return output

    def get_feature_names_out(self, input_features=None):
        base = input_features[0] if input_features else "feature"
        return np.array([f"{base}__{label}" for label in self.classes_], dtype=object)

    def _tokenise(self, X: Iterable) -> List[List[str]]:
        if isinstance(X, pd.DataFrame):
            X = X.iloc[:, 0]
        elif isinstance(X, np.ndarray):
            if X.ndim == 2 and X.shape[1] == 1:
                X = X[:, 0]
        if isinstance(X, pd.Series):
            series = X.fillna("")
        else:
            series = pd.Series(list(X)).fillna("")

        results: List[List[str]] = []
        pattern = re.compile(self.separator_pattern)
        for value in series:
            tokens = [
                token.strip().lower()
                for token in pattern.split(str(value))
                if token.strip()
            ]
            results.append(tokens)
        return results


NUMERIC_FEATURES = ['age', 'gpa', 'math score', 'science score', 'english score', 'salary expectation']
CATEGORICAL_FEATURES = ['education level', 'ug course', 'preferred work environment']
MULTI_VALUE_FEATURES = ['technical skills', 'soft skills', 'interests']
TARGET_COLUMN = 'target career'
COLUMN_ALIASES = {
    'age': ['age', 'Age'],
    'gpa': ['gpa', 'GPA', 'percentage'],
    'math score': ['math score', 'math_score', 'Math Score'],
    'science score': ['science score', 'science_score', 'Science Score'],
    'english score': ['english score', 'english_score', 'English Score'],
    'education level': ['education level', 'education_level', 'Education Level'],
    'ug course': ['ug course', 'ug_course', 'UG Course', 'Undergraduate Course', 'course in ug', 'What was your course in UG?'],
    'preferred work environment': ['preferred work environment', 'preferred_work_environment', 'Preferred Work Environment'],
    'technical skills': ['technical skills', 'technical_skills', 'Technical Skills'],
    'soft skills': ['soft skills', 'soft_skills', 'Soft Skills'],
    'interests': ['interests', 'What are your interests?', 'Interests'],
    'salary expectation': ['salary expectation', 'salary_expectation', 'Salary Expectation'],
    'target career': ['target career', 'target_career', 'Target Career'],
}


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                'numeric',
                Pipeline(
                    steps=[
                        ('imputer', SimpleImputer(strategy='median')),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                'categorical',
                Pipeline(
                    steps=[
                        ('imputer', SimpleImputer(strategy='most_frequent')),
                        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
            *[
                (
                    feature.replace(' ', '_'),
                    Pipeline(
                        steps=[
                            ('binarizer', MultiLabelBinarizerTransformer()),
                        ]
                    ),
                    feature,
                )
                for feature in MULTI_VALUE_FEATURES
            ],
        ],
        remainder='drop',
        sparse_threshold=0.0,
    )


def build_pipeline(max_depth: int = 10) -> Pipeline:
    preprocessor = build_preprocessor()
    classifier = DecisionTreeClassifier(
        criterion='gini',
        max_depth=max_depth,
        min_samples_leaf=5,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', classifier),
        ]
    )


def load_training_dataframe(csv_path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(csv_path)
    dataframe = _normalise_column_names(dataframe)
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + MULTI_VALUE_FEATURES + [TARGET_COLUMN]

    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f'Dataset is missing columns: {missing_columns}')

    trimmed = dataframe[required_columns].copy()

    for column in NUMERIC_FEATURES:
        trimmed[column] = pd.to_numeric(trimmed[column], errors='coerce')
    if 'gpa' in trimmed.columns:
        trimmed['gpa'] = trimmed['gpa'].apply(lambda v: v / 25.0 if pd.notna(v) and v > 10 else v)

    for column in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        trimmed[column] = (
            trimmed[column]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({'nan': np.nan})
        )

    for column in MULTI_VALUE_FEATURES:
        trimmed[column] = (
            trimmed[column]
            .astype(str)
            .str.replace('\n', ' ', regex=False)
            .str.strip()
        )

    trimmed = trimmed.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    trimmed[TARGET_COLUMN] = trimmed[TARGET_COLUMN].str.title()

    return trimmed


def _normalise_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    renamed = dataframe.copy()

    lower_map = {col.lower(): col for col in dataframe.columns}

    for canonical, aliases in COLUMN_ALIASES.items():
        canonical_lower = canonical.lower()
        if canonical in renamed.columns:
            continue
        matched_column = None
        for alias in aliases:
            alias_lower = alias.lower()
            if alias in renamed.columns:
                matched_column = alias
                break
            if alias_lower in lower_map:
                matched_column = lower_map[alias_lower]
                break

        if matched_column:
            renamed = renamed.rename(columns={matched_column: canonical})

    return renamed

