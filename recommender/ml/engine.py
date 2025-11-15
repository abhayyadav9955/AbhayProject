from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import re
import math
from django.conf import settings
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .pipeline import (
    CATEGORICAL_FEATURES,
    MULTI_VALUE_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_pipeline,
    load_training_dataframe,
)


ARTIFACT_DIR = Path(settings.BASE_DIR) / 'recommender' / 'ml' / 'artifacts'
ARTIFACT_PATH = ARTIFACT_DIR / 'career_recommender.joblib'
DATASET_PATH = Path(settings.BASE_DIR) / 'Dataset for project.csv'


@dataclass
class PredictionResult:
    recommended_career: str
    confidence: float
    top_alternatives: List[Dict[str, float]]
    explanation: str
    feature_snapshot: Dict[str, object]


class CareerPathRecommender:
    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.pipeline = artifact['pipeline']
        self.numeric_stats = artifact.get('numeric_stats', {})
        self.evaluation = artifact.get('evaluation', {})

    @classmethod
    def load(cls, force: bool = False) -> 'CareerPathRecommender':
        if force or not ARTIFACT_PATH.exists():
            train_and_save()
        artifact = joblib.load(ARTIFACT_PATH)
        return cls(artifact)

    def predict(self, payload: Dict[str, object], top_n: int = 3) -> PredictionResult:
        features_df = self._prepare_dataframe(payload)
        proba = self.pipeline.predict_proba(features_df)[0]
        classes = self.pipeline.named_steps['classifier'].classes_
        sorted_indices = np.argsort(proba)[::-1]
        try:
            from recommender.models import Career
            careers_map = {c.title: [s.strip().lower() for s in c.skills_list()] for c in Career.objects.all()}
        except Exception:
            careers_map = {}
        tokens = set(
            [s.strip().lower() for s in re.split(r"[;,/]", str(payload.get('technical_skills', ''))) if s.strip()] +
            [s.strip().lower() for s in re.split(r"[;,/]", str(payload.get('soft_skills', ''))) if s.strip()] +
            [s.strip().lower() for s in re.split(r"[;,/]", str(payload.get('interests', ''))) if s.strip()]
        )
        class_dist = self.evaluation.get('class_distribution', {})
        total_count = sum(class_dist.values()) or 1
        combined_scores = []
        max_proba = float(np.max(proba))
        for idx in sorted_indices:
            label = str(classes[idx])
            skills = careers_map.get(label, [])
            match = 0.0
            if skills:
                matched = [s for s in skills if s in tokens]
                match = float(len(matched)) / float(len(skills)) if skills else 0.0
            weight = 0.75 if max_proba >= 0.5 else 0.5
            combined = weight * float(proba[idx]) + (1.0 - weight) * match
            prior = (class_dist.get(label) or 0) / total_count
            bias_factor = max(0.6, 1.0 - 0.5 * prior)
            combined *= bias_factor
            combined_scores.append((idx, combined, match))
        combined_scores.sort(key=lambda t: t[1], reverse=True)
        if combined_scores and combined_scores[0][2] < 0.2 and max_proba < 0.35:
            combined_scores.sort(key=lambda t: t[2], reverse=True)
        top_indices = [idx for idx, _, _ in combined_scores[:top_n]]
        top_alternatives = [
            {
                'career': str(classes[idx]),
                'confidence': float(round(proba[idx] * 100, 2)),
            }
            for idx in top_indices
        ]
        primary = top_alternatives[0]
        explanation = self._build_explanation(payload, primary['career'])
        feature_snapshot = self._build_snapshot(payload)

        return PredictionResult(
            recommended_career=primary['career'],
            confidence=primary['confidence'],
            top_alternatives=top_alternatives,
            explanation=explanation,
            feature_snapshot=feature_snapshot,
        )

    def _prepare_dataframe(self, payload: Dict[str, object]) -> pd.DataFrame:
        prepared = {}
        for feature in NUMERIC_FEATURES:
            value = payload.get(feature.replace(' ', '_'))
            prepared[feature] = float(value) if value is not None else np.nan

        for feature in CATEGORICAL_FEATURES:
            key = feature.replace(' ', '_')
            value = payload.get(key, '')
            prepared[feature] = str(value).strip().lower()

        for feature in MULTI_VALUE_FEATURES:
            key = feature.replace(' ', '_')
            value = payload.get(key, '')
            if isinstance(value, list):
                value = '; '.join(value)
            prepared[feature] = str(value)

        features_df = pd.DataFrame([prepared])
        return features_df

    def _build_explanation(self, payload: Dict[str, object], career: str) -> str:
        highlights: List[str] = []

        for feature in ('gpa', 'math_score', 'science_score', 'english_score'):
            value = payload.get(feature)
            stats_key = feature.replace('_', ' ')
            average = self.numeric_stats.get(stats_key)
            if value is not None and average is not None and value >= average:
                highlights.append(f"{feature.replace('_', ' ').title()} above cohort average")

        technical = payload.get('technical_skills', '')
        tokens = [s.strip() for s in re.split(r"[;,/]", str(technical)) if s.strip()]
        top_skills = tokens[:3]
        if top_skills:
            highlights.append(f"Technical skills in {', '.join(top_skills)}")

        interests = payload.get('interests', '')
        top_interests = [s.strip() for s in re.split(r"[;,/]", str(interests)) if s.strip()][:2]
        if top_interests:
            highlights.append(f"Interest towards {', '.join(top_interests)} domains")

        if not highlights:
            highlights.append("Profile aligns with historical placements in the dataset")

        if payload.get('ug_course'):
            highlights.append(f"UG course: {str(payload.get('ug_course')).title()}")
        name = payload.get('full_name') or 'The student'
        return f"{name} shows {'; '.join(highlights)}. This pattern closely matches successful {career} profiles."

    def _build_snapshot(self, payload: Dict[str, object]) -> Dict[str, object]:
        return {
            'age': payload.get('age'),
            'education_level': payload.get('education_level'),
            'ug_course': payload.get('ug_course'),
            'preferred_work_environment': payload.get('preferred_work_environment'),
            'technical_skills': [skill.strip() for skill in str(payload.get('technical_skills', '')).split(';') if skill.strip()],
            'soft_skills': [skill.strip() for skill in str(payload.get('soft_skills', '')).split(';') if skill.strip()],
            'interests': [interest.strip() for interest in str(payload.get('interests', '')).split(';') if interest.strip()],
            'gpa': payload.get('gpa'),
            'math_score': payload.get('math_score'),
            'science_score': payload.get('science_score'),
            'english_score': payload.get('english_score'),
            'salary_expectation': payload.get('salary_expectation'),
        }

    def evaluation_summary(self) -> Dict[str, object]:
        return self.evaluation


def train_and_save(dataset_path: Optional[Path] = None) -> Dict[str, object]:
    dataset_path = dataset_path or DATASET_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f'Dataset not found at {dataset_path}')

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = load_training_dataframe(dataset_path)
    X = dataframe.drop(columns=[TARGET_COLUMN])
    y = dataframe[TARGET_COLUMN]

    class_distribution = y.value_counts()
    excluded_classes = {}
    if (class_distribution < 2).any():
        excluded_classes = class_distribution[class_distribution < 2].to_dict()
        dataframe = dataframe[~dataframe[TARGET_COLUMN].isin(excluded_classes.keys())].reset_index(drop=True)
        X = dataframe.drop(columns=[TARGET_COLUMN])
        y = dataframe[TARGET_COLUMN]
        class_distribution = y.value_counts()

    if y.empty:
        raise ValueError('Not enough data to train the model after filtering rare classes.')

    stratify_labels = y if class_distribution.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_labels,
    )

    pipeline = build_pipeline()

    min_class_count = class_distribution.min()
    cv_splits = max(2, min(5, int(min_class_count)))

    param_grid = {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': [5, 10, 15, 20, None],
        'classifier__min_samples_leaf': [1, 3, 5, 10],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__class_weight': [None, 'balanced'],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42),
        scoring='f1_macro',
        n_jobs=-1,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    best_pipeline = grid.best_estimator_

    y_pred = best_pipeline.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    labels = best_pipeline.named_steps['classifier'].classes_
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    top_confusions = _extract_top_confusions(cm, labels)

    feature_names = best_pipeline.named_steps['preprocessor'].get_feature_names_out()
    importances = best_pipeline.named_steps['classifier'].feature_importances_
    top_features = sorted(
        [
            {'feature': feature_names[idx], 'importance': float(importances[idx])}
            for idx in range(len(importances))
            if importances[idx] > 0
        ],
        key=lambda item: item['importance'],
        reverse=True,
    )[:25]

    artifact = {
        'pipeline': best_pipeline,
        'numeric_stats': dataframe[NUMERIC_FEATURES].mean(numeric_only=True).to_dict(),
        'dataset_samples': len(dataframe),
        'feature_names': feature_names.tolist(),
        'class_labels': labels.tolist(),
        'model_metadata': {
            'classifier': 'DecisionTreeClassifier',
            'best_params': grid.best_params_,
        },
        'evaluation': {
            'generated_at': datetime.utcnow().isoformat() + 'Z',
            'cv_accuracy': float(grid.best_score_),
            'test_accuracy': float(test_accuracy),
            'train_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'cv_folds': cv_splits,
            'class_distribution': {str(label): int(count) for label, count in class_distribution.items()},
            'excluded_classes': {str(label): int(count) for label, count in excluded_classes.items()},
            'top_confusions': top_confusions,
            'top_features': top_features,
            'classification_report': report,
        },
    }

    joblib.dump(artifact, ARTIFACT_PATH)
    return artifact


def _extract_top_confusions(confusion_matrix_array: np.ndarray, labels: np.ndarray, limit: int = 15):
    confusions: List[Dict[str, object]] = []
    for actual_idx, actual_label in enumerate(labels):
        for predicted_idx, predicted_label in enumerate(labels):
            if actual_idx == predicted_idx:
                continue
            count = int(confusion_matrix_array[actual_idx, predicted_idx])
            if count > 0:
                confusions.append(
                    {
                        'actual': str(actual_label),
                        'predicted': str(predicted_label),
                        'count': count,
                    }
                )
    confusions.sort(key=lambda item: item['count'], reverse=True)
    return confusions[:limit]

