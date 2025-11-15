from __future__ import annotations

from django.db import transaction

from .ml.engine import CareerPathRecommender
from .models import RecommendationResult, StudentProfile


def generate_recommendation(profile: StudentProfile) -> RecommendationResult:
    recommender = CareerPathRecommender.load()

    payload = {
        'full_name': profile.full_name,
        'age': profile.age,
        'education_level': profile.education_level,
        'gpa': float(profile.gpa),
        'math_score': profile.math_score,
        'science_score': profile.science_score,
        'english_score': profile.english_score,
        'technical_skills': profile.technical_skills,
        'soft_skills': profile.soft_skills,
        'interests': profile.interests,
        'preferred_work_environment': profile.preferred_work_environment,
        'salary_expectation': profile.salary_expectation,
    }

    prediction = recommender.predict(payload)

    with transaction.atomic():
        result = RecommendationResult.objects.create(
            student=profile,
            recommended_career=prediction.recommended_career,
            confidence=prediction.confidence,
            explanation=prediction.explanation,
            top_alternatives=prediction.top_alternatives,
            feature_snapshot=prediction.feature_snapshot,
        )
    return result

