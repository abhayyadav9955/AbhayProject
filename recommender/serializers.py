from rest_framework import serializers

from .models import EducationLevel, WorkEnvironment


class RecommendationRequestSerializer(serializers.Serializer):
    full_name = serializers.CharField(required=False, allow_blank=True, max_length=255)
    age = serializers.IntegerField(min_value=15, max_value=100)
    education_level = serializers.ChoiceField(choices=EducationLevel.choices)
    gpa = serializers.FloatField(min_value=0.0, max_value=10.0)
    math_score = serializers.IntegerField(min_value=0, max_value=100)
    science_score = serializers.IntegerField(min_value=0, max_value=100)
    english_score = serializers.IntegerField(min_value=0, max_value=100)
    technical_skills = serializers.CharField()
    soft_skills = serializers.CharField()
    interests = serializers.CharField()
    preferred_work_environment = serializers.ChoiceField(choices=WorkEnvironment.choices)
    salary_expectation = serializers.IntegerField(min_value=0)

    def to_internal_value(self, data):
        data = super().to_internal_value(data)
        for field in ('technical_skills', 'soft_skills', 'interests'):
            data[field] = self._normalise_list(data[field])
        return data

    def _normalise_list(self, value: str) -> str:
        items = [
            item.strip()
            for item in value.replace(';', ',').split(',')
            if item.strip()
        ]
        return '; '.join(dict.fromkeys(items))


class RecommendationResponseSerializer(serializers.Serializer):
    recommended_career = serializers.CharField()
    confidence = serializers.FloatField()
    explanation = serializers.CharField()
    top_alternatives = serializers.ListField(child=serializers.DictField())
    feature_snapshot = serializers.DictField()

