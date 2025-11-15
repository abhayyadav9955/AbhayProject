from django.db import models
from django.utils import timezone


class EducationLevel(models.TextChoices):
    HIGH_SCHOOL = 'high_school', 'High School'
    BACHELOR = 'bachelor', 'Bachelor'
    MASTER = 'master', 'Master'
    PHD = 'phd', 'PhD'
    OTHER = 'other', 'Other'


class WorkEnvironment(models.TextChoices):
    ONSITE = 'onsite', 'Onsite'
    HYBRID = 'hybrid', 'Hybrid'
    REMOTE = 'remote', 'Remote'


class StudentProfile(models.Model):
    full_name = models.CharField(max_length=255, blank=True)
    age = models.PositiveSmallIntegerField()
    education_level = models.CharField(max_length=32, choices=EducationLevel.choices)
    gpa = models.DecimalField(max_digits=4, decimal_places=2)
    math_score = models.PositiveSmallIntegerField()
    science_score = models.PositiveSmallIntegerField()
    english_score = models.PositiveSmallIntegerField()
    technical_skills = models.TextField(help_text='Comma separated skills list.')
    soft_skills = models.TextField(help_text='Comma separated skills list.')
    interests = models.TextField(help_text='Comma separated interests list.')
    preferred_work_environment = models.CharField(
        max_length=32, choices=WorkEnvironment.choices
    )
    salary_expectation = models.PositiveIntegerField(help_text='Expected annual salary in INR.')
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ('-created_at',)

    def __str__(self) -> str:
        return self.full_name or f'Student {self.pk}'


class RecommendationResult(models.Model):
    student = models.ForeignKey(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name='recommendations',
    )
    recommended_career = models.CharField(max_length=255)
    confidence = models.FloatField(help_text='Confidence percentage between 0 and 100.')
    explanation = models.TextField(blank=True)
    top_alternatives = models.JSONField(default=list, blank=True)
    feature_snapshot = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ('-created_at',)

    def __str__(self) -> str:
        return f'{self.recommended_career} ({self.confidence:.1f}%)'


class Career(models.Model):
    title = models.CharField(max_length=255, unique=True)
    short_description = models.TextField()
    recommended_skills = models.TextField(help_text='Comma separated list of key skills.')
    salary_range_inr = models.CharField(max_length=120, help_text='e.g. 6 LPA - 12 LPA')
    growth_outlook = models.CharField(max_length=255, help_text='e.g. High demand in fintech.')
    industries = models.TextField(help_text='Comma separated industries.')
    education_path = models.TextField(blank=True)
    resources_link = models.URLField(blank=True)
    created_at = models.DateTimeField(default=timezone.now)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ('title',)

    def __str__(self) -> str:
        return self.title

    def industries_list(self):
        return [item.strip() for item in self.industries.split(',') if item.strip()]

    def skills_list(self):
        return [item.strip() for item in self.recommended_skills.split(',') if item.strip()]

    def growth_score(self):
        import re
        m = re.search(r"(\d+)", self.growth_outlook or "")
        return int(m.group(1)) if m else 0

    def growth_index(self):
        score = self.growth_score()
        return max(10, min(100, score * 3))
