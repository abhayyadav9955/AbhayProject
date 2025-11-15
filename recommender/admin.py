from django.contrib import admin
from django.utils.html import format_html_join

from .models import Career, RecommendationResult, StudentProfile


@admin.register(StudentProfile)
class StudentProfileAdmin(admin.ModelAdmin):
    list_display = ('full_name', 'education_level', 'preferred_work_environment', 'created_at')
    search_fields = ('full_name', 'education_level', 'preferred_work_environment')
    list_filter = ('education_level', 'preferred_work_environment', 'created_at')
    ordering = ('-created_at',)


@admin.register(RecommendationResult)
class RecommendationResultAdmin(admin.ModelAdmin):
    list_display = ('recommended_career', 'confidence', 'student', 'created_at')
    search_fields = ('recommended_career', 'student__full_name')
    list_filter = ('recommended_career', 'created_at')
    ordering = ('-created_at',)


@admin.register(Career)
class CareerAdmin(admin.ModelAdmin):
    list_display = ('title', 'salary_range_inr', 'growth_outlook', 'formatted_skills', 'created_at')
    search_fields = ('title', 'recommended_skills', 'industries')
    list_filter = ('created_at',)
    readonly_fields = ('created_at', 'updated_at')

    def formatted_skills(self, obj):
        return format_html_join(', ', '{}', ((skill,) for skill in obj.skills_list()))
