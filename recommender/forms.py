from django import forms

from .models import EducationLevel, StudentProfile, WorkEnvironment


class StudentProfileForm(forms.ModelForm):
    technical_skills = forms.CharField(
        widget=forms.Textarea(attrs={'rows': 3}),
        help_text='List technical skills separated by commas (e.g. Python, SQL, Tableau).',
    )
    soft_skills = forms.CharField(
        widget=forms.Textarea(attrs={'rows': 3}),
        help_text='List soft skills separated by commas (e.g. Communication, Leadership).',
    )
    interests = forms.CharField(
        widget=forms.Textarea(attrs={'rows': 3}),
        help_text='List interests separated by commas (e.g. Data Science, Design).',
    )

    class Meta:
        model = StudentProfile
        fields = (
            'full_name',
            'age',
            'education_level',
            'gpa',
            'math_score',
            'science_score',
            'english_score',
            'technical_skills',
            'soft_skills',
            'interests',
            'preferred_work_environment',
            'salary_expectation',
        )
        widgets = {
            'education_level': forms.Select(choices=EducationLevel.choices),
            'preferred_work_environment': forms.Select(choices=WorkEnvironment.choices),
        }
        labels = {
            'salary_expectation': 'Salary Expectation (INR)',
        }
        help_texts = {
            'gpa': 'Enter on a 0-4 scale. For percentages, divide by 25 (e.g. 75% becomes 3.0).',
            'salary_expectation': 'Expected annual salary in INR.',
        }

    def clean_technical_skills(self):
        return self._normalise_multi_value_field('technical_skills')

    def clean_soft_skills(self):
        return self._normalise_multi_value_field('soft_skills')

    def clean_interests(self):
        return self._normalise_multi_value_field('interests')

    def _normalise_multi_value_field(self, field_name: str) -> str:
        value = self.cleaned_data.get(field_name, '')
        items = [
            item.strip()
            for item in value.replace(';', ',').split(',')
            if item.strip()
        ]
        return '; '.join(dict.fromkeys(items))

