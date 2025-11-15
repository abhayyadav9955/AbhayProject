from collections import Counter
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from recommender.models import Career


class Command(BaseCommand):
    help = "Seed the Career library using aggregated insights from the project dataset."

    def handle(self, *args, **options):
        dataset_path = Path(settings.BASE_DIR) / 'Dataset for project.csv'
        if not dataset_path.exists():
            raise CommandError(f'Dataset not found at {dataset_path}')

        dataframe = pd.read_csv(dataset_path)
        target_col = self._resolve_column(dataframe, ['target career', 'target_career'])
        if not target_col:
            raise CommandError('Dataset missing "target career" column.')

        created, updated = 0, 0

        for career_name, group in dataframe.groupby(target_col):
            if pd.isna(career_name):
                continue

            title = str(career_name).strip().title()

            top_skills = self._top_values(self._get_series(group, dataframe, ['technical skills', 'technical_skills']))
            top_interests = self._top_values(self._get_series(group, dataframe, ['interests']))
            top_industries = self._top_values(
                self._get_series(group, dataframe, ['What are your interests?', 'interests'])
            )

            salary_range = self._salary_range(self._get_series(group, dataframe, ['salary expectation', 'salary_expectation']))
            growth_outlook = f"Strong demand observed from {len(group)} learner profiles."
            study_path = self._most_common(self._get_series(group, dataframe, ['What was your course in UG?'])) or self._most_common(
                self._get_series(group, dataframe, ['education level'])
            )

            short_description = (
                f"{title} roles leverage strengths in {', '.join(top_skills[:3]) or 'core domain expertise'}. "
                f"This pathway resonates with interests such as {', '.join(top_interests[:3]) or 'emerging fields'}."
            )

            defaults = {
                'short_description': short_description,
                'recommended_skills': ', '.join(top_skills) or 'Analytical Thinking',
                'salary_range_inr': salary_range,
                'growth_outlook': growth_outlook,
                'industries': ', '.join(top_industries) or 'Technology, Services',
                'education_path': f"Common academic background: {study_path}" if study_path else '',
            }

            obj, created_flag = Career.objects.update_or_create(title=title, defaults=defaults)
            if created_flag:
                created += 1
            else:
                updated += 1

        self.stdout.write(self.style.SUCCESS(f'Career seeding complete. Created: {created}, Updated: {updated}'))

    def _resolve_column(self, dataframe, options):
        for option in options:
            if option in dataframe.columns:
                return option
        return None

    def _get_series(self, group, dataframe, candidates):
        column = self._resolve_column(dataframe, candidates)
        if not column:
            return None
        if column not in group:
            return None
        return group[column]

    def _top_values(self, series, limit: int = 6):
        if series is None:
            return []
        counter = Counter()
        for value in series.dropna().astype(str):
            value = value.replace('\n', ' ')
            parts = [part.strip() for chunk in value.split(';') for part in chunk.split(',')]
            for part in parts:
                if part:
                    counter[part.lower()] += 1
        return [item.title() for item, _ in counter.most_common(limit)]

    def _salary_range(self, series):
        if series is None or series.dropna().empty:
            return 'Data not available'
        values = pd.to_numeric(series, errors='coerce').dropna()
        if values.empty:
            return 'Data not available'
        min_val, max_val = int(values.min()), int(values.max())
        if min_val == max_val:
            return f"{min_val:,} INR"
        return f"{min_val:,} - {max_val:,} INR"

    def _most_common(self, series):
        if series is None or series.dropna().empty:
            return ''
        counter = Counter(str(item).strip() for item in series.dropna() if str(item).strip())
        if not counter:
            return ''
        return counter.most_common(1)[0][0]

