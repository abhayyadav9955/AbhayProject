from django.core.management.base import BaseCommand

from recommender.ml.engine import CareerPathRecommender


class Command(BaseCommand):
    help = "Display evaluation metrics for the trained career recommendation model."

    def handle(self, *args, **options):
        recommender = CareerPathRecommender.load()
        evaluation = recommender.evaluation_summary()

        if not evaluation:
            self.stdout.write(self.style.WARNING('No evaluation metadata found. Retrain the model first.'))
            return

        self.stdout.write(self.style.SUCCESS('Model Evaluation Summary'))
        self.stdout.write('-' * 60)
        self.stdout.write(f"Generated at    : {evaluation.get('generated_at')}")
        self.stdout.write(f"Cross-val acc. : {evaluation.get('cv_accuracy'):.4f}")
        self.stdout.write(f"Test accuracy  : {evaluation.get('test_accuracy'):.4f}")
        self.stdout.write(f"Train samples  : {evaluation.get('train_size')}")
        self.stdout.write(f"Test samples   : {evaluation.get('test_size')}")

        top_features = evaluation.get('top_features', [])[:10]
        if top_features:
            self.stdout.write('\nTop Features:')
            for feature in top_features:
                self.stdout.write(f"  - {feature['feature']}: {feature['importance']:.4f}")

        top_confusions = evaluation.get('top_confusions', [])
        if top_confusions:
            self.stdout.write('\nTop Confusions:')
            for entry in top_confusions[:10]:
                self.stdout.write(
                    f"  - Actual '{entry['actual']}' predicted as '{entry['predicted']}' ({entry['count']})"
                )

        report = evaluation.get('classification_report')
        if report:
            self.stdout.write('\nPer-class Metrics:')
            for label, metrics in report.items():
                if label in {'accuracy', 'macro avg', 'weighted avg'}:
                    continue
                self.stdout.write(
                    f"  - {label}: precision={metrics.get('precision', 0):.3f}, "
                    f"recall={metrics.get('recall', 0):.3f}, f1={metrics.get('f1-score', 0):.3f}"
                )

