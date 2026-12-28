"""Only the help text of ``severity_low_max``: the smoke map has a severity formula of its own."""
import django.core.validators
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('sysconfig', '0006_smoke_mask_threshold_help_dbnet'),
    ]

    operations = [
        migrations.AlterField(
            model_name='systemsetting',
            name='severity_low_max',
            field=models.FloatField(default=0.5, help_text='Severity score (0-1) at or below this is "low". The score grows with the size of the plume and with how dense or dark it is.', validators=[django.core.validators.MinValueValidator(0.0), django.core.validators.MaxValueValidator(1.0)]),
        ),
    ]
