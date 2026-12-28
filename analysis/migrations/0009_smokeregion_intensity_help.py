"""Only the help text of ``SmokeRegion.intensity``: the smoke map has a severity formula of its own."""
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('analysis', '0008_vehicle_type_vehicle'),
    ]

    operations = [
        migrations.AlterField(
            model_name='smokeregion',
            name='intensity',
            field=models.FloatField(help_text='Severity score, 0-1: grows with the size of the plume and with how dense or dark it is. The severity bands apply to this value.'),
        ),
    ]
