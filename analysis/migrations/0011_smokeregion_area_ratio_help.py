"""Only the help text of ``SmokeRegion.area_ratio``, which named the wrong box."""
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('analysis', '0010_vehicle_type_unidentified'),
    ]

    operations = [
        migrations.AlterField(
            model_name='smokeregion',
            name='area_ratio',
            field=models.FloatField(default=0.0, help_text='How much of the box the smoke was measured in is smoke, 0-1: a box around the smoke, or the exhaust area of the vehicle (exhaust-ROI detector). Not a share of the picture or of the vehicle.'),
        ),
    ]
