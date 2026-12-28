from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('analysis', '0009_smokeregion_intensity_help'),
    ]

    operations = [
        migrations.AlterField(
            model_name='detectedvehicle',
            name='vehicle_type',
            field=models.CharField(choices=[('car', 'Car'), ('truck', 'Truck'), ('bus', 'Bus'), ('motorcycle', 'Motorcycle'), ('vehicle', 'Vehicle'), ('unidentified', 'Vehicle not identified')], max_length=30),
        ),
        migrations.AlterField(
            model_name='identifiedvehicle',
            name='vehicle_type',
            field=models.CharField(choices=[('car', 'Car'), ('truck', 'Truck'), ('bus', 'Bus'), ('motorcycle', 'Motorcycle'), ('vehicle', 'Vehicle'), ('unidentified', 'Vehicle not identified')], max_length=30),
        ),
    ]
