# Data

The raw data is not stored on GitHub. Put the two downloaded files in `data/raw/` (no need to unzip):

| Task | File | Size | Download |
|---|---|---|---|
| Task 2 | `jena_climate_2009_2016.csv.zip` | ~13 MB | https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip |
| Task 3 | `ORAND-CAR-2014.tar.gz` | 194 MB | https://www.orand.cl/orand_car/ORAND-CAR-2014.tar.gz (page: https://www.orand.cl/icfhr2014-hdsr/) |

The EDA scripts unzip / extract the files the first time they run.

ORAND-CAR-2014 is licensed under CC BY-NC-ND 4.0. Any work that uses it must cite the HDSRC 2014 paper (see the main README).

## Processed data (created by the scripts)

| File | Created by | Content |
|---|---|---|
| `processed/t2_hourly_scaled.csv` | `t2_02_preprocessing.py` | Hourly table of the 16 standardised features + `split` column; missing hours are empty rows |
| `processed/t2_scaler.csv` | `t2_02_preprocessing.py` | Training mean and SD of each feature (used to convert predictions back to degC) |
