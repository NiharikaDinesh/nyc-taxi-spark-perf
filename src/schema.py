"""The kickoff contract: column names/types every stage can rely on.

Cleaned trips (output of P1's ingest+clean, input to everyone else):
"""

CLEAN_SCHEMA = [
    ("pickup_ts", "timestamp"),
    ("pickup_date", "date"),
    ("pu_id", "int"),            # PULocationID
    ("do_id", "int"),            # DOLocationID
    ("passenger_count", "int"),
    ("trip_distance", "double"),  # miles
    ("fare_amount", "double"),    # NOT a feature: it is computed from duration (leakage)
    ("duration_min", "double"),   # TARGET
    ("split_bucket", "int"),      # 0..99, deterministic hash of the row; <80 = train
]

LABEL = "duration_min"

# Never use as features. dropoff time is dropped in clean(); fare is kept for
# cleaning/analysis but excluded from the model because it leaks the target.
LEAKY_COLUMNS = ["dropoff_ts", "fare_amount", "total_amount"]

# Added by the zone join stage (P2)
ZONE_COLUMNS = ["pu_borough", "pu_zone", "do_borough", "do_zone"]

# Added by the time feature stage (P3)
TIME_FEATURES = ["hour", "dow", "month", "is_weekend"]

NUMERIC_FEATURES = TIME_FEATURES + ["trip_distance", "passenger_count"]
CATEGORICAL_FEATURES = ["pu_borough", "do_borough"]
