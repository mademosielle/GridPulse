"""Column names and settings, checked against the organisers' DATA_DICTIONARY.md (S2).

Times in every table are naive local IST. INTERVAL_END_TIME is the *end* of a
15-minute slot (the 23:45-24:00 slot ends at 00:00 of the next day).
"""

# meter_load_survey
KEY_METER = "METER_CODE"
KEY_TIME = "INTERVAL_END_TIME"
TARGET = "Int-kWh-I"          # active energy imported in the interval (scored target)
PRED = "pred_kwh_import"      # column name required in the submission file
SLOT_MINUTES = 15
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES

# meter_power_fail_events: one row per event, not per outage.
# An outage is an "Occurrence" row followed by the next "Restoration" row of the same meter.
PF_METER = "METER_CODE"
PF_DESC = "MASTER_EVENT_DESCRIPTION"
PF_CATEGORY = "EVENT_CATEGORY"
PF_TIME = "EVENT_TIME"
PF_OCCURRENCE = "Occurrence"
PF_RESTORATION = "Restoration"
PF_MAX_HOURS = 24             # an Occurrence with no Restoration is capped at this length

# reference/consumer_details (lower-case column names in the source)
DET_METER = "meter_code"
DET_TARIFF = "tariff_category"
DET_CATEGORICALS = ["tariff_category"]
DET_NUMERIC = ["contract_load"]
DET_GROUPS = ["dt_name", "feeder_name"]   # network hierarchy, used for roll-ups not features

# meter_registers: daily cumulative registers, energy split into 4 time-of-day zones.
# The zone hours are not published in the data guide, so zones are kept as Z1..Z4.
REG_TIME = "END_TIME"
REG_KWH = "CKWH"
REG_TOD = ["CKWH_TOD1", "CKWH_TOD2", "CKWH_TOD3", "CKWH_TOD4"]
REG_MD = "KWH_MD"

# Forecast settings
PROFILE_WINDOWS = [7, 28, 56]   # days of history before the cutoff used for profiles
MIN_HISTORY_DAYS = 28

LGB_PARAMS = dict(
    objective="l1",            # target is y/scale with weight=scale, so L1 == WAPE
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
)
NUM_ROUNDS = 1500
EARLY_STOP = 100

# Split boundaries of the released data (train / val / test)
TRAIN_END = "2026-08-01"
VAL_END = "2026-10-01"
TEST_MONTH = "2026-10-01"
