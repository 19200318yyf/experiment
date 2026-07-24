"""Shared configuration for FL-FD reproduction."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"
PROCESSED_DIR = PROJECT_ROOT / "outputs" / "processed"

SENSOR_CSV = DATASET_DIR / "CompleteDataSet.csv"
CAMERA_DIR = DATASET_DIR / "camera"
CAMERA_RESIZED_OF_CSV = DATASET_DIR / "CameraResizedOF.csv"
OF_GRID_SIZE = 20

EXCLUDED_SUBJECTS = {5, 9}
ALL_SUBJECTS = sorted(s for s in range(1, 18) if s not in EXCLUDED_SUBJECTS)
NUM_CLIENTS = len(ALL_SUBJECTS)  # 15
CLIENTS_PER_ROUND = 12

SENSOR_SITES = ["Ankle", "RightPocket", "Belt", "Neck", "Wrist"]
INPUT_MODES = ["TS+C1", "TS+C2", "TS", "C1", "C2"]

TIME_STEPS = 140
IMAGE_SIZE = 70
LOCAL_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MOMENTUM = 0.0001

BINARY_ROUNDS = 100
MULTICLASS_ROUNDS = 200

# Activity 1-5: fall (0), 6-11: non-fall (1)
FALL_ACTIVITIES = {1, 2, 3, 4, 5}
NON_FALL_ACTIVITIES = {6, 7, 8, 9, 10, 11}
NUM_CLASSES_MULTICLASS = 11
NUM_CLASSES_BINARY = 2

KEEP_COLUMNS = [
    1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13,
    15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27,
    29, 30, 31, 32, 33, 34, 43, 44, 45,
]

SENSOR_COLUMNS = [
    "AnkleAccelerometer_x", "AnkleAccelerometer_y", "AnkleAccelerometer_z",
    "AnkleAngularVelocity_x", "AnkleAngularVelocity_y", "AnkleAngularVelocity_z",
    "RightPocketAccelerometer_x", "RightPocketAccelerometer_y", "RightPocketAccelerometer_z",
    "RightPocketAngularVelocity_x", "RightPocketAngularVelocity_y", "RightPocketAngularVelocity_z",
    "BeltAccelerometer_x", "BeltAccelerometer_y", "BeltAccelerometer_z",
    "BeltAngularVelocity_x", "BeltAngularVelocity_y", "BeltAngularVelocity_z",
    "NeckAccelerometer_x", "NeckAccelerometer_y", "NeckAccelerometer_z",
    "NeckAngularVelocity_x", "NeckAngularVelocity_y", "NeckAngularVelocity_z",
    "WristAccelerometer_x", "WristAccelerometer_y", "WristAccelerometer_z",
    "WristAngularVelocity_x", "WristAngularVelocity_y", "WristAngularVelocity_z",
    "Subject", "Activity", "Trial",
]
