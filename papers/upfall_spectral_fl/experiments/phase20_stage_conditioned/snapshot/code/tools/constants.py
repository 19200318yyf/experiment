"""UP-Fall 本论文实验常量。"""

EXCLUDED_SUBJECTS = {5, 9}
ALL_SUBJECTS = sorted(s for s in range(1, 18) if s not in EXCLUDED_SUBJECTS)
NUM_CLIENTS = len(ALL_SUBJECTS)

SENSOR_SITE = "Belt"
CAMERA_VIEW = "C1"
INPUT_MODES = ["TS", "C1", "TS+C1"]

TIME_STEPS = 140
ALIGN_STEPS = 32
IMAGE_SIZE = 70
# 频域分段参数的唯一来源：code/proposed/spectral_config.py。
# 不要在数据管线常量中再定义含义不清的 NUM_SEGMENTS。

NUM_CLASSES_MULTICLASS = 11
NUM_CLASSES_BINARY = 2

# 开发阶段默认；Phase1A 扫描 {4,8} 与 {3,5}
BATCH_SIZE = 4
LOCAL_EPOCHS = 3
LEARNING_RATE = 0.001
MOMENTUM = 0.0001
CLIENTS_PER_ROUND = 12
FEDPROX_MU = 0.01

MULTICLASS_ROUNDS = 200
BINARY_ROUNDS = 100

KEEP_COLUMNS = [
    1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13,
    15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27,
    29, 30, 31, 32, 33, 34, 43, 44, 45,
]

BELT_COLUMNS = [
    "BeltAccelerometer_x", "BeltAccelerometer_y", "BeltAccelerometer_z",
    "BeltAngularVelocity_x", "BeltAngularVelocity_y", "BeltAngularVelocity_z",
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

ACTIVITIES = list(range(1, 12))
TRIALS = ["1", "2", "3"]

DEV_TRAIN_TRIALS = {"1"}
DEV_VAL_TRIALS = {"2"}
DEV_TEST_TRIALS = set()  # dev 完全隐藏 Trial3

FINAL_TRAIN_TRIALS = {"1", "2"}
FINAL_TEST_TRIALS = {"3"}
