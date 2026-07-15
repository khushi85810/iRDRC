# Train DQN Agent

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
print("Monitor =", Monitor)
print("Project Root =", PROJECT_ROOT)
from stable_baselines3.common.callbacks import CheckpointCallback
from callbacks.metrics_callback import MetricsCallback

import configs
from utils import set_seed
from envs import IRDRCEnv

# Create directories

os.makedirs(configs.MODEL_DIR, exist_ok=True)
os.makedirs(configs.LOG_DIR, exist_ok=True)
os.makedirs(configs.CHECKPOINT_DIR, exist_ok=True)
os.makedirs(configs.TENSORBOARD_DIR, exist_ok=True)

# Random Seed

set_seed()

# Environment

env = IRDRCEnv()

env = Monitor(
    env,
    filename=os.path.join(
        configs.LOG_DIR,
        "training_monitor.csv"
    )
)

# Checkpoints

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path=configs.CHECKPOINT_DIR,
    name_prefix="irdrc_dqn"
)

metrics_callback = MetricsCallback(
    save_path="results/training_metrics.csv"
)


# DQN Model

model = DQN(

    policy="MlpPolicy",

    env=env,

    learning_rate=configs.LEARNING_RATE,

    buffer_size=configs.BUFFER_SIZE,

    learning_starts=configs.LEARNING_STARTS,

    batch_size=configs.BATCH_SIZE,

    gamma=configs.GAMMA,

    tau=configs.TAU,

    train_freq=configs.TRAIN_FREQ,

    target_update_interval=configs.TARGET_UPDATE_INTERVAL,

    exploration_initial_eps=configs.EXPLORATION_INITIAL,

    exploration_final_eps=configs.EXPLORATION_FINAL,

    exploration_fraction=configs.EXPLORATION_FRACTION,

    tensorboard_log=configs.TENSORBOARD_DIR,

    verbose=1,

    seed=configs.SEED,
)

# Train

print("=" * 60)
print("Starting Training...")
print("=" * 60)

from stable_baselines3.common.callbacks import CallbackList

callback = CallbackList([
    checkpoint_callback,
    metrics_callback
])

model.learn(
    total_timesteps=configs.TOTAL_TIMESTEPS,
    callback=callback,
    progress_bar=False,
    tb_log_name="IRD_RC"
)

# Save Model

model.save(

    os.path.join(
        configs.MODEL_DIR,
        "irdrc_dqn"
    )
)

print("=" * 60)
print("Training Completed")
print("=" * 60)