import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import DQN

import configs
from envs import IRDRCEnv

# Load environment

env = IRDRCEnv()

# Load trained model

model = DQN.load(
    os.path.join(
        configs.MODEL_DIR,
        "irdrc_dqn"
    ),
    env=env
)

# Evaluate

NUM_EPISODES = 100

total_reward = 0
total_throughput = 0
total_events = 0
total_detected = 0
total_missed = 0

total_priority_sent = 0
total_normal_sent = 0

total_priority_overflow = 0
total_normal_overflow = 0

comm_actions = 0
radar_actions = 0

for episode in range(NUM_EPISODES):

    obs, info = env.reset()

    done = False

    while not done:

        action, _ = model.predict(obs, deterministic=True)
        
        if action == configs.COMMUNICATION:
            comm_actions += 1
        else:
            radar_actions += 1

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

    total_reward += info["total_reward"]
    total_throughput += info["total_throughput"]

    total_events += info["total_events"]
    total_detected += info["detected_events"]
    total_missed += info["missed_events"]

    total_priority_sent += env.priority_sent
    total_normal_sent += env.normal_sent

    total_priority_overflow += env.priority_overflow
    total_normal_overflow += env.normal_overflow

print("=" * 60)
print(f"Evaluation over {NUM_EPISODES} Episodes")
print("=" * 60)

print(f"Average Reward          : {total_reward / NUM_EPISODES:.2f}")
print(f"Average Throughput      : {total_throughput / NUM_EPISODES:.2f}")

print(f"Average Events          : {total_events / NUM_EPISODES:.2f}")
print(f"Average Detected Events : {total_detected / NUM_EPISODES:.2f}")
print(f"Average Missed Events   : {total_missed / NUM_EPISODES:.2f}")

if total_events > 0:
    print(f"Detection Rate          : {100 * total_detected / total_events:.2f}%")
    print(f"Miss Rate               : {100 * total_missed / total_events:.2f}%")

print()
print(f"Priority Packets Sent   : {total_priority_sent}")
print(f"Normal Packets Sent     : {total_normal_sent}")

print(f"Priority Overflow       : {total_priority_overflow}")
print(f"Normal Overflow         : {total_normal_overflow}")

print()
print("Communication Actions:", comm_actions)
print("Radar Actions:", radar_actions)


