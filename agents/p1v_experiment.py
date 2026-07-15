# Train + Evaluate DQN for different P1v values

import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import DQN
import configs
from envs import IRDRCEnv

# P1v values

P1V_VALUES = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]

NUM_EPISODES = 100

results = []

os.makedirs("results", exist_ok=True)
os.makedirs("models/p1v_models", exist_ok=True)

# Loop over every P1v

for p1v in P1V_VALUES:

    print("=" * 60)
    print(f"Training model for P1v = {p1v}")
    print("=" * 60)

    # Change probability of unexpected event caused by high speed
    configs.SPEED_BAD = p1v

    # New environment
    env = IRDRCEnv()

    # New DQN
    model = DQN(
        "MlpPolicy",
        env,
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
        verbose=1,
        seed=configs.SEED
    )

    # Train

    model.learn(
        total_timesteps=configs.TOTAL_TIMESTEPS,
        progress_bar=False
    )

    # Save Model

    model.save(
        f"models/p1v_models/dqn_p1v_{p1v:.2f}"
    )

    # Evaluate

    total_reward = 0
    total_throughput = 0

    total_events = 0
    total_detected = 0
    total_missed = 0

    for ep in range(NUM_EPISODES):

        obs, info = env.reset()

        done = False

        while not done:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

        total_reward += info["total_reward"]
        total_throughput += info["total_throughput"]

        total_events += info["total_events"]
        total_detected += info["detected_events"]
        total_missed += info["missed_events"]

    avg_reward = total_reward / NUM_EPISODES
    avg_throughput = total_throughput / NUM_EPISODES

    detection_rate = (
        100 * total_detected / total_events
        if total_events > 0 else 0
    )

    miss_rate = (
        100 * total_missed / total_events
        if total_events > 0 else 0
    )

    print(f"Reward      : {avg_reward:.2f}")
    print(f"Throughput  : {avg_throughput:.2f}")
    print(f"Detection   : {detection_rate:.2f}%")
    print(f"Miss Rate   : {miss_rate:.2f}%")

    results.append({
        "P1v": p1v,
        "Average Reward": avg_reward,
        "Average Throughput": avg_throughput,
        "Detection Rate (%)": detection_rate,
        "Miss Detection (%)": miss_rate
    })

# Save Results

df = pd.DataFrame(results)

print("\n")
print(df)

df.to_csv(
    "results/p1v_results.csv",
    index=False
)

print("\nResults saved to results/p1v_results.csv")