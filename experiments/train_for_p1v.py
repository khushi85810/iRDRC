import os
import pandas as pd

import configs

from envs import IRDRCEnv
from stable_baselines3 import DQN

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

results = []

for p1v in P1V_VALUES:

    print("="*60)
    print("Training for P1v =", p1v)


    configs.SPEED_BAD = p1v

    env = IRDRCEnv()


    model = DQN(

        "MlpPolicy",

        env,

        learning_rate=configs.LEARNING_RATE,

        buffer_size=configs.BUFFER_SIZE,

        batch_size=configs.BATCH_SIZE,

        learning_starts=configs.LEARNING_STARTS,

        gamma=configs.GAMMA,

        train_freq=configs.TRAIN_FREQ,

        target_update_interval=configs.TARGET_UPDATE_INTERVAL,

        exploration_initial_eps=configs.EXPLORATION_INITIAL,

        exploration_final_eps=configs.EXPLORATION_FINAL,

        exploration_fraction=configs.EXPLORATION_FRACTION,

        verbose=0
    )


    # Train
    model.learn(
        total_timesteps=configs.TOTAL_TIMESTEPS
    )

    # Evaluate

    NUM_EPISODES = 100

    total_reward = 0
    total_throughput = 0

    total_events = 0
    total_missed = 0

    for episode in range(NUM_EPISODES):

        obs, _ = env.reset()

        done = False

        while not done:

            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

        total_reward += info["total_reward"]
        total_throughput += info["total_throughput"]

        total_events += info["total_events"]
        total_missed += info["missed_events"]

    # Compute averages

    avg_reward = total_reward / NUM_EPISODES

    avg_throughput = total_throughput / NUM_EPISODES

    miss_rate = 100 * total_missed / total_events


    results.append({

        "P1v": p1v,

        "Average Reward": avg_reward,

        "Average Throughput": avg_throughput,

        "Miss Detection": miss_rate

    })


df = pd.DataFrame(results)

print(df)

df.to_csv(
    "results/p1v_results.csv",
    index=False
)

print("Saved to results/p1v_results.csv")