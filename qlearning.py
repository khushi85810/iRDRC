# Tabular Q-Learning Baseline

import os
import sys
import random
from collections import defaultdict

import numpy as np
import pandas as pd

# Project Path

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import Environment

from envs import IRDRCEnv

# Hyperparameters

EPISODES = 1000

ALPHA = 0.1

GAMMA = 0.99

EPSILON = 1.0

EPSILON_MIN = 0.05

EPSILON_DECAY = 0.995

# Environment

env = IRDRCEnv()

# Q-Table

Q = defaultdict(lambda: np.zeros(env.action_space.n))

# State Discretization

def discretize_state(state):

    queue = min(int(state[0]), 10)

    return (
        queue,
        int(state[1]),
        int(state[2]),
        int(state[3]),
        int(state[4]),
        int(state[5]),
    )

# ε-Greedy Policy

def choose_action(state, epsilon):

    if random.random() < epsilon:

        return env.action_space.sample()

    return int(np.argmax(Q[state]))

print("=" * 60)
print("Q-Learning Initialized")
print("=" * 60)
print("Action Space :", env.action_space.n)
print("Initial Q-table Size :", len(Q))



# Training

print("=" * 60)
print("Starting Q-Learning Training...")
print("=" * 60)

epsilon = EPSILON

reward_history = []

for episode in range(EPISODES):

    observation, _ = env.reset()

    state = discretize_state(observation)

    done = False

    episode_reward = 0

    while not done:

        # ε-greedy action
        action = choose_action(state, epsilon)

        # Environment step
        next_observation, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        next_state = discretize_state(next_observation)

        # Bellman Equation
        old_q = Q[state][action]

        next_max = np.max(Q[next_state])

        new_q = old_q + ALPHA * (
            reward + GAMMA * next_max - old_q
        )

        Q[state][action] = new_q

        state = next_state

        episode_reward += reward

    reward_history.append(episode_reward)

    # ε decay
    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

    if (episode + 1) % 100 == 0:

        print(
            f"Episode {episode+1:4d} | "
            f"Reward = {episode_reward:6.1f} | "
            f"Epsilon = {epsilon:.3f} | "
            f"Q States = {len(Q)}"
        )

print("=" * 60)
print("Training Finished")
print("=" * 60)


# Evaluation

print("=" * 60)
print("Evaluating Q-Learning...")
print("=" * 60)

NUM_EVAL_EPISODES = 100

results = []

for episode in range(NUM_EVAL_EPISODES):

    observation, _ = env.reset()

    state = discretize_state(observation)

    done = False

    while not done:

        # Greedy policy (no exploration)
        action = int(np.argmax(Q[state]))

        next_observation, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        state = discretize_state(next_observation)

    results.append({

        "episode": episode + 1,

        "reward": info["total_reward"],

        "throughput": info["total_throughput"],

        "detected": info["detected_events"],

        "missed": info["missed_events"],

        "overflow": info["total_overflow"]

    })

results = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results.to_csv(
    "results/qlearning_results.csv",
    index=False
)

print("=" * 60)
print("Q-Learning Evaluation Results")
print("=" * 60)

print(results.describe())