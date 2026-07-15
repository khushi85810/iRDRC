import numpy as np
from envs import IRDRCEnv

env = IRDRCEnv()

NUM_EPISODES = 1000

queues = []
events = 0
good_channels = 0
bad_channels = 0
overflow = 0

for _ in range(NUM_EPISODES):

    obs, _ = env.reset()

    done = False

    while not done:

        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        queues.append(info["queue"])

        if info["event"]:
            events += 1

        if info["channel"] == 1:
            good_channels += 1
        else:
            bad_channels += 1

        overflow += info["overflow"]

print("=" * 60)
print("Environment Statistics")
print("=" * 60)

print("Average Queue      :", np.mean(queues))
print("Maximum Queue      :", np.max(queues))
print("Events Generated   :", events)
print("Good Channel Count :", good_channels)
print("Bad Channel Count  :", bad_channels)
print("Overflow Count     :", overflow)