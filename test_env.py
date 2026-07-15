from envs import IRDRCEnv
import configs

env = IRDRCEnv()

state, _ = env.reset()

print(env.packet_queue)

print("Initial State:", state)

done = False

step = 0

while not done and step < 15:

    action = env.action_space.sample()

    state, reward, done, trunc, info = env.step(action)

    print("=" * 60)
    print("Step:", step + 1)
    print("Action:", "COMM" if action == 0 else "RADAR")
    print("State:", state)
    print("Reward:", reward)
    print("Info:", info)

    print("Packet Queue:", env.packet_queue)

    print("Priority Sent:", env.priority_sent)
    print("Normal Sent:", env.normal_sent)

    print("Priority Overflow:", env.priority_overflow)
    print("Normal Overflow:", env.normal_overflow)

    print("Queue Length:", len(env.packet_queue))

    step += 1




