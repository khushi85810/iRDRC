import os
import csv

from stable_baselines3.common.callbacks import BaseCallback


class MetricsCallback(BaseCallback):

    def __init__(self, save_path, verbose=0):
        super().__init__(verbose)

        self.save_path = save_path

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(self.save_path, "w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow([
                "episode",
                "reward",
                "throughput",
                "detected",
                "missed",
                "overflow"
            ])

        self.episode = 0

    def _on_step(self):

        infos = self.locals["infos"]

        dones = self.locals["dones"]

        for done, info in zip(dones, infos):

            if done:

                self.episode += 1

                with open(self.save_path, "a", newline="") as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        self.episode,
                        info["total_reward"],
                        info["total_throughput"],
                        info["detected_events"],
                        info["missed_events"],
                        info["total_overflow"]
                    ])

        return True