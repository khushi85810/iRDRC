import gymnasium as gym
from gymnasium import spaces

import numpy as np

import configs
from utils import set_seed


class IRDRCEnv(gym.Env):
    """
    Environment

    State:
        (queue,
         channel,
         road,
         weather,
         speed,
         moving_object)

    Actions:
        0 -> Communication
        1 -> Radar
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self):

        super(IRDRCEnv, self).__init__()

        # Random Seed

        set_seed()

        # Action Space

        self.action_space = spaces.Discrete(2)

        # Observation Space

        self.observation_space = spaces.MultiDiscrete(
            [
                configs.QUEUE_SIZE + 1,  # queue
                configs.QUEUE_SIZE + 1,   # number of priority packets
                2,                       # channel
                2,                       # road
                2,                       # weather
                2,                       # speed
                2                        # moving object
            ]
        )

        # Environment Variables

        self.queue = 0

        self.channel = 0

        self.road = 0

        self.weather = 0

        self.speed = 0

        self.object = 0

        # Episode Variables

        self.step_count = 0

        self.total_reward = 0.0

        self.total_throughput = 0

        self.total_events = 0

        self.total_missed_events = 0

        self.total_detected_events = 0

        self.state = None
    
        self.total_overflow = 0


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        if seed is not None:
            np.random.seed(seed)

        # Queue

        # Packet Priority Queue
        # 0 -> Normal Packet
        # 1 -> Priority Packet

        self.packet_queue = []

        for _ in range(self.queue):

            priority = int(np.random.choice(
                [0, 1],
                p=[0.8, 0.2]
            ))

            self.packet_queue.append(priority)

        # Channel

        self.channel = np.random.randint(0, 2)

        # Road

        self.road = np.random.randint(0, 2)

        # Weather

        self.weather = np.random.randint(0, 2)

        # Speed

        self.speed = np.random.randint(0, 2)

        # Moving Object

        self.object = np.random.randint(0, 2)

        # Statistics

        self.step_count = 0

        self.total_reward = 0

        self.total_events = 0

        self.total_detected_events = 0

        self.total_missed_events = 0

        self.total_throughput = 0

        self.total_overflow = 0

        self.priority_sent = 0
        self.normal_sent = 0

        self.priority_overflow = 0
        self.normal_overflow = 0

        self.total_priority_sent = 0
        self.total_normal_sent = 0

        priority_count = self.packet_queue.count(1)

        self.state = np.array(
            [
                self.queue,
                priority_count,
                self.channel,
                self.road,
                self.weather,
                self.speed,
                self.object
            ],
            dtype=np.int32
        )

        return self.state, {}
        

    def _markov_transition(self, current_state, stay_probability):
        """
        Generic two-state Markov transition.
        current_state : 0 or 1
        stay_probability :
            Probability of remaining in the same state.
        """

        if np.random.rand() < stay_probability:
            return current_state

        return 1 - current_state
    

    def _update_environment(self):
        """
        Update all environment states using
        Markov transitions.
        """

        self.channel = self._markov_transition(
            self.channel,
            configs.CHANNEL_STAY
        )

        self.road = self._markov_transition(
            self.road,
            configs.ROAD_STAY
        )

        self.weather = self._markov_transition(
            self.weather,
            configs.WEATHER_STAY
        )

        self.speed = self._markov_transition(
            self.speed,
            configs.SPEED_STAY
        )

        self.object = self._markov_transition(
            self.object,
            configs.OBJECT_STAY
        )

    def _packet_arrival(self):
    
        """
        Poisson packet arrivals with packet priority.
        0 -> Normal packet
        1 -> Priority packet
        """

        arrivals = np.random.poisson(
            configs.ARRIVAL_RATE
        )

        overflow = 0

        # Add new packets
        for _ in range(arrivals):

            priority = int(np.random.choice(
                [0, 1],
                p=[0.8, 0.2]      # 80% Normal, 20% Priority
            ))

            # Queue has space
            if len(self.packet_queue) < configs.QUEUE_SIZE:

                self.packet_queue.append(priority)

            # Queue full
            else:

                overflow += 1

                if priority == 1:
                    self.priority_overflow += 1
                else:
                    self.normal_overflow += 1

        # Queue length for state representation
        self.queue = len(self.packet_queue)

        return arrivals, overflow
        

    def _event_probability(self):
        """
        Calculate unexpected event probability.
        """

        probability = 0.0

        probability += (
            configs.ROAD_GOOD
            if self.road == 0
            else configs.ROAD_BAD
        )

        probability += (
            configs.WEATHER_GOOD
            if self.weather == 0
            else configs.WEATHER_BAD
        )

        probability += (
            configs.SPEED_GOOD
            if self.speed == 0
            else configs.SPEED_BAD
        )

        probability += (
            configs.OBJECT_GOOD
            if self.object == 0
            else configs.OBJECT_BAD
        )

        return min(1.0, probability)


    def _generate_event(self):
        """
        Generate unexpected event.
        """

        probability = self._event_probability()

        event = np.random.rand() < probability

        if event:
            self.total_events += 1

        return event


    def _communication_mode(self, event):
        """
        Communication mode with priority packet scheduling.

        Priority:
            1 -> Priority Packet
            0 -> Normal Packet
        """

        reward = 0
        throughput = 0
        miss = 0

        self.priority_sent = 0
        self.normal_sent = 0

        self.total_priority_sent += 1
        self.total_normal_sent += 1

        # Transmission capacity
        if self.channel == configs.GOOD_CHANNEL:
            capacity = configs.GOOD_CHANNEL_TX
        else:
            capacity = configs.BAD_CHANNEL_TX

        transmitted = 0

        # Transmit Priority Packets First
        while capacity > 0 and 1 in self.packet_queue:

            self.packet_queue.remove(1)

            capacity -= 1
            transmitted += 1
            throughput += 1

            self.priority_sent += 1

            reward += configs.PRIORITY_PACKET_REWARD

        # Then Transmit Normal Packets
        while capacity > 0 and 0 in self.packet_queue:

            self.packet_queue.remove(0)

            capacity -= 1
            transmitted += 1
            throughput += 1

            self.normal_sent += 1

            reward += configs.NORMAL_TX_REWARD

        # Update queue length
        self.queue = len(self.packet_queue)

        # Missed radar event
        if event:

            reward -= configs.R3

            miss = 1

            self.total_missed_events += 1

        else:

           reward += 1

        return reward, throughput, miss

    
    def _radar_mode(self, event):
        """
        Execute radar action.

        Returns:
            reward, throughput, miss
        """

        reward = 0
        throughput = 0
        miss = 0

        if event:

            danger_level = (
                self.road +
                self.weather +
                self.speed +
                self.object
            )

            # reward += configs.R4 * (danger_level + 1)
            reward += configs.R4

            reward += danger_level

            self.total_detected_events += 1

        return reward, throughput, miss

    
    def step(self, action):

        self.step_count += 1

        # Overflow in the current step only
        self.priority_overflow = 0
        self.normal_overflow = 0

        # Generate Event

        event = self._generate_event()

        # Execute Action

        if action == configs.COMMUNICATION:

            # reward, throughput, miss = \
            #     self._communication_mode(event)
            reward, throughput, miss = self._communication_mode(event) 
            transmitted = throughput

        else:

            # reward, throughput, miss = \
            #     self._radar_mode(event)
            reward, throughput, miss = self._radar_mode(event)
            transmitted = 0

        # Packet Arrivals

        arrivals, overflow = self._packet_arrival()

        # Apply different penalties for dropped packets
        reward -= (
            self.priority_overflow * configs.PRIORITY_OVERFLOW_PENALTY
        )

        reward -= (
            self.normal_overflow * configs.NORMAL_OVERFLOW_PENALTY
        )

        self.total_overflow += overflow 

        
        # Update Environment

        self._update_environment()

        # Statistics

        self.total_reward += reward

        self.total_throughput += throughput

        # Next State

        priority_count = self.packet_queue.count(1)

        self.state = np.array(
            [
                self.queue,
                priority_count,
                self.channel,
                self.road,
                self.weather,
                self.speed,
                self.object
            ],
            dtype=np.int32
        )

        # Episode End

        terminated = (
            self.step_count >= configs.EPISODE_LENGTH
        )

        truncated = False


        # Information Dictionary

        info = {

            "throughput": throughput,

            "reward": reward,

            "event": event,

            "miss": miss,

            "queue": self.queue,

            "channel": self.channel,

            "total_reward": self.total_reward,

            "total_events": self.total_events,

            "detected_events": self.total_detected_events,

            "missed_events": self.total_missed_events,

            "total_throughput": self.total_throughput,

            "overflow": overflow,

            "total_overflow": self.total_overflow,

            "transmitted": transmitted,

            "priority_overflow": self.priority_overflow,
            "normal_overflow": self.normal_overflow,

            "priority_sent": self.priority_sent,
            "normal_sent": self.normal_sent,

        }

        if terminated:

            info["episode"] = {

            "total_reward": self.total_reward,

            "total_events": self.total_events,

            "detected_events": self.total_detected_events,

            "missed_events": self.total_missed_events,

            "throughput": self.total_throughput,

            "overflow": self.total_overflow

        }

        return (
            self.state,
            reward,
            terminated,
            truncated,
            info
        )


    def render(self):

        print("-" * 60)

        print("Queue :", self.queue)

        print("Channel :", self.channel)

        print("Road :", self.road)

        print("Weather :", self.weather)

        print("Speed :", self.speed)

        print("Object :", self.object)

        print("Reward :", self.total_reward)

        print("Throughput :", self.total_throughput)


    def close(self):
        pass


    
    

























# import gymnasium as gym
# from gymnasium import spaces

# import numpy as np

# import configs

# class IRDRCEnv(gym.Env):

#     # metadata = {"render_modes": ["human"]}

#     def __init__(self):

#         super(IRDRCEnv, self).__init__()

#         self.action_space = spaces.Discrete(2)

#         self.observation_space = spaces.MultiDiscrete(
#             [
#                 configs.QUEUE_SIZE + 1,
#                 2,
#                 2,
#                 2,
#                 2,
#                 2,
#             ]
#         )

        
#         self.queue = 0

#         self.channel = 0

#         self.road = 0

#         self.weather = 0

#         self.speed = 0

#         self.object = 0

#         self.state = None

#         self.steps = 0



#     def reset(self, seed=None, options=None):

#         super().reset(seed=seed)

#         self.queue = np.random.randint(
#             0,
#             configs.QUEUE_SIZE + 1
#         )

#         self.channel = np.random.randint(0,2)

#         self.road = np.random.randint(0,2)

#         self.weather = np.random.randint(0,2)

#         self.speed = np.random.randint(0,2)

#         self.object = np.random.randint(0,2)

#         self.steps = 0

#         self.state = np.array(
#             [
#                 self.queue,
#                 self.channel,
#                 self.road,
#                 self.weather,
#                 self.speed,
#                 self.object,
#             ],
#             dtype=np.int32,
#         )

#         return self.state, {}



#     def event_probability(self):

#         p = 0

#         p += configs.ROAD_P0 if self.road == 0 else configs.ROAD_P1

#         p += configs.WEATHER_P0 if self.weather == 0 else configs.WEATHER_P1

#         p += configs.SPEED_P0 if self.speed == 0 else configs.SPEED_P1

#         p += configs.OBJECT_P0 if self.object == 0 else configs.OBJECT_P1

#         return p  


    
#     def step(self, action):

#         self.steps += 1

#         reward = 0

#         throughput = 0

#         miss = 0

#         # ----------------------------------------
#         # Unexpected event generation
#         # ----------------------------------------

#         event = np.random.rand() < self.event_probability()

#         # ----------------------------------------
#         # Communication Mode
#         # ----------------------------------------

#         if action == configs.COMMUNICATION:

#             if self.channel == configs.GOOD_CHANNEL:

#                 tx = min(
#                     self.queue,
#                     configs.GOOD_CHANNEL_TX
#                 )

#                 self.queue -= tx

#                 throughput = tx

#                 reward += configs.R1

#             else:

#                 tx = min(
#                     self.queue,
#                     configs.BAD_CHANNEL_TX
#                 )

#                 self.queue -= tx

#                 throughput = tx

#                 reward += configs.R2

#             if event:

#                 reward -= configs.R3

#                 miss = 1

#         # ----------------------------------------
#         # Radar Mode
#         # ----------------------------------------

#         else:

#             if event:

#                 bad_conditions = (
#                     self.road +
#                     self.weather +
#                     self.speed +
#                     self.object
#                 )

#                 reward += configs.R4 * (bad_conditions + 1)
    
        
#         # ----------------------------------------
#         # New packet arrivals
#         # ----------------------------------------

#         arrivals = np.random.poisson(
#             configs.ARRIVAL_RATE
#         )

#         self.queue = min(
#             configs.QUEUE_SIZE,
#             self.queue + arrivals
#         )


#         # ----------------------------------------
#         # Update Environment
#         # ----------------------------------------

#         self.channel = np.random.choice(
#             [0,1],
#             p=[
#                 1-configs.CHANNEL_BAD_PROB,
#                 configs.CHANNEL_BAD_PROB
#             ]
#         )

#         self.road = np.random.randint(0,2)

#         self.weather = np.random.randint(0,2)

#         self.speed = np.random.randint(0,2)

#         self.object = np.random.randint(0,2)


#         self.state = np.array(
#             [
#                 self.queue,
#                 self.channel,
#                 self.road,
#                 self.weather,
#                 self.speed,
#                 self.object
#             ],
#             dtype=np.int32
#         )

#         terminated = False

#         truncated = False

#         if self.steps >= 500:

#             terminated = True
        

#         info = {

#             "throughput": throughput,

#             "miss": miss,

#             "event": event

#         }

#         return (
#             self.state,
#             reward,
#             terminated,
#             truncated,
#             info
#         )



