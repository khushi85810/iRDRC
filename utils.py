# Utility Functions

import random
import numpy as np
import torch

import configs

def set_seed(seed=configs.SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)


def clip(value, low, high):

    return max(low, min(value, high))