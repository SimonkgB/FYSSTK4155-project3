import torch
from dataclasses import dataclass
import numpy as np
import random


DURATIONS = ("0.5", "1.0", "2.0", "4.0")
N_CLASSES = 22
BLANK_STD = 0.015


"""
# learning
dataclass is a decorator that automaticcly creates a 'template' class, see:
@dataclass
class Config:
    seed: int = 2026
    epochs: int = 50

class Config:
    def __init__(self, seed=2026, epochs=50):
        self.seed = seed
        self.epochs = epochs
"""

@dataclass
class Config:
    h5_path: str = "./data/raw/trainingsetv1d1.h5"
    meta_path: str = "./data/raw/trainingset_v1d1_metadata.csv"
    seed: int = 2026
    views: tuple[str, ...] = ("1.0",)
    pool: int = 4
    blank_rule: str = "any"
    batch_size: int = 64
    epochs: int = 1000
    lr: float = 1e-3
    weight_decay: float = 0.0



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)