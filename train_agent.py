import os
import random
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from ChefsHatGym.env.ChefsHatEnv import ChefsHatEnv



# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

os.makedirs("models", exist_ok=True)

env = ChefsHatEnv()
env = Monitor(env)
env.reset(seed=SEED)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99
)

model.learn(total_timesteps=400000)
model.save("models/ppo_baseline")

env.close()
