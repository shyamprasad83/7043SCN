import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import os

env = gym.make("LunarLander-v3")
env = Monitor(env)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64
)

model.learn(total_timesteps=200000)

os.makedirs("models", exist_ok=True)
model.save("models/ppo_baseline")

env.close()
