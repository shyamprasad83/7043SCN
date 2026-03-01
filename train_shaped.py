import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import os

log_dir = "./logs/"
os.makedirs(log_dir, exist_ok=True)

class RewardShapingWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if not terminated:
            reward += 0.01

        return obs, reward, terminated, truncated, info


env = RewardShapingWrapper(gym.make("LunarLander-v3"))
env = Monitor(env, log_dir)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=200000)

env.close()
