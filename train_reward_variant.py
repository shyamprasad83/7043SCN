import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from ChefsHatGym.env.ChefsHatEnv import ChefsHatEnv

import os


class RewardShapingWrapper(gym.Wrapper):

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Encourage longer survival
        reward += 0.01

        # Bonus if winning detected
        if info.get("winner", False):
            reward += 2.0

        return obs, reward, terminated, truncated, info


os.makedirs("models", exist_ok=True)

env = RewardShapingWrapper(ChefsHatEnv())
env = Monitor(env)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=400000)

model.save("models/ppo_shaped")
env.close()
