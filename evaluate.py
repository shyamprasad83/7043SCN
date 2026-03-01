import numpy as np
from ChefsHatGym.env.ChefsHatEnv import ChefsHatEnv
from stable_baselines3 import PPO

model = PPO.load("models/ppo_baseline")
env = ChefsHatEnv()

episodes = 100
wins = 0
scores = []

for _ in range(episodes):

    obs, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        action, _ = model.predict(obs)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        total_reward += reward

    scores.append(total_reward)

    if info.get("winner", False):
        wins += 1

print("Average Score:", np.mean(scores))
print("Win Rate:", wins / episodes)

env.close()
