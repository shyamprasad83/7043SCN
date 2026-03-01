
# Task 2 – Reinforcement Learning (Chef's Hat Gym)

## Assignment Variant
Sparse / Delayed Reward Variant as Student ID mod 7 = 2
This variant focuses on environments where rewards are sparse and primarily given at the end of an episode. The objective is to analyze how delayed feedback affects learning stability and convergence speed in PPO. In sparse reward settings, the agent receives limited guidance during gameplay, making exploration more challenging. This setup helps evaluate how well PPO can propagate terminal rewards backward through time and learn meaningful policies despite limited intermediate feedback signals.

## Overview
Project investigates sparse and delayed rewards in the Chef’s Hat Gym environment. A PPO agent is trained using terminal rewards and compared against a reward-shaped variant. The baseline agent learns only from final game outcomes (win/loss), while the shaped variant receives intermediate rewards to guide exploration and improve learning efficiency. The study aims to observe differences in convergence speed, stability, and final performance. By comparing both approaches, we assess whether reward shaping provides better gradient signals and improves overall training effectiveness in complex multi-step environments.

## Requirements
- Python 3.9+
- Install Chef's Hat Gym from official GitHub repository
The project requires a compatible Python environment and essential reinforcement learning libraries. Stable-Baselines3 is used for PPO implementation, Gymnasium provides environment compatibility, and Matplotlib is used for visualization of learning curves. Torch is required as the deep learning backend. Ensuring correct installation of dependencies is important for reproducibility and consistent training behavior across different systems.

## Installation
```bash
git clone https://github.com/pablovin/ChefsHatGYM.git
cd ChefsHatGYM
pip install -e .
pip install stable-baselines3 gymnasium matplotlib
```
The installation process clones the official Chef’s Hat Gym repository and installs it in editable mode. This allows modifications if needed during experimentation. Additional libraries required for reinforcement learning training and evaluation are installed afterward. It is recommended to use a virtual environment to prevent dependency conflicts and ensure a clean experimental setup.

## Running Experiments
```bash
python train_baseline.py
python train_shaped.py
python evaluate.py
```
Run train_baseline.py to train PPO with terminal rewards only.
Run train_shaped.py to train PPO with additional intermediate rewards.
Use evaluate.py to compare trained models and analyze performance metrics.

Run train_baseline.py to train PPO with terminal rewards only. Run train_shaped.py to train PPO with additional intermediate rewards. Use evaluate.py to compare trained models and analyze performance metrics. Training may take several minutes depending on hardware capabilities. Logs and saved models are stored locally for later evaluation and visualization.

## Experiments Conducted
The baseline experiment evaluates how PPO performs when only final outcomes determine rewards. The shaped experiment introduces incremental step rewards to improve exploration and learning stability. Both models are trained for an equal number of timesteps to ensure fair comparison. Performance differences are measured using episodic reward trends and consistency across multiple episodes.

- Baseline PPO with terminal rewards only
- Reward-shaped PPO with intermediate survival rewards
The baseline experiment tests learning under sparse reward conditions.
The shaped experiment introduces small step-wise rewards to accelerate convergence and encourage longer survival during gameplay.

## Results Interpretation
Compare learning curves and mean episodic rewards to assess the impact of reward shaping. Higher and more stable reward trends indicate better policy learning. If the shaped agent converges faster or achieves higher average rewards, it demonstrates that intermediate rewards help overcome sparse reward challenges. Variability in reward curves may indicate instability, insufficient exploration, or sensitivity to hyperparameters during training.
Higher and more stable reward trends indicate better policy learning.
If the shaped agent converges faster or achieves higher average rewards, it demonstrates that intermediate rewards help overcome sparse reward challenges.# 7043SCN
