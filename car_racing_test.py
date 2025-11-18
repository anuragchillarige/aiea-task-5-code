

import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("CarRacing-v3", render_mode="human")


# load the model, created by the training script
# specifying the device as mps as this is designed to run on ARM based mac
model = PPO.load("car_racing_model", device="mps")

# reset the environment
obs, info = env.reset()

while True:
    action, _state = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, info = env.step(action)

    env.render()
    
    if terminated or truncated:
        obs, info = env.reset()
