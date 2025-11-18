import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import torch

print(torch.backends.mps.is_available()) # checking to see if mac's gpu is available


# creating the environment 
# running the make command to make the env, n_envs = 8 to speedup training time 
env = make_vec_env(
    lambda: gym.make("CarRacing-v3", render_mode ="rgb_array"), 
    n_envs=8
)


#building the model 
# adjusted certain params to decrease training time without hindering 
# model accuracy too much
# also specified device to be mps because this code is designed to be run on ARM mac
# saving logs to directory called car_racing_logs/
model = PPO("CnnPolicy", env, verbose=1, n_steps=2048, batch_size=128,device="mps", tensorboard_log="./car_racing_logs/")

# 100,000 timestamps to try to increase accuracy 
# results: need to make it more, will improve at a later time 
model.learn(total_timesteps=100000, tb_log_name="first_run")

model.save("car_racing_model")
env.close()

print("Finished training model. Log saved to /car_racing_logs/")