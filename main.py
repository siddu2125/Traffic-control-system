import os
import sys
import time

import numpy as np
import torch
import environment
print("ENV FILE PATH:", environment.__file__)
os.environ['SUMO_HOME'] = r"C:\Program Files (x86)\Eclipse\Sumo"

from agent import Agent
from environment import TrafficEnvironment
from utils import build_adjacency

# --------------------------
# PARAMETERS
# --------------------------
STATE_DIM = 3
HIDDEN_DIM = 64
ACTION_DIM = 4

sumo_cmd = [
    r"C:\Program Files (x86)\Eclipse\Sumo\bin\sumo-gui.exe",
    "-c",
    r"E:\bunny\MJ\sumo_config\grid.sumocfg"
]

# --------------------------
# INIT ENV
# --------------------------
env = TrafficEnvironment(sumo_cmd, min_green=10)

env.start()   # ✅ ONLY ONE START

traffic_lights = env.traffic_lights
NUM_AGENTS = len(traffic_lights)

print("Detected Traffic Lights:", NUM_AGENTS)

if NUM_AGENTS == 0:
    raise ValueError("❌ No traffic lights found!")

# --------------------------
# AGENT + MODEL
# --------------------------
agent = Agent(STATE_DIM, HIDDEN_DIM, ACTION_DIM, NUM_AGENTS)
adj = build_adjacency(NUM_AGENTS)

# 🔥 LOAD TRAINED MODEL
agent.model.load_state_dict(torch.load("traffic_model.pth"))
agent.model.eval()
print("✅ Loaded trained model")

# reset hidden state
agent.hidden = torch.zeros_like(agent.hidden)
print("Before loop", flush=True)

# --------------------------
# INFERENCE LOOP
# --------------------------
print("🚀 Starting inference loop", flush=True)

for step in range(1000):

    print(f"Running step {step}", flush=True)

    state = env.get_state()
    state_tensor = torch.tensor(state, dtype=torch.float32)
    state_tensor = state_tensor.unsqueeze(0)

    actions, _, _ = agent.select_action(state_tensor, adj)

    env.apply_hybrid(actions)
    env.step()

    time.sleep(0.05)

    if step % 100 == 0:
        queue, waiting = env.get_metrics()
        print(f"Step {step} | Queue: {queue}", flush=True)

# --------------------------
# CLOSE
# --------------------------
env.close()
print("✅ Inference run completed")