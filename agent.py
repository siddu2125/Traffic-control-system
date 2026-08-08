import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from model import GraphA2C


class Agent:
    def __init__(self, state_dim, hidden_dim, action_dim, num_agents, lr=0.0005):
        self.model = GraphA2C(state_dim, hidden_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = 0.99
        self.hidden = torch.zeros(1, num_agents, hidden_dim)

    def select_action(self, state, adj):
        policy, value, self.hidden = self.model(state, adj, self.hidden)

        dist = Categorical(policy)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action, log_prob, value

    def update(self, rewards, values, log_probs):
        returns = []
        R = 0

        for r in reversed(rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns, dtype=torch.float32)

        values = torch.stack(values)           # (steps, num_agents, 1)
        values = values.mean(dim=1).squeeze()  # (steps,)

        log_probs = torch.stack(log_probs)
        log_probs = log_probs.mean(dim=1)      # (steps,)

        # Normalize
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        advantage = returns - values

        actor_loss = -(log_probs * advantage.detach()).mean()
        critic_loss = F.mse_loss(values, returns)

        # Entropy (exploration)
        entropy = - (torch.exp(log_probs) * log_probs).mean()

        loss = actor_loss + critic_loss - 0.01 * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
        self.optimizer.step()