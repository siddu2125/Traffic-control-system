import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GraphLayer, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        # x: (num_agents, features)
        x = torch.matmul(adj, x)
        return F.relu(self.linear(x))


class GraphA2C(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(GraphA2C, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.graph = GraphLayer(hidden_dim, hidden_dim)

        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj, hidden):
        # x: (1, num_agents, state_dim)

        # Remove batch dimension
        x = x.squeeze(0)  # (num_agents, state_dim)

        # Fully connected
        x = F.relu(self.fc1(x))  # (num_agents, hidden_dim)

        # Graph layer
        x = self.graph(x, adj)  # (num_agents, hidden_dim)

        # 🔥 FIX: Correct GRU input shape
        x = x.unsqueeze(1)  # (num_agents, 1, hidden_dim)

        # GRU
        out, hidden = self.gru(x, hidden)

        out = out.squeeze(1)  # (num_agents, hidden_dim)

        # Actor-Critic
        policy = F.softmax(self.actor(out), dim=-1)
        value = self.critic(out)

        return policy, value, hidden