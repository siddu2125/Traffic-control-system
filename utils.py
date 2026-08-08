import torch

def build_adjacency(num_agents):
    adj = torch.eye(num_agents)

    # Connect neighbors
    for i in range(num_agents - 1):
        adj[i][i+1] = 1
        adj[i+1][i] = 1

    # 🔥 NORMALIZATION (important for GNN)
    degree = torch.sum(adj, dim=1)
    degree_inv_sqrt = torch.diag(1.0 / torch.sqrt(degree))

    adj = degree_inv_sqrt @ adj @ degree_inv_sqrt

    return adj