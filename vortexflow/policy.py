import torch
from torch import nn

from vortexflow.env import ACTION_LEVEL_COUNT, OBS_SIZE


def mlp(in_features, hidden_size, out_features):
    return nn.Sequential(
        nn.Linear(in_features, hidden_size),
        nn.GELU(),
        nn.Linear(hidden_size, hidden_size),
        nn.GELU(),
        nn.Linear(hidden_size, out_features),
    )


class JetPolicy(nn.Module):
    """One policy shared by every jet; actor and critic are separate networks."""

    def __init__(self, hidden_size=128):
        super().__init__()
        self.actor = mlp(OBS_SIZE, hidden_size, ACTION_LEVEL_COUNT)
        self.critic = mlp(OBS_SIZE, hidden_size, 1)

    def forward(self, observations):
        return self.actor(observations), self.critic(observations).squeeze(-1)

    def act(self, observations, greedy=False):
        logits, value = self(observations)
        distribution = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(dim=-1) if greedy else distribution.sample()
        return action, distribution.log_prob(action), distribution.entropy(), value

    def evaluate_actions(self, observations, actions):
        logits, value = self(observations)
        distribution = torch.distributions.Categorical(logits=logits)
        return distribution.log_prob(actions), distribution.entropy(), value
