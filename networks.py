"""Actor and Critic neural networks for PPO."""

import torch
import torch.nn as nn


class Actor(nn.Module):
    """Policy network that maps states to action probabilities."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden = hidden
        # TODO: Build MLP layers (state_dim -> hidden -> hidden -> action_dim)
        # Output should produce action logits (use softmax externally).

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return action logits for the given state.

        Args:
            state: Tensor of shape (batch, state_dim).

        Returns:
            Tensor of shape (batch, action_dim) with raw logits.
        """
        raise NotImplementedError("Implement the Actor forward pass.")


class Critic(nn.Module):
    """Value network that estimates state values."""

    def __init__(self, state_dim: int, hidden: int = 64):
        super().__init__()
        self.state_dim = state_dim
        self.hidden = hidden
        # TODO: Build MLP layers (state_dim -> hidden -> hidden -> 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return estimated value for the given state.

        Args:
            state: Tensor of shape (batch, state_dim).

        Returns:
            Tensor of shape (batch, 1) with state-value estimates.
        """
        raise NotImplementedError("Implement the Critic forward pass.")
