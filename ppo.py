"""Proximal Policy Optimisation (PPO) agent with clipped objective."""

from typing import Dict, List

import numpy as np
import torch

from networks import Actor, Critic


class PPOAgent:
    """PPO agent that learns a policy via clipped surrogate objective.

    Attributes:
        actor:   Policy network mapping states to action distributions.
        critic:  Value network estimating state values.
        gamma:   Discount factor for future rewards.
        epsilon: Clipping range for the PPO surrogate objective.
        epochs:  Number of optimisation epochs per update.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        epochs: int = 10,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epochs = epochs

        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)

        # TODO: Create Adam optimisers for actor and critic with learning rate `lr`.

    def act(self, state: np.ndarray) -> int:
        """Select an action for the given state using the current policy.

        The action should be sampled from the categorical distribution
        produced by the actor network.

        Args:
            state: 1-D numpy array of shape (state_dim,).

        Returns:
            Integer action index.
        """
        raise NotImplementedError("Implement action selection.")

    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool],
        next_value: float,
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> np.ndarray:
        """Compute Generalised Advantage Estimation (GAE).

        Uses the GAE-lambda formula to produce low-variance,
        low-bias advantage estimates from a trajectory.

        Args:
            rewards:    List of rewards at each timestep.
            values:     List of value estimates V(s_t).
            dones:      List of done flags (True = episode ended).
            next_value: Bootstrap value V(s_{T+1}).
            gamma:      Discount factor.
            lam:        GAE smoothing parameter (lambda).

        Returns:
            1-D numpy array of advantage estimates, same length as rewards.
        """
        raise NotImplementedError("Implement GAE computation.")

    def update(self, trajectories: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Run PPO clipped update on a batch of trajectories.

        Performs multiple epochs of minibatch updates using the clipped
        surrogate objective for the actor and MSE loss for the critic.

        Args:
            trajectories: Dictionary with keys
                'states', 'actions', 'log_probs', 'returns', 'advantages'.

        Returns:
            Dictionary of training metrics (e.g. policy_loss, value_loss).
        """
        raise NotImplementedError("Implement the PPO clipped update.")
