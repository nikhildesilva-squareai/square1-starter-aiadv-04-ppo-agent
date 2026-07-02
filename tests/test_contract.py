"""Contract tests for PPO starter — all must FAIL against stubs."""

import sys
import os

import pytest
import torch

# Ensure the starter package is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from networks import Actor
from ppo import PPOAgent


def test_actor_forward_shape():
    """Actor.forward should return logits with shape (batch, action_dim)."""
    actor = Actor(state_dim=4, action_dim=2)
    state = torch.randn(1, 4)
    logits = actor(state)  # Should raise NotImplementedError from stub
    assert logits.shape == (1, 2)


def test_ppo_act_returns_action():
    """PPOAgent.act should return an integer action index."""
    import numpy as np

    agent = PPOAgent(state_dim=4, action_dim=2)
    state = np.zeros(4, dtype=np.float32)
    action = agent.act(state)
    assert isinstance(action, int)
    assert 0 <= action < 2


def test_compute_gae_returns_advantages():
    """PPOAgent.compute_gae should return advantages matching reward length."""
    import numpy as np

    agent = PPOAgent(state_dim=4, action_dim=2)
    rewards = [1.0, 1.0, 1.0]
    values = [0.5, 0.5, 0.5]
    dones = [False, False, True]
    next_value = 0.0

    advantages = agent.compute_gae(rewards, values, dones, next_value)
    assert isinstance(advantages, np.ndarray)
    assert advantages.shape == (3,)
