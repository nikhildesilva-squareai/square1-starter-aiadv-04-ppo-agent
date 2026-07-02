"""Training loop for PPO Game Agent."""

from ppo import PPOAgent


def train(
    env_name: str = "CartPole-v1",
    total_timesteps: int = 100_000,
    lr: float = 3e-4,
    gamma: float = 0.99,
    epsilon: float = 0.2,
    epochs: int = 10,
    rollout_steps: int = 2048,
) -> None:
    """Train a PPO agent on the specified environment.

    Steps:
        1. Create the environment and PPO agent.
        2. Collect rollout trajectories using the current policy.
        3. Compute advantages with GAE.
        4. Update the policy with the PPO clipped objective.
        5. Repeat until total_timesteps is reached.

    Args:
        env_name:        Gymnasium environment ID.
        total_timesteps: Total environment steps for training.
        lr:              Learning rate for actor and critic.
        gamma:           Discount factor.
        epsilon:         PPO clipping parameter.
        epochs:          Optimisation epochs per update.
        rollout_steps:   Steps per rollout before each update.
    """
    raise NotImplementedError("Implement the training loop.")


if __name__ == "__main__":
    train()
