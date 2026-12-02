"""Train a small, reproducible PPO demonstration on the inventory simulator.

This runner deliberately uses one policy shared by every supply-chain node. It
is a locally runnable PPO baseline; the repository's experimental
centralized-critic variants remain in their original scripts.
"""

import argparse
import os

os.environ.setdefault("RAY_AUTH_MODE", "disabled")

import ray
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.policy.policy import PolicySpec
from ray.train._internal.storage import StorageContext

from env3rundiv import MultiAgentInvManagementDiv


CONNECTIONS = {
    0: [1, 2],
    1: [3, 4],
    2: [4, 5],
    3: [],
    4: [],
    5: [],
}
POLICY_ID = "shared_inventory_policy"


def build_algorithm(periods: int, train_batch_size: int) -> PPO:
    env_config = {
        "connections": CONNECTIONS,
        "num_nodes": 6,
        "num_agents": 6,
        "num_periods": periods,
        "seed": 52,
        "demand_dist": "poisson",
        "mu": 5,
        "rllib_compatible_infos": True,
    }
    env = MultiAgentInvManagementDiv(env_config)
    policies = {
        POLICY_ID: PolicySpec(
            observation_space=env.observation_space,
            action_space=env.action_space,
        )
    }

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env=MultiAgentInvManagementDiv, env_config=env_config)
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length=periods,
            batch_mode="complete_episodes",
            enable_connectors=False,
        )
        .training(
            train_batch_size=train_batch_size,
            minibatch_size=min(64, train_batch_size),
            num_epochs=1,
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=lambda agent_id, *args, **kwargs: POLICY_ID,
            count_steps_by="env_steps",
        )
    )

    output_root = os.path.join(os.path.dirname(__file__), "local_runs")
    storage = StorageContext(
        storage_path=output_root,
        experiment_dir_name="local_ppo_demo",
        trial_dir_name="shared_policy",
    )
    return PPO(config=config, storage=storage)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local shared-policy PPO inventory-control demonstration.")
    parser.add_argument("--iterations", type=int, default=3, help="PPO training iterations (default: 3).")
    parser.add_argument("--periods", type=int, default=10, help="Simulation periods per episode (default: 10).")
    parser.add_argument("--train-batch-size", type=int, default=60, help="Environment steps per PPO iteration (default: 60).")
    args = parser.parse_args()

    if args.iterations < 1 or args.periods < 1 or args.train_batch_size < 1:
        parser.error("--iterations, --periods, and --train-batch-size must be positive integers.")

    ray.init(include_dashboard=False, log_to_driver=False)
    algorithm = None
    try:
        algorithm = build_algorithm(args.periods, args.train_batch_size)
        print(f"Local PPO demo: 6 agents, {args.periods} periods per episode, {args.iterations} iteration(s).")
        for iteration in range(1, args.iterations + 1):
            result = algorithm.train()
            sampler_metrics = result.get("env_runners", {})
            reward = sampler_metrics.get("episode_reward_mean")
            timesteps = result.get("timesteps_total", result.get("num_env_steps_sampled_lifetime"))
            print(f"iteration={iteration}  mean_episode_reward={reward}  timesteps={timesteps}")

        saved_result = algorithm.save()
        checkpoint = getattr(saved_result, "checkpoint", saved_result)
        checkpoint_path = getattr(checkpoint, "path", str(checkpoint))
        print(f"Checkpoint saved to: {checkpoint_path}")
    finally:
        if algorithm is not None:
            algorithm.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
