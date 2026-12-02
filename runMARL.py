
import os

# Keep standalone Ray state and training outputs inside this project instead
# of writing to protected user-profile folders.
os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_STORAGE", os.path.join(os.path.dirname(__file__), "ray_results"))

from env3rundiv import MultiAgentInvManagementDiv
import gymnasium as gym
from gymnasium.spaces import Dict, Box
import numpy as np 
from ray.rllib.models import ModelCatalog
import ray 
from ray import tune 
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.policy.policy import PolicySpec #For policy mapping
from ray.train._internal.storage import StorageContext
from ccmodel import CentralisedCriticModel, FillInActions
import argparse

config = {"connections": {0: [1,2], 1:[3,4], 2:[4, 5], 3:[], 4:[], 5:[]}, 
          #"num_products":2, 
          "num_nodes": 6,
          "rllib_compatible_infos": True}

#num_agents= config["num_nodes"] * config["num_products"]
#num_products = config["num_products"]
num_nodes = config["num_nodes"]
num_agents = num_nodes

def ensure_dir(file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

ModelCatalog.register_custom_model("cc_model", CentralisedCriticModel)
ray.shutdown()
ray.init(log_to_driver= False)

#todo - create centralised critic model class in models.py file 



# Set script seed
SEED = 52
np.random.seed(seed=SEED)

"""# Agent/Policy ids
agent_ids = []
for i in range(num_nodes * num_products):
    agent_id = "node_" + str(i)
    agent_ids.append(agent_id)"""

# Test environment
test_env = MultiAgentInvManagementDiv(config)
obs_space = test_env.observation_space
print("obs space",obs_space)
act_space = test_env.action_space
print(act_space)
size = obs_space.shape[0]
size_action = act_space.shape[0]


opponent_obs_space = Box(low=np.tile(obs_space.low, num_agents-1), 
                        high=np.tile(obs_space.high, num_agents-1),
                         dtype=np.float64, shape=(size*(num_agents-1),))

opponent_act_space = Box(
low = np.tile(act_space.low, (num_agents -1)), 
high = np.tile(act_space.high, (num_agents -1))
)


cc_obs_space = Dict({
        "own_obs": obs_space,
        "opponent_obs": opponent_obs_space,
        "opponent_action": opponent_act_space,
    })


def create_network(connections):
    num_nodes = max(connections.keys())
    network = np.zeros((num_nodes + 1, num_nodes + 1))
    for parent, children in connections.items():
        if children:
            for child in children:
                network[parent][child] = 1

    return network


def get_stage(node, network):
    reached_root = False
    stage = 0
    counter = 0
    if node == 0:
        return 0
    while not reached_root:
        for i in range(len(network)):
            if network[i][node] == 1:
                stage += 1
                node = i
                if node == 0:
                    return stage
        counter += 1
        if counter > len(network):
            raise Exception("Infinite Loop")

# Agent/Policy ids
agent_ids = []
network = create_network(config["connections"])
echelons = {node: get_stage(node, network) for node in range(len(network))}

agent_ids = []
#agent_ids = [f"{echelons[node]}_{node:02d}_{product}" for node in range(len(network)) for product in range(num_products)]
agent_ids = [f"{echelons[node]}_{node:02d}" for node in range(len(network))]
print(agent_ids)
# Define policies to train
policy_graphs = {}
for i in range(num_agents):
    policy_graphs[agent_ids[i]] = None, cc_obs_space, act_space, {}



        
def central_critic_observer(agent_obs, **kw):
    """agent observation includes all agents observation data for 
        training which enable centrailised training ."""
    agents = [*agent_obs]
    num_agents = len(agents)
    obs_space = len(agent_obs[agents[0]])

    new_obs = dict()
    for agent in agents:
        new_obs[agent] = dict()
        new_obs[agent]["own_obs"] = agent_obs[agent]
        new_obs[agent]["opponent_obs"] = np.zeros((num_agents - 1)*obs_space)
        new_obs[agent]["opponent_action"] = np.zeros(2*(num_agents - 1))
        #2* as our action space for each agent is (2,)
        i = 0
        for other_agent in agents:
            if agent != other_agent:
                new_obs[agent]["opponent_obs"][i*obs_space:i*obs_space + obs_space] \
                    = agent_obs[other_agent]
                i += 1

    return new_obs


# Register environment
def env_creator(config):
    return MultiAgentInvManagementDiv(config = config)
tune.register_env("MultiAgentInvManagementDiv", env_creator)   # noqa: E501



training_storage = StorageContext(
    storage_path=os.path.join(os.path.dirname(__file__), "local_runs"),
    experiment_dir_name="marl_inventory_control",
    trial_dir_name="local_run",
)

training_config = (
    PPOConfig()
    .api_stack(
        enable_rl_module_and_learner=False,
        enable_env_runner_and_connector_v2=False,
    )
    .environment(
        env= "MultiAgentInvManagementDiv",
        env_config=config,
    )
    .env_runners(
        batch_mode="complete_episodes",
        num_env_runners=0,
        enable_connectors=False,
    )
    .callbacks(FillInActions)
    .training(
        model = {"custom_model": "cc_model",
                 }
    )
    .multi_agent(
        policies= policy_graphs,
        # Map "agent0" -> "pol0", etc...
        policy_mapping_fn=(
            lambda agent_id, episode, worker, **kwargs: (
        print(f"Agent ID: {agent_id}"),
        str(agent_id)
    )[1]
    ),
    observation_fn = central_critic_observer, 
    )
)
algo_w_5_policies = PPO(config=training_config, storage=training_storage)
parser = argparse.ArgumentParser(description="Train the six-node centralized-critic MARL example.")
parser.add_argument("--iterations", type=int, default=60, help="Number of PPO training iterations (default: 60).")
args = parser.parse_args()

for i in range(args.iterations):
    algo_w_5_policies.train()
    path_to_checkpoint = algo_w_5_policies.save()
    print(
                "An Algorithm checkpoint has been created inside directory: "
                f"'{path_to_checkpoint}'. It should contain 5 policies in the 'policies/' sub dir."
            )

# Let's terminate the algo for demonstration purposes.

algo_w_5_policies.stop()
print("donee")
