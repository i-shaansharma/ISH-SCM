# ISH-SCM

Ishaan Sharma's local supply-chain monitoring and simulation workspace.

## Start the dashboard

Double-click `Start ISH-SCM.bat` in this project folder.

The first launch can take about one minute because Ray and RLlib load before the lightweight interactive dashboard opens. No internet connection is required after the Python environment is already installed.

## What the dashboard demonstrates

ISH-SCM runs a real six-node episode of the supplied `MultiAgentInvManagementDiv` simulator. It shows:

- A supplier, two distribution centres, and three retailers.
- Per-period inventory, backlog, order quantity, and local profit for every node.
- Total system profit, total inventory, and total backlog.
- A demand shock scenario versus stable demand.
- Three transparent reference policies: adaptive `(s, S)`, conservative `(s, S)`, and no replenishment.

The dashboard is a simulator visualisation. It deliberately does not represent a newly trained GNN/MARL model or a reproduced research result.

## Suggested live demonstration

1. Start with **Demand shock** and **Responsive (s, S)**, then select **Run scenario**.
2. Move the timeline slowly through the early periods.
3. Point out the network flow from the supplier to distribution centres and then retailers.
4. Explain that red nodes have high backlog, amber nodes have some backlog, and teal nodes have none.
5. Change the policy to **No replenishment**, run the same scenario, and compare inventory/backlog trends.
6. Return to **Responsive (s, S)** and explain that the full research direction is to learn such decisions using MARL and graph neural networks.

## Accurate attribution

Say: "ISH-SCM is our local supply-chain monitoring and simulation workspace. It helps us inspect deterministic reference scenarios. The MARL-GNN research reference is credited to Niki Kotecha and Antonio del Rio Chanona (2025)."

Do not say that the dashboard proves a trained model's performance unless you have separately run, saved, and documented a real training/evaluation experiment.

## Laptop recommendation

This laptop has an Intel Core i5-9300H, 8 GB RAM, and an NVIDIA GTX 1050 with 3 GB VRAM. It is appropriate for the short local visual demo. Avoid starting a full multi-agent training run during a live presentation because it can take a long time and consume the machine's available RAM.
