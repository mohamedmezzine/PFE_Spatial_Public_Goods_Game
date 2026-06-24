# Spatial Public Goods Game with Multi-Agent Reinforcement Learning

Implementation of a Master's thesis project on the emergence of cooperation in the Public Goods Game using spatial multi-agent simulation, evolutionary imitation dynamics, tabular reinforcement learning, and Deep Q-Networks.

## Overview

The project studies a central question in evolutionary game theory and multi-agent learning: how can cooperation emerge in a population when individual incentives favor defection?

The simulation models a population of agents placed on a spatial grid. Agents repeatedly play a continuous Public Goods Game with their local neighborhood. Three adaptation mechanisms are compared:

1. **Fermi Rule** — social imitation based on payoff differences.
2. **Q-Learning** — tabular reinforcement learning with local state representation.
3. **Deep Q-Network (DQN)** — neural Q-learning with experience replay, target networks, and a dueling architecture.

The objective is not only to reach high cooperation, but also to compare the trade-off between model simplicity, stability, computational cost, and final cooperation level.

## Research Question

How do different adaptation mechanisms influence the emergence and stability of cooperation in a spatial population of agents playing the Public Goods Game?

More specifically, the project compares:

- imitation-based adaptation vs. individual reinforcement learning;
- tabular Q-learning vs. deep reinforcement learning;
- performance gains vs. computational complexity;
- sensitivity to game and learning hyperparameters.

## Public Goods Game

Each agent chooses a contribution level. Contributions are pooled inside a local group, multiplied by a public-good multiplier `r`, and redistributed among the group members.

For each agent `i`, the payoff follows:

```text
π_i = r * G / n - c_i
```

where:

- `G` is the sum of contributions in the local group;
- `n` is the group size;
- `c_i` is the contribution of agent `i`;
- `r` is the multiplier of the public good.

When `1 < r < n`, the collective optimum is cooperation, but the individual incentive pushes agents toward lower contribution. This creates the social dilemma studied in the project.

## Environment

- Spatial grid of agents
- Von Neumann neighborhood: up, down, left, right
- Toroidal boundary conditions
- Continuous or discretized contribution levels between 0 and 1
- Repeated interactions over multiple episodes and time steps
- Metrics collected over time: average contribution, average payoff, cooperation level, free-rider ratio, efficiency, and inequality indicators

## Methods Implemented

### 1. Fermi Rule

The Fermi rule models social imitation. Agents compare their payoff with neighbors and may imitate better-performing strategies with a probability controlled by a selection-intensity parameter `β`.

Main parameters studied:

- public-good multiplier `r`;
- selection intensity `β`.

This method provides a baseline from evolutionary game theory.

### 2. Tabular Q-Learning

Each agent learns an action-value table through repeated interaction with the environment.

Reference configuration used in the report:

| Parameter | Value |
|---|---:|
| Grid size | 10x10 |
| Episodes | 15 |
| Steps per episode | 1300 |
| Multiplier `r` | 2.5 |
| Learning rate `α` | 0.05 |
| Discount factor `γ` | 0.95 |
| Epsilon decay | 0.995 |

Tested ranges:

| Parameter | Values |
|---|---|
| `r` | `{0.5, 1.0, 1.5, 2.0, 2.5, 3.0}` |
| `α` | `{0.05, 0.1, 0.15, 0.2, 0.25}` |
| `γ` | `{0.9, 0.95, 0.99}` |
| `epsilon_decay` | `{0.995, 0.998, 0.999, 0.9995}` |

### 3. Deep Q-Network

The DQN implementation extends Q-learning using a neural network approximation of the Q-function.

Implemented mechanisms include:

- PyTorch neural network
- dueling architecture
- target network
- experience replay
- prioritized replay memory
- epsilon-greedy exploration
- GPU detection
- visualizations and model checkpoints

Reference configuration from the implementation:

| Parameter | Value |
|---|---:|
| Grid size | 10x10 |
| Episodes | 10 |
| Steps per episode | 2000 |
| Multiplier `r` | 3.0 |
| Contribution levels | 11 |
| Learning rate | 0.0005 |
| Discount factor | 0.95 |
| Batch size | 32 |
| Hidden size | 128 |
| Target update frequency | 100 |
| Replay capacity | 10000 |

## Comparative Results

The final comparison in the report evaluates the best configuration found for each model.

| Model | Optimal multiplier `r` | Final average contribution | Simulation constraints |
|---|---:|---:|---|
| Fermi Rule | 5.0 | 0.85 | 10x10 grid, 15 episodes, 1300 steps |
| Q-Learning | 2.5 | 0.91 | 10x10 grid, 15 episodes, 1300 steps |
| DQN | 3.5 | 0.76 | 5x5 grid, 5 episodes, 500 steps |

The strongest result is obtained by tabular Q-learning, which reaches a final average cooperation level of **0.91** with a moderate multiplier of **r = 2.5**. This result is important because it shows that a simpler learning method can outperform a deeper model when the state-action space is manageable and the learning dynamics are stable.

## Interpretation

The experiments suggest three main conclusions:

1. **Cooperation can emerge without punishment or reputation.** Local repeated interaction and adaptive learning are sufficient to generate cooperative behavior.
2. **The public-good multiplier controls the transition toward cooperation.** Above a critical threshold, cooperation becomes much more stable.
3. **Model complexity is not always beneficial.** DQN has greater representational capacity, but it is more sensitive to hyperparameters and computational constraints. In this project, Q-learning provided the best performance/complexity trade-off.

## Report

The full academic report is available here: [Apprentissage par Renforcement et l'Évolution de la Coopération](L%27APPRENTISSAGE_PAR_RENFORCEMENT_ET_L%27EVOLUTION_DE_LA_COOPERATION.pdf).

## Repository Structure

```text
.
├── dqn_agent/
│   ├── main.py
│   ├── models/
│   │   ├── agent.py
│   │   ├── environment.py
│   │   └── game.py
│   └── utils/
│       ├── config.py
│       ├── memory.py
│       └── visualization.py
├── q_learning/
├── evolutionary_dynamics/
│   ├── fermi_rule/
│   │   └── runner.py
│   └── proportional_imitation/
├── L'APPRENTISSAGE_PAR_RENFORCEMENT_ET_L'EVOLUTION_DE_LA_COOPERATION.pdf
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mohamedmezzine/PFE_Spatial_Public_Goods_Game.git
cd PFE_Spatial_Public_Goods_Game
pip install -r requirements.txt
```

## Usage

### Run the DQN simulation

```bash
cd dqn_agent
python main.py
```

### Run the Fermi rule experiments

```bash
cd evolutionary_dynamics/fermi_rule
python runner.py
```

## Outputs

Depending on the module executed, the project generates:

- learning curves of average contribution and payoff;
- parameter-sensitivity plots;
- comparative curves between episodes;
- CSV summaries of experiments;
- visualizations of cooperation dynamics;
- saved DQN checkpoints.

## Limitations

- The environment is based on a fixed grid; agents do not migrate.
- The main simulations use relatively small grids because of computation limits.
- The action space is discretized in the Q-learning and DQN experiments.
- Agents are mostly homogeneous at initialization.
- The DQN experiments are more expensive and require careful tuning.

## Future Work

- Test larger spatial grids.
- Replace the grid with small-world or scale-free networks.
- Add heterogeneous agents with different learning rates or risk profiles.
- Introduce dynamic environments, shocks, or changing public-good multipliers.
- Extend the RL comparison to actor-critic algorithms such as A2C or PPO.
- Add continuous-action reinforcement learning methods.
- Add statistical evaluation across more random seeds.

## Academic Context

This project was developed as part of a Master's thesis in **Business Intelligence and Big Data Analytics** at **Université Chouaib Doukkali – Faculté des Sciences El Jadida**.

**Thesis title:** Apprentissage par Renforcement et l'Évolution de la Coopération  
**Author:** Mohamed Mezzine  
**Supervisor:** Pr. Jalal Eddine Bahbouhi  
**Academic year:** 2024/2025
