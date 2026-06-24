# Spatial Public Goods Game with Multi-Agent Reinforcement Learning

This repository contains the implementation code for my Master's Thesis (Projet de Fin d'Études). It explores the dynamics of cooperation in a continuous Public Goods Game (PGG) played by a matrix of agents using various reinforcement learning and evolutionary game theory strategies.

## Project Structure

The codebase is organized into modular components testing different learning mechanisms:

- **`dqn_agent/`**: Implementation of Deep Q-Networks (DQN) for agents playing the continuous PGG. Includes full modular architecture (agent, environment, game logic, memory buffer).
- **`q_learning/`**: Tabular Q-learning applied to the continuous PGG.
- **`evolutionary_dynamics/`**: Evolutionary approaches to the game:
  - `fermi_rule/`: Simulation framework using the Fermi Rule for strategy update.
  - `proportional_imitation/`: Implementation of proportional imitation dynamics.

## Key Features

- **Spatial Matrix Environment**: Agents are arranged in a grid, playing the PGG only with their local von Neumann neighborhood.
- **Continuous Actions**: Instead of binary contribute/defect decisions, agents make continuous contributions.
- **Multi-Agent Simulation**: Evaluating emergent behavior when hundreds of learning agents interact simultaneously.
- **Comprehensive Visualization**: Built-in matplotlib utilities for plotting cooperation evolution, agent strategies over time, and neighborhood clusters.

## Installation

```bash
git clone <your-repository-url>
cd PFE_Public_Goods_Game
pip install -r requirements.txt
```

## Usage

Each module contains its own execution entry point. For example, to run the Deep Q-Network simulation:

```bash
cd dqn_agent
python main.py
```

To run the evolutionary dynamics (Fermi Rule):
```bash
cd evolutionary_dynamics/fermi_rule
python runner.py
```
