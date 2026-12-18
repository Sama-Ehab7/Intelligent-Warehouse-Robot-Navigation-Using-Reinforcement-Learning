

# Intelligent Warehouse Robot Navigation Using Reinforcement Learning

Course project for **Supervised and Unsupervised Learning**.

This project simulates a warehouse where an autonomous robot learns to navigate to its destination using Reinforcement Learning. The environment includes static and moving obstacles, temporary blockages, battery management, and charging stations.

## Implemented Algorithms

- Q-Learning
- SARSA
- Expected SARSA
- Ensemble Agent

The project also includes a PySide6 graphical interface for interacting with the warehouse and selecting an agent.

## Installation

**Requirements:** Python 3.

Clone the repository:

```bash
git clone https://github.com/Sama-Ehab7/Intelligent-Warehouse-Robot-Navigation-Using-Reinforcement-Learning.git
cd Intelligent-Warehouse-Robot-Navigation-Using-Reinforcement-Learning
```

Create a virtual environment:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install PySide6
```

## Running the Project

Launch the graphical interface:

```bash
python -m gui.main
```

Run the warehouse grid visualization:

```bash
python main.py
```

## Running Tests

From the project root:

```bash
python -m pytest
```

## Project Structure

| Folder | Description |
|---|---|
| `environment/` | Warehouse environment and dynamics |
| `agents/` | Reinforcement learning algorithms |
| `training/` | Agent training scripts |
| `evaluation/` | Evaluation and comparison tools |
| `gui/` | Graphical user interface |
| `tests/` | Project tests |
| `models/` | Saved agent models |
| `results/` | Evaluation results and plots |
| `docs/` | Project documentation |

