# MH6832 Assignment 1

## 1. Project Overview

This project studies portfolio optimization in a binomial market using three reinforcement learning methods:

- Task 1: Value Iteration
- Task 2: Policy Iteration
- Task 3: First-visit Monte Carlo Control

All three tasks use the same market parameters, wealth grid, portfolio menu, utility function and discount factor.

## 2. File Structure

| File | Description |
|---|---|
| market.py | Shared market model and pilot simulation |
| task1.py | Value iteration |
| task2.py | Policy iteration |
| task3.py | First-visit Monte Carlo control |
| requirements.txt | Python dependencies |
| README.md | Project instructions |
| .gitignore | Files excluded from Git tracking |

## 3. Environment Setup

The project was developed and tested using Python 3.14.7.

The main Python libraries are:

- NumPy
- Pandas
- Matplotlib

Exact dependency versions are listed in requirements.txt.

Open a terminal in the project directory and create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment on macOS or Linux:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## 4. Market Design

The market consists of 10 independent stocks with two possible weekly returns.

| Parameter | Value |
|---|---|
| Number of stocks | 10 |
| Up return | 20% |
| Down return | -20% |
| Up probabilities | 0.51, 0.52, ..., 0.60 |
| Initial wealth | 50 |
| Lower wealth bound | 30 |
| Upper wealth bound | 70 |
| Wealth grid interval | 1 |
| Risk aversion coefficient | 0.02 |
| Discount factor | 0.95 |

Three portfolios are available:

| Portfolio | Investment per stock | Total investment |
|---|---:|---:|
| A | 1 | 10 |
| B | 3 | 30 |
| C | 5 | 50 |

A portfolio is feasible only when its total investment does not exceed the current wealth.

Rewards are calculated using wealth before projection. If the episode continues, wealth is rounded down to the nearest grid point.

The market model enumerates all 1024 possible weekly return outcomes for exact policy evaluation.

## 5. Market Validation and Pilot Simulation

Run:

```bash
python market.py
```

This script verifies the transition probabilities and calculates the expected gain and variance of each portfolio.

It also performs a pilot simulation using four simple investment policies, with 1,000 episodes per policy and random seed 6832.

All episodes are simulated until reaching the lower or upper terminal state.

## 6. Task 1: Value Iteration

Run:

```bash
python task1.py
```

Value iteration starts with zero values for all states. The algorithm stops when the maximum absolute difference between consecutive sweeps is at most 1e-10.

Expected results:

- Number of sweeps: 439
- Final value at initial wealth: 13.5282113765
- Greedy portfolio at initial wealth: C

Output file:

- value_iteration.pdf (Figure 1)

## 7. Task 2: Policy Iteration

Run:

```bash
python task2.py
```

The initial deterministic policy selects Portfolio A at every nonterminal state.

Policy evaluation is performed by solving a system of linear equations. Policy improvement continues until the policy remains unchanged.

The current action is retained in a tie, with a numerical tie tolerance of 1e-12.

The results are compared with Task 1 using a numerical agreement tolerance of 1e-8.

Expected results:

- Number of evaluated policies: 3
- Final value at initial wealth: 13.5282113783
- Optimal portfolio at initial wealth: C
- Maximum value difference from Task 1: approximately 1.878e-9
- Different portfolio choices: 0

Output files:

- policy_iteration.pdf (Figure 2)
- table1.csv (Table 1)

## 8. Task 3: First-visit Monte Carlo Control

Run:

```bash
python task3.py
```

Three policies are trained independently:

- Monte Carlo control with exploring starts
- On-policy Monte Carlo control with epsilon = 0.05
- On-policy Monte Carlo control with epsilon = 0.20

Each experiment starts with zero action values and Portfolio A as the initial greedy action at every state.

Ties are resolved by selecting the first feasible portfolio in the order A, B and C.

Exploring starts uses a uniform distribution over all feasible state-action pairs. Both epsilon-greedy methods start from the initial wealth of 50.

All training episodes are simulated until reaching a terminal state, without artificial truncation.

### Training Settings

| Parameter | Value |
|---|---|
| Episodes per method | 50,000 |
| Checkpoints | 100, 500, 1000, 5000, 10000, 50000 |
| Exploring starts seed | 6833 |
| Epsilon 0.05 seed | 6834 |
| Epsilon 0.20 seed | 6835 |
| Test episodes per policy | 10,000 |
| Exploring starts testing seed | 6836 |
| Epsilon 0.05 testing seed | 6837 |

At each checkpoint, the frozen policy is evaluated exactly under the known market law.

The optimality gap is calculated using the converged policy iteration value as the numerical benchmark. Exploration is retained when evaluating the epsilon-greedy policies.

### Expected Final Results

| Method | Policy Value | Optimality Gap | Greedy Portfolio |
|---|---:|---:|---|
| Exploring Starts | 13.375159 | 0.153053 | B |
| Epsilon 0.05 | 13.311387 | 0.216825 | C |
| Epsilon 0.20 | 12.950547 | 0.577664 | C |

### Final Policy Testing

| Policy | Lower Exit | Upper Exit | Mean Weeks |
|---|---:|---:|---:|
| Exploring Starts | 0.1126 | 0.8874 | 1901.6072 |
| Epsilon 0.05 | 0.0669 | 0.9331 | 698.0638 |

Output files:

- exploration_sensitivity.pdf (Figure 3)
- table2.csv (Table 2)
- mc_checkpoints.csv (Checkpoint results)

## 9. Reproducing All Results

After installing the dependencies, run the following commands from the project directory:

```bash
python market.py
python task1.py
python task2.py
python task3.py
```

Each task can also be executed separately without running the previous tasks in advance, provided that all required Python source files are present.

All figures and CSV files are saved in the project directory.

Task 3 requires more computation than Tasks 1 and 2 because it simulates 150,000 training episodes and 20,000 fresh testing episodes.

Fixed random seeds are used for all simulations. Minor numerical differences may occur across different computing environments.

## 10. Reference

Sutton, R. S. and Barto, A. G. (2018).
Reinforcement Learning: An Introduction, 2nd edition.
MIT Press.