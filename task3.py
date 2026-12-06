import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from market import m, s0, gamma, LOW, HIGH, portfolios, portfolio_names, feasible_actions, build_model, sample_step
from task2 import policy_iteration


# Feasible actions and state-action pairs
actions_by_state = [feasible_actions(s) for s in range(m)]
feasible_pairs = [(s, a) for s in range(m) for a in actions_by_state[s]]


# Generate one complete episode
def generate_episode(greedy, epsilon, rng, start_pair=None):
    s = s0 if start_pair is None else start_pair[0]
    episode = []

    while s < m:
        if not episode and start_pair is not None:
            a = start_pair[1]

        elif epsilon > 0 and rng.random() < epsilon:
            actions = actions_by_state[s]
            a = actions[rng.integers(len(actions))]

        else:
            a = greedy[s]

        next_s, reward = sample_step(s, a, rng)
        episode.append((s, a, reward))
        s = next_s

    return episode, s


# Exact evaluation of a frozen policy
def evaluate_policy(P, R, greedy, epsilon):
    pi = np.zeros_like(R)

    for s in range(m):
        actions = actions_by_state[s]
        pi[s, actions] = epsilon / len(actions)
        pi[s, greedy[s]] += 1 - epsilon

    P_pi = np.sum(pi[:, :, None] * P[:, :, :m], axis=1)
    R_pi = np.sum(pi * R, axis=1)

    v = np.linalg.solve(np.eye(m) - gamma * P_pi, R_pi)

    return v


# First-visit Monte Carlo control
def mc_control(P, R, benchmark, method, epsilon, seed, checkpoints):
    rng = np.random.default_rng(seed)

    Q = np.zeros_like(R)
    N = np.zeros_like(R, dtype=int)
    greedy = np.zeros(m, dtype=int)

    results = []
    n_episodes = max(checkpoints)

    for n in range(1, n_episodes + 1):

        # Starting distribution
        if method == 'Exploring Starts':
            start_pair = feasible_pairs[rng.integers(len(feasible_pairs))]
        else:
            start_pair = None

        episode, terminal = generate_episode(greedy, epsilon, rng, start_pair)

        # Identify the first visit of every state-action pair
        first_visit = {}

        for t, (s, a, reward) in enumerate(episode):
            if (s, a) not in first_visit:
                first_visit[s, a] = t

        # Calculate discounted returns backwards
        Gt = 0.0

        for t in range(len(episode) - 1, -1, -1):
            s, a, reward = episode[t]
            Gt = reward + gamma * Gt

            if first_visit[s, a] == t:
                N[s, a] += 1
                Q[s, a] += (Gt - Q[s, a]) / N[s, a]

        # Improve the policy at visited states
        visited_states = {s for s, a in first_visit}

        for s in visited_states:
            actions = actions_by_state[s]
            greedy[s] = actions[np.argmax(Q[s, actions])]

        # Evaluate the frozen policy at checkpoints
        if n in checkpoints:
            v = evaluate_policy(P, R, greedy, epsilon)
            gap = benchmark - v[s0]

            results.append({
                'Method': method,
                'Episodes': n,
                'Policy value': v[s0],
                'Optimality gap': gap,
                'Greedy portfolio': portfolio_names[greedy[s0]]
            })

            print(f'{method}: episodes={n}, value={v[s0]:.8f}, gap={gap:.8f}, greedy={portfolio_names[greedy[s0]]}', flush=True)

    return greedy, results


# Test a trained policy on fresh episodes
def test_policy(greedy, epsilon, n_episodes, seed):
    rng = np.random.default_rng(seed)

    lengths = []
    low = 0
    high = 0

    for i in range(n_episodes):
        episode, terminal = generate_episode(greedy, epsilon, rng)
        lengths.append(len(episode))

        if terminal == LOW:
            low += 1
        elif terminal == HIGH:
            high += 1

    return low / n_episodes, high / n_episodes, np.mean(lengths)


if __name__ == '__main__':

    P, R = build_model()

    # Numerical benchmark from Task 2
    v_star, optimal_policy, _, _ = policy_iteration(P, R)
    benchmark = v_star[s0]

    print('Task 3: First-visit Monte Carlo Control')
    print(f'Optimal value benchmark: {benchmark:.10f}')

    checkpoints = [100, 500, 1000, 5000, 10000, 50000]

    # Experiment 1: Exploring starts
    print('\nTraining Exploring Starts:', flush=True)
    greedy_es, results_es = mc_control(P, R, benchmark, 'Exploring Starts', 0.0, 6833, checkpoints)

    # Experiment 2: Epsilon = 0.05
    print('\nTraining Epsilon 0.05:', flush=True)
    greedy_005, results_005 = mc_control(P, R, benchmark, 'Epsilon 0.05', 0.05, 6834, checkpoints)

    # Experiment 3: Epsilon = 0.20
    print('\nTraining Epsilon 0.20:', flush=True)
    greedy_020, results_020 = mc_control(P, R, benchmark, 'Epsilon 0.20', 0.20, 6835, checkpoints)

    # Save checkpoint results
    results = pd.DataFrame(results_es + results_005 + results_020)
    results.to_csv('mc_checkpoints.csv', index=False)

    print('\nMonte Carlo checkpoint results:')
    print(results.to_string(index=False))

    # Figure 3
    plt.figure(figsize=(7, 3.5))

    for method in ['Exploring Starts', 'Epsilon 0.05', 'Epsilon 0.20']:
        data = results[results['Method'] == method]
        plt.plot(data['Episodes'], data['Optimality gap'], marker='o', linewidth=1.6, label=method)

    plt.xscale('log')
    plt.xlabel('Training episodes (n)')
    plt.ylabel('Optimality gap')
    plt.title('Exploration Sensitivity')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('exploration_sensitivity.pdf', bbox_inches='tight')
    plt.close()

    print('\nFigure 3 saved as exploration_sensitivity.pdf')

    # First and last checkpoint portfolios
    print('\nGreedy portfolios at first and last checkpoints:')

    for method in ['Exploring Starts', 'Epsilon 0.05', 'Epsilon 0.20']:
        data = results[results['Method'] == method]
        print(f"{method}: {data.iloc[0]['Greedy portfolio']} -> {data.iloc[-1]['Greedy portfolio']}")

    # Final policy testing
    n_test = 10000

    print('\nTesting final policies:', flush=True)

    low_es, high_es, weeks_es = test_policy(greedy_es, 0.0, n_test, 6836)
    low_005, high_005, weeks_005 = test_policy(greedy_005, 0.05, n_test, 6837)

    # Table 2
    table2 = pd.DataFrame([
        ['Exploring Starts', low_es, high_es, weeks_es],
        ['Epsilon 0.05', low_005, high_005, weeks_005]
    ], columns=['Policy', 'Lower exit', 'Upper exit', 'Mean weeks'])

    print('\nTable 2: Exit Outcomes')
    print('Fresh episodes per policy:', n_test)
    print(table2.to_string(index=False))

    table2.to_csv('table2.csv', index=False)

    print('\nFinal greedy portfolios at x0:')
    print('Exploring Starts:', portfolio_names[greedy_es[s0]])
    print('Epsilon 0.05:', portfolio_names[greedy_005[s0]])
    print('Epsilon 0.20:', portfolio_names[greedy_020[s0]])

    print('\nTable 2 saved as table2.csv')
    print('Checkpoint results saved as mc_checkpoints.csv')
    print('Task 3 completed.')