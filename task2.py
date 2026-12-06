import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from market import m, s0, gamma, G, portfolios, portfolio_names, feasible_actions, build_model
from task1 import value_iteration


# Policy evaluation
def policy_evaluation(P, R, policy):
    states = np.arange(m)
    P_pi = P[states, policy, :m]
    R_pi = R[states, policy]

    v = np.zeros(m + 2)
    v[:m] = np.linalg.solve(np.eye(m) - gamma * P_pi, R_pi)

    return v


# Policy iteration
def policy_iteration(P, R, tie_tol=1e-12):
    policy = np.zeros(m, dtype=int)
    value_history = []
    policy_history = []

    while True:
        v = policy_evaluation(P, R, policy)

        value_history.append(v[s0])
        policy_history.append(policy.copy())

        new_policy = policy.copy()

        for s in range(m):
            actions = feasible_actions(s)
            q = R[s, actions] + gamma * (P[s, actions] @ v)

            best_action = actions[np.argmax(q)]
            current_q = R[s, policy[s]] + gamma * (P[s, policy[s]] @ v)

            if np.max(q) - current_q > tie_tol:
                new_policy[s] = best_action

        if np.array_equal(new_policy, policy):
            break

        policy = new_policy

    return v, policy, value_history, policy_history


if __name__ == '__main__':
    P, R = build_model()
    tie_tol = 1e-12
    comparison_tol = 1e-8

    v, policy, value_history, policy_history = policy_iteration(P, R, tie_tol)

    # Print results
    print('Task 2: Policy Iteration')
    print('Initial policy: Portfolio A at every state')
    print('Tie tolerance:', tie_tol)

    for j in range(len(value_history)):
        print(f'Round {j}: value at x0 = {value_history[j]:.10f}')

    print('Number of evaluated policies:', len(value_history))
    print(f'Final value at x0: {v[s0]:.10f}')
    print('Optimal portfolio at x0:', portfolio_names[policy[s0]])
    print('Portfolio allocation:', portfolios[policy[s0]])

    # Compare with Task 1
    v_vi, policy_vi, _, _, _ = value_iteration(P, R)

    max_diff = np.max(np.abs(v[:m] - v_vi[:m]))
    different_states = G[policy != policy_vi]

    print('\nComparison with Value Iteration:')
    print(f'Value iteration result: {v_vi[s0]:.10f}')
    print(f'Policy iteration result: {v[s0]:.10f}')
    print(f'Maximum value difference: {max_diff:.3e}')
    print('Agreement tolerance:', comparison_tol)
    print('Values agree:', max_diff <= comparison_tol)
    print('Different portfolio choices:', len(different_states))
    print('Wealth levels with different choices:', different_states)

    # Figure 2
    plt.figure(figsize=(7, 3.5))
    plt.plot(range(len(value_history)), value_history, color='steelblue', marker='o', linewidth=1.8)
    plt.xlabel('Policy round (j)')
    plt.ylabel('Value at initial wealth')
    plt.title('Policy Iteration Convergence')
    plt.xticks(range(len(value_history)))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('policy_iteration.pdf', bbox_inches='tight')
    plt.close()

    # Table 1
    selected_wealth = [40, 50, 60]
    rows = []

    for wealth in selected_wealth:
        s = np.where(G == wealth)[0][0]

        rows.append({
            'Wealth': wealth,
            'Initial portfolio': portfolio_names[policy_history[0][s]],
            'After first improvement': portfolio_names[policy_history[min(1, len(policy_history)-1)][s]],
            'Final portfolio': portfolio_names[policy[s]]
        })

    table1 = pd.DataFrame(rows)

    print('\nTable 1: Portfolio Choices')
    print(table1.to_string(index=False))

    table1.to_csv('table1.csv', index=False)

    print('\nFigure 2 saved as policy_iteration.pdf')
    print('Table 1 saved as table1.csv')