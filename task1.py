import numpy as np
import matplotlib.pyplot as plt
from market import m, s0, gamma, G, portfolios, portfolio_names, feasible_actions, build_model

# Value iteration
def value_iteration(P, R, eta=1e-10):
    v = np.zeros(m + 2)
    history = [v[s0]]
    k = 0

    while True:
        v_new = np.zeros(m + 2)

        for s in range(m):
            actions = feasible_actions(s)
            q = R[s, actions] + gamma * (P[s, actions] @ v)
            v_new[s] = np.max(q)

        delta = np.max(np.abs(v_new[:m] - v[:m]))
        v = v_new
        history.append(v[s0])
        k += 1

        if delta <= eta:
            break

    # Extract the greedy policy
    policy = np.zeros(m, dtype=int)

    for s in range(m):
        actions = feasible_actions(s)
        q = R[s, actions] + gamma * (P[s, actions] @ v)
        policy[s] = actions[np.argmax(q)]

    return v, policy, history, k, delta


if __name__ == '__main__':
    P, R = build_model()
    eta = 1e-10

    v, policy, history, k, delta = value_iteration(P, R, eta)

    # Print results
    print('Task 1: Value Iteration')
    print('Tolerance:', eta)
    print('Number of sweeps:', k)
    print(f'Final maximum difference: {delta:.3e}')
    print(f'Final value at x0: {v[s0]:.10f}')
    print('Greedy portfolio at x0:', portfolio_names[policy[s0]])
    print('Portfolio allocation:', portfolios[policy[s0]])

    # Figure 1
    plt.figure(figsize=(7, 3.5))
    plt.plot(range(len(history)), history, color='steelblue', linewidth=1.8)
    plt.xlabel('Sweep number (k)')
    plt.ylabel('Value at initial wealth')
    plt.title('Value Iteration Convergence')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('value_iteration.pdf', bbox_inches='tight')
    plt.close()

    print('Figure 1 saved as value_iteration.pdf')