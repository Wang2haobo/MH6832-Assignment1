import numpy as np
from itertools import product

# Market parameters
d = 10
L = 30
H = 70
x0 = 50
alpha = 0.02
gamma = 0.95

p_up = np.arange(51, 61) / 100
r_up = 20
r_down = -20

# Wealth grid and terminal states
G = np.arange(L, H)
m = len(G)
LOW = m
HIGH = m + 1
s0 = x0 - L

# Portfolio menu
portfolios = np.array([[1] * d, [3] * d, [5] * d])
portfolio_names = ['A', 'B', 'C']
costs = portfolios.sum(axis=1)


# Feasible actions at each state
def feasible_actions(s):
    return np.flatnonzero(costs <= G[s])


# Utility function
def utility(y):
    return 1 - np.exp(-alpha * y)


# Project wealth onto the grid
def project(y_cents):
    return np.where(y_cents < 100 * L, LOW, np.where(y_cents >= 100 * H, HIGH, y_cents // 100 - L))


# Build the transition and reward model
def build_model():
    outcomes = np.array(list(product([r_down, r_up], repeat=d)))
    probs = np.prod(np.where(outcomes == r_up, p_up, 1 - p_up), axis=1)

    P = np.zeros((m, len(portfolios), m + 2))
    R = np.zeros((m, len(portfolios)))

    for s in range(m):
        for a in feasible_actions(s):
            y_cents = 100 * G[s] + outcomes @ portfolios[a]
            next_states = project(y_cents)

            P[s, a] = np.bincount(next_states, weights=probs, minlength=m + 2)
            R[s, a] = np.sum(probs * utility(y_cents / 100))

    return P, R


# Simulate one week
def sample_step(s, a, rng):
    z = np.where(rng.random(d) < p_up, r_up, r_down)
    y_cents = 100 * G[s] + z @ portfolios[a]

    next_state = int(project(y_cents))
    reward = float(utility(y_cents / 100))

    return next_state, reward

# Pilot simulation
def pilot_simulation(n_episodes=1000, seed=6832):
    rng = np.random.default_rng(seed)

    for name in ['A only', 'B only', 'C when feasible', 'Random']:
        lengths = []
        low = 0
        high = 0

        for i in range(n_episodes):
            s = s0
            weeks = 0

            while s < m:
                actions = feasible_actions(s)

                if name == 'A only':
                    a = 0
                elif name == 'B only':
                    a = 1
                elif name == 'C when feasible':
                    a = actions[-1]
                else:
                    a = rng.choice(actions)

                s, reward = sample_step(s, a, rng)
                weeks += 1

            lengths.append(weeks)

            if s == LOW:
                low += 1
            elif s == HIGH:
                high += 1

        print(f'{name}: mean={np.mean(lengths):.2f}, median={np.median(lengths):.1f}, max={max(lengths)}, low={low/n_episodes:.3f}, high={high/n_episodes:.3f}')

# Market validation
if __name__ == '__main__':
    mean_z = (p_up * r_up + (1 - p_up) * r_down) / 100
    var_z = p_up * (1 - p_up) * ((r_up - r_down) / 100) ** 2

    for a in range(len(portfolios)):
        expected_gain = portfolios[a] @ mean_z
        variance = (portfolios[a] ** 2) @ var_z
        print(f'Portfolio {portfolio_names[a]}: cost={costs[a]}, mean={expected_gain:.4f}, variance={variance:.5f}')

    P, R = build_model()

    for s in range(m):
        assert np.allclose(P[s, feasible_actions(s)].sum(axis=1), 1)

    print('Number of stocks:', d)
    print('Number of nonterminal states:', m)
    print('Number of return outcomes:', 2 ** d)
    print('Feasible portfolios at x0:', [portfolio_names[a] for a in feasible_actions(s0)])
    print('All transition probabilities verified.')

    print('\nPilot simulation results:')
    pilot_simulation()