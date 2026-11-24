"""B8 cost rule. t = measured GPU-hours per evaluation; P(B, S) = S (26 + 4B) t + 6 S t + 30 GPU-hours (PLAN B8).

26 = O + 25 T evaluations per seed, 4B = arms C, R, H, L, 6 = test refits; 30 = reserve. Choose the largest B in
BUDGETS with P(B, 5) <= cap; otherwise the largest with P(B, 3) <= cap; otherwise stop.
"""
BUDGETS = (50, 40, 30, 20, 12)


def projected_gpu_hours(b, s, t):
    return s * (26 + 4 * b) * t + 6 * s * t + 30


def choose_budget(t, cap=300.):
    for s in (5, 3):
        for b in BUDGETS:
            if projected_gpu_hours(b, s, t) <= cap:
                return b, s
    raise RuntimeError('B8 rule cannot fit the cap at B = 12 and 3 seeds')
