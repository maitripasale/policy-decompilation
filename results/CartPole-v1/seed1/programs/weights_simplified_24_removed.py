def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    score = 0.274*cart_x + 9.42*cart_v + 19*pole_theta + 26.9*pole_omega + 0.171
    return 1 if score > 0 else 0
