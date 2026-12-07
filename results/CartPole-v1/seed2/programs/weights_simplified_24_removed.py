def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    score = 1.65*cart_x + 14.1*cart_v + 39.6*pole_theta + 24.6*pole_omega + 0.641
    return 1 if score > 0 else 0
