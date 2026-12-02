def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    score = 0.0344*cart_x + 0.166*cart_v + 0.426*pole_theta + 1.6*pole_omega - 0.0256
    return 1 if score > 0 else 0
