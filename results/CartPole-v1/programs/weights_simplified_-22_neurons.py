def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 2. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N4 = max(0.0, 0.418*cart_x + 0.0648*cart_v - 0.251*pole_theta + 0.164*pole_omega - 0.265)
    L1_N13 = max(0.0, -0.228*cart_x + 0.546*cart_v - 0.0904*pole_theta + 0.0213*pole_omega + 0.193)
    score = -0.0463*cart_x + 0.359*cart_v + 0.394*pole_theta + 1.61*pole_omega - 0.285*L1_N4 - 0.354*L1_N13 + 0.0427
    return 1 if score > 0 else 0
