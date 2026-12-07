def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 3. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N8 = max(0.0, -0.574*cart_x - 0.0931*cart_v + 0.317*pole_theta - 0.108*pole_omega - 0.226)
    L1_N11 = max(0.0, 0.498*cart_x - 0.99*cart_v - 0.522*pole_theta - 0.598*pole_omega + 0.0494)
    # hidden layer 2: 1 switching neuron(s)
    L2_N7 = max(0.0, -0.237*cart_x - 0.42*cart_v - 3.08*pole_theta - 2.83*pole_omega - 0.273*L1_N8 + 0.764*L1_N11 + 0.967)
    score = 3.54*cart_x + 9.81*cart_v + 35.8*pole_theta + 20.6*pole_omega - 0.268*L1_N8 - 3.63*L1_N11 - 0.568*L2_N7 + 1.39
    return 1 if score > 0 else 0
