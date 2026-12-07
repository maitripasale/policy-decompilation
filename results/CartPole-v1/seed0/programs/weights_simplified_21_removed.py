def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 3. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 3 switching neuron(s)
    L1_N3 = max(0.0, -0.665*cart_x + 0.23*cart_v + 0.489*pole_theta - 0.227*pole_omega - 0.184)
    L1_N10 = max(0.0, 0.286*cart_x + 0.0719*cart_v - 0.564*pole_theta - 1.41*pole_omega + 0.126)
    L1_N13 = max(0.0, 0.819*cart_x + 0.404*cart_v + 0.577*pole_theta + 0.385*pole_omega + 0.185)
    score = 1.36*cart_x + 9.3*cart_v + 30.4*pole_theta + 22.6*pole_omega + 2.86*L1_N3 - 0.892*L1_N10 + 2.74*L1_N13 + 0.519
    return 1 if score > 0 else 0
