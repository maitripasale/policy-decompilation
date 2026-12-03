def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 6. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 5 switching neuron(s)
    L1_N3 = max(0.0, -0.665*cart_x + 0.23*cart_v + 0.489*pole_theta - 0.227*pole_omega - 0.184)
    L1_N7 = max(0.0, 0.53*cart_x - 0.0278*cart_v + 1.24*pole_theta + 0.757*pole_omega + 0.294)
    L1_N10 = max(0.0, 0.286*cart_x + 0.0719*cart_v - 0.564*pole_theta - 1.41*pole_omega + 0.126)
    L1_N11 = max(0.0, 0.346*cart_x - 0.453*cart_v - 1.55*pole_theta - 0.593*pole_omega + 0.169)
    L1_N13 = max(0.0, 0.819*cart_x + 0.404*cart_v + 0.577*pole_theta + 0.385*pole_omega + 0.185)
    # hidden layer 2: 1 switching neuron(s)
    L2_N3 = max(0.0, 0.119*cart_x + 1.13*cart_v + 2.6*pole_theta + 2.49*pole_omega - 0.132*L1_N3 + 0.367*L1_N7 + 0.809*L1_N10 - 0.349*L1_N11 + 0.56*L1_N13 + 0.118)
    score = 0.971*cart_x + 7.17*cart_v + 20.3*pole_theta + 17*pole_omega + 2.95*L1_N3 + 2.43*L1_N7 - 1.44*L1_N10 - 2.97*L1_N11 + 2.36*L1_N13 + 0.674*L2_N3 + 0.194
    return 1 if score > 0 else 0
