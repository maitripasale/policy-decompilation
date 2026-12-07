def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 6. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N8 = max(0.0, -0.574*cart_x - 0.0931*cart_v + 0.317*pole_theta - 0.108*pole_omega - 0.226)
    L1_N11 = max(0.0, 0.498*cart_x - 0.99*cart_v - 0.522*pole_theta - 0.598*pole_omega + 0.0494)
    # hidden layer 2: 4 switching neuron(s)
    L2_N4 = max(0.0, 0.656*cart_x + 1.49*cart_v + 4.51*pole_theta + 2.95*pole_omega + 0.218*L1_N8 - 0.7*L1_N11 + 0.764)
    L2_N5 = max(0.0, 0.53*cart_x + 1.41*cart_v + 4.65*pole_theta + 1.66*pole_omega - 0.774*L1_N8 - 0.349*L1_N11 + 0.421)
    L2_N6 = max(0.0, 0.668*cart_x + 1.71*cart_v + 6.27*pole_theta + 2.79*pole_omega - 0.429*L1_N8 - 0.0147*L1_N11 + 0.564)
    L2_N7 = max(0.0, -0.237*cart_x - 0.42*cart_v - 3.08*pole_theta - 2.83*pole_omega - 0.273*L1_N8 + 0.764*L1_N11 + 0.967)
    score = 1.4*cart_x + 4.51*cart_v + 17.9*pole_theta + 12*pole_omega + 0.874*L1_N8 - 2.47*L1_N11 + 1.09*L2_N4 + 1.09*L2_N5 + 1.26*L2_N6 - 0.568*L2_N7 - 0.613
    return 1 if score > 0 else 0
