def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 8. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 1: 3 switching neuron(s)
    L1_N10 = max(0.0, 0.131*cos_a1 - 1.08*sin_a1 + 0.568*cos_a2 + 0.803*sin_a2 + 0.143*vel_a1 + 0.0518*vel_a2 + 0.374)
    L1_N12 = max(0.0, 0.105*cos_a1 - 0.738*sin_a1 - 0.22*cos_a2 + 0.703*sin_a2 + 0.0912*vel_a1 - 0.215*vel_a2 - 0.184)
    L1_N16 = max(0.0, -0.369*cos_a1 + 0.115*sin_a1 - 0.751*cos_a2 - 0.243*sin_a2 + 0.0181*vel_a1 + 0.00534*vel_a2 + 0.962)
    # hidden layer 2: 5 switching neuron(s)
    L2_N6 = max(0.0, -0.273*cos_a1 + 0.92*sin_a1 + 0.977*cos_a2 - 0.957*sin_a2 - 0.111*vel_a1 - 0.0121*vel_a2 - 0.0363*L1_N10 - 0.358*L1_N12 - 0.00522*L1_N16 + 0.536)
    L2_N12 = max(0.0, -0.213*cos_a1 + 0.521*sin_a1 + 0.311*cos_a2 + 0.0311*sin_a2 + 0.0747*vel_a1 - 0.2*vel_a2 - 0.117*L1_N10 - 0.244*L1_N12 + 0.0243*L1_N16 + 0.237)
    L2_N18 = max(0.0, -0.105*cos_a1 + 0.232*sin_a1 + 0.168*cos_a2 - 0.36*sin_a2 + 0.708*vel_a1 + 0.622*vel_a2 + 0.257*L1_N10 + 0.0522*L1_N12 - 0.0584*L1_N16 - 1.19)
    L2_N20 = max(0.0, -0.346*cos_a1 - 0.639*sin_a1 - 0.257*cos_a2 + 1.36*sin_a2 + 0.113*vel_a1 + 0.00434*vel_a2 - 0.11*L1_N10 - 1.07*L1_N12 + 0.744*L1_N16 + 0.146)
    L2_N26 = max(0.0, -1.08*cos_a1 - 1.4*sin_a1 - 0.151*cos_a2 - 0.382*sin_a2 + 0.192*vel_a1 + 0.262*vel_a2 - 0.171*L1_N10 - 0.0623*L1_N12 + 0.505*L1_N16 + 0.538)
    logit_0 = -8.86*cos_a1 - 0.611*sin_a1 - 7.56*cos_a2 - 2.12*sin_a2 - 0.37*vel_a1 + 0.24*vel_a2 - 1.5*L1_N10 + 0.493*L1_N12 - 6.43*L1_N16 - 0.496*L2_N6 + 0.778*L2_N12 + 1.19*L2_N18 - 0.895*L2_N20 - 0.55*L2_N26 - 51.2
    logit_1 = -8.87*cos_a1 - 0.56*sin_a1 - 7.49*cos_a2 - 2.21*sin_a2 - 0.393*vel_a1 + 0.302*vel_a2 - 1.37*L1_N10 + 0.481*L1_N12 - 6.32*L1_N16 - 0.323*L2_N6 + 0.593*L2_N12 + 1.17*L2_N18 - 0.711*L2_N20 - 0.64*L2_N26 - 51.6
    logit_2 = -8.88*cos_a1 - 0.553*sin_a1 - 7.57*cos_a2 - 2.24*sin_a2 - 0.391*vel_a1 + 0.33*vel_a2 - 1.36*L1_N10 + 0.438*L1_N12 - 6.27*L1_N16 - 0.274*L2_N6 + 0.462*L2_N12 + 1.08*L2_N18 - 0.676*L2_N20 - 0.675*L2_N26 - 51.5
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
