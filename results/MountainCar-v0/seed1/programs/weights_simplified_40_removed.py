def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 5. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 2: 5 switching neuron(s)
    L2_N27 = max(0.0, 0.00599*position - 4.19*velocity - 0.117)
    L2_N28 = max(0.0, 0.343*position + 1.14*velocity - 0.459)
    L2_N29 = max(0.0, -0.00102*position - 0.841*velocity - 0.0497)
    L2_N30 = max(0.0, 0.0113*position + 1.88*velocity - 0.246)
    L2_N31 = max(0.0, 0.0334*position + 0.314*velocity - 0.201)
    logit_0 = 0.0698*position + 0.205*velocity - 0.109*L2_N27 - 0.172*L2_N28 + 0.169*L2_N29 + 0.0745*L2_N30 + 0.0277*L2_N31 - 7.26
    logit_1 = 0.0659*position + 0.116*velocity + 0.0601*L2_N27 - 0.134*L2_N28 + 0.0105*L2_N29 + 0.104*L2_N30 + 0.0572*L2_N31 - 7.26
    logit_2 = 0.0641*position - 0.132*velocity - 0.148*L2_N27 - 0.0641*L2_N28 - 0.123*L2_N29 + 0.119*L2_N30 + 0.0752*L2_N31 - 7.26
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
