def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 1. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N2 = max(0.0, 0.091*position + 13*velocity + 0.0061)
    logit_0 = -0.173*position - 0.892*velocity - 0.696*L1_N2 - 47.2
    logit_1 = -0.178*position - 0.887*velocity - 0.674*L1_N2 - 47.2
    logit_2 = -0.168*position - 0.952*velocity - 0.662*L1_N2 - 47.2
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
