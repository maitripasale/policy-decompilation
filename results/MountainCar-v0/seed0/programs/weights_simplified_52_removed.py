def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = 2.07*position - 195*velocity - 43.5
    logit_1 = 1.89*position - 192*velocity - 43.7
    logit_2 = 1.6*position - 168*velocity - 44
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
