def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = -125*position + 3.41e+03*velocity - 54.9
    logit_1 = -127*position + 3.5e+03*velocity - 54.7
    logit_2 = -124*position + 3.62e+03*velocity - 51.8
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
