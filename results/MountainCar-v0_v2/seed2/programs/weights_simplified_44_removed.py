def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = -25*position + 220*velocity - 62.5
    logit_1 = -24.6*position + 308*velocity - 61.1
    logit_2 = -25*position + 338*velocity - 61
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
