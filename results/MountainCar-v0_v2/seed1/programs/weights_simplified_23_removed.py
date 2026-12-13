def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = -0.022*position + 7.69*velocity - 49.1
    logit_1 = -0.0508*position + 8.59*velocity - 49.1
    logit_2 = -0.0271*position + 9.14*velocity - 49.1
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
