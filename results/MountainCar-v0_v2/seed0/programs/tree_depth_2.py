def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= -3e-05:
        if position <= -0.84642:
            return 1
        else:
            return 0
    else:
        if position <= -1.17519:
            return 0
        else:
            return 2