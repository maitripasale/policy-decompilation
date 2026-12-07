def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= 0.00535:
        if position <= -0.26005:
            return 0
        else:
            return 2
    else:
        return 2