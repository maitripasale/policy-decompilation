def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= 0.00131:
        if velocity <= 0.0011:
            return 1
        else:
            return 1
    else:
        if velocity <= 0.00152:
            return 0
        else:
            return 0