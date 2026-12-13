def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= -0.00044:
        if position <= -1.10178:
            return 1
        else:
            return 0
    else:
        if velocity <= 0.01349:
            return 1
        else:
            return 1