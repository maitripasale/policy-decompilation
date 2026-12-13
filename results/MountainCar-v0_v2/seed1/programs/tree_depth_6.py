def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= 0.00384:
        if position <= -1.19122:
            if velocity <= 0.00186:
                return 0
            else:
                return 1
        else:
            return 0
    else:
        if velocity <= 0.00718:
            if position <= -0.3542:
                return 1
            else:
                return 0
        else:
            return 1