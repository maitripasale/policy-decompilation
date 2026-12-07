def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= 0.00535:
        if position <= -0.26005:
            if position <= -1.19428:
                return 2
            else:
                if position <= -0.83986:
                    return 0
                else:
                    return 0
        else:
            if position <= -0.00807:
                if velocity <= -0.01036:
                    return 1
                else:
                    return 0
            else:
                if position <= 0.09075:
                    return 2
                else:
                    return 2
    else:
        return 2