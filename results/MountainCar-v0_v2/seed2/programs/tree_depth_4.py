def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= -0.00044:
        if position <= -1.10178:
            if velocity <= -0.01765:
                return 0
            else:
                return 1
        else:
            if position <= -0.98028:
                if velocity <= -0.00936:
                    return 0
                else:
                    return 1
            else:
                return 0
    else:
        if velocity <= 0.01349:
            if position <= -0.35682:
                if position <= -0.38391:
                    return 1
                else:
                    return 1
            else:
                if velocity <= 0.01063:
                    return 0
                else:
                    return 0
        else:
            return 1