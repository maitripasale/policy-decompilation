def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= 0.00131:
        if velocity <= 0.0011:
            return 1
        else:
            if position <= -0.40951:
                if position <= -0.41847:
                    return 1
                else:
                    if velocity <= 0.00127:
                        return 1
                    else:
                        return 0
            else:
                if velocity <= 0.00116:
                    if position <= -0.4:
                        return 1
                    else:
                        return 0
                else:
                    return 0
    else:
        if velocity <= 0.00152:
            if position <= -0.43981:
                return 1
            else:
                if position <= -0.43009:
                    if velocity <= 0.00138:
                        return 1
                    else:
                        return 0
                else:
                    return 0
        else:
            if velocity <= 0.00172:
                if position <= -0.46134:
                    return 1
                else:
                    return 0
            else:
                return 0