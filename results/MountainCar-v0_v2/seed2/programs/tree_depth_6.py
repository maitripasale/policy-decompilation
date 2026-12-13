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
                    if velocity <= -0.01219:
                        return 0
                    else:
                        if position <= -1.05982:
                            return 1
                        else:
                            return 0
                else:
                    return 1
            else:
                if velocity <= -0.00474:
                    return 0
                else:
                    if position <= -0.67581:
                        return 1
                    else:
                        return 0
    else:
        if velocity <= 0.01349:
            if position <= -0.35682:
                if position <= -0.38391:
                    if velocity <= 4e-05:
                        if position <= -0.43639:
                            return 1
                        else:
                            return 0
                    else:
                        return 1
                else:
                    if velocity <= 0.0065:
                        return 0
                    else:
                        return 1
            else:
                if velocity <= 0.01063:
                    return 0
                else:
                    if position <= -0.33051:
                        return 1
                    else:
                        return 0
        else:
            return 1