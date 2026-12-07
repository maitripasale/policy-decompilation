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
                    if velocity <= -0.01025:
                        return 0
                    else:
                        if velocity <= 0.00267:
                            return 1
                        else:
                            return 2
                else:
                    return 0
        else:
            if position <= -0.00807:
                if velocity <= -0.01036:
                    if position <= -0.0625:
                        if position <= -0.14669:
                            return 1
                        else:
                            if velocity <= -0.03085:
                                return 2
                            else:
                                return 1
                    else:
                        if velocity <= -0.02374:
                            return 2
                        else:
                            return 1
                else:
                    return 0
            else:
                if position <= 0.09075:
                    if velocity <= -0.00948:
                        return 2
                    else:
                        return 0
                else:
                    if velocity <= -0.00455:
                        if velocity <= -0.012:
                            return 2
                        else:
                            if velocity <= -0.00586:
                                return 0
                            else:
                                return 2
                    else:
                        return 2
    else:
        return 2