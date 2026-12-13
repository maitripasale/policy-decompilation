def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if velocity <= -3e-05:
        if position <= -0.84642:
            if velocity <= -0.0247:
                return 0
            else:
                if velocity <= -0.00959:
                    return 1
                else:
                    if position <= -1.0659:
                        if velocity <= -0.00202:
                            return 1
                        else:
                            return 2
                    else:
                        return 2
        else:
            return 0
    else:
        if position <= -1.17519:
            return 0
        else:
            if velocity <= 0.00737:
                if position <= -0.302:
                    if position <= -0.35483:
                        return 2
                    else:
                        if velocity <= 0.00327:
                            return 0
                        else:
                            return 2
                else:
                    if position <= -0.26492:
                        if velocity <= 0.00608:
                            return 0
                        else:
                            return 2
                    else:
                        return 0
            else:
                if velocity <= 0.01003:
                    if position <= -0.22248:
                        return 2
                    else:
                        return 0
                else:
                    return 2