def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    if vel_a1 <= 0.11251:
        if vel_a2 <= -0.32528:
            if sin_a1 <= 0.87097:
                if vel_a1 <= -1.38582:
                    if vel_a2 <= -1.95313:
                        if sin_a2 <= 0.23667:
                            return 0
                        else:
                            return 1
                    else:
                        return 2
                else:
                    if vel_a2 <= -0.64194:
                        return 0
                    else:
                        if cos_a1 <= 0.82992:
                            return 2
                        else:
                            return 0
            else:
                if vel_a2 <= -2.32399:
                    return 0
                else:
                    if cos_a2 <= 0.19104:
                        if vel_a2 <= -1.06631:
                            if cos_a1 <= 0.04009:
                                return 2
                            else:
                                return 0
                        else:
                            return 2
                    else:
                        return 0
        else:
            if vel_a1 <= -0.16487:
                if vel_a2 <= 6.48347:
                    if vel_a2 <= -0.21068:
                        if cos_a1 <= 0.92478:
                            return 2
                        else:
                            return 0
                    else:
                        return 2
                else:
                    if cos_a2 <= -0.50491:
                        return 0
                    else:
                        return 2
            else:
                if sin_a2 <= 0.38198:
                    return 2
                else:
                    if vel_a2 <= 0.46922:
                        return 0
                    else:
                        if cos_a1 <= 0.56083:
                            if vel_a2 <= 1.0057:
                                return 0
                            else:
                                return 2
                        else:
                            if cos_a2 <= 0.80961:
                                return 0
                            else:
                                return 2
    else:
        if vel_a2 <= 1.70089:
            if vel_a2 <= -1.00126:
                return 0
            else:
                if sin_a2 <= -0.90156:
                    return 2
                else:
                    if cos_a1 <= -0.17545:
                        return 2
                    else:
                        return 0
        else:
            if cos_a1 <= 0.4255:
                if cos_a1 <= -0.75089:
                    return 0
                else:
                    if vel_a1 <= 1.67396:
                        if cos_a1 <= -0.06582:
                            return 2
                        else:
                            if cos_a2 <= -0.48698:
                                return 2
                            else:
                                return 1
                    else:
                        if vel_a2 <= 3.00896:
                            return 0
                        else:
                            return 2
            else:
                if sin_a2 <= 0.6358:
                    if cos_a2 <= 0.06397:
                        return 0
                    else:
                        return 1
                else:
                    return 1