def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    if vel_a2 <= -0.26582:
        if vel_a1 <= -0.09322:
            if vel_a2 <= -0.8411:
                if vel_a2 <= -6.05548:
                    if cos_a1 <= 0.90676:
                        if vel_a1 <= -1.86094:
                            return 1
                        else:
                            if cos_a2 <= -0.41089:
                                return 0
                            else:
                                return 1
                    else:
                        return 1
                else:
                    if vel_a1 <= -4.20179:
                        if cos_a2 <= -0.99447:
                            return 0
                        else:
                            return 1
                    else:
                        if sin_a1 <= 0.99471:
                            return 0
                        else:
                            if vel_a1 <= -0.95659:
                                return 0
                            else:
                                return 2
            else:
                if sin_a2 <= -0.99619:
                    return 0
                else:
                    if sin_a1 <= 0.52204:
                        return 0
                    else:
                        return 2
        else:
            if vel_a2 <= -8.95502:
                if cos_a2 <= 0.13986:
                    return 0
                else:
                    if sin_a1 <= -0.55243:
                        return 0
                    else:
                        if vel_a1 <= 4.0911:
                            if vel_a1 <= 2.57186:
                                return 1
                            else:
                                if vel_a2 <= -11.92787:
                                    return 1
                                else:
                                    return 0
                        else:
                            return 0
            else:
                return 0
    else:
        if vel_a1 <= -0.28162:
            if cos_a2 <= -0.97557:
                if cos_a1 <= 0.73517:
                    return 2
                else:
                    return 0
            else:
                if sin_a1 <= -0.84363:
                    if vel_a2 <= 2.62092:
                        if sin_a2 <= 0.99606:
                            return 0
                        else:
                            return 2
                    else:
                        if sin_a2 <= -0.39735:
                            if sin_a1 <= -0.98826:
                                return 0
                            else:
                                return 2
                        else:
                            return 2
                else:
                    if sin_a2 <= 0.74362:
                        return 2
                    else:
                        if vel_a2 <= 1.85381:
                            return 0
                        else:
                            return 2
        else:
            if sin_a2 <= -0.09728:
                if vel_a1 <= 2.5613:
                    return 2
                else:
                    return 0
            else:
                if vel_a2 <= 1.86314:
                    if cos_a1 <= -0.28612:
                        return 2
                    else:
                        return 0
                else:
                    if vel_a2 <= 2.18703:
                        return 0
                    else:
                        return 2