def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    if vel_a2 <= -0.26582:
        if vel_a1 <= -0.09322:
            if vel_a2 <= -0.8411:
                if vel_a2 <= -6.05548:
                    return 1
                else:
                    return 0
            else:
                if sin_a2 <= -0.99619:
                    return 0
                else:
                    return 2
        else:
            if vel_a2 <= -8.95502:
                if cos_a2 <= 0.13986:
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
                    return 2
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
                    return 0
                else:
                    return 2