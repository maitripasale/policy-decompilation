def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 15. Exact full-precision coefficients.
    """
    position, velocity = obs
    # hidden layer 1: 15 switching neuron(s)
    L1_N1 = max(0.0, 0.13497872650623322*position - 1.7306108474731445*velocity - 0.08967292308807373)
    L1_N2 = max(0.0, 0.0909578800201416*position + 13.024036407470703*velocity + 0.006096869707107544)
    L1_N4 = max(0.0, 0.13332633674144745*position - 5.885680198669434*velocity - 0.41408950090408325)
    L1_N6 = max(0.0, -0.17276842892169952*position + 8.259986877441406*velocity - 0.695978581905365)
    L1_N8 = max(0.0, 0.3324931859970093*position - 5.959208965301514*velocity - 0.36526259779930115)
    L1_N9 = max(0.0, -0.37241607904434204*position + 7.716912746429443*velocity + 0.5674939155578613)
    L1_N10 = max(0.0, 0.009955593384802341*position - 13.877124786376953*velocity + 0.06229119375348091)
    L1_N11 = max(0.0, 0.16592438519001007*position + 1.3276244401931763*velocity - 0.16255034506320953)
    L1_N15 = max(0.0, -0.6023469567298889*position - 0.5595870018005371*velocity - 0.7445586919784546)
    L1_N17 = max(0.0, 0.2302672266960144*position - 2.5311479568481445*velocity - 0.1920047104358673)
    L1_N20 = max(0.0, -0.32297974824905396*position - 9.44000244140625*velocity + 0.6714101433753967)
    L1_N21 = max(0.0, 0.2562613785266876*position + 2.7497780323028564*velocity - 0.30485326051712036)
    L1_N22 = max(0.0, 0.16071604192256927*position + 2.2791314125061035*velocity - 0.2235611230134964)
    L1_N25 = max(0.0, 0.287888765335083*position + 5.062225818634033*velocity - 0.41112539172172546)
    L1_N30 = max(0.0, 0.3160991668701172*position - 9.1983060836792*velocity + 0.9863187670707703)
    logit_0 = -1.4502680749009789*position - 40.19594837441456*velocity - 0.16759837317739024*L1_N1 - 0.6959912796674628*L1_N2 - 0.2892422654494764*L1_N4 - 0.32876364558704385*L1_N6 - 0.04401031187896576*L1_N8 - 3.7802497292667274*L1_N9 + 0.8448661327539552*L1_N10 + 0.06021477952423537*L1_N11 - 0.25553950656337476*L1_N15 + 0.03731034371555597*L1_N17 - 4.042686161552932*L1_N20 + 0.7410857815217716*L1_N21 + 0.7271339810991989*L1_N22 + 0.2265680852684201*L1_N25 - 4.570131801188982*L1_N30 - 37.86050663045383
    logit_1 = -1.458431934640836*position - 41.23650303395961*velocity - 0.19977129551385017*L1_N1 - 0.6741106370189812*L1_N2 - 0.34968905804973976*L1_N4 - 0.3461559271640726*L1_N6 - 0.007962754412277118*L1_N8 - 3.7694332476446784*L1_N9 + 0.8311664717220214*L1_N10 + 0.05371503518717724*L1_N11 - 0.2861941961593093*L1_N15 - 0.03805123110857733*L1_N17 - 4.094777121469384*L1_N20 + 0.8054954124398576*L1_N21 + 0.7960598642892172*L1_N22 + 0.3160048651970892*L1_N25 - 4.600542643181095*L1_N30 - 37.80370788520229
    logit_2 = -1.4615154968126163*position - 40.77798540924771*velocity - 0.17636359858555753*L1_N1 - 0.662279181666574*L1_N2 - 0.29363250883687503*L1_N4 - 0.3242280888302289*L1_N6 - 0.018472934244998962*L1_N8 - 3.778313945685838*L1_N9 + 0.8447793418798686*L1_N10 + 0.09054393532150584*L1_N11 - 0.24696768596983787*L1_N15 + 0.0012083501246997197*L1_N17 - 4.095348262931314*L1_N20 + 0.7404078625041153*L1_N21 + 0.6960241528311522*L1_N22 + 0.29363911903871864*L1_N25 - 4.571104025570912*L1_N30 - 37.82699996101327
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))


def decompiled_policy(obs):
    """
    Certified rules: in 92 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    position, velocity = obs
    if velocity <= 0.015:
        if position <= -0.447:
            if velocity <= 0.00486:
                if position <= -0.75:
                    return 1  # no_push
                else:
                    if position <= -0.665:
                        return 1  # no_push
                    else:
                        if position <= -0.556:
                            if velocity <= -0.03257000387430191:
                                if position <= -0.6105:
                                    if position <= -0.625:
                                        if position <= -0.651:
                                            return 1  # no_push
                                        else:
                                            if velocity <= -0.0447:
                                                return exact_policy(obs)
                                            else:
                                                return 1  # no_push
                                    else:
                                        return exact_policy(obs)
                                else:
                                    if position <= -0.587:
                                        return exact_policy(obs)
                                    else:
                                        if velocity <= -0.051285005811452865:
                                            return 0  # push_left
                                        else:
                                            if position <= -0.5715:
                                                return exact_policy(obs)
                                            else:
                                                return 0  # push_left
                            else:
                                if position <= -0.622:
                                    return 1  # no_push
                                else:
                                    if position <= -0.581:
                                        if position <= -0.597:
                                            if position <= -0.614:
                                                return 1  # no_push
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            if position <= -0.589:
                                                return exact_policy(obs)
                                            else:
                                                if velocity <= -0.013855001937150955:
                                                    return exact_policy(obs)
                                                else:
                                                    if velocity <= 0.00134:
                                                        if position <= -0.587:
                                                            if velocity <= -0.00113:
                                                                return exact_policy(obs)
                                                            else:
                                                                return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                                    else:
                                                        if velocity <= 0.00362:
                                                            if position <= -0.583:
                                                                return 1  # no_push
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return 1  # no_push
                                    else:
                                        if velocity <= 0.0019:
                                            if velocity <= -0.00357:
                                                if position <= -0.569:
                                                    return exact_policy(obs)
                                                else:
                                                    if velocity <= -0.00672:
                                                        if position <= -0.564:
                                                            return exact_policy(obs)
                                                        else:
                                                            if position <= -0.561:
                                                                return exact_policy(obs)
                                                            else:
                                                                if velocity <= -0.019645001937150956:
                                                                    return 0  # push_left
                                                                else:
                                                                    return exact_policy(obs)
                                                    else:
                                                        return exact_policy(obs)
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            if velocity <= 0.00399:
                                                return exact_policy(obs)
                                            else:
                                                return 1  # no_push
                        else:
                            if velocity <= -0.00199:
                                if velocity <= -0.03599500387430191:
                                    if velocity <= -0.0552:
                                        if velocity <= -0.0578:
                                            return exact_policy(obs)
                                        else:
                                            return 0  # push_left
                                    else:
                                        return 0  # push_left
                                else:
                                    if position <= -0.531:
                                        if position <= -0.545:
                                            if velocity <= -0.0169:
                                                return 0  # push_left
                                            else:
                                                if velocity <= -0.0133:
                                                    return 0  # push_left
                                                else:
                                                    if position <= -0.552:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.546:
                                                            if velocity <= -0.011:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return 0  # push_left
                                        else:
                                            return 0  # push_left
                                    else:
                                        return 0  # push_left
                            else:
                                if velocity <= 0.00178:
                                    if position <= -0.54:
                                        return exact_policy(obs)
                                    else:
                                        return 0  # push_left
                                else:
                                    if velocity <= 0.00355:
                                        if position <= -0.484:
                                            return exact_policy(obs)
                                        else:
                                            return 0  # push_left
                                    else:
                                        if position <= -0.508:
                                            if velocity <= 0.004205:
                                                return exact_policy(obs)
                                            else:
                                                if position <= -0.53:
                                                    return 1  # no_push
                                                else:
                                                    return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
            else:
                if position <= -0.527:
                    return 1  # no_push
                else:
                    if velocity <= 0.00789:
                        if position <= -0.515:
                            return 1  # no_push
                        else:
                            if position <= -0.476:
                                if velocity <= 0.00586:
                                    if position <= -0.507:
                                        return 1  # no_push
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return 1  # no_push
                            else:
                                if velocity <= 0.00592:
                                    return exact_policy(obs)
                                else:
                                    if velocity <= 0.006905:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # no_push
                    else:
                        return 1  # no_push
        else:
            if position <= -0.213:
                if velocity <= 0.00696:
                    if position <= -0.352:
                        if position <= -0.39949999999999997:
                            if velocity <= -0.00205:
                                if velocity <= -0.03602500387430191:
                                    if velocity <= -0.053012505811452865:
                                        return exact_policy(obs)
                                    else:
                                        return 0  # push_left
                                else:
                                    return 0  # push_left
                            else:
                                if velocity <= 0.0024549999999999997:
                                    return 0  # push_left
                                else:
                                    if velocity <= 0.0042:
                                        return 0  # push_left
                                    else:
                                        if velocity <= 0.00462:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                        else:
                            if velocity <= -0.03152000387430191:
                                if velocity <= -0.0508:
                                    return exact_policy(obs)
                                else:
                                    return 0  # push_left
                            else:
                                if velocity <= 0.00259:
                                    return 0  # push_left
                                else:
                                    if position <= -0.369:
                                        if velocity <= 0.004775:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return 0  # push_left
                    else:
                        if velocity <= -0.0439:
                            if velocity <= -0.0497:
                                return exact_policy(obs)
                            else:
                                if position <= -0.313:
                                    return 0  # push_left
                                else:
                                    if velocity <= -0.047:
                                        return exact_policy(obs)
                                    else:
                                        if position <= -0.263:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                        else:
                            if velocity <= -0.01847:
                                if position <= -0.237:
                                    return 0  # push_left
                                else:
                                    if position <= -0.219:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                            else:
                                if velocity <= 0.00113:
                                    return 0  # push_left
                                else:
                                    return exact_policy(obs)
                else:
                    if position <= -0.382:
                        if velocity <= 0.0123:
                            if velocity <= 0.00893:
                                if velocity <= 0.007945:
                                    return exact_policy(obs)
                                else:
                                    if position <= -0.405:
                                        return 1  # no_push
                                    else:
                                        return exact_policy(obs)
                            else:
                                return 1  # no_push
                        else:
                            if position <= -0.437:
                                return 1  # no_push
                            else:
                                if velocity <= 0.013:
                                    return 1  # no_push
                                else:
                                    return exact_policy(obs)
                    else:
                        if velocity <= 0.00888:
                            return exact_policy(obs)
                        else:
                            if position <= -0.269:
                                return exact_policy(obs)
                            else:
                                if velocity <= 0.01194:
                                    return exact_policy(obs)
                                else:
                                    return 2  # push_right
            else:
                if velocity <= 0.00871:
                    if position <= -0.125:
                        if velocity <= -0.0307:
                            if velocity <= -0.036:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            if velocity <= -0.000999:
                                return 0  # push_left
                            else:
                                if velocity <= 0.0038555000000000004:
                                    return 0  # push_left
                                else:
                                    if velocity <= 0.00628275:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                    else:
                        if velocity <= 0.00371:
                            if velocity <= -0.0112:
                                if velocity <= -0.02:
                                    if position <= -0.0549:
                                        if velocity <= -0.0289:
                                            if velocity <= -0.0296:
                                                return exact_policy(obs)
                                            else:
                                                return 0  # push_left
                                        else:
                                            return 0  # push_left
                                    else:
                                        if position <= -0.0168:
                                            if velocity <= -0.0261:
                                                return exact_policy(obs)
                                            else:
                                                return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                else:
                                    if position <= 0.0453:
                                        return 0  # push_left
                                    else:
                                        if position <= 0.0746:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                            else:
                                if position <= -0.0384:
                                    return 0  # push_left
                                else:
                                    if position <= 0.0993:
                                        if velocity <= 0.00158:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        if velocity <= 0.000676:
                                            if position <= 0.116:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            if velocity <= 0.00302:
                                                return exact_policy(obs)
                                            else:
                                                return 2  # push_right
                        else:
                            if position <= 0.0565:
                                if position <= 0.0313:
                                    if velocity <= 0.0075:
                                        if velocity <= 0.00535:
                                            return exact_policy(obs)
                                        else:
                                            if position <= -0.04685:
                                                if velocity <= 0.00683:
                                                    return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                                            else:
                                                return 2  # push_right
                                    else:
                                        return 2  # push_right
                                else:
                                    return 2  # push_right
                            else:
                                return 2  # push_right
                else:
                    return 2  # push_right
    else:
        if position <= -0.30000004172325134:
            if position <= -0.745:
                if velocity <= 0.0209:
                    return 1  # no_push
                else:
                    if velocity <= 0.0259:
                        return 1  # no_push
                    else:
                        if velocity <= 0.0349:
                            if position <= -0.955:
                                return 1  # no_push
                            else:
                                if position <= -0.86:
                                    if velocity <= 0.0311:
                                        return 1  # no_push
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                        else:
                            if position <= -0.88:
                                if position <= -0.916:
                                    if position <= -1.0580000834465026:
                                        return exact_policy(obs)
                                    else:
                                        if position <= -0.9870000417232514:
                                            return exact_policy(obs)
                                        else:
                                            if position <= -0.9515000208616258:
                                                return exact_policy(obs)
                                            else:
                                                if position <= -0.933750010430813:
                                                    return exact_policy(obs)
                                                else:
                                                    if position <= -0.9248750052154064:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 2  # push_right
                                else:
                                    return 2  # push_right
                            else:
                                return 2  # push_right
            else:
                if velocity <= 0.0321:
                    if position <= -0.614:
                        if velocity <= 0.0216:
                            return 1  # no_push
                        else:
                            if velocity <= 0.0235:
                                if position <= -0.66:
                                    return 1  # no_push
                                else:
                                    if position <= -0.637:
                                        if velocity <= 0.0228:
                                            return 1  # no_push
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                    else:
                        if velocity <= 0.023549999999999998:
                            if position <= -0.497:
                                if velocity <= 0.016:
                                    return 1  # no_push
                                else:
                                    if velocity <= 0.0172:
                                        return 1  # no_push
                                    else:
                                        if velocity <= 0.019:
                                            if position <= -0.549:
                                                return 1  # no_push
                                            else:
                                                if velocity <= 0.018099999999999998:
                                                    if position <= -0.523:
                                                        return 1  # no_push
                                                    else:
                                                        return exact_policy(obs)
                                                else:
                                                    return exact_policy(obs)
                                        else:
                                            if position <= -0.555:
                                                if velocity <= 0.0195:
                                                    return 1  # no_push
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                if velocity <= 0.0208:
                                                    return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                            else:
                                if velocity <= 0.019275:
                                    if position <= -0.39850002086162567:
                                        if velocity <= 0.0169:
                                            if position <= -0.483:
                                                return 1  # no_push
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            if position <= -0.44775001043081286:
                                                if velocity <= 0.0185:
                                                    return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                                            else:
                                                return 2  # push_right
                                    else:
                                        return 2  # push_right
                                else:
                                    return 2  # push_right
                        else:
                            return 2  # push_right
                else:
                    return 2  # push_right
        else:
            return 2  # push_right
