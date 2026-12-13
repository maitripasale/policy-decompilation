def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Exact full-precision coefficients.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, 0.01867210492491722*cart_x + 0.009435092099010944*cart_v - 0.10983579605817795*pole_theta + 0.15522390604019165*pole_omega - 0.12798257172107697)
    L1_N1 = max(0.0, 0.4441143870353699*cart_x - 0.26792383193969727*cart_v + 0.5973907113075256*pole_theta + 0.3059106171131134*pole_omega + 0.20951703190803528)
    L1_N2 = max(0.0, 0.06234447658061981*cart_x - 0.039333898574113846*cart_v + 0.2752991318702698*pole_theta + 1.0023307800292969*pole_omega + 0.27250412106513977)
    L1_N3 = max(0.0, -0.5752776265144348*cart_x - 0.3065779209136963*cart_v - 0.6154953241348267*pole_theta - 0.9794290065765381*pole_omega + 0.2229180932044983)
    L1_N4 = max(0.0, 0.06836342066526413*cart_x - 0.20683541893959045*cart_v - 0.9657420516014099*pole_theta - 0.6882199048995972*pole_omega + 0.22026373445987701)
    L1_N5 = max(0.0, 0.1796492487192154*cart_x + 0.8232940435409546*cart_v + 1.1190917491912842*pole_theta - 0.2096831202507019*pole_omega + 0.34170112013816833)
    L1_N6 = max(0.0, 0.6808810234069824*cart_x + 0.07731789350509644*cart_v - 0.8230271339416504*pole_theta - 0.32540109753608704*pole_omega - 0.08804161846637726)
    L1_N7 = max(0.0, -0.21121306717395782*cart_x - 0.24149586260318756*cart_v - 1.2590910196304321*pole_theta - 1.3856858015060425*pole_omega + 0.4046122431755066)
    L1_N8 = max(0.0, 0.1617778241634369*cart_x - 0.27498045563697815*cart_v - 0.618683397769928*pole_theta - 0.6501976251602173*pole_omega + 0.166855588555336)
    L1_N9 = max(0.0, -0.44148582220077515*cart_x + 0.18736296892166138*cart_v - 0.18883520364761353*pole_theta + 0.7596718668937683*pole_omega - 0.23529739677906036)
    L1_N10 = max(0.0, 0.13213294744491577*cart_x - 0.5006468892097473*cart_v - 0.17183059453964233*pole_theta - 1.1471105813980103*pole_omega + 0.3025248050689697)
    L1_N11 = max(0.0, -0.044910237193107605*cart_x + 0.34145113825798035*cart_v + 0.6908498406410217*pole_theta + 1.1930243968963623*pole_omega + 0.31061750650405884)
    L1_N12 = max(0.0, -0.578452467918396*cart_x + 0.9817917346954346*cart_v + 0.30846986174583435*pole_theta + 0.11433058232069016*pole_omega + 0.19927871227264404)
    L1_N13 = max(0.0, 0.42436060309410095*cart_x + 0.4355063736438751*cart_v - 0.21363112330436707*pole_theta + 0.27436840534210205*pole_omega - 0.001224645646288991)
    L1_N14 = max(0.0, -0.08526794612407684*cart_x + 0.2633703351020813*cart_v + 0.33137762546539307*pole_theta + 0.7152071595191956*pole_omega + 0.20862671732902527)
    L1_N15 = max(0.0, -0.17254586517810822*cart_x - 0.07826539129018784*cart_v + 0.9085065126419067*pole_theta + 1.0076367855072021*pole_omega + 0.3568931221961975)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.05024901404976845*L1_N0 + 0.08512451499700546*L1_N1 + 0.5451949238777161*L1_N2 - 0.03507715091109276*L1_N3 - 0.18337126076221466*L1_N4 - 0.4212336242198944*L1_N5 + 0.44275957345962524*L1_N6 - 0.5728007555007935*L1_N7 - 0.8663861751556396*L1_N8 + 0.6566236615180969*L1_N9 - 0.19552847743034363*L1_N10 + 0.03785072639584541*L1_N11 + 0.11470499634742737*L1_N12 + 0.3201899826526642*L1_N13 + 0.4555756449699402*L1_N14 - 0.1364217847585678*L1_N15 + 0.17804455757141113)
    L2_N1 = max(0.0, -0.154598206281662*L1_N0 + 0.5162072777748108*L1_N1 + 0.3268367052078247*L1_N2 - 0.4065769612789154*L1_N3 - 1.179543375968933*L1_N4 + 0.4842768609523773*L1_N5 - 0.05866793170571327*L1_N6 - 0.357706755399704*L1_N7 - 0.7661190629005432*L1_N8 + 0.0705244243144989*L1_N9 + 0.19534268975257874*L1_N10 + 0.8089220523834229*L1_N11 + 0.25106438994407654*L1_N12 + 0.1626410186290741*L1_N13 + 0.48555025458335876*L1_N14 + 0.47845950722694397*L1_N15 + 0.2630307972431183)
    L2_N2 = max(0.0, -0.7266476154327393*L1_N0 + 0.3316277861595154*L1_N1 + 0.4780239462852478*L1_N2 - 0.8497405648231506*L1_N3 + 0.0832536518573761*L1_N4 + 0.17883799970149994*L1_N5 - 0.09775320440530777*L1_N6 - 0.2569650113582611*L1_N7 - 0.31007879972457886*L1_N8 + 0.43757882714271545*L1_N9 - 0.5009693503379822*L1_N10 + 0.6549479365348816*L1_N11 + 0.4610133171081543*L1_N12 - 0.5604819059371948*L1_N13 + 0.7352293729782104*L1_N14 + 0.5865577459335327*L1_N15 + 0.3661145567893982)
    L2_N3 = max(0.0, -0.03735596686601639*L1_N0 - 0.43928414583206177*L1_N1 - 0.23234285414218903*L1_N2 - 0.3175223469734192*L1_N3 + 0.11045561730861664*L1_N4 + 0.49204421043395996*L1_N5 - 0.7243625521659851*L1_N6 + 0.116759292781353*L1_N7 - 0.5226438641548157*L1_N8 + 0.11083664745092392*L1_N9 - 0.05698779225349426*L1_N10 - 0.3491704761981964*L1_N11 - 0.35089659690856934*L1_N12 + 0.16347236931324005*L1_N13 + 0.3728007972240448*L1_N14 - 0.43041589856147766*L1_N15 - 0.012867124751210213)
    L2_N4 = max(0.0, -0.2160634696483612*L1_N0 + 0.17929485440254211*L1_N1 - 0.6586106419563293*L1_N2 + 0.8912842273712158*L1_N3 + 0.6427532434463501*L1_N4 - 0.19449050724506378*L1_N5 + 0.5635535717010498*L1_N6 + 0.4771980941295624*L1_N7 + 0.36820876598358154*L1_N8 - 0.4501177668571472*L1_N9 + 1.0359793901443481*L1_N10 - 0.3242749869823456*L1_N11 - 0.7186576724052429*L1_N12 - 0.08094830065965652*L1_N13 - 0.013979220762848854*L1_N14 - 0.001326335477642715*L1_N15 + 0.3042924404144287)
    L2_N5 = max(0.0, 0.2613120675086975*L1_N0 - 0.4893748164176941*L1_N1 + 0.38179638981819153*L1_N2 - 0.5012131333351135*L1_N3 - 0.2750028371810913*L1_N4 + 0.5991817116737366*L1_N5 + 0.6433858275413513*L1_N6 - 0.5412748456001282*L1_N7 - 0.05851638689637184*L1_N8 + 0.05476685240864754*L1_N9 - 0.42115968465805054*L1_N10 + 0.22083142399787903*L1_N11 + 0.15710465610027313*L1_N12 - 0.019758326932787895*L1_N13 + 0.6161647439002991*L1_N14 + 0.7705971002578735*L1_N15 + 0.32289260625839233)
    L2_N6 = max(0.0, -0.2357032299041748*L1_N0 + 0.08615937829017639*L1_N1 + 0.07368729263544083*L1_N2 + 0.6464229226112366*L1_N3 + 0.2822157144546509*L1_N4 + 0.21360456943511963*L1_N5 + 0.4254550039768219*L1_N6 + 1.0032329559326172*L1_N7 + 0.453767865896225*L1_N8 + 0.18710839748382568*L1_N9 + 0.9775061011314392*L1_N10 - 1.2125085592269897*L1_N11 + 0.1676461547613144*L1_N12 + 0.15875893831253052*L1_N13 - 0.8186008930206299*L1_N14 + 0.19513985514640808*L1_N15 + 0.35594287514686584)
    L2_N7 = max(0.0, -0.04229655861854553*L1_N0 - 0.059447031468153*L1_N1 + 0.4073982536792755*L1_N2 - 0.05803797394037247*L1_N3 - 0.10787706822156906*L1_N4 - 0.18251946568489075*L1_N5 - 0.47349855303764343*L1_N6 - 0.5165502429008484*L1_N7 - 0.12373372167348862*L1_N8 + 0.0893579050898552*L1_N9 - 0.2655503451824188*L1_N10 + 0.4279371201992035*L1_N11 + 0.49528247117996216*L1_N12 + 0.838564395904541*L1_N13 + 0.7056405544281006*L1_N14 + 1.0048848390579224*L1_N15 + 0.28382259607315063)
    score = 0.3270397335290909*L2_N0 + 0.9632120430469513*L2_N1 + 1.1996703743934631*L2_N2 + 0.006132996873930097*L2_N3 - 1.2963956594467163*L2_N4 + 0.632966935634613*L2_N5 - 1.2782984375953674*L2_N6 + 0.7154347598552704*L2_N7 + 0.03159855492413044
    return 1 if score > 0 else 0


def decompiled_policy(obs):
    """
    Certified rules: in 82 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= 0.0:
        if cart_v <= 0.171:
            if cart_x <= -0.159:
                if pole_omega <= -0.216:
                    if pole_theta <= 0.00896:
                        return 0  # push_left
                    else:
                        if pole_theta <= 0.0183:
                            if pole_omega <= -0.279:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            return exact_policy(obs)
                else:
                    if pole_theta <= 0.0109:
                        if pole_omega <= -0.169:
                            return 0  # push_left
                        else:
                            if cart_v <= -0.0239:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= -0.0845:
                                    return exact_policy(obs)
                                else:
                                    if cart_v <= 0.0163:
                                        if cart_x <= -0.405:
                                            return exact_policy(obs)
                                        else:
                                            if pole_omega <= -0.04225:
                                                return 0  # push_left
                                            else:
                                                if pole_omega <= -0.021125:
                                                    return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                    else:
                        return exact_policy(obs)
            else:
                if pole_theta <= 0.0068:
                    if cart_x <= 0.0995:
                        if pole_omega <= -0.164:
                            return 0  # push_left
                        else:
                            if cart_v <= 0.0235:
                                if pole_omega <= -0.082:
                                    return 0  # push_left
                                else:
                                    if pole_omega <= -0.041:
                                        return 0  # push_left
                                    else:
                                        if cart_v <= -0.0123:
                                            if cart_v <= -0.0289:
                                                if pole_omega <= -0.0205:
                                                    return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                if pole_theta <= -0.00657:
                                                    return 0  # push_left
                                                else:
                                                    if pole_omega <= -0.0153:
                                                        return 0  # push_left
                                                    else:
                                                        if cart_v <= -0.0238:
                                                            if pole_theta <= 0.000737:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return exact_policy(obs)
                                        else:
                                            if cart_v <= 0.000645:
                                                if pole_omega <= -0.0205:
                                                    return 0  # push_left
                                                else:
                                                    if pole_omega <= -0.00606:
                                                        if pole_omega <= -0.01328:
                                                            return 0  # push_left
                                                        else:
                                                            if pole_theta <= -0.00471:
                                                                return 0  # push_left
                                                            else:
                                                                if pole_theta <= 0.001045:
                                                                    if pole_omega <= -0.00874:
                                                                        return 0  # push_left
                                                                    else:
                                                                        return exact_policy(obs)
                                                                else:
                                                                    return exact_policy(obs)
                                                    else:
                                                        if pole_theta <= -0.00203:
                                                            if pole_theta <= -0.00641:
                                                                if pole_omega <= -0.00358:
                                                                    return 0  # push_left
                                                                else:
                                                                    return exact_policy(obs)
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            if cart_v <= -0.00334:
                                                                return exact_policy(obs)
                                                            else:
                                                                if pole_theta <= 0.00355:
                                                                    return exact_policy(obs)
                                                                else:
                                                                    return 1  # push_right
                                            else:
                                                if pole_omega <= -0.0129:
                                                    if pole_theta <= -0.00551:
                                                        return 0  # push_left
                                                    else:
                                                        if pole_omega <= -0.0268:
                                                            return 0  # push_left
                                                        else:
                                                            return exact_policy(obs)
                                                else:
                                                    return exact_policy(obs)
                            else:
                                if cart_v <= 0.0506:
                                    if pole_omega <= -0.0457:
                                        return 0  # push_left
                                    else:
                                        if pole_omega <= -0.0169:
                                            if pole_omega <= -0.031299999999999994:
                                                return 0  # push_left
                                            else:
                                                if pole_theta <= -0.00245:
                                                    if pole_omega <= -0.024099999999999996:
                                                        return 0  # push_left
                                                    else:
                                                        return exact_policy(obs)
                                                else:
                                                    return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                else:
                                    if pole_omega <= -0.082:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                    else:
                        if cart_x <= 0.25:
                            if pole_omega <= -0.0307:
                                return exact_policy(obs)
                            else:
                                if cart_v <= 0.0464:
                                    if pole_omega <= -0.01535:
                                        if cart_v <= 0.0359:
                                            return exact_policy(obs)
                                        else:
                                            if pole_omega <= -0.0201:
                                                if pole_theta <= 0.000283:
                                                    if pole_omega <= -0.0251:
                                                        return 0  # push_left
                                                    else:
                                                        return exact_policy(obs)
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                                else:
                                    if pole_theta <= -0.00464:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= -0.01535:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                        else:
                            return exact_policy(obs)
                else:
                    if pole_omega <= -0.181:
                        if pole_theta <= 0.019:
                            if cart_x <= -0.0159:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                    else:
                        if pole_theta <= 0.016:
                            if cart_x <= 0.08:
                                if cart_v <= 0.0152:
                                    if cart_v <= -0.024:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= -0.0109:
                                            if pole_omega <= -0.0348:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                else:
                                    if pole_omega <= -0.0905:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                            else:
                                if cart_x <= 0.272:
                                    if cart_v <= 0.0469:
                                        if pole_omega <= -0.0905:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                        else:
                            return exact_policy(obs)
        else:
            if cart_v <= 0.24:
                if pole_omega <= -0.275:
                    if cart_x <= -0.0535:
                        if pole_omega <= -0.295:
                            if pole_omega <= -0.299:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            return 0  # push_left
                    else:
                        if pole_theta <= 0.00717:
                            return 0  # push_left
                        else:
                            if cart_x <= 0.0711:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                else:
                    if cart_x <= -0.0755:
                        return exact_policy(obs)
                    else:
                        if pole_theta <= 0.00779:
                            if pole_omega <= -0.216:
                                return 0  # push_left
                            else:
                                if pole_omega <= -0.0694:
                                    if pole_omega <= -0.166:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                        else:
                            return exact_policy(obs)
            else:
                if cart_v <= 0.362:
                    if pole_omega <= -0.309:
                        if cart_x <= 0.0243:
                            return exact_policy(obs)
                        else:
                            if pole_theta <= 0.0091:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                    else:
                        return exact_policy(obs)
                else:
                    return exact_policy(obs)
    else:
        if cart_v <= -0.206:
            if pole_omega <= 0.299:
                if cart_x <= -0.18:
                    if cart_v <= -0.231:
                        return exact_policy(obs)
                    else:
                        if pole_omega <= 0.286:
                            if pole_theta <= -0.00563:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= 0.117:
                                    if pole_omega <= 0.101:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    return 1  # push_right
                        else:
                            return 1  # push_right
                else:
                    if pole_theta <= 0.00411:
                        if cart_x <= -0.0264:
                            if cart_v <= -0.222:
                                if pole_omega <= 0.1495:
                                    return exact_policy(obs)
                                else:
                                    if cart_v <= -0.244:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.22425:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                            else:
                                if pole_omega <= 0.284:
                                    if pole_omega <= 0.269:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    return 1  # push_right
                        else:
                            if cart_x <= 0.0638:
                                if cart_v <= -0.224:
                                    return exact_policy(obs)
                                else:
                                    if pole_omega <= 0.264:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                            else:
                                return exact_policy(obs)
                    else:
                        if cart_v <= -0.231:
                            return exact_policy(obs)
                        else:
                            if pole_omega <= 0.268:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
            else:
                if cart_v <= -0.365:
                    return exact_policy(obs)
                else:
                    if cart_x <= 0.0:
                        if cart_x <= -0.283:
                            if pole_omega <= 0.342:
                                return 1  # push_right
                            else:
                                return exact_policy(obs)
                        else:
                            return 1  # push_right
                    else:
                        return exact_policy(obs)
        else:
            if cart_x <= 0.00831:
                if cart_x <= -0.313:
                    if cart_x <= -0.776:
                        return exact_policy(obs)
                    else:
                        if pole_theta <= -0.00598:
                            return exact_policy(obs)
                        else:
                            if pole_omega <= 0.0547:
                                if cart_v <= -0.0479:
                                    if pole_theta <= 0.00769:
                                        if cart_v <= -0.12695:
                                            if pole_omega <= 0.02735:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                                else:
                                    if cart_v <= -0.0114:
                                        if pole_omega <= 0.02735:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                            else:
                                if pole_omega <= 0.135:
                                    if cart_v <= -0.155:
                                        if pole_omega <= 0.0847:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return 1  # push_right
                else:
                    if pole_theta <= -0.00808:
                        if pole_theta <= -0.0183:
                            if pole_theta <= -0.0276:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= 0.205:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                        else:
                            if pole_omega <= 0.185:
                                if cart_v <= -0.0265:
                                    if pole_omega <= 0.0869:
                                        if pole_omega <= 0.04345:
                                            if pole_omega <= 0.0237:
                                                if cart_v <= -0.11624999999999999:
                                                    return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    if pole_omega <= 0.0925:
                                        if cart_v <= -0.00688:
                                            if pole_omega <= 0.04625:
                                                if pole_omega <= 0.023125:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                                            else:
                                                return 1  # push_right
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                            else:
                                return 1  # push_right
                    else:
                        if pole_omega <= 0.155:
                            if cart_v <= -0.0265:
                                if cart_v <= -0.0473:
                                    if pole_omega <= 0.106:
                                        if pole_omega <= 0.053:
                                            if cart_v <= -0.0499:
                                                return exact_policy(obs)
                                            else:
                                                if pole_omega <= 0.0265:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                                        else:
                                            if pole_omega <= 0.0793:
                                                return exact_policy(obs)
                                            else:
                                                return 1  # push_right
                                    else:
                                        return 1  # push_right
                                else:
                                    if pole_omega <= 0.0169:
                                        if pole_theta <= 0.00105:
                                            return exact_policy(obs)
                                        else:
                                            if pole_omega <= 0.00756:
                                                return exact_policy(obs)
                                            else:
                                                if cart_v <= -0.0269:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                                    else:
                                        if pole_omega <= 0.0306:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                            else:
                                if pole_omega <= 0.0775:
                                    if cart_v <= -0.00681:
                                        if pole_omega <= 0.03875:
                                            if pole_omega <= 0.019375:
                                                if pole_theta <= 0.000986:
                                                    if pole_omega <= 0.00526:
                                                        return exact_policy(obs)
                                                    else:
                                                        if pole_omega <= 0.0123175:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 1  # push_right
                                                else:
                                                    if pole_theta <= 0.0103:
                                                        if pole_omega <= 0.00802:
                                                            if cart_x <= -0.146:
                                                                return exact_policy(obs)
                                                            else:
                                                                if pole_omega <= 0.00401:
                                                                    if pole_theta <= 0.00707:
                                                                        return exact_policy(obs)
                                                                    else:
                                                                        return 1  # push_right
                                                                else:
                                                                    return 1  # push_right
                                                        else:
                                                            return 1  # push_right
                                                    else:
                                                        return 1  # push_right
                                            else:
                                                return 1  # push_right
                                        else:
                                            return 1  # push_right
                                    else:
                                        if cart_v <= -0.00054:
                                            if pole_theta <= 0.00565:
                                                if pole_omega <= 0.00897:
                                                    if pole_theta <= 7e-05:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 1  # push_right
                                                else:
                                                    return 1  # push_right
                                            else:
                                                return 1  # push_right
                                        else:
                                            return exact_policy(obs)
                                else:
                                    return 1  # push_right
                        else:
                            return 1  # push_right
            else:
                if cart_x <= 0.204:
                    if pole_omega <= 0.268:
                        if pole_omega <= 0.26:
                            if pole_theta <= -0.0172:
                                if pole_theta <= -0.0295:
                                    return exact_policy(obs)
                                else:
                                    if pole_omega <= 0.13:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                            else:
                                if pole_omega <= 0.13:
                                    if cart_v <= -0.0401:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.065:
                                            if cart_v <= -0.00503:
                                                if pole_omega <= 0.0325:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                else:
                                    return 1  # push_right
                        else:
                            return 1  # push_right
                    else:
                        return 1  # push_right
                else:
                    if pole_omega <= 0.226:
                        return exact_policy(obs)
                    else:
                        if cart_x <= 0.62:
                            if pole_theta <= -0.00678:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
                        else:
                            return exact_policy(obs)
