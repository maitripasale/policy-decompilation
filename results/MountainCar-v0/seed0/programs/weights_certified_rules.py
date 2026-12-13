def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 31. Exact full-precision coefficients.
    """
    position, velocity = obs
    # hidden layer 1: 21 switching neuron(s)
    L1_N0 = max(0.0, -0.7612602710723877*position + 2.166377067565918*velocity + 0.605082631111145)
    L1_N2 = max(0.0, -5.200077056884766*position - 7.838974475860596*velocity - 1.4333887100219727)
    L1_N3 = max(0.0, -0.7008545398712158*position - 48.638145446777344*velocity - 0.3473958373069763)
    L1_N8 = max(0.0, 0.37293189764022827*position - 13.867356300354004*velocity - 0.6816038489341736)
    L1_N9 = max(0.0, -1.0924110412597656*position - 16.394166946411133*velocity + 0.7538376450538635)
    L1_N11 = max(0.0, -0.9846671223640442*position + 6.453729152679443*velocity + 0.47671180963516235)
    L1_N13 = max(0.0, 1.2499737739562988*position - 28.791128158569336*velocity + 0.07629886269569397)
    L1_N14 = max(0.0, 1.078979253768921*position + 44.770206451416016*velocity + 0.7889986038208008)
    L1_N15 = max(0.0, -0.20225700736045837*position + 7.426965236663818*velocity - 0.5933046936988831)
    L1_N16 = max(0.0, -0.21427011489868164*position - 30.413320541381836*velocity - 0.41369688510894775)
    L1_N17 = max(0.0, -1.2323397397994995*position - 9.483695030212402*velocity + 0.7194692492485046)
    L1_N18 = max(0.0, -1.434751272201538*position + 2.7325401306152344*velocity + 0.6756426095962524)
    L1_N20 = max(0.0, -1.9832943677902222*position + 27.894201278686523*velocity - 0.6543980240821838)
    L1_N21 = max(0.0, 0.19012875854969025*position - 4.128759860992432*velocity - 0.3954859972000122)
    L1_N23 = max(0.0, 0.30476170778274536*position + 3.856001615524292*velocity - 0.42537105083465576)
    L1_N24 = max(0.0, -0.4546410143375397*position - 21.48361587524414*velocity + 0.7590286135673523)
    L1_N25 = max(0.0, 0.2682238519191742*position + 7.015298366546631*velocity - 0.5535132884979248)
    L1_N26 = max(0.0, 1.7599411010742188*position + 11.102998733520508*velocity + 1.443453073501587)
    L1_N27 = max(0.0, 1.9956369400024414*position + 8.737967491149902*velocity + 1.6473537683486938)
    L1_N29 = max(0.0, -0.017070116475224495*position - 14.691170692443848*velocity + 0.6932389140129089)
    L1_N31 = max(0.0, -0.46539604663848877*position + 3.0517425537109375*velocity - 0.5983167886734009)
    # hidden layer 2: 10 switching neuron(s)
    L2_N2 = max(0.0, -0.1869502996992538*position - 0.25544812858718347*velocity - 0.14794769883155823*L1_N0 - 0.2740434408187866*L1_N2 - 0.27943509817123413*L1_N3 - 0.26844465732574463*L1_N8 - 0.12612119317054749*L1_N9 - 0.18573251366615295*L1_N11 + 0.06402035057544708*L1_N13 - 0.2743975818157196*L1_N14 + 0.11184613406658173*L1_N15 - 0.020399048924446106*L1_N16 - 0.1931726187467575*L1_N17 + 0.027530726045370102*L1_N18 - 0.1080252155661583*L1_N20 - 0.03701150417327881*L1_N21 + 0.04934625327587128*L1_N23 - 0.029188359156250954*L1_N24 + 0.06243027746677399*L1_N25 - 0.15642975270748138*L1_N26 - 0.15141083300113678*L1_N27 - 0.019020630046725273*L1_N29 + 0.12095500528812408*L1_N31 - 0.7496731217378267)
    L2_N3 = max(0.0, 0.1000136167064154*position - 1.6417046798914736*velocity - 0.12469443678855896*L1_N0 - 0.12461592257022858*L1_N2 - 0.09731277078390121*L1_N3 + 0.007436662912368774*L1_N8 + 0.1139543205499649*L1_N9 - 0.12135936319828033*L1_N11 + 0.12373192608356476*L1_N13 - 0.06354503333568573*L1_N14 + 0.1491091400384903*L1_N15 + 0.06392379105091095*L1_N16 + 0.02238452434539795*L1_N17 - 0.0013159364461898804*L1_N18 + 0.022179529070854187*L1_N20 - 0.040366023778915405*L1_N21 + 0.02255547046661377*L1_N23 - 0.1382756233215332*L1_N24 - 0.09265422075986862*L1_N25 + 0.14274589717388153*L1_N26 - 0.14346253871917725*L1_N27 + 0.17487435042858124*L1_N29 + 0.005005091428756714*L1_N31 - 0.1674359425503198)
    L2_N4 = max(0.0, 0.15288060569993833*position + 0.897194109571597*velocity - 0.1772180050611496*L1_N0 - 0.14993445575237274*L1_N2 - 0.07420069724321365*L1_N3 - 0.0019524722592905164*L1_N8 + 0.13431581854820251*L1_N9 - 0.135782390832901*L1_N11 - 0.12496274709701538*L1_N13 - 0.0989437997341156*L1_N14 + 0.05199404060840607*L1_N15 + 0.05837026238441467*L1_N16 + 0.10860095918178558*L1_N17 - 0.0809289962053299*L1_N18 + 0.06698749214410782*L1_N20 - 0.17095935344696045*L1_N21 - 0.14618061482906342*L1_N23 - 0.021585242822766304*L1_N24 - 0.030055001378059387*L1_N25 - 0.1171247735619545*L1_N26 - 0.0006568690878339112*L1_N27 - 0.07569699734449387*L1_N29 - 0.06537888199090958*L1_N31 - 0.012878616816750288)
    L2_N5 = max(0.0, 1.5154465738630214*position - 5.5839148739431*velocity - 0.7964217662811279*L1_N0 + 2.7941415309906006*L1_N2 + 2.4155468940734863*L1_N3 + 3.5945088863372803*L1_N8 - 1.0978187322616577*L1_N9 - 1.0948001146316528*L1_N11 - 1.4000308513641357*L1_N13 + 1.2977540493011475*L1_N14 - 0.08309872448444366*L1_N15 + 1.0218219757080078*L1_N16 - 0.7929871082305908*L1_N17 - 1.70938241481781*L1_N18 + 3.0094571113586426*L1_N20 - 0.11480076611042023*L1_N21 + 0.0506453812122345*L1_N23 - 0.902429461479187*L1_N24 - 0.11894980072975159*L1_N25 - 0.3186878561973572*L1_N26 + 0.5717005729675293*L1_N27 + 0.11575746536254883*L1_N29 + 0.05207052826881409*L1_N31 - 0.37434587536719066)
    L2_N7 = max(0.0, -0.19593252803125688*position - 3.52109791273158*velocity - 0.12502574920654297*L1_N0 - 0.2792963981628418*L1_N2 + 0.13393646478652954*L1_N3 - 0.059920042753219604*L1_N8 - 0.22566021978855133*L1_N9 - 0.2928180694580078*L1_N11 + 0.11221595108509064*L1_N13 - 0.2624024748802185*L1_N14 + 0.06916257739067078*L1_N15 + 0.0406755730509758*L1_N16 + 0.03700859844684601*L1_N17 + 0.014913583174347878*L1_N18 - 0.06818897277116776*L1_N20 - 0.062038302421569824*L1_N21 + 0.09906207025051117*L1_N23 - 0.24611903727054596*L1_N24 + 0.15892527997493744*L1_N25 - 0.05608808994293213*L1_N26 - 0.043899472802877426*L1_N27 - 0.0889771357178688*L1_N29 + 0.13812564313411713*L1_N31 - 0.8776160851008581)
    L2_N14 = max(0.0, 0.8782280321314464*position + 3.6049975781881383*velocity - 0.5122332572937012*L1_N0 + 2.369534730911255*L1_N2 - 0.18464507162570953*L1_N3 + 0.14002902805805206*L1_N8 - 4.3751349449157715*L1_N9 - 0.5736979246139526*L1_N11 + 4.299589157104492*L1_N13 + 1.9415560960769653*L1_N14 + 0.008449390530586243*L1_N15 - 0.3376924693584442*L1_N16 - 2.5594799518585205*L1_N17 - 2.2710812091827393*L1_N18 + 1.5713862180709839*L1_N20 + 0.16668622195720673*L1_N21 - 0.031742364168167114*L1_N23 - 7.069567680358887*L1_N24 + 0.08884932100772858*L1_N25 + 1.1113544702529907*L1_N26 + 0.9795932769775391*L1_N27 - 2.0860750675201416*L1_N29 + 0.14630703628063202*L1_N31 + 0.3598701141204348)
    L2_N18 = max(0.0, -0.061781051827568545*position - 1.1877583274878343*velocity - 0.08929125219583511*L1_N0 + 0.010429639369249344*L1_N2 + 0.07935488224029541*L1_N3 + 0.09782630205154419*L1_N8 - 0.17553827166557312*L1_N9 - 0.06690076738595963*L1_N11 + 0.12085799872875214*L1_N13 - 0.08593820780515671*L1_N14 - 0.1464560627937317*L1_N15 + 0.08759148418903351*L1_N16 - 0.004634479992091656*L1_N17 + 0.01334061287343502*L1_N18 + 0.05791863426566124*L1_N20 + 0.1674349159002304*L1_N21 - 0.1651179939508438*L1_N23 + 0.06695038825273514*L1_N24 - 0.1310712993144989*L1_N25 - 0.016450129449367523*L1_N26 - 0.03318275511264801*L1_N27 + 0.004671979695558548*L1_N29 + 0.04026256501674652*L1_N31 - 0.3086370411269892)
    L2_N22 = max(0.0, -0.39022817136623655*position + 1.8907824879787754*velocity + 0.18141935765743256*L1_N0 + 0.7013553380966187*L1_N2 - 10.745576858520508*L1_N3 - 0.9603910446166992*L1_N8 - 0.07222460955381393*L1_N9 + 0.28469356894493103*L1_N11 + 5.344366550445557*L1_N13 - 0.05859296768903732*L1_N14 + 0.12703683972358704*L1_N15 + 0.5074073076248169*L1_N16 - 0.01467596273869276*L1_N17 + 0.24273623526096344*L1_N18 - 2.5186994075775146*L1_N20 + 0.0035860086791217327*L1_N21 - 0.11367323994636536*L1_N23 - 0.3403775990009308*L1_N24 - 0.09164012968540192*L1_N25 - 0.2578176259994507*L1_N26 - 0.24046802520751953*L1_N27 - 0.6444079875946045*L1_N29 - 0.03578054904937744*L1_N31 - 0.07083461861392637)
    L2_N27 = max(0.0, -0.045254092419800385*position - 0.5881227366291899*velocity - 0.16201120615005493*L1_N0 + 0.12344247847795486*L1_N2 - 0.21245767176151276*L1_N3 + 0.00359377171844244*L1_N8 + 0.08973687887191772*L1_N9 + 0.003561432007700205*L1_N11 + 0.11516518890857697*L1_N13 - 0.13505768775939941*L1_N14 + 0.015279963612556458*L1_N15 + 0.09031032025814056*L1_N16 + 0.12183932214975357*L1_N17 - 0.21164770424365997*L1_N18 - 0.06830237060785294*L1_N20 - 0.17310349643230438*L1_N21 - 0.09623964875936508*L1_N23 - 0.010252617299556732*L1_N24 - 0.11477172374725342*L1_N25 - 0.1670248657464981*L1_N26 - 0.04851832240819931*L1_N27 + 0.06882737576961517*L1_N29 + 0.13798455893993378*L1_N31 - 0.37086144549156996)
    L2_N31 = max(0.0, 0.018811968192192996*position - 0.27605482675089554*velocity - 0.010889291763305664*L1_N0 - 0.06394049525260925*L1_N2 + 0.11487622559070587*L1_N3 + 0.0037622004747390747*L1_N8 - 0.16222186386585236*L1_N9 - 0.017818331718444824*L1_N11 - 0.035338401794433594*L1_N13 + 0.1393667310476303*L1_N14 + 0.13045893609523773*L1_N15 - 0.11981168389320374*L1_N16 + 0.08211751282215118*L1_N17 - 0.13866055011749268*L1_N18 + 0.054037436842918396*L1_N20 + 0.002597987651824951*L1_N21 - 0.17050178349018097*L1_N23 - 0.0684366375207901*L1_N24 + 0.05904333293437958*L1_N25 - 0.16362476348876953*L1_N26 - 0.17173245549201965*L1_N27 - 0.12735065817832947*L1_N29 - 0.06810962408781052*L1_N31 - 0.0687718787304199)
    logit_0 = 1.47141593733514*position - 36.670149944771346*velocity - 2.5904146026078214*L1_N0 - 2.2761494593672404*L1_N2 + 1.10243869589111*L1_N3 - 0.5230703478326362*L1_N8 - 2.4505607221183183*L1_N9 - 2.4194127312840727*L1_N11 - 7.392919098673776*L1_N13 - 4.100100274964003*L1_N14 - 0.22876903105822172*L1_N15 + 4.704301002673127*L1_N16 - 2.7380963048511324*L1_N17 - 2.7898988919895835*L1_N18 + 2.0018544095351736*L1_N20 - 0.2139608483981692*L1_N21 + 0.45609574171760137*L1_N23 - 1.7637604905169777*L1_N24 + 0.17147751406188327*L1_N25 - 4.133721596369847*L1_N26 - 5.028061276199708*L1_N27 - 1.3649549465815822*L1_N29 - 0.07771880613836579*L1_N31 + 0.01224098913371563*L2_N2 - 0.15139077603816986*L2_N3 - 0.07885295897722244*L2_N4 + 4.781768321990967*L2_N5 - 0.06809363514184952*L2_N7 + 4.280023574829102*L2_N14 - 0.11046452075242996*L2_N18 - 0.4494483172893524*L2_N22 - 0.05701937526464462*L2_N27 - 0.17207612097263336*L2_N31 - 16.912961700675385
    logit_1 = 1.4769643793694271*position - 36.42148851906083*velocity - 2.6533761031661394*L1_N0 - 2.3991472268889806*L1_N2 + 1.3043746008527084*L1_N3 - 0.2756223535391682*L1_N8 - 2.4341910534505873*L1_N9 - 2.374699656786799*L1_N11 - 7.349163398419908*L1_N13 - 4.060910522589705*L1_N14 - 0.2487726762820262*L1_N15 + 4.326105285958857*L1_N16 - 2.631804472456846*L1_N17 - 2.866040233920809*L1_N18 + 2.370366185579499*L1_N20 - 0.26335428585232057*L1_N21 + 0.4213050439902618*L1_N23 - 1.7720693718612424*L1_N24 + 0.2691842666941865*L1_N25 - 4.148928067956577*L1_N26 - 4.993732110031932*L1_N27 - 1.3907520315655866*L1_N29 - 0.03600152221744812*L1_N31 - 0.16688774526119232*L2_N2 + 0.13775737583637238*L2_N3 + 0.13093574345111847*L2_N4 + 4.808516502380371*L2_N5 - 0.048527609556913376*L2_N7 + 4.427012920379639*L2_N14 + 0.1142578125*L2_N18 - 0.4584808647632599*L2_N22 - 0.051610589027404785*L2_N27 - 0.17425960302352905*L2_N31 - 17.00309764957698
    logit_2 = 1.5433085377424822*position - 37.376764376192384*velocity - 2.72147555996827*L1_N0 - 2.443498315289328*L1_N2 + 1.280399793589342*L1_N3 - 0.6101441810320114*L1_N8 - 2.5848014979009477*L1_N9 - 2.520251124548385*L1_N11 - 7.032825170232247*L1_N13 - 4.009213397014731*L1_N14 - 0.23237642024121408*L1_N15 + 4.491452093311819*L1_N16 - 2.692756443321799*L1_N17 - 2.912167452257318*L1_N18 + 2.8985193077836886*L1_N20 - 0.25073454301585385*L1_N21 + 0.47099773176658166*L1_N23 - 1.8668164048107467*L1_N24 + 0.24091714431842848*L1_N25 - 4.267643896647398*L1_N26 - 4.9689176847435945*L1_N27 - 1.6253570422869563*L1_N29 - 0.06291466053337014*L1_N31 - 0.2368195801973343*L2_N2 + 0.04383683204650879*L2_N3 + 0.10647420585155487*L2_N4 + 4.849573135375977*L2_N5 - 0.13945335149765015*L2_N7 + 4.542756080627441*L2_N14 + 0.03833417221903801*L2_N18 - 0.6253448128700256*L2_N22 - 0.13350965082645416*L2_N27 - 0.0797615796327591*L2_N31 - 16.444572678260872
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))


def decompiled_policy(obs):
    """
    Certified rules: in 144 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    position, velocity = obs
    if position <= -0.6:
        if velocity <= -0.00207:
            if velocity <= -0.03603500387430191:
                return 0  # push_left
            else:
                if position <= -0.9000000834465027:
                    if velocity <= -0.0333:
                        return 0  # push_left
                    else:
                        if position <= -0.927:
                            if velocity <= -0.0317:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                        else:
                            if velocity <= -0.00955:
                                return exact_policy(obs)
                            else:
                                return 1  # no_push
                else:
                    if velocity <= -0.019052501937150957:
                        return 0  # push_left
                    else:
                        if velocity <= -0.010561250968575478:
                            if position <= -0.797:
                                if position <= -0.857:
                                    if velocity <= -0.0121:
                                        return 0  # push_left
                                    else:
                                        if position <= -0.8785000417232514:
                                            return exact_policy(obs)
                                        else:
                                            return 0  # push_left
                                else:
                                    return 0  # push_left
                            else:
                                return 0  # push_left
                        else:
                            if position <= -0.7500000417232513:
                                if position <= -0.825000062584877:
                                    if position <= -0.842:
                                        if velocity <= -0.00704:
                                            if velocity <= -0.00917:
                                                if position <= -0.8710000417232513:
                                                    return exact_policy(obs)
                                                else:
                                                    return 0  # push_left
                                            else:
                                                if position <= -0.884:
                                                    return 1  # no_push
                                                else:
                                                    if velocity <= -0.008105:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.855:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                        else:
                                            if position <= -0.859:
                                                return 1  # no_push
                                            else:
                                                if position <= -0.845:
                                                    return 1  # no_push
                                                else:
                                                    return exact_policy(obs)
                                    else:
                                        return 0  # push_left
                                else:
                                    return 0  # push_left
                            else:
                                return 0  # push_left
        else:
            if velocity <= 0.0234:
                if velocity <= 0.010665000000000001:
                    if position <= -0.797:
                        if position <= -1.19:
                            return 2  # push_right
                        else:
                            if velocity <= 0.00977:
                                if velocity <= 0.00706:
                                    if position <= -0.853:
                                        if velocity <= 0.0024950000000000003:
                                            if position <= -0.91:
                                                return exact_policy(obs)
                                            else:
                                                if velocity <= 0.00021250000000000023:
                                                    return 1  # no_push
                                                else:
                                                    if velocity <= 0.00159:
                                                        if position <= -0.891:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 1  # no_push
                                                    else:
                                                        return exact_policy(obs)
                                        else:
                                            if position <= -0.891:
                                                return 2  # push_right
                                            else:
                                                if velocity <= 0.00364:
                                                    return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                                    else:
                                        if velocity <= 0.00307:
                                            if position <= -0.825:
                                                if position <= -0.846:
                                                    return 1  # no_push
                                                else:
                                                    if position <= -0.836:
                                                        if position <= -0.844:
                                                            return 1  # no_push
                                                        else:
                                                            if position <= -0.84:
                                                                return exact_policy(obs)
                                                            else:
                                                                if position <= -0.838:
                                                                    return exact_policy(obs)
                                                                else:
                                                                    return 0  # push_left
                                                    else:
                                                        return 0  # push_left
                                            else:
                                                return 0  # push_left
                                        else:
                                            if velocity <= 0.005065:
                                                if velocity <= 0.00417:
                                                    if position <= -0.818:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                return 2  # push_right
                                else:
                                    return 2  # push_right
                            else:
                                return 2  # push_right
                    else:
                        if velocity <= 0.00293:
                            return 0  # push_left
                        else:
                            if velocity <= 0.00388:
                                return 0  # push_left
                            else:
                                if velocity <= 0.00454:
                                    return 0  # push_left
                                else:
                                    if velocity <= 0.0076025:
                                        if velocity <= 0.00527:
                                            if position <= -0.6985:
                                                if position <= -0.74775:
                                                    if velocity <= 0.00474:
                                                        return 0  # push_left
                                                    else:
                                                        if velocity <= 0.0048:
                                                            return 0  # push_left
                                                        else:
                                                            if position <= -0.772375:
                                                                return exact_policy(obs)
                                                            else:
                                                                if velocity <= 0.0050349999999999995:
                                                                    return 0  # push_left
                                                                else:
                                                                    return exact_policy(obs)
                                                else:
                                                    return 0  # push_left
                                            else:
                                                return 0  # push_left
                                        else:
                                            if velocity <= 0.00556:
                                                if position <= -0.665:
                                                    if position <= -0.758:
                                                        return 2  # push_right
                                                    else:
                                                        if position <= -0.721:
                                                            return exact_policy(obs)
                                                        else:
                                                            if velocity <= 0.00529:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                else:
                                                    return 0  # push_left
                                            else:
                                                if position <= -0.735:
                                                    return 2  # push_right
                                                else:
                                                    if position <= -0.699:
                                                        if velocity <= 0.00608:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                                    else:
                                                        return exact_policy(obs)
                                    else:
                                        return 2  # push_right
                else:
                    return 2  # push_right
            else:
                return 2  # push_right
    else:
        if position <= -0.457:
            if velocity <= -0.00296:
                return 0  # push_left
            else:
                if velocity <= 0.03352000387430191:
                    if velocity <= 0.0:
                        return 0  # push_left
                    else:
                        if velocity <= 0.016760001937150954:
                            if velocity <= 0.000882:
                                return 0  # push_left
                            else:
                                if velocity <= 0.00133:
                                    return 0  # push_left
                                else:
                                    if velocity <= 0.009045000968575478:
                                        if velocity <= 0.005187500484287739:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                        else:
                            return 2  # push_right
                else:
                    return 2  # push_right
        else:
            if velocity <= 0.0362:
                if velocity <= -0.0119:
                    if position <= 0.07150004172325133:
                        if position <= -0.19274997913837433:
                            if velocity <= -0.0439:
                                if position <= -0.379:
                                    if velocity <= -0.05695000387430191:
                                        return exact_policy(obs)
                                    else:
                                        return 0  # push_left
                                else:
                                    if velocity <= -0.0456:
                                        return exact_policy(obs)
                                    else:
                                        if position <= -0.28587498956918717:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                            else:
                                if position <= -0.32487498956918714:
                                    return 0  # push_left
                                else:
                                    if position <= -0.289:
                                        if velocity <= -0.0279:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        if velocity <= -0.0382:
                                            if position <= -0.264:
                                                return 0  # push_left
                                            else:
                                                if position <= -0.262:
                                                    return 0  # push_left
                                                else:
                                                    if position <= -0.22737498956918717:
                                                        if velocity <= -0.04105:
                                                            return exact_policy(obs)
                                                        else:
                                                            if position <= -0.2446874947845936:
                                                                return exact_policy(obs)
                                                            else:
                                                                return 1  # no_push
                                                    else:
                                                        return exact_policy(obs)
                                        else:
                                            if position <= -0.252:
                                                if position <= -0.258:
                                                    if position <= -0.263:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.2605:
                                                            return exact_policy(obs)
                                                        else:
                                                            if position <= -0.25925:
                                                                return exact_policy(obs)
                                                            else:
                                                                return 1  # no_push
                                                else:
                                                    return 1  # no_push
                                            else:
                                                return 1  # no_push
                        else:
                            if velocity <= -0.0241:
                                if position <= -0.116:
                                    if velocity <= -0.0295:
                                        if velocity <= -0.0341:
                                            if position <= -0.151:
                                                if velocity <= -0.036:
                                                    return exact_policy(obs)
                                                else:
                                                    if position <= -0.17187498956918718:
                                                        return 1  # no_push
                                                    else:
                                                        return exact_policy(obs)
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            if position <= -0.147:
                                                return 1  # no_push
                                            else:
                                                if velocity <= -0.0305:
                                                    if velocity <= -0.032299999999999995:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.1315:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                                else:
                                                    return 1  # no_push
                                    else:
                                        return 1  # no_push
                                else:
                                    if position <= -0.029:
                                        if velocity <= -0.0277:
                                            if position <= -0.0803:
                                                if velocity <= -0.0316:
                                                    return 2  # push_right
                                                else:
                                                    if velocity <= -0.0289:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.09815:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                            else:
                                                return 2  # push_right
                                        else:
                                            if position <= -0.0875:
                                                return 1  # no_push
                                            else:
                                                if position <= -0.0674:
                                                    if velocity <= -0.0266:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.07744999999999999:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                                else:
                                                    if velocity <= -0.0259:
                                                        return 2  # push_right
                                                    else:
                                                        if position <= -0.0505:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                    else:
                                        return 2  # push_right
                            else:
                                if position <= -0.0606249687075615:
                                    return 1  # no_push
                                else:
                                    if position <= 0.00208:
                                        if velocity <= -0.0166:
                                            if velocity <= -0.0211:
                                                if position <= -0.0121:
                                                    if position <= -0.0393:
                                                        if position <= -0.0536:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                                    else:
                                                        if velocity <= -0.0234:
                                                            return 2  # push_right
                                                        else:
                                                            return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                                            else:
                                                if position <= -0.02927248435378075:
                                                    return 1  # no_push
                                                else:
                                                    if velocity <= -0.0186:
                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= -0.00673:
                                                            return 1  # no_push
                                                        else:
                                                            return exact_policy(obs)
                                        else:
                                            return 1  # no_push
                                    else:
                                        if position <= 0.0543:
                                            if velocity <= -0.0196:
                                                return 2  # push_right
                                            else:
                                                if position <= 0.0436:
                                                    if velocity <= -0.0151:
                                                        if position <= 0.02284:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                                    else:
                                                        return exact_policy(obs)
                                                else:
                                                    return 2  # push_right
                                        else:
                                            return 2  # push_right
                    else:
                        if position <= 0.135:
                            return 2  # push_right
                        else:
                            if position <= 0.225:
                                if velocity <= -0.0161:
                                    return 2  # push_right
                                else:
                                    if velocity <= -0.0132:
                                        return 2  # push_right
                                    else:
                                        return exact_policy(obs)
                            else:
                                if position <= 0.255:
                                    if velocity <= -0.0151:
                                        return 2  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                else:
                    if position <= 0.263:
                        if position <= -0.181:
                            if velocity <= 0.0228:
                                if velocity <= -0.0016:
                                    if position <= -0.319:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                                else:
                                    if velocity <= 0.0106:
                                        if velocity <= 0.0045:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                            else:
                                return 2  # push_right
                        else:
                            if position <= 0.0614:
                                if velocity <= 0.0284:
                                    if velocity <= 0.0232:
                                        if velocity <= 0.0082:
                                            if position <= 0.00665:
                                                if velocity <= 0.00178:
                                                    if velocity <= -0.00521:
                                                        if velocity <= -0.008555:
                                                            if velocity <= -0.0102275:
                                                                return 1  # no_push
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return 0  # push_left
                                                    else:
                                                        return 0  # push_left
                                                else:
                                                    return 0  # push_left
                                            else:
                                                if position <= 0.034025:
                                                    if velocity <= 0.00408:
                                                        if velocity <= -0.00693:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 0  # push_left
                                                    else:
                                                        return 0  # push_left
                                                else:
                                                    if velocity <= -0.00292:
                                                        return exact_policy(obs)
                                                    else:
                                                        if velocity <= 0.00479:
                                                            if position <= 0.047712500000000005:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return exact_policy(obs)
                                        else:
                                            if velocity <= 0.0142:
                                                if position <= 0.0353:
                                                    if position <= -0.0295:
                                                        if velocity <= 0.0116:
                                                            return 0  # push_left
                                                        else:
                                                            return exact_policy(obs)
                                                    else:
                                                        if velocity <= 0.0124:
                                                            if velocity <= 0.0105:
                                                                if position <= 0.0129:
                                                                    if position <= -0.008299999999999998:
                                                                        return 0  # push_left
                                                                    else:
                                                                        return exact_policy(obs)
                                                                else:
                                                                    return exact_policy(obs)
                                                            else:
                                                                if position <= 0.0029:
                                                                    return exact_policy(obs)
                                                                else:
                                                                    return 2  # push_right
                                                        else:
                                                            return 2  # push_right
                                                else:
                                                    return 2  # push_right
                                            else:
                                                if position <= -0.0434:
                                                    if velocity <= 0.0187:
                                                        if position <= -0.0559:
                                                            if position <= -0.11845:
                                                                return exact_policy(obs)
                                                            else:
                                                                if position <= -0.068:
                                                                    if velocity <= 0.018:
                                                                        return exact_policy(obs)
                                                                    else:
                                                                        return 2  # push_right
                                                                else:
                                                                    if velocity <= 0.01645:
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
                                if velocity <= 0.0217:
                                    if velocity <= -0.000692:
                                        if velocity <= -0.00594:
                                            if velocity <= -0.00848:
                                                if velocity <= -0.00919:
                                                    if position <= 0.128:
                                                        if velocity <= -0.010545:
                                                            return 2  # push_right
                                                        else:
                                                            return exact_policy(obs)
                                                    else:
                                                        return exact_policy(obs)
                                                else:
                                                    return 0  # push_left
                                            else:
                                                return 0  # push_left
                                        else:
                                            if velocity <= -0.003316:
                                                if velocity <= -0.004628:
                                                    if position <= 0.128:
                                                        return 0  # push_left
                                                    else:
                                                        if velocity <= -0.00577:
                                                            return 0  # push_left
                                                        else:
                                                            return exact_policy(obs)
                                                else:
                                                    if position <= 0.154:
                                                        if position <= 0.141:
                                                            if position <= 0.0907:
                                                                return exact_policy(obs)
                                                            else:
                                                                if velocity <= -0.003972:
                                                                    return exact_policy(obs)
                                                                else:
                                                                    return 2  # push_right
                                                        else:
                                                            return 2  # push_right
                                                    else:
                                                        return 2  # push_right
                                            else:
                                                if position <= 0.151:
                                                    if position <= 0.0956:
                                                        if position <= 0.0785:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                                    else:
                                                        return 2  # push_right
                                                else:
                                                    return 2  # push_right
                                    else:
                                        if velocity <= 0.00494:
                                            if position <= 0.15:
                                                if position <= 0.0972:
                                                    if position <= 0.0793:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 2  # push_right
                                                else:
                                                    return 2  # push_right
                                            else:
                                                return 2  # push_right
                                        else:
                                            if velocity <= 0.0174:
                                                if position <= 0.0942:
                                                    if velocity <= 0.00828:
                                                        if position <= 0.0864:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                                    else:
                                                        return 2  # push_right
                                                else:
                                                    return 2  # push_right
                                            else:
                                                if position <= 0.132:
                                                    if velocity <= 0.019549999999999998:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 2  # push_right
                                                else:
                                                    return 2  # push_right
                                else:
                                    return 2  # push_right
                    else:
                        if velocity <= 0.0119:
                            if velocity <= 0.00935:
                                if position <= 0.342:
                                    if velocity <= 0.00441:
                                        if velocity <= -0.00437:
                                            if velocity <= -0.00526:
                                                if velocity <= -0.00958:
                                                    return 0  # push_left
                                                else:
                                                    if velocity <= -0.00631:
                                                        return 0  # push_left
                                                    else:
                                                        return exact_policy(obs)
                                            else:
                                                return 2  # push_right
                                        else:
                                            return 2  # push_right
                                    else:
                                        return 2  # push_right
                                else:
                                    if velocity <= -0.001275:
                                        if velocity <= -0.0021:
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
