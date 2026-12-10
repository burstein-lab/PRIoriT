# fmt: off
class ProfileGroupsConfig:
    relaxase_to_mobility: dict[str, str] = {
        "relaxase.MobB": "MobB", "relaxase.MobC": "MobC", "relaxase.MobF": "MobF", "relaxase.MobH": "MobH",
        "relaxase.MobP1": "MobP1", "relaxase.MobP2": "MobP2", "relaxase.MobP3": "MobP3", "relaxase.MobQ": "MobQ",
        "relaxase.MobT": "MobT", "relaxase.MobV": "MobV", "relaxase.MobM": "MobM", "PF03389.14": "MobQ",
        "PF05713.10": "MobC", "PF03432.13": "MobP1", "PF02486.18": "MobT", "PF07057.10": "MobF", "PF07514.10": "MobH",
        "PF08751.10": "MobF", "PF01076.18": "MobV", "T4SS_MOBB": "MobB", "T4SS_MOBC": "MobC", "profile_MOBF": "MobF",
        "T4SS_MOBH": "MobH", "T4SS_MOBP1": "MobP1", "T4SS_MOBP2": "MobP2", "T4SS_MOBP3": "MobP3", "T4SS_MOBQ": "MobQ",
        "profile_MOBT": "MobT", "T4SS_MOBV": "MobV", "profile_MOBM": "MobM", "MOBB": "MobB", "MOBC": "MobC",
        "MOBF": "MobF", "MOBH": "MobH", "MOBP1": "MobP1", "MOBP2": "MobP2", "MOBP3": "MobP3", "MOBQ": "MobQ",
        "MOBT": "MobT", "MOBV": "MobV",
    }
    tram: list[str] = ["TraM", "Relaxosome protein TraM"]
    t4cp: list[str] = ["t4cp1", "t4cp2", "tcpA"]
    t4ss: list[str] = ["virb4", "I_traU"]
    t4ss_aux: list[str] = [
        "B_traE", "B_traF", "B_traH", "B_traI", "B_traJ", "B_traK", "B_traL", "B_traM", "B_traN", "B_traO", "B_traP",
        "B_traQ", "C_alr7204", "C_alr7205", "C_alr7207", "C_alr7208", "C_alr7209", "C_alr7210", "C_alr7211",
        "C_alr7212", "F_traB", "F_traE", "F_traF", "F_traG", "F_traH", "F_traK", "F_traL", "F_traN", "F_traU",
        "F_traV", "F_traW", "F_trbC", "FA_orf13", "FA_orf14", "FA_orf15", "FA_orf17a", "FA_orf17b", "FA_orf19",
        "FA_orf23", "FATA_cd411", "FATA_cd419_1", "FATA_cd419a", "FATA_cd419b", "FATA_cd424", "FATA_gbs1346",
        "FATA_gbs1347", "FATA_gbs1350", "FATA_gbs1354", "FATA_gbs1365", "FATA_gbs1369", "FATA_prgB", "FATA_prgC",
        "FATA_prgF", "FATA_prgHa", "FATA_prgHb", "FATA_prgIa", "FATA_prgIb", "FATA_prgIc", "FATA_prgK", "FATA_prgL",
        "FATA_trsC", "FATA_trsD", "FATA_trsF", "FATA_trsG", "FATA_trsJ", "FATA_trsL", "G_tfc10", "G_tfc11", "G_tfc12",
        "G_tfc13", "G_tfc14", "G_tfc15", "G_tfc17", "G_tfc18", "G_tfc19", "G_tfc22", "G_tfc23", "G_tfc24", "G_tfc2",
        "G_tfc3", "G_tfc5", "G_tfc7", "G_tfc8", "G_tfc9", "I_traE", "I_traI", "I_traK", "I_traL", "I_traM", "I_traN",
        "I_traO", "I_traP", "I_traQ", "I_traR", "I_traT", "I_traV", "I_traW", "I_traY", "I_trbA", "I_trbB", "T_virB10",
        "T_virB11", "T_virB1", "T_virB2", "T_virB3", "T_virB5", "T_virB6", "T_virB8", "T_virB9",
    ]
    relaxase_aux: list[str] = [
        "PF13814.5", "DNA relaxase MbeA", "Relaxosome protein TraY", "Mobilization protein A",
        "Mobilization protein MbeC", "Multifunctional conjugation protein TraI",
    ]
    t6ss: list[str] = [
        "Type VII secretion system extracellular protein A", "Type VII secretion system extracellular protein B",
        "Type VII secretion system extracellular protein C", "Type VII secretion system extracellular protein D",
    ]
    anti_defense: list[str] = [
        "abc1", "abc2", "aca1", "aca10", "aca11", "aca12", "aca13", "aca2", "aca3", "aca4", "aca5", "aca6", "aca7",
        "aca8", "aca9", "acb1", "acb2", "acria1", "acric1", "acric10", "acric11", "acric3", "acric4", "acric5",
        "acric6", "acric7", "acric8", "acric9", "acrid1", "acrie1", "acrie2", "acrie3", "acrie4-if7", "acrie4",
        "acrie5", "acrie6", "acrie7", "acrie8", "acrie9", "acrif1", "acrif10", "acrif11", "acrif12", "acrif13",
        "acrif14", "acrif15", "acrif16", "acrif17", "acrif18", "acrif19", "acrif2", "acrif20", "acrif21", "acrif22",
        "acrif23", "acrif24", "acrif2_c2", "acrif3", "acrif4", "acrif5", "acrif6", "acrif7", "acrif8", "acrif9",
        "acriia1", "acriia10", "acriia11", "acriia12", "acriia13", "acriia14", "acriia15", "acriia16", "acriia17",
        "acriia18", "acriia19", "acriia2", "acriia20", "acriia21", "acriia22", "acriia23", "acriia24", "acriia25",
        "acriia26", "acriia27", "acriia28", "acriia29", "acriia3", "acriia30", "acriia31", "acriia32", "acriia4",
        "acriia5", "acriia6", "acriia7", "acriia8", "acriia9", "acriic1", "acriic2", "acriic3", "acriic4", "acriic5",
        "acriic6", "acriii-1", "acriii1", "acriiib1", "acriiib2", "acrva1", "acrva2", "acrva3", "acrva4", "acrva5",
        "acrvia1lse", "acrvib1", "acrx", "adfa", "adnd_p0020", "adnd_p0021", "alt", "apyc1", "arda", "ardb", "ardc",
        "ardk", "ardr", "ardu", "arn", "atd1", "dam", "dara", "darb", "ddra", "ddrb", "dmd", "dsad1", "gad1", "gad2",
        "gam", "gnarl1", "gnarl2", "gnarl3", "gp4.5", "gp5.9", "had1", "hdf", "hia5", "hin1523", "ip1", "ipi", "ipii",
        "klca", "lar", "mom", "narp1_adps", "narp1_namat", "narp2_nampt", "narp2_nmnat", "nma1821", "ntase", "ocr",
        "orba", "orf126", "orf148", "psia", "psib", "racc", "rad", "ral", "rexb", "samase", "stp", "tad1", "tad2",
        "tifa", "ugi", "ulx", "vcrx089", "vcrx090", "vcrx091", "vcrx092", "vcrx093",
    ]

# fmt: on
