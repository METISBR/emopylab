"""Additional catalog entries. Import only the module requested by the caller."""

from __future__ import annotations

_FAMILIES = {
    "problems.many.dtlz": (
        "DTLZ8", "DTLZ9", "IDTLZ1", "IDTLZ2", "SDTLZ1", "SDTLZ2", "DC1_DTLZ1", "DC1_DTLZ3",
        "DC2_DTLZ1", "DC2_DTLZ3", "DC3_DTLZ1", "DC3_DTLZ3",
    ),
    "problems.many.glsmop": (
        "GLSMOP1", "GLSMOP2", "GLSMOP3", "GLSMOP4", "GLSMOP5", "GLSMOP6", "GLSMOP7", "GLSMOP8",
        "GLSMOP9",
    ),
    "problems.many.inverted": (
        "IDTLZ3", "IDTLZ4", "MinusDTLZ1", "MinusDTLZ2", "MinusDTLZ3", "MinusDTLZ4", "MinusDTLZ5",
        "MinusDTLZ6", "MinusDTLZ7", "MinusIDTLZ1", "MinusIDTLZ2", "MinusIDTLZ3", "MinusIDTLZ4",
        "MinusWFG1", "MinusWFG2", "MinusWFG3", "MinusWFG4", "MinusWFG5", "MinusWFG6", "MinusWFG7",
        "MinusWFG8", "MinusWFG9",
    ),
    "problems.many.lsmop": (
        "LSMOP1", "LSMOP2", "LSMOP3", "LSMOP4", "LSMOP5", "LSMOP6", "LSMOP7", "LSMOP8", "LSMOP9",
    ),
    "problems.many.maopp": (
        "MaOPP_real", "MaOPP_binary",
    ),
    "problems.many.zcat": (
        "ZCAT1", "ZCAT2", "ZCAT3", "ZCAT4", "ZCAT5", "ZCAT6", "ZCAT7", "ZCAT8", "ZCAT9", "ZCAT10",
        "ZCAT11", "ZCAT12", "ZCAT13", "ZCAT14", "ZCAT15", "ZCAT16", "ZCAT17", "ZCAT18", "ZCAT19",
        "ZCAT20",
    ),
    "problems.multi.bt": (
        "BT1", "BT2", "BT3", "BT4", "BT5", "BT6", "BT7", "BT8", "BT9",
    ),
    "problems.multi.cf": (
        "CF1", "CF2", "CF3", "CF4", "CF5", "CF6", "CF7", "CF8", "CF9", "CF10",
    ),
    "problems.multi.dascmop": (
        "DASCMOP1", "DASCMOP2", "DASCMOP3", "DASCMOP4", "DASCMOP5", "DASCMOP6", "DASCMOP7", "DASCMOP8",
        "DASCMOP9",
    ),
    "problems.multi.doc": (
        "DOC1", "DOC2", "DOC3", "DOC4", "DOC5", "DOC6", "DOC7", "DOC8", "DOC9",
    ),
    "problems.multi.dsmop": (
        "DSMOP1", "DSMOP2", "DSMOP3", "DSMOP4", "DSMOP5", "DSMOP6", "DSMOP7", "DSMOP8", "DSMOP9",
        "DSMOP10", "DSMOP11", "DSMOP12",
    ),
    "problems.multi.fcp": (
        "FCP1", "FCP2", "FCP3", "FCP4", "FCP5",
    ),
    "problems.multi.fda": (
        "FDA1", "FDA2", "FDA3", "FDA4", "FDA5",
    ),
    "problems.multi.hyl": (
        "HYL1", "HYL2", "HYL3", "HYL4", "HYL5",
    ),
    "problems.multi.immoea": (
        "IMMOEA_F1", "IMMOEA_F2", "IMMOEA_F3", "IMMOEA_F4", "IMMOEA_F5", "IMMOEA_F6", "IMMOEA_F7",
        "IMMOEA_F8", "IMMOEA_F9", "IMMOEA_F10",
    ),
    "problems.multi.lircmop": (
        "LIRCMOP1", "LIRCMOP2", "LIRCMOP3", "LIRCMOP4", "LIRCMOP5", "LIRCMOP6", "LIRCMOP7", "LIRCMOP8",
        "LIRCMOP9", "LIRCMOP10", "LIRCMOP11", "LIRCMOP12", "LIRCMOP13", "LIRCMOP14",
    ),
    "problems.multi.lrmop": (
        "LRMOP1", "LRMOP2", "LRMOP3", "LRMOP4", "LRMOP5", "LRMOP6",
    ),
    "problems.multi.lscm": (
        "LSCM1", "LSCM2", "LSCM3", "LSCM4", "LSCM5", "LSCM6", "LSCM7", "LSCM8", "LSCM9", "LSCM10",
        "LSCM11", "LSCM12",
    ),
    "problems.multi.lsmmop": (
        "MMOP_NS1", "MMOP_NS2", "MMOP_MS1", "MMOP_MS2", "MMOP_HS1", "MMOP_HS2", "MMOP_LS1", "MMOP_LS2",
    ),
    "problems.multi.mmf": (
        "MMF1", "MMF2", "MMF3", "MMF4", "MMF5", "MMF6", "MMF7", "MMF8",
    ),
    "problems.multi.mmmop": (
        "MMMOP1", "MMMOP2", "MMMOP3", "MMMOP4", "MMMOP5", "MMMOP6",
    ),
    "problems.multi.moeadde": (
        "MOEADDE_F1", "MOEADDE_F2", "MOEADDE_F3", "MOEADDE_F4", "MOEADDE_F5", "MOEADDE_F6",
        "MOEADDE_F7", "MOEADDE_F8", "MOEADDE_F9",
    ),
    "problems.multi.moeadm2m": (
        "MOEADM2M_F1", "MOEADM2M_F2", "MOEADM2M_F3", "MOEADM2M_F4", "MOEADM2M_F5", "MOEADM2M_F6",
        "MOEADM2M_F7",
    ),
    "problems.multi.multitasking_mops": (
        "Instance1", "Instance2",
    ),
    "problems.multi.mw": (
        "MW1", "MW2", "MW3", "MW4", "MW5", "MW6", "MW7", "MW8", "MW9", "MW10", "MW11", "MW12", "MW13",
        "MW14",
    ),
    "problems.multi.realworld_mops": (
        "MLDMP", "MPDMP", "MOKP", "MONRP", "MOTSP", "mQAP",
    ),
    "problems.multi.rmmeda": (
        "RMMEDA_F1", "RMMEDA_F2", "RMMEDA_F3", "RMMEDA_F4", "RMMEDA_F5", "RMMEDA_F6", "RMMEDA_F7",
        "RMMEDA_F8", "RMMEDA_F9", "RMMEDA_F10",
    ),
    "problems.multi.rwmop": (
        "RWMOP1", "RWMOP2", "RWMOP3", "RWMOP4", "RWMOP5", "RWMOP6", "RWMOP7", "RWMOP8", "RWMOP9",
        "RWMOP10", "RWMOP11", "RWMOP12", "RWMOP13", "RWMOP14", "RWMOP15", "RWMOP16", "RWMOP17",
        "RWMOP18", "RWMOP19", "RWMOP20", "RWMOP21", "RWMOP22", "RWMOP23", "RWMOP24", "RWMOP25",
        "RWMOP26", "RWMOP27", "RWMOP28", "RWMOP29", "RWMOP30", "RWMOP31", "RWMOP32", "RWMOP33",
        "RWMOP34", "RWMOP35", "RWMOP36", "RWMOP37", "RWMOP38", "RWMOP39", "RWMOP40", "RWMOP41",
        "RWMOP42", "RWMOP43", "RWMOP44", "RWMOP45", "RWMOP46", "RWMOP47", "RWMOP48", "RWMOP49",
        "RWMOP50",
    ),
    "problems.multi.scmop": (
        "SCMOP1", "SCMOP2", "SCMOP3", "SCMOP4", "SCMOP5", "SCMOP6", "SCMOP7", "SCMOP8",
    ),
    "problems.multi.sdc": (
        "SDC1", "SDC2", "SDC3", "SDC4", "SDC5", "SDC6", "SDC7", "SDC8", "SDC9", "SDC10", "SDC11",
        "SDC12", "SDC13", "SDC14", "SDC15",
    ),
    "problems.multi.smd": (
        "SMD1", "SMD2", "SMD3", "SMD4", "SMD5", "SMD6", "SMD7", "SMD8", "SMD9", "SMD10", "SMD11",
        "SMD12",
    ),
    "problems.multi.smmop": (
        "SMMOP1", "SMMOP2", "SMMOP3", "SMMOP4", "SMMOP5", "SMMOP6", "SMMOP7", "SMMOP8",
    ),
    "problems.multi.smop": (
        "SMOP1", "SMOP2", "SMOP3", "SMOP4", "SMOP5", "SMOP6", "SMOP7", "SMOP8",
    ),
    "problems.multi.sparse_realworld_mops": (
        "Sparse_CD", "Sparse_CN", "Sparse_FS", "Sparse_IS", "Sparse_KP", "Sparse_NN", "Sparse_PM",
        "Sparse_PO", "Sparse_SR",
    ),
    "problems.multi.tp": (
        "TP1", "TP2", "TP3", "TP4", "TP5", "TP6", "TP7", "TP8", "TP9", "TP10",
    ),
    "problems.multi.vnt": (
        "VNT1", "VNT2", "VNT3", "VNT4",
    ),
    "problems.multi.zxh_cf": (
        "ZXH_CF1", "ZXH_CF2", "ZXH_CF3", "ZXH_CF4", "ZXH_CF5", "ZXH_CF6", "ZXH_CF7", "ZXH_CF8",
        "ZXH_CF9", "ZXH_CF10", "ZXH_CF11", "ZXH_CF12", "ZXH_CF13", "ZXH_CF14", "ZXH_CF15", "ZXH_CF16",
    ),
    "problems.single.bbob": (
        "BBOB_F1", "BBOB_F2", "BBOB_F3", "BBOB_F4", "BBOB_F5", "BBOB_F6", "BBOB_F7", "BBOB_F8",
        "BBOB_F9", "BBOB_F10", "BBOB_F11", "BBOB_F12", "BBOB_F13", "BBOB_F14", "BBOB_F15", "BBOB_F16",
        "BBOB_F17", "BBOB_F18", "BBOB_F19", "BBOB_F20", "BBOB_F21", "BBOB_F22", "BBOB_F23", "BBOB_F24",
    ),
    "problems.single.cec_constrained": (
        "CEC2010_F1", "CEC2010_F2", "CEC2010_F3", "CEC2010_F4", "CEC2010_F5", "CEC2010_F6",
        "CEC2010_F7", "CEC2010_F8", "CEC2010_F9", "CEC2010_F10", "CEC2010_F11", "CEC2010_F12",
        "CEC2010_F13", "CEC2010_F14", "CEC2010_F15", "CEC2010_F16", "CEC2010_F17", "CEC2010_F18",
        "CEC2017_F1", "CEC2017_F2", "CEC2017_F3", "CEC2017_F4", "CEC2017_F5", "CEC2017_F6",
        "CEC2017_F7", "CEC2017_F8", "CEC2017_F9", "CEC2017_F10", "CEC2017_F11", "CEC2017_F12",
        "CEC2017_F13", "CEC2017_F14", "CEC2017_F15", "CEC2017_F16", "CEC2017_F17", "CEC2017_F18",
        "CEC2017_F19", "CEC2017_F20", "CEC2017_F21", "CEC2017_F22", "CEC2017_F23", "CEC2017_F24",
        "CEC2017_F25", "CEC2017_F26", "CEC2017_F27", "CEC2017_F28",
    ),
    "problems.single.cec2008": (
        "CEC2008_F1", "CEC2008_F2", "CEC2008_F3", "CEC2008_F4", "CEC2008_F5", "CEC2008_F6",
        "CEC2008_F7",
    ),
    "problems.single.cec2013": (
        "CEC2013_F1", "CEC2013_F2", "CEC2013_F3", "CEC2013_F4", "CEC2013_F5", "CEC2013_F6",
        "CEC2013_F7", "CEC2013_F8", "CEC2013_F9", "CEC2013_F10", "CEC2013_F11", "CEC2013_F12",
        "CEC2013_F13", "CEC2013_F14", "CEC2013_F15",
    ),
    "problems.single.cec2020": (
        "CEC2020_F1", "CEC2020_F2", "CEC2020_F3", "CEC2020_F4", "CEC2020_F5", "CEC2020_F6",
        "CEC2020_F7", "CEC2020_F8", "CEC2020_F9", "CEC2020_F10",
    ),
    "problems.single.multitasking_sops": (
        "CI_HS", "CI_LS", "CI_MS", "NI_HS", "NI_MS",
    ),
    "problems.single.realworld_sops": (
        "CommunityDetection", "KP", "MaxCut", "TSP",
    ),
    "problems.single.simple_sops": (
        "SOP_F1", "SOP_F2", "SOP_F3", "SOP_F4", "SOP_F5", "SOP_F6", "SOP_F7", "SOP_F8", "SOP_F9",
        "SOP_F10", "SOP_F11", "SOP_F12", "SOP_F13", "SOP_F14", "SOP_F15", "SOP_F16", "SOP_F17",
        "SOP_F18", "SOP_F19", "SOP_F20", "SOP_F21", "SOP_F22", "SOP_F23",
    ),
}

CATALOG = {
    name.lower(): (module, name)
    for module, names in _FAMILIES.items()
    for name in names
}
