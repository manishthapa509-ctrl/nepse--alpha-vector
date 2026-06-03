NEPSE_STOCKS = {
    "Commercial Banks": [
        "ADBL", "CBL", "CZBIL", "EBL", "GBIME", "HBL", "KBL", "LBBL",
        "MBL", "NABIL", "NBL", "NBBL", "NICA", "NIMB", "NMB", "PCBL",
        "PRVU", "SANIMA", "SBI", "SRBL", "SCB", "SBL", "CCBL", "BOKL",
        "MEGA", "NCCB", "MLBL", "JBNL", "SHINE", "KUMARI", "GIME2",
        "KRBL", "SKBBL", "SWBBL", "MBLB",
    ],
    "Development Banks": [
        "CORBL", "EDBL", "GBBL", "GRDBL", "JBBL", "KBBL",
        "MNBBL", "MPBL", "MSBBL", "NABBC", "NESDO", "NGBL",
        "SADBL", "SAPDBL", "SBBL", "SINDU", "SMFDB", "SMFBS",
        "SSBL", "CBBL", "LBBL", "MLBBL",
    ],
    "Finance Companies": [
        "BFC", "CFCL", "GMFIL", "GFCL", "ICFC", "JANAKI", "JFL",
        "MFIL", "MPFL", "NFS", "NFCL", "PROFL", "RLFL", "SFCL",
        "SIFC", "UFL", "GUFL", "MKLB",
    ],
    "Microfinance": [
        "CBBL", "CLBSL", "CYCL", "DDBL", "FMDBL", "FOWAD",
        "GBLBS", "GILB", "GLBSL", "GMFBS", "JSLBB", "KMCDB", "LLBS",
        "MADU", "MERO", "MLBSL", "MLBS", "MSLB",
        "NICLBSL", "NLBSL", "NMFBS", "NMBMF", "NRDBL", "NSLB", "NUBL",
        "RMDC", "RSDC", "SAMAJ", "SDBL", "SLBBL", "SLBS", "SMATA",
        "SMBSL", "SPDBL", "SRMBL", "SWMF", "USLB", "CBSL",
    ],
    "Life Insurance": [
        "ALICL", "ANLICL", "CLI", "GLI", "JLIC", "LICN", "LICI",
        "LLICL", "NLIC", "NLICL", "PLI", "PMLI", "RLIC", "RMLI",
        "SALICL", "SRLI", "ULICL", "SJLIC",
    ],
    "Non-Life Insurance": [
        "AIL", "CICL", "GDIL", "GIC", "GILC", "HGI", "IGI",
        "NLG", "PICL", "PRIC", "PRIN", "RBCL", "SGIC", "SIC",
        "SICL", "SIIL", "SLICL", "SPIL", "SUI", "SURYA", "UAIL",
    ],
    "Hydropower": [
        "AHPC", "AKPL", "API", "BARUN", "BEDC", "BHDC", "BPCL",
        "DHPL", "DORDI", "GHL", "HDHPC", "HHPL", "HHL", "HIDCL",
        "HPPL", "HURJA", "JANH", "JOSHI", "KKHC", "KPCL", "LEC",
        "MBJC", "MCHL", "MHNL", "MKJC", "MMKJL", "MHL", "NHPC",
        "NKHL", "NLHL", "NPCBL", "PPCL", "RADHI", "RFPL", "RHPL",
        "RHGCL", "RUCBL", "RRHPL", "SAHAS", "SHEL", "SHL", "SHPC",
        "SJCL", "SKJBN", "SNPIL", "SPDL", "SPHL", "SSHL", "SYNERGY",
        "TPC", "UMHL", "UMRH", "UNHPL", "UPCL", "UPPER", "USHL",
        "NGPL", "CKHL", "NHDL", "HPPL2", "MEHRO", "RURU",
    ],
    "Manufacturing & Processing": [
        "BNT", "BNL", "BSM", "CHL", "GCIL", "HDL", "HNBBC",
        "HRL", "HTIL", "IHL", "JIME", "NBME", "NRM", "NSTE",
        "RUPA", "SBPP", "SFMF", "SHIVAM", "SMJB", "SML", "SRBTL",
        "TRPCL", "UNFL", "VLUCL", "CIMENT", "BSML",
    ],
    "Hotels & Tourism": [
        "CGH", "OHL", "TRHEL", "YATRI", "SHL",
    ],
    "Trading": [
        "BBC", "STC",
    ],
    "Telecom & Others": [
        "CHCL", "CIT", "NIFRA", "NTC", "NWCL", "SHIVM", "SWRPCL",
    ],
    "Mutual Funds": [
        "NIBLSF2", "NIBLPF", "NMBHF1", "NMBSF1", "LEMF",
        "SEF", "CMF1", "SMBF", "GIMES2", "JBMLF", "LSML",
        "NBF2", "NBF3", "PRSF", "NIBLMF2",
    ],
}

ALL_STOCKS = []
STOCK_SECTOR_MAP = {}
for _sector, _tickers in NEPSE_STOCKS.items():
    for _t in _tickers:
        if _t not in STOCK_SECTOR_MAP:
            ALL_STOCKS.append(_t)
            STOCK_SECTOR_MAP[_t] = _sector
