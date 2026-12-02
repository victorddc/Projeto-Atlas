import math

ATLAS_BRANCH_SIGNATURE = {
    "lep_n", "lep_pt", "lep_eta", "lep_phi", "lep_charge", "lep_type",
    "met", "met_phi", "met_mpx", "met_mpy",
    "truth_elec_pt", "truth_muon_pt", "truth_photon_pt", "truth_tau_pt",
}

DEFAULT_PROFILE = {
    "name": "generic_lhc_simplified",
    "display_name": "Detector LHC simplificado",
    "beam_axis": "z",
    "b_field_t": 2.0,
    "pt_scale_to_gev": 1.0,
    "length_unit": "cm",
    "notes": [
        "Trajetorias exibidas sao extrapolacoes cinematicas a partir de pT, eta, phi e carga.",
        "Este formato ROOT nao contem hits por sensor/camada do detector."
    ],
}

ATLAS_OPEN_DATA_PROFILE = {
    **DEFAULT_PROFILE,
    "name": "atlas_open_data_13tev",
    "display_name": "ATLAS Open Data 13 TeV - visualizacao simplificada",
    "b_field_t": 2.0,
    "pt_scale_to_gev": 1.0,
}


def detect_detector_profile(branches):
    branches = set(branches or [])
    score = len(ATLAS_BRANCH_SIGNATURE.intersection(branches))
    if score >= 8 or {"met_mpx", "met_mpy", "lep_isTrigMatched"}.intersection(branches):
        return dict(ATLAS_OPEN_DATA_PROFILE)
    return dict(DEFAULT_PROFILE)


def infer_pt_scale_to_gev(sample_values, default=1.0):
    """Infer a conservative momentum scale.

    ATLAS educational ROOTs often store pT in GeV in recent releases, while older
    ntuples may store MeV. If the typical nonzero value is huge, use MeV->GeV.
    """
    values = []
    for value in sample_values or []:
        if isinstance(value, (list, tuple)):
            values.extend([float(v) for v in value if _is_finite(v) and float(v) > 0])
        elif _is_finite(value) and float(value) > 0:
            values.append(float(value))
    if not values:
        return default
    values.sort()
    median = values[len(values)//2]
    return 0.001 if median > 1000.0 else 1.0


def _is_finite(value):
    try:
        return math.isfinite(float(value))
    except Exception:
        return False
