# Core unit system:
# - distances in centimeters
# - momentum in GeV
# - magnetic field in Tesla

# Campo magnetico padrao para ROOT ATLAS/Open Data no solenoide central (Tesla).
B_FIELD_T = 2.0

# Common conversions
MEV_TO_GEV = 1.0  # mantido por compatibilidade; a escala real e inferida no leitor ROOT
M_TO_CM = 100.0

# Geometria cilindrica visual simplificada (cm), mantida sem redesenhar o detector:
# comprimento total ~ 2100 cm e diametro externo ~ 1500 cm.

TRACKER_RADIUS_CM = 125.0
TRACKER_HALF_Z_CM = 290.0

ECAL_RADIUS_CM = 185.0
ECAL_HALF_Z_CM = 350.0

HCAL_RADIUS_CM = 300.0
HCAL_HALF_Z_CM = 430.0

# Mantido por compatibilidade com codigo legado.
CALO_RADIUS_CM = HCAL_RADIUS_CM
CALO_HALF_Z_CM = HCAL_HALF_Z_CM

MUON_RADIUS_CM = 730.0
MUON_HALF_Z_CM = 1050.0

# Visualization defaults in cm
BEAM_Z_CM = 900.0
MIN_AXIS_LIMIT_CM = 800.0
AXIS_PADDING = 1.15

# Baseline trajectory lengths in cm
PHOTON_LENGTH_CM = 500.0
JET_LENGTH_CM = 520.0
MET_SCALE_CM_PER_GEV = 4.0
