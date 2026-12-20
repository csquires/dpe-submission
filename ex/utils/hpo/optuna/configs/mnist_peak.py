"""mnist peak study grid: 18 peak methods x 4 alpha slices.

read by ex.semisynth.mnist.assemble_winners_perslice for the (method, slice)
pairs, the experiment name and fixed_hp. it sets no campaign budget:
target_trials, the hyperband schedule and the lanes are the StudyConfig
defaults. a campaign on this grid has its own config with the same experiment,
methods, slices and fixed_hp.
"""
from ex.utils.hpo.optuna.study_config import StudyConfig

CONFIG = StudyConfig(
    study_seed=1729,
    experiment="mnist",
    methods=[
        # cls family
        "BDRE_peak",
        "MDRE_peak",
        "MultiHeadTDRE_peak",
        "TriangularMDRE_peak",
        "MultiHeadTriangularTDRE_peak",
        # reg flat
        "TSM_peak",
        "CTSM_peak",
        "VFM_peak",
        "FMDRE_peak",
        "FMDRE_S2_peak",
        # triangular reg
        "TriangularTSM_peak",
        "TriangularCTSM_V1_peak",
        "TriangularCTSM_V2_peak",
        "TriangularCTSM_V3_peak",
        "TriangularVFM_V1_peak",
        "TriangularVFM_V2_peak",
        "TriangularVFM_V3_peak",
        "TriangularFMDRE_peak",
    ],
    slices=[0, 1, 2, 3],
    # StudyConfig requires a walltime; this config submits no campaign.
    walltime_minutes=480,
    fixed_hp={"n_hidden_layers": 5},
)
