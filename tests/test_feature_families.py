"""Intensity-free CellProfiler column selection (issue #4, plan 2)."""
import pytest

from prot_loc_benchmark.classification.feature_families import (
    drop_intensity, is_intensity_magnitude, variant_channels,
)

DROPPED = [
    "Cells_Intensity_MeanIntensity_GFP", "Cytoplasm_Intensity_MedianIntensity_DNA",
    "Nuclei_Intensity_IntegratedIntensity_AGP", "Nuclei_Intensity_MinIntensity_GFP",
    "Cytoplasm_Intensity_MaxIntensity_Mito", "Cytoplasm_Intensity_LowerQuartileIntensity_GFP",
    "Cells_Intensity_UpperQuartileIntensity_DNA", "Cells_Intensity_MaxIntensityEdge_GFP",
    "Cytoplasm_Intensity_StdIntensityEdge_GFP", "Nuclei_Intensity_StdIntensity_AGP",
    "Cytoplasm_Intensity_MADIntensity_AGP", "Cells_Location_MaxIntensity_Y_GFP",
    "Cytoplasm_Location_CenterMassIntensity_X_Mito",
]
KEPT = [
    "Cells_Intensity_MassDisplacement_GFP", "Nuclei_Correlation_Correlation_DNA_GFP",
    "Cells_Correlation_Manders_GFP_Mito", "Cells_RadialDistribution_FracAtD_GFP_1of4",
    "Cytoplasm_RadialDistribution_RadialCV_GFP_3of4", "Nuclei_Texture_SumAverage_GFP_3_00_256",
    "Cytoplasm_Granularity_1_GFP", "Nuclei_AreaShape_Solidity", "Nuclei_ObjectSkeleton_TotalObjectSkeletonLength_x",
    "Nuclei_Location_Center_X",
]


@pytest.mark.parametrize("name", DROPPED)
def test_intensity_magnitude_dropped(name):
    assert is_intensity_magnitude(name)


@pytest.mark.parametrize("name", KEPT)
def test_non_magnitude_kept(name):
    assert not is_intensity_magnitude(name)


def test_variants_and_order():
    columns = ["Cells_Intensity_MeanIntensity_DNA", "Cells_Intensity_MeanIntensity_GFP",
               "Cells_Texture_Contrast_GFP_3_00_256", "Cells_Intensity_MassDisplacement_GFP"]
    assert drop_intensity(columns, gfp_only=False) == columns[2:]
    assert drop_intensity(columns, gfp_only=True) == [columns[0], columns[2], columns[3]]
    channels = {"GFP": columns[1:], "ALL": columns}
    a = variant_channels(channels, ["GFP", "ALL"], gfp_only=False)
    b = variant_channels(channels, ["GFP", "ALL"], gfp_only=True)
    assert a["GFP"] == b["GFP"] == columns[2:]
    assert a["ALL"] == columns[2:] and b["ALL"] == [columns[0], *columns[2:]]


def test_empty_channel_rejected():
    with pytest.raises(ValueError):
        variant_channels({"GFP": ["Cells_Intensity_MeanIntensity_GFP"]}, ["GFP"], gfp_only=True)
