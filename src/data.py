"""Load ABIDE I AAL connectivity features and phenotype metadata with local caching."""

from pathlib import Path
import numpy as np
from nilearn import datasets
from nilearn.connectome import ConnectivityMeasure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "abide_aal_corr.npz"


def load_abide_aal(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    data_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Load ABIDE I (CPAC, AAL-116) upper-triangle correlation features and metadata.

    Returns a dictionary of NumPy arrays aligned by `subject_id`:
      - X: (N, 6670) float32 upper-triangle Pearson correlations across 116 AAL ROIs
      - y: (N,) int64 binary diagnosis labels (1 = ASD, 0 = Control)
      - site: (N,) str imaging site ID (SITE_ID)
      - age: (N,) float32 age at scan (AGE_AT_SCAN)
      - sex: (N,) int64 sex code from ABIDE phenotypic table (SEX)
      - subject_id: (N,) int64 unique subject identifier (SUB_ID)
    """
    resolved_cache_path = Path(cache_path)
    if not resolved_cache_path.is_absolute():
        resolved_cache_path = PROJECT_ROOT / resolved_cache_path

    # Reuse the cached .npz file so the 1,035 correlation matrices are computed only once.
    if resolved_cache_path.exists():
        with np.load(resolved_cache_path, allow_pickle=False) as cached_bundle:
            return {key: cached_bundle[key] for key in cached_bundle.files}

    # quality_checked=False keeps all 1,035 preprocessed subjects to match the base paper.
    abide_dataset = datasets.fetch_abide_pcp(
        derivatives=["rois_aal"],
        pipeline="cpac",
        quality_checked=False,
        data_dir=str(data_dir) if data_dir else None,
        verbose=0,
    )
    phenotype_table = abide_dataset.phenotypic.reset_index(drop=True)
    assert len(abide_dataset.rois_aal) == len(phenotype_table), (
        "Mismatch between ROI time series count and phenotype rows"
    )
    assert phenotype_table["SUB_ID"].is_unique, "Duplicate SUB_ID found in phenotype table"
    assert set(phenotype_table["DX_GROUP"].unique()) == {1, 2}, (
        f"Unexpected DX_GROUP values: {phenotype_table['DX_GROUP'].unique()}"
    )

    # Sort deterministically by SUB_ID so time series and metadata stay paired by subject.
    sort_order_by_subject_id = np.argsort(phenotype_table["SUB_ID"].to_numpy(dtype=np.int64))
    phenotype_table = phenotype_table.iloc[sort_order_by_subject_id].reset_index(drop=True)
    aligned_time_series = [abide_dataset.rois_aal[idx] for idx in sort_order_by_subject_id]

    # ConnectivityMeasure computes each subject's 116x116 correlation matrix independently
    # (no cross-subject statistics, so zero leakage between subjects).
    correlation_matrices = ConnectivityMeasure(kind="correlation").fit_transform(aligned_time_series)

    # Keep only the strict upper triangle (k=1 skips diagonal self-correlations and symmetric duplicates):
    # 116 * 115 / 2 = 6,670 unique ROI-to-ROI connections per subject.
    num_rois = correlation_matrices.shape[1]
    upper_tri_rows, upper_tri_cols = np.triu_indices(num_rois, k=1)
    connectivity_features = correlation_matrices[:, upper_tri_rows, upper_tri_cols].astype(np.float32)
    assert not np.isnan(connectivity_features).any(), "NaNs found in connectivity matrix"

    # Recode ABIDE's DX_GROUP (1=ASD, 2=Control) to standard binary labels (1=ASD, 0=Control).
    asd_labels = (phenotype_table["DX_GROUP"].to_numpy() == 1).astype(np.int64)

    dataset_bundle = {
        "X": connectivity_features,
        "y": asd_labels,
        "site": phenotype_table["SITE_ID"].to_numpy(dtype=str),
        "age": phenotype_table["AGE_AT_SCAN"].to_numpy(dtype=np.float32),
        "sex": phenotype_table["SEX"].to_numpy(dtype=np.int64),
        "subject_id": phenotype_table["SUB_ID"].to_numpy(dtype=np.int64),
    }

    resolved_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(resolved_cache_path, **dataset_bundle)
    return dataset_bundle
