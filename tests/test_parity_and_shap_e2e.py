"""End-to-end parity (<1e-5), coherent 5-fold Top-3 SHAP additivity (<2e-5), and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from tissue_classifier.cli import app
from tissue_classifier.config import PipelineConfig, ReferenceData
from tissue_classifier.pipeline import run_pipeline
from tissue_classifier.prediction.explainer import SHAPExplainer, display_values
from tissue_classifier.prediction.fast_shap import build_shap_grouping
from tissue_classifier.prediction.predictor import TissuePredictor
from tissue_classifier.preprocessing.compiler import compile_sample_features
from tissue_classifier.reporting.formatting import classify_feature_modality, format_feature_name, format_feature_value


def test_demo_samples_exact_cached_probability_parity(
    tmp_path: Path,
    demo_dir: Path,
    ref_data: ReferenceData,
    predictor_cache: dict[Path, TissuePredictor],
) -> None:
    """Verify all 6 synthetic demo cases match deterministic reference probs < 1e-5 and predict true class."""
    manifest = pd.read_csv(demo_dir / "demo_manifest.csv")
    assert len(manifest) == 6
    assert int((manifest["split"] == "synthetic_demo").sum()) == 6

    for _, row in manifest.iterrows():
        sid = str(row["sample_id"])
        assert sid.startswith("SYNTH_"), f"Expected synthetic demo ID, got {sid}"
        sv_file = str(row.get("sv_file", "") or "").strip()
        sv_path = (demo_dir / sv_file) if (sv_file and sv_file != "nan") else None

        cfg = PipelineConfig(
            maf_path=demo_dir / str(row["maf_file"]),
            seg_path=demo_dir / str(row["seg_file"]),
            sv_path=sv_path,
            age=float(row["age"]),
            sex=str(row["sex"]),
            genome="hg19",
            output_dir=tmp_path / "parity_runs",
            sample_id=sid,
            compute_shap=False,
            true_tumor_type=str(row["true_tumor_type"]),
        )
        out = run_pipeline(cfg, predictor_cache=predictor_cache, ref=ref_data)
        assert out.status == "CALLABLE"
        assert out.prediction is not None
        labels = out.prediction.labels
        pred_probs = np.array([out.prediction.all_probabilities[c] for c in labels], dtype=float)
        cached_probs = np.array([float(row[f"prob_{c}"]) for c in labels], dtype=float)
        max_diff = float(np.max(np.abs(pred_probs - cached_probs)))
        assert max_diff < 1e-5, f"Parity failed for {sid}: max_diff={max_diff:.3e}"
        assert out.prediction.predicted_class == str(row["cached_predicted_class"])
        assert out.prediction.predicted_class == str(row["true_tumor_type"])


def test_full_pipeline_top3_shap_additivity_and_multipage_pdf(
    tmp_path: Path,
    demo_dir: Path,
    ref_data: ReferenceData,
    predictor_cache: dict[Path, TissuePredictor],
) -> None:
    """Full pipeline with SHAP produces 4-page PDF, JSON, CSV, HTML, and < 2e-5 22-class additivity."""
    manifest = pd.read_csv(demo_dir / "demo_manifest.csv")
    row = manifest.iloc[0]
    sid = str(row["sample_id"])
    sv_file = str(row.get("sv_file", "") or "").strip()
    sv_path = (demo_dir / sv_file) if (sv_file and sv_file != "nan") else None

    cfg = PipelineConfig(
        maf_path=demo_dir / str(row["maf_file"]),
        seg_path=demo_dir / str(row["seg_file"]),
        sv_path=sv_path,
        age=float(row["age"]),
        sex=str(row["sex"]),
        genome="hg19",
        output_dir=tmp_path / "full_shap_e2e",
        sample_id=sid,
        compute_shap=True,
        shap_permutations=2,
        shap_background_size=32,
        generate_html=True,
        true_tumor_type=str(row["true_tumor_type"]),
    )
    out = run_pipeline(cfg, predictor_cache=predictor_cache, ref=ref_data)
    assert out.status == "CALLABLE"
    assert out.prediction is not None
    assert out.shap_result is not None
    assert out.shap_result.max_additivity_residual < 2e-5
    assert len(out.shap_result.top3_explanations) == 3

    for rank_idx, cls_exp in enumerate(out.shap_result.top3_explanations, start=1):
        assert cls_exp.rank == rank_idx
        assert cls_exp.additivity_residual < 2e-5
        # Verify shap.Explanation carries formatted display_data and human-readable feature_names
        assert cls_exp.explanation.display_data is not None
        assert len(cls_exp.explanation.feature_names) == out.shap_result.total_union_features

    assert out.report_pdf_path.exists() and out.report_pdf_path.stat().st_size > 15_000
    assert out.prediction_json_path.exists()
    assert out.features_fold0_path is not None and out.features_fold0_path.exists()
    assert out.report_html_path is not None and out.report_html_path.exists()

    js = json.loads(out.prediction_json_path.read_text())
    assert js["status"] == "CALLABLE"
    assert js["shap"]["fast_engine_used"] is True
    assert js["shap"]["shap_grouping"] == "cna_arms_focal"
    assert len(js["shap"]["top3_explanations"]) == 3


def test_cna_grouping_partition_and_focal_detection(
    demo_dir: Path,
    ref_data: ReferenceData,
    predictor_cache: dict[Path, TissuePredictor],
) -> None:
    """Verify CNA arm + focal-outlier grouping is a complete disjoint partition and preserves focal events."""
    from tissue_classifier.config import PRIMARY_MODEL_DIR, ModelSpec

    spec = ModelSpec.from_dir(PRIMARY_MODEL_DIR)
    cfg = PipelineConfig(
        maf_path=demo_dir / "SYNTH_LUNG_01.maf",
        seg_path=demo_dir / "SYNTH_LUNG_01.seg",
        age=68.0,
        sex="Female",
        genome="hg19",
        sample_id="SYNTH_LUNG_01",
        compute_shap=False,
    )
    comp = compile_sample_features(cfg, ref_data, spec, None)
    assert comp.packed_vector is not None
    _bg, features, coord_map, _ids = ref_data.load_shap_background(mode="primary", n_donors=32)
    fg_disp = display_values(comp.packed_vector[None, :], coord_map, len(features))[0]

    s_none = build_shap_grouping(features, coord_map, fg_disp, mode="none")
    assert len(s_none.unit_names) == len(features)
    assert np.array_equal(s_none.unit_coord_map, coord_map)

    s_arms = build_shap_grouping(features, coord_map, fg_disp, mode="cna_arms")
    assert s_arms.n_focal_bins == 0
    assert 39 <= s_arms.n_cna_arms <= 41
    assert sum(len(m) for m in s_arms.unit_members) == len(features)
    assert len(s_arms.unit_coord_map) == len(coord_map)

    s_focal = build_shap_grouping(features, coord_map, fg_disp, mode="cna_arms_focal")
    assert s_focal.n_cna_arms >= 35
    assert s_focal.n_focal_bins >= 1
    assert sum(len(m) for m in s_focal.unit_members) == len(features)
    assert len(s_focal.unit_coord_map) == len(coord_map)
    # Every grouped CNA arm & focal unit classifies cleanly as Copy Number (CNA) with readable labels
    for u_i, uname in enumerate(s_focal.unit_names):
        if uname.startswith(("CNA_arm__", "CNA_focal__")):
            assert classify_feature_modality(uname) == "Copy Number (CNA)"
            lbl = format_feature_name(uname)
            assert lbl.startswith("CNA ")
            val_txt = format_feature_value(uname, float(s_focal.unit_display_values[u_i]))
            assert val_txt.endswith(" Z")

    # CNA-free feature list must pass through identically
    _bg_nc, feats_nc, cmap_nc, _ids_nc = ref_data.load_shap_background(mode="without_cna", n_donors=8)
    s_nc = build_shap_grouping(feats_nc, cmap_nc, np.zeros(len(feats_nc), dtype=np.float32), mode="cna_arms_focal")
    assert s_nc.unit_names == feats_nc
    assert np.array_equal(s_nc.unit_coord_map, cmap_nc)


def test_fast_incremental_shap_exact_parity_with_reference(
    demo_dir: Path,
    ref_data: ReferenceData,
    predictor_cache: dict[Path, TissuePredictor],
) -> None:
    """Verify exact (<1e-5) SHAP parity between fast Layer-0 incremental engine and shap.PermutationExplainer."""
    from tissue_classifier.config import PRIMARY_MODEL_DIR, ModelSpec

    spec = ModelSpec.from_dir(PRIMARY_MODEL_DIR)
    active_dir = PRIMARY_MODEL_DIR.resolve()
    if active_dir not in predictor_cache:
        predictor_cache[active_dir] = TissuePredictor(model_dir=active_dir, spec=spec)
    predictor = predictor_cache[active_dir]

    cfg = PipelineConfig(
        maf_path=demo_dir / "SYNTH_LUNG_01.maf",
        seg_path=demo_dir / "SYNTH_LUNG_01.seg",
        age=68.0,
        sex="Female",
        genome="hg19",
        sample_id="SYNTH_LUNG_01",
        compute_shap=False,
    )
    comp = compile_sample_features(cfg, ref_data, spec, None)
    assert comp.packed_vector is not None
    pred = predictor.predict_single(comp.packed_vector)

    for grp, n_bg in [("cna_arms_focal", 8), ("none", 4)]:
        exp_fast = SHAPExplainer(
            predictor=predictor,
            ref=ref_data,
            n_background=n_bg,
            permutations=1,
            grouping=grp,  # type: ignore[arg-type]
            use_fast_engine=True,
        )
        exp_ref = SHAPExplainer(
            predictor=predictor,
            ref=ref_data,
            n_background=n_bg,
            permutations=1,
            grouping=grp,  # type: ignore[arg-type]
            use_fast_engine=False,
        )
        r_fast = exp_fast.explain(comp.packed_vector, pred, usable_maf=comp.maf_result.usable_maf)
        r_ref = exp_ref.explain(comp.packed_vector, pred, usable_maf=comp.maf_result.usable_maf)

        assert r_fast.fast_engine_used is True
        assert r_ref.fast_engine_used is False
        assert r_fast.raw_feature_names == r_ref.raw_feature_names
        assert r_fast.max_additivity_residual < 2e-5
        max_val_diff = float(np.max(np.abs(r_fast.all_values - r_ref.all_values)))
        max_base_diff = float(np.max(np.abs(r_fast.all_base_values - r_ref.all_base_values)))
        assert max_val_diff < 1e-5, f"Parity mismatch ({grp}): max_val_diff={max_val_diff:.3e}"
        assert max_base_diff < 1e-5, f"Base value mismatch ({grp}): max_base_diff={max_base_diff:.3e}"


def test_cli_info_validate_and_predict(tmp_path: Path, project_root: Path) -> None:
    runner = CliRunner()
    r_info = runner.invoke(app, ["info"])
    assert r_info.exit_code == 0
    assert "primary_50pct_blend" in r_info.stdout or "Primary Ensemble" in r_info.stdout

    ex_maf = project_root / "examples" / "example_sample.maf"
    ex_seg = project_root / "examples" / "example_sample.seg"
    r_val = runner.invoke(
        app,
        ["validate", "--maf", str(ex_maf), "--seg", str(ex_seg), "--sample-id", "SYNTH_EXAMPLE_01"],
    )
    assert r_val.exit_code == 0
    assert "MAF valid" in r_val.stdout
    assert "SEG valid" in r_val.stdout

    r_pred = runner.invoke(
        app,
        [
            "predict",
            "--maf",
            str(ex_maf),
            "--seg",
            str(ex_seg),
            "--sample-id",
            "CLI_SMOKE_01",
            "--output",
            str(tmp_path / "cli_out"),
            "--no-shap",
        ],
    )
    assert r_pred.exit_code == 0
    assert (tmp_path / "cli_out" / "CLI_SMOKE_01" / "report.pdf").exists()
