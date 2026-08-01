from __future__ import annotations

import math
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[3]
CODE = WORKSPACE / "code"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed", SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.clinical_metrics import compute_classification_metrics
from revision.federated_algorithms import (
    fedprox_penalty,
    normalized_weights,
    scaffold_client_control_update,
    scaffold_server_control_update,
    trainable_reference,
    weighted_average_state_dicts,
    zero_control,
)
from revision.robustness import add_awgn_at_snr, deterministic_missing_mask, shift_sequence, zero_missing_samples
from revision.subject_protocol import build_strict_fold, load_jsonl, unique_events, validate_subject_disjoint
from revision.unified_runner import RunnerConfig, run_unified_experiment
from fusion_models import build_fusion_model, segment_frequency_coherence
from aggregate_results import collect, summarize
from aggregate_adam_aligned_results import is_aligned, is_reused_legacy
from audit_thesis import extract_bib_keys
from check_completed import is_complete
from generate_adam_aligned_jobs import build_flfd_metrics, build_participating, build_sensitivity, build_strict
from plot_phase10_results import resolve_cjk_font_path


class ThesisAuditTests(unittest.TestCase):
    def test_bib_key_extraction_detects_standard_and_control_entries(self) -> None:
        text = """@article{alpha2026,\n title={A}\n}\n@IEEEtranBSTCTL{IEEEexample:BSTcontrol,\n}"""
        self.assertEqual(extract_bib_keys(text), ["alpha2026", "IEEEexample:BSTcontrol"])


class ClinicalMetricsTests(unittest.TestCase):
    def test_binary_clinical_metrics_from_known_confusion_matrix(self) -> None:
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 8 + [1] * 2 + [0] + [1] * 9)
        scores = np.linspace(0.0, 1.0, 20)
        result = compute_classification_metrics(y_true, y_pred, scores, num_classes=2, positive_label=1)
        self.assertEqual(result["confusion_matrix"], [[8, 2], [1, 9]])
        self.assertAlmostEqual(result["accuracy"], 85.0)
        self.assertAlmostEqual(result["fall_recall"], 90.0)
        self.assertAlmostEqual(result["specificity"], 80.0)
        self.assertAlmostEqual(result["ppv"], 100.0 * 9.0 / 11.0)
        self.assertAlmostEqual(result["npv"], 100.0 * 8.0 / 9.0)
        self.assertAlmostEqual(result["fall_f1"], 100.0 * 18.0 / 21.0)
        self.assertAlmostEqual(result["fnr"], 10.0)
        self.assertAlmostEqual(result["fpr"], 20.0)
        self.assertAlmostEqual(result["balanced_accuracy"], 85.0)
        self.assertAlmostEqual(result["mcc"], 70.0 / math.sqrt(9900.0))
        self.assertAlmostEqual(result["auroc"], 1.0)
        self.assertAlmostEqual(result["auprc"], 1.0)

    def test_tied_scores_are_grouped(self) -> None:
        result = compute_classification_metrics(
            [1, 0], [1, 0], np.array([0.5, 0.5]), num_classes=2, positive_label=1
        )
        self.assertAlmostEqual(result["auroc"], 0.5)
        self.assertAlmostEqual(result["auprc"], 0.5)

    def test_multiclass_macro_metrics(self) -> None:
        result = compute_classification_metrics([0, 1, 2], [0, 2, 2], num_classes=3)
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertAlmostEqual(result["accuracy"], 200.0 / 3.0)
        self.assertIsNone(result["auroc"])


class RobustnessTests(unittest.TestCase):
    def test_exact_missing_count_and_zeroing(self) -> None:
        mask = deterministic_missing_mask(20, 0.25, seed=42)
        self.assertEqual(int(mask.sum()), 5)
        x = torch.ones(20, 3)
        out = zero_missing_samples(x, mask)
        self.assertEqual(int((out.sum(dim=1) == 0).sum()), 5)

    def test_zero_padded_temporal_shift(self) -> None:
        x = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
        self.assertTrue(torch.equal(shift_sequence(x, 2), torch.tensor([[[0.0], [0.0], [1.0], [2.0]]])))
        self.assertTrue(torch.equal(shift_sequence(x, -1), torch.tensor([[[2.0], [3.0], [4.0], [0.0]]])))

    def test_awgn_has_requested_per_sample_snr(self) -> None:
        x = torch.ones(4, 64, 3)
        out = add_awgn_at_snr(x, 20.0, seed=7)
        noise = out - x
        signal_rms = x.pow(2).mean(dim=(1, 2)).sqrt()
        noise_rms = noise.pow(2).mean(dim=(1, 2)).sqrt()
        measured = 20.0 * torch.log10(signal_rms / noise_rms)
        self.assertTrue(torch.allclose(measured, torch.full_like(measured, 20.0), atol=1e-4))


class SpectralSensitivityTests(unittest.TestCase):
    def test_descriptor_shape_tracks_fft_length(self) -> None:
        a = torch.randn(2, 32)
        b = torch.randn(2, 32)
        for fft_length, expected in ((8, 10), (16, 18), (32, 34)):
            descriptor = segment_frequency_coherence(
                a, b, num_segments=4, fft_length=fft_length, window="hann"
            )
            self.assertEqual(tuple(descriptor.shape), (2, 4, expected))

    def test_dropping_dc_removes_constant_signal_descriptor(self) -> None:
        signal = torch.ones(2, 32)
        descriptor = segment_frequency_coherence(
            signal,
            signal,
            num_segments=4,
            fft_length=8,
            window="rectangular",
            keep_dc=False,
        )
        self.assertTrue(torch.equal(descriptor, torch.zeros_like(descriptor)))

    def test_model_projection_matches_dynamic_descriptor(self) -> None:
        model = build_fusion_model(
            "A4L",
            11,
            spectral_options={
                "num_segments": 4,
                "spectral_fft_length": 16,
                "spectral_window": "hamming",
                "spectral_keep_dc": True,
            },
        )
        self.assertEqual(model.gate_core.spectral_proj.in_features, 18)
        logits = model(torch.randn(2, 32, 6), torch.randn(2, 32, 1280))
        self.assertEqual(tuple(logits.shape), (2, 11))


class FederatedAlgorithmTests(unittest.TestCase):
    def test_weighted_state_average_includes_integer_buffers(self) -> None:
        states = [
            {"weight": torch.tensor([1.0]), "counter": torch.tensor(1, dtype=torch.long)},
            {"weight": torch.tensor([5.0]), "counter": torch.tensor(3, dtype=torch.long)},
        ]
        weights = normalized_weights([1, 3])
        averaged = weighted_average_state_dicts(states, weights)
        self.assertAlmostEqual(float(averaged["weight"].item()), 4.0)
        self.assertEqual(int(averaged["counter"].item()), 2)

    def test_fedprox_zero_reference_penalty(self) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        reference = trainable_reference(model)
        self.assertEqual(float(fedprox_penalty(model, reference)), 0.0)
        with torch.no_grad():
            model.weight.add_(1.0)
        self.assertAlmostEqual(float(fedprox_penalty(model, reference)), 2.0, places=6)

    def test_scaffold_control_updates(self) -> None:
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.9)
        global_parameters = {"weight": torch.tensor([[1.0]])}
        server = {"weight": torch.tensor([[0.2]])}
        client = {"weight": torch.tensor([[0.1]])}
        new_client, delta = scaffold_client_control_update(
            global_parameters,
            model,
            server,
            client,
            local_steps=2,
            learning_rate=0.5,
        )
        self.assertAlmostEqual(float(new_client["weight"].item()), 0.0, places=6)
        updated_server = scaffold_server_control_update(
            server,
            [delta],
            [1.0],
            participation_fraction=0.5,
        )
        self.assertAlmostEqual(float(updated_server["weight"].item()), 0.15, places=6)
        self.assertEqual(set(zero_control(model)), {"weight"})


class SubjectProtocolTests(unittest.TestCase):
    def test_existing_fold_definition_builds_strict_disjoint_manifests(self) -> None:
        manifest_dir = WORKSPACE / "manifest"
        dev = load_jsonl(manifest_dir / "events_dev_v2_fallpos.jsonl")
        final = load_jsonl(manifest_dir / "events_final_v2_fallpos.jsonl")
        events = unique_events(dev, final)
        folds = __import__("json").loads((manifest_dir / "subject_folds_v1.json").read_text(encoding="utf-8"))["folds"]
        seen_test_subjects: set[int] = set()
        for fold in folds.values():
            rows = build_strict_fold(events, set(fold["train"]), set(fold["test"]))
            summary = validate_subject_disjoint(rows)
            self.assertEqual(summary["n_train_subjects"], 12)
            self.assertEqual(summary["n_test_subjects"], 3)
            self.assertTrue(seen_test_subjects.isdisjoint(summary["test_subjects"]))
            seen_test_subjects.update(summary["test_subjects"])
        self.assertEqual(len(seen_test_subjects), 15)


class ResultAggregationTests(unittest.TestCase):
    def test_completed_result_is_aggregated_without_filling_missing_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            run_dir.mkdir()
            config = {
                "method": "fedavg",
                "variant": "A4L",
                "task": "binary",
                "seed": 42,
                "run_profile": "phase10_participating_v1",
                "eval_split": "val",
            }
            result = {
                "val_metrics": {
                    "n": 4,
                    "accuracy": 75.0,
                    "macro_f1": 73.0,
                    "fall_recall": 80.0,
                }
            }
            (run_dir / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
            records = collect(Path(temporary))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["accuracy"], 75.0)
            self.assertIsNone(records[0]["specificity"])
            groups = summarize(records)
            self.assertEqual(groups[0]["runs"], 1)
            self.assertEqual(groups[0]["accuracy_std"], 0.0)

    def test_adam_merge_keeps_only_aligned_and_required_legacy_records(self) -> None:
        aligned = {
            "experiment": "participating",
            "method": "fedavg",
            "optimizer": "adam",
            "run_profile": "phase10_adam_aligned_participating_v1",
        }
        legacy_fedavg = {
            "experiment": "participating",
            "method": "fedavg",
            "optimizer": "sgd",
            "run_profile": "phase10_participating_v1",
        }
        legacy_scaffold = {
            "experiment": "participating",
            "method": "scaffold",
            "optimizer": "sgd",
            "run_profile": "phase10_participating_v1",
        }
        personalization = {
            "experiment": "personalization",
            "method": "fedper",
            "optimizer": None,
            "run_profile": None,
        }
        self.assertTrue(is_aligned(aligned))
        self.assertFalse(is_reused_legacy(legacy_fedavg))
        self.assertTrue(is_reused_legacy(legacy_scaffold))
        self.assertTrue(is_reused_legacy(personalization))


class AdamAlignedWorkflowTests(unittest.TestCase):
    def test_job_matrix_has_expected_size_and_protocol(self) -> None:
        queues = (build_participating(), build_strict(), build_sensitivity())
        self.assertEqual([len(rows) for rows in queues], [60, 200, 40])
        rows = [row.split("\t") for queue in queues for row in queue]
        self.assertEqual(len(rows), len({tuple(row) for row in rows}))
        self.assertTrue(all(len(row) == 13 for row in rows))
        self.assertTrue(all(row[11:] == ["adam", "0.001"] for row in rows))
        self.assertNotIn("scaffold", {row[0] for row in rows})
        self.assertEqual(len(build_flfd_metrics()), 10)

    def test_completion_check_rejects_optimizer_or_learning_rate_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            run_dir.mkdir()
            config = {
                "method": "fedavg",
                "variant": "A4L",
                "task": "multiclass",
                "seed": 42,
                "protocol_dir": "/tmp/protocol_dev_v2_fallpos",
                "eval_split": "val",
                "run_profile": "phase10_adam_aligned_participating_v1",
                "spectral_num_segments": 4,
                "spectral_fft_length": None,
                "spectral_window": "rectangular",
                "spectral_keep_dc": True,
                "optimizer": "adam",
                "learning_rate": 0.001,
                "rounds": 50,
                "batch_size": 4,
                "local_epochs": 3,
                "clients_per_round": 12,
                "fedprox_mu": 0.01,
            }
            expected = dict(config)
            expected["protocol_dir"] = "protocol_dev_v2_fallpos"
            (run_dir / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            (run_dir / "result.json").write_text(
                json.dumps({"val_metrics": {"n": 10, "accuracy": 90.0}}), encoding="utf-8"
            )
            self.assertTrue(is_complete(run_dir, expected))
            expected["optimizer"] = "sgd"
            self.assertFalse(is_complete(run_dir, expected))
            expected["optimizer"] = "adam"
            expected["learning_rate"] = 0.01
            self.assertFalse(is_complete(run_dir, expected))

    def test_explicit_cjk_font_path_is_honored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            font = Path(temporary) / "font.ttf"
            font.write_bytes(b"placeholder")
            previous = os.environ.get("CJK_FONT_PATH")
            try:
                os.environ["CJK_FONT_PATH"] = str(font)
                self.assertEqual(resolve_cjk_font_path(), font)
            finally:
                if previous is None:
                    os.environ.pop("CJK_FONT_PATH", None)
                else:
                    os.environ["CJK_FONT_PATH"] = previous


class UnifiedRunnerTests(unittest.TestCase):
    class TinyFusion(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 4)
            self.classifier = torch.nn.Linear(4, 2)

        def forward(self, imu, camera):
            features = torch.stack((imu.mean(dim=(1, 2)), camera.mean(dim=(1, 2))), dim=1)
            return self.classifier(torch.tanh(self.encoder(features)))

    @staticmethod
    def _samples(split_offset: float) -> list[dict]:
        samples = []
        for client_id in range(2):
            for index in range(4):
                label = index % 2
                value = float(label) + split_offset
                samples.append({
                    "event_id": f"c{client_id}_e{index}_{split_offset}",
                    "client_id": client_id,
                    "imu": np.full((4, 6), value, dtype=np.float32),
                    "camera": np.full((4, 3), value, dtype=np.float32),
                    "binary_label": label,
                    "binary_label_v2": label,
                    "multiclass_label": label,
                })
        return samples

    def test_federated_algorithms_complete_on_synthetic_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposed = root / "protocol" / "proposed"
            proposed.mkdir(parents=True)
            for split, offset in (("train", 0.0), ("val", 0.05)):
                with (proposed / f"{split}.pkl").open("wb") as handle:
                    pickle.dump(self._samples(offset), handle)
            for method in ("fedavg", "fedprox", "scaffold"):
                config = RunnerConfig(
                    method=method,
                    task="binary",
                    variant="TEST",
                    protocol_dir=str(root / "protocol"),
                    eval_split="val",
                    seed=42,
                    rounds=1,
                    batch_size=2,
                    local_epochs=1,
                    learning_rate=0.05,
                    clients_per_round=2,
                    optimizer="sgd",
                    fedprox_mu=0.01,
                    run_profile="synthetic",
                )
                outcome = run_unified_experiment(
                    config,
                    root / "runs",
                    model_factory=self.TinyFusion,
                    quiet=True,
                )
                result_path = Path(outcome["run_dir"]) / "result.json"
                self.assertTrue(result_path.exists())
                self.assertEqual(outcome["result"]["val_metrics"]["n"], 8)

    def test_fedprox_mu_zero_matches_fedavg_update(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposed = root / "protocol" / "proposed"
            proposed.mkdir(parents=True)
            for split, offset in (("train", 0.0), ("val", 0.05)):
                with (proposed / f"{split}.pkl").open("wb") as handle:
                    pickle.dump(self._samples(offset), handle)
            states = {}
            for method in ("fedavg", "fedprox"):
                config = RunnerConfig(
                    method=method,
                    task="binary",
                    variant="TEST",
                    protocol_dir=str(root / "protocol"),
                    eval_split="val",
                    seed=43,
                    rounds=1,
                    batch_size=2,
                    local_epochs=1,
                    learning_rate=0.05,
                    clients_per_round=2,
                    optimizer="sgd",
                    fedprox_mu=0.0,
                    run_profile="synthetic_mu_zero",
                )
                outcome = run_unified_experiment(
                    config,
                    root / "runs",
                    model_factory=self.TinyFusion,
                    quiet=True,
                )
                states[method] = torch.load(
                    Path(outcome["run_dir"]) / "model.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            self.assertEqual(set(states["fedavg"]), set(states["fedprox"]))
            for key in states["fedavg"]:
                torch.testing.assert_close(states["fedavg"][key], states["fedprox"][key])

    def test_zero_shot_protocol_rejects_local_only(self) -> None:
        config = RunnerConfig(
            method="local_only",
            task="binary",
            variant="TEST",
            protocol_dir="unused",
            eval_split="test",
            seed=42,
            rounds=1,
            batch_size=2,
            local_epochs=1,
            learning_rate=0.01,
            clients_per_round=1,
            optimizer="sgd",
            fedprox_mu=0.01,
            run_profile="strict",
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "undefined"):
                run_unified_experiment(config, Path(temporary), model_factory=self.TinyFusion, quiet=True)


if __name__ == "__main__":
    unittest.main()
