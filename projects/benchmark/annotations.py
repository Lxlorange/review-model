"""Export blind, editable prediction worksheets after inference."""

from __future__ import annotations

import json
import random

from .common import digest_json, output_root, read_jsonl, require_manifest, write_once_jsonl


def prediction_path(out, layer: str, model_id: str, unit_id: str):
    if layer == "l0":
        return out / "predictions" / "l0" / model_id / f"{unit_id}.json"
    return out / "predictions" / "l2" / model_id / unit_id / "prediction.json"


def export(config: dict) -> None:
    manifest = require_manifest(config)
    out = output_root(config)
    units = [("l1", sample_id) for sample_id in manifest["l1_sample_ids"]]
    units += [("l2", doc_id) for doc_id in manifest["l2_candidate_doc_ids"]]
    rows = []
    blind_key = {}
    for layer, unit_id in units:
        source_layer = "l0" if layer == "l1" else "l2"
        for model_id in config["inference"]["models"]:
            source = prediction_path(out, source_layer, model_id, unit_id)
            if not source.is_file():
                continue
            prediction = json.loads(source.read_text(encoding="utf-8"))
            if prediction.get("status") != "completed":
                continue
            findings = prediction.get("findings") or []
            blind_id = digest_json([config["selection"]["seed"], layer, unit_id, model_id])[:16]
            blind_key[blind_id] = {"layer": layer, "unit_id": unit_id, "model_id": model_id}
            rows.append({
                "layer": layer, "unit_id": unit_id, "blind_id": blind_id,
                "prediction_sha256": digest_json(findings),
                "reviewed": False,
                "predictions": [
                    {
                        "pred_id": finding["pred_id"],
                        "section_number": finding["section_number"],
                        "dimension": finding["dimension"],
                        "quote": finding["quote"],
                        "problem": finding["problem"],
                        "correction": finding["correction"],
                        "rule_evidence": finding["rule_evidence"],
                        "error_type": "",
                        "validity": "unreviewed",
                        "match_gold_id": "",
                        "repair_verdict": "unreviewed",
                        "edited_unit": "",
                        "evidence_note": "",
                    }
                    for finding in findings
                ],
            })
    target = out / "annotations" / "prediction_review.jsonl"
    if target.exists():
        raise FileExistsError(f"人工核验表已存在，避免覆盖：{target}")
    random.Random(config["selection"]["seed"]).shuffle(rows)
    from .common import write_json
    write_json(out / "annotations" / "blind_key.json", blind_key)
    write_once_jsonl(target, rows)
    print(f"已导出 {len(rows)} 份匿名核验表：{target}")
