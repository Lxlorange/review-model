"""Freeze source data and create annotation candidates without treating references as Gold."""

from __future__ import annotations

import json
import random
from collections import defaultdict

from .common import digest_file, digest_json, digest_tree, output_root, path, read_jsonl, write_json, write_once_jsonl


def _meta(row: dict) -> dict:
    value = row.get("meta") or {}
    return json.loads(value) if isinstance(value, str) else value


def _reference(row: dict) -> dict:
    for message in row.get("messages") or []:
        if message.get("role") == "assistant":
            value = message.get("content") or "{}"
            try:
                return json.loads(value) if isinstance(value, str) else value
            except json.JSONDecodeError:
                return {}
    return {}


def _user(row: dict) -> str:
    for message in row.get("messages") or []:
        if message.get("role") == "user":
            return str(message.get("content") or "")
    raise ValueError("SFT 样本缺少 user 消息")


def _l1_sample(items: list[dict], selection: dict) -> list[str]:
    rng = random.Random(selection["seed"])
    buckets = defaultdict(list)
    for item in items:
        key = (item["task_family"], item["skill_id"], item["reference_has_finding"])
        buckets[key].append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = list(buckets)
    rng.shuffle(keys)
    selected, per_job = [], defaultdict(int)
    target = min(selection["l1_target"], len(items))
    cap = selection["l1_max_per_job"]
    while len(selected) < target:
        changed = False
        for key in keys:
            bucket = buckets[key]
            while bucket and per_job[bucket[-1]["job_id"]] >= cap:
                bucket.pop()
            if not bucket:
                continue
            item = bucket.pop()
            selected.append(item["sample_id"])
            per_job[item["job_id"]] += 1
            changed = True
            if len(selected) == target:
                break
        if not changed:
            break
    return selected


def _candidate_gold(sample_id: str, finding: dict, index: int, dimension: str) -> dict:
    return {
        "gold_id": f"{sample_id}:G{index + 1}",
        "status": "candidate",
        "section_number": str(finding.get("所处位置") or ""),
        "dimension": dimension,
        "error_type": "",
        "quote": str(finding.get("问题原文") or ""),
        "problem": str(finding.get("存在的问题") or ""),
        "reference_correction": str(finding.get("修改建议") or ""),
        "rule_evidence": str(finding.get("规则依据") or ""),
        "correction_specification": {
            "must_satisfy": [], "must_preserve": [], "must_not": []
        },
    }


def prepare(config: dict) -> None:
    out = output_root(config)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"已有冻结清单，避免覆盖人工工作；请换 version：{manifest_path}")
    sources = {
        key: {"path": str(path(config["paths"][key])), "sha256": digest_file(path(config["paths"][key]))}
        for key in ("test", "train", "dev", "documents")
    }
    train_ids, train_series, train_inputs, train_samples = set(), set(), set(), set()
    for split in ("train", "dev"):
        for row in read_jsonl(path(config["paths"][split])):
            meta = _meta(row)
            train_ids.update(str(meta.get(key)) for key in ("job_id", "doc_id") if meta.get(key))
            if meta.get("sample_id"):
                train_samples.add(str(meta["sample_id"]))
            train_inputs.add(digest_json(_user(row)))
            doc_meta = meta.get("doc_meta") or {}
            series = meta.get("series_key") or doc_meta.get("series_key")
            if series:
                train_series.add(str(series))
    items, seed_rows = [], {}
    seen_samples = set()
    for row in read_jsonl(path(config["paths"]["test"])):
        meta = _meta(row)
        sample_id = str(meta.get("sample_id") or "")
        if not sample_id or sample_id in seen_samples:
            raise ValueError(f"test sample_id 缺失或重复：{sample_id}")
        seen_samples.add(sample_id)
        reference = _reference(row)
        user = _user(row)
        if sample_id in train_samples or digest_json(user) in train_inputs:
            raise ValueError(f"test 与 train/dev 的 sample_id 或输入重复：{sample_id}")
        item = {
            "sample_id": sample_id,
            "job_id": str(meta.get("job_id") or ""),
            "skill_id": str(meta.get("skill_id") or ""),
            "task_family": str(meta.get("task_family") or ""),
            "source_kind": str(meta.get("source_kind") or ""),
            "input_sha256": digest_json(user),
            "reference_has_finding": bool(reference.get("findings")),
        }
        items.append(item)
        seed_rows[sample_id] = (item, reference)
    l1_ids = _l1_sample(items, config["selection"])
    exclusions = []
    candidates = []
    seen_series = set()
    blocked_ids = train_ids | set(map(str, config["selection"].get("exclude_doc_ids") or []))
    blocked_series = train_series | set(map(str, config["selection"].get("exclude_series_keys") or []))
    for row in read_jsonl(path(config["paths"]["documents"])):
        if row.get("doc_kind") != "standard" or row.get("status") != "ready":
            continue
        doc_id = str(row.get("doc_id") or "")
        series = str(row.get("series_key") or "")
        aliases = {doc_id, *map(str, row.get("original_doc_ids") or [])}
        reason = ""
        if not doc_id or not series:
            reason = "missing_id_or_series"
        elif aliases & blocked_ids:
            reason = "train_dev_or_explicit_doc_id"
        elif series in blocked_series:
            reason = "train_dev_or_explicit_series"
        elif series in seen_series:
            reason = "duplicate_series_in_pilot"
        source = path(str(row.get("source_text") or ""))
        if not reason and not source.is_file():
            reason = "missing_source_text"
        if reason:
            exclusions.append({"doc_id": doc_id, "series_key": series, "reason": reason})
            continue
        seen_series.add(series)
        candidates.append({
            "doc_id": doc_id,
            "series_key": series,
            "source_text": str(source),
            "source_sha256": digest_file(source),
            "length": row.get("length"),
            "approved": False,
            "leakage_review": "pending",
        })
    rng = random.Random(config["selection"]["seed"])
    rng.shuffle(candidates)
    pilot = candidates[:config["selection"]["l2_target"]]
    manifest = {
        "version": config["version"],
        "config_sha256": digest_json(config),
        "agent_source_sha256": digest_tree(path(config["paths"]["agent_source"])),
        "sources": sources,
        "selection": config["selection"],
        "l0": items,
        "train_dev_job_overlap": sorted({item["job_id"] for item in items if item["job_id"] in train_ids}),
        "l1_sample_ids": l1_ids,
        "l2_candidate_doc_ids": [item["doc_id"] for item in pilot],
        "l2_exclusions": exclusions,
        "note": "L0 references are silver; L2 requires manual leakage approval and complete Gold for paper metrics.",
    }
    write_once_jsonl(out / "annotations" / "l2_approval.jsonl", pilot)
    write_once_jsonl(out / "annotations" / "l1_gold.jsonl", (
        {
            "unit_id": sample_id,
            "layer": "l1",
            "job_id": seed_rows[sample_id][0]["job_id"],
            "skill_id": seed_rows[sample_id][0]["skill_id"],
            "task_family": seed_rows[sample_id][0]["task_family"],
            "complete": False,
            "clause_count": None,
            "no_error_units": [],
            "gold": [
                _candidate_gold(sample_id, finding, index, seed_rows[sample_id][0]["skill_id"])
                for index, finding in enumerate(seed_rows[sample_id][1].get("findings") or [])
                if isinstance(finding, dict)
            ],
        }
        for sample_id in l1_ids
    ))
    write_once_jsonl(out / "annotations" / "l2_gold.jsonl", (
        {
            "unit_id": item["doc_id"], "layer": "l2", "series_key": item["series_key"],
            "complete": False, "clause_count": None, "no_error_units": [], "gold": [],
        }
        for item in pilot
    ))
    write_json(manifest_path, manifest)
    print(f"已冻结 L0={len(items)}、L1 候选={len(l1_ids)}、L2 候选={len(pilot)}：{out}")
