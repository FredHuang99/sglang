"""Self-contained input/source archives and human-readable offline experiment exports."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

from .profiles import ProfileCatalog, digest
from .reports import case_name, compact_layout, render_audit, table


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")


def git_read(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, encoding="utf-8", errors="replace", timeout=20
    )


def archive_inputs(output: Path, source: Path | None, catalog: ProfileCatalog, manifest: dict) -> None:
    provenance = output / "provenance"
    provenance.mkdir(exist_ok=True)
    package = Path(__file__).resolve().parent
    repo = package.parents[3]
    # Snapshot every planner source, including new files that are absent from git diff.
    hashes = {}
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(repo)
        dest = provenance / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    project = package.parents[1] / "pyproject.toml"
    shutil.copyfile(project, provenance / "pyproject.toml")
    state = {
        "branch": git_read(repo, "branch", "--show-current").strip(),
        "commit": git_read(repo, "rev-parse", "HEAD").strip(),
        "status": git_read(repo, "status", "--short"),
        "source_files_sha256": hashes,
    }
    write_json(provenance / "source_state.json", state)
    (provenance / "changes.patch").write_text(
        git_read(repo, "diff", "--binary", "HEAD", "--", "experimental/pave"), "utf-8"
    )
    manifest["source_state"] = {k: state[k] for k in ("branch", "commit")}
    if source is not None:
        data = source.read_bytes()
        raw_sha = hashlib.sha256(data).hexdigest()
        if source.suffix.lower() == ".py" and raw_sha != catalog.snapshot["source_sha256"]:
            raise ValueError("Profile source changed while freezing inputs")
        inputs = output / "inputs"
        inputs.mkdir(exist_ok=True)
        (inputs / source.name).write_bytes(data)
        manifest["input_source"] = {"path": str(source.resolve()), "sha256": raw_sha}
    manifest["experiment_sha256"] = digest({
        "parameters": manifest["parameters"],
        "nodes": manifest["nodes_by_scenario"],
        "profiles": catalog.snapshot["values_sha256"],
        "code": manifest["environment"]["code_sha256"],
    })
    write_json(provenance / "parameters.json", manifest["parameters"])


def save_table(root: Path, name: str, rows: list[dict]) -> None:
    write_json(root / f"{name}.json", rows)
    headers = list(dict.fromkeys(k for row in rows for k in row))
    with (root / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, headers)
        writer.writeheader()
        writer.writerows(rows)
    # Verify exported numbers round-trip; empty cells represent unknown/not applicable.
    with (root / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        loaded = list(csv.DictReader(stream))
    if len(loaded) != len(rows):
        raise ValueError(f"CSV row count mismatch: {name}")
    for original, restored in zip(rows, loaded):
        for key, value in original.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if float(restored[key]) != float(value):
                    raise ValueError(f"CSV numeric precision mismatch: {name}/{key}")


def export_analysis(output: Path, cases: list[tuple], templates: list[dict], manifest: dict,
                    catalog: ProfileCatalog) -> None:
    root = output / "tables"
    root.mkdir(exist_ok=True)
    template_rows, mapping, startups = [], [], {}
    for record in templates:
        for hw, candidates in record["legal"].items():
            for candidate in candidates:
                key = (record["generator"], hw, candidate["name"])
                startup = candidate["startup"]
                startups[key] = {
                    "generator": record["generator"], "hardware": hw,
                    "template": candidate["name"], "width": candidate["width"],
                    "measurement_scope": startup["measurement_scope"],
                    "non_optimized_ms": startup["non_optimized_s"] * 1000,
                    "optimized_ms": startup["optimized_s"] * 1000,
                    "non_optimized_s": startup["non_optimized_s"],
                    "optimized_s": startup["optimized_s"],
                    "profile_fields": json.dumps(startup["profile_fields"], sort_keys=True),
                    "used_in_steady_state_objective": False,
                }
                for stage, profile in candidate["stages"].items():
                    template_rows.append({
                        "case": record["case"], "output_tokens": record["output_tokens"],
                        "hardware": hw, "template": candidate["name"], "stage": stage,
                        "width": candidate["width"], "legal": True,
                        "latency_s": profile["latency_s"],
                        "capacity_req_s": profile["capacity_req_s"],
                        "capacity_req_min": profile["capacity_req_s"] * 60,
                        "template_memory_per_gpu_gib": candidate["memory_per_gpu_gib"],
                        "memory_feasibility": profile.get("memory_feasibility", "profiled"),
                        "kv_cache_per_gpu_gib": profile["memory_components_per_gpu_gb"].get("kv_cache"),
                        "ttft_ms": profile.get("ttft_ms"), "tpot_ms": profile.get("tpot_ms"),
                        "reason": "",
                    })
                    mapping.append({
                        "case": record["case"], "hardware": hw, "stage": stage,
                        "width": candidate["width"], "input_tokens": record["input_tokens"],
                        "output_tokens": record["output_tokens"],
                        "fields": json.dumps(profile["profile_fields"]),
                        "latency_formula": "(TTFT+(output_tokens-1)*TPOT)/1000" if stage == "PE" else "duration_ms/1000",
                    })
        for candidate in record["rejected"]:
            for stage, profile in candidate["stages"].items():
                template_rows.append({
                    "case": record["case"], "output_tokens": record["output_tokens"],
                    "hardware": candidate["hardware"], "template": candidate["template"],
                    "stage": stage, "width": candidate["width"], "legal": False,
                    "latency_s": profile["latency_s"],
                    "capacity_req_s": profile["capacity_req_s"],
                    "capacity_req_min": profile["capacity_req_s"] * 60,
                    "template_memory_per_gpu_gib": candidate["memory_per_gpu_gb"],
                    "memory_feasibility": "profiled",
                    "hbm_per_gpu_gib": candidate["hbm_per_gpu_gb"], "reason": candidate["reason"],
                })

    deployment_rows, capacity_rows, flip_rows, solver_rows = [], [], [], []
    for source, target, flip in cases:
        case = case_name(source["generator"], source["scenario"])
        variants = [("bin1", source), ("bin2_full", target),
                    ("bin2_restricted", flip["restricted"]["deployment"])]
        for variant, deployment in variants:
            for item in deployment["instances"]:
                deployment_rows.append({
                    "case": case, "variant": variant, "output_tokens": deployment["output_tokens"],
                    "node": item["node"], "hardware": item["hardware"], "instance": item["id"],
                    "template": item["template"], "gpus_per_instance": item["bundle_size"],
                    "gpu_ids": ",".join(map(str, item["gpu_ids"])),
                    "memory_per_gpu_gib": item["memory_per_gpu_gb"],
                    "kv_cache_per_gpu_gib": item["stages"].get("PE", {}).get("memory_components_per_gpu_gb", {}).get("kv_cache"),
                    "memory_feasibility": "assumed" if item["memory_per_gpu_gb"] is None else "profiled",
                })
            caps = deployment["stage_capacities_req_s"]
            for stage in ("PE", "TE", "DiT", "VAE"):
                capacity_rows.append({
                    "case": case, "variant": variant, "output_tokens": deployment["output_tokens"],
                    "stage": stage, "capacity_req_s": caps[stage], "capacity_req_min": caps[stage] * 60,
                    "system_req_s": deployment["throughput_req_s"],
                    "system_req_min": deployment["throughput_req_s"] * 60,
                    "cpu_te_instances": deployment["cpu_te"]["instances"],
                })
            phases = deployment["solver"]["phases"]
            phases = phases + deployment.get("placement_solver", [])
            solver_rows.extend(dict(case=case, variant=variant, **phase) for phase in phases)
        for stage, cap in flip["no_flip"]["stage_capacities_req_s"].items():
            capacity_rows.append({
                "case": case, "variant": "bin2_no_flip", "output_tokens": target["output_tokens"],
                "stage": stage, "capacity_req_s": cap, "capacity_req_min": cap * 60,
                "system_req_s": flip["no_flip"]["throughput_req_s"],
                "system_req_min": flip["no_flip"]["throughput_req_s"] * 60,
                "cpu_te_instances": flip["no_flip"]["cpu_instances"],
            })
        for kind in ("full", "restricted"):
            record = flip[kind]
            benefit = record["benefit"]
            flip_rows.append({
                "case": case, "kind": kind,
                "no_flip_req_s": benefit["no_flip_req_s"],
                "no_flip_req_min": benefit["no_flip_req_s"] * 60,
                "with_flip_req_s": benefit["with_flip_req_s"],
                "with_flip_req_min": benefit["with_flip_req_s"] * 60,
                "delta_req_s": benefit["delta_req_s"],
                "delta_req_min": benefit["delta_req_s"] * 60,
                "improvement_percent": benefit["improvement_percent"],
                "changed_gpus": len({(a["node"], g) for a in record["actions"] for g in a["gpu_ids"]}),
                "removed_instances": sum(len(a["remove_instance_ids"]) for a in record["actions"]),
                "added_instances": sum(len(a["add_instances"]) for a in record["actions"]),
            })
    for name, rows in (("templates", template_rows), ("profile_mapping", mapping),
                       ("startup", list(startups.values())), ("deployments", deployment_rows),
                       ("stage_capacities", capacity_rows), ("flip_benefits", flip_rows),
                       ("solver_phases", solver_rows)):
        save_table(root, name, rows)
    write_json(output / "provenance" / "used_profile_values.json",
               {name: catalog.values[name] for name in sorted(catalog.used_fields)})
    lines = ["# Qwen14B离线ILP结果分析" if catalog.pe_model == "qwen2.5-14b" else "# 离线ILP结果分析",
             "", f"共{len(cases)}组、{2*len(cases)}份独立部署。以下收益均固定在目标bin请求下比较，不计迁移和启动损失。", ""]
    rows = []
    for source, target, flip in cases:
        rows.append([
            f"{source['generator']} / {source['scenario']}",
            f"{flip['no_flip']['throughput_req_s']*60:.6f}",
            f"{target['throughput_req_s']*60:.6f}",
            f"{flip['full']['benefit']['improvement_percent']:.2f}%",
            f"{flip['restricted']['deployment']['throughput_req_s']*60:.6f}",
            f"{flip['restricted']['benefit']['improvement_percent']:.2f}%",
        ])
    lines += [table(["设置", "不flip req/min", "完整目标 req/min", "完整提升", "受限目标 req/min", "受限提升"], rows), ""]
    for source, target, flip in cases:
        no_caps = flip["no_flip"]["stage_capacities_req_s"]
        no_min = min(no_caps.values())
        bottleneck = "/".join(k for k,v in no_caps.items() if math.isclose(v, no_min, abs_tol=1e-8))
        lines += [f"## {source['generator']} / {source['scenario']}", "",
                  f"原部署在目标bin下的瓶颈是{bottleneck}。完整目标的瓶颈为{'/'.join(target['bottlenecks'])}。",
                  f"原部署：{compact_layout(source)}。",
                  f"完整目标：{compact_layout(target)}。",
                  f"受限目标：{compact_layout(flip['restricted']['deployment'])}。",
                  f"受限方案与完整最优容量相差{flip['restricted']['gap_to_full_req_s']*60:.6f} req/min。", ""]
        if abs(flip["full"]["benefit"]["delta_req_s"]) <= 2e-8:
            lines += ["本组没有可确认的正容量增益；不将布局变化或数值容差解释为性能提升。", ""]
    lines += ["## 数据与解释边界", "", render_audit(manifest), "",
              "完整精度数据见tables；CSV用UTF-8 BOM编码，空单元格表示未知或不适用。",
              "startup表中的同一次生成pipeline测量可能被多个候选模板引用，不应跨模板或阶段累加为一次flip耗时。", ""]
    (output / "analysis.md").write_text("\n".join(lines), "utf-8")


def finish_archive(output: Path, manifest: dict) -> None:
    start = datetime.fromisoformat(manifest["started_utc"])
    end = datetime.fromisoformat(manifest["finished_utc"])
    phases = json.loads((output / "tables" / "solver_phases.json").read_text("utf-8"))
    statuses = dict(Counter(p["status"] for p in phases))
    execution = {
        "started_utc": manifest["started_utc"], "finished_utc": manifest["finished_utc"],
        "solve_loop_elapsed_s": (end-start).total_seconds(),
        "solver_phase_count": len(phases), "solver_status_counts": statuses,
        "solver_elapsed_s": math.fsum(p["elapsed_s"] for p in phases),
        "max_mip_gap": max((p["mip_gap"] or 0 for p in phases), default=0),
        "tests_run": False, "simulation_run": False, "new_profiling_run": False,
    }
    write_json(output / "execution.json", execution)
    (output / "execution.md").write_text(
        "# 执行与核对\n\n"
        f"- 分支：{manifest['source_state']['branch']}；基础提交：{manifest['source_state']['commit']}。\n"
        f"- 从运行清单创建到求解及单组报告完成：{execution['solve_loop_elapsed_s']:.3f}秒。\n"
        f"- 共{len(phases)}个优化阶段，状态：{statuses}；求解器耗时合计{execution['solver_elapsed_s']:.3f}秒。\n"
        "- 部署、flip动作和容量由CLI重新计算校验；CSV数值逐项检查往返精度。\n"
        "- 未运行测试套件、在线模拟、GPU服务或新profiling；未提交或推送。\n"
        "- 当前源码快照含未提交修改；changes.patch与source_state.json记录来源。\n",
        "utf-8",
    )
    hashes = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}")
    (output / "checksums.sha256").write_text("\n".join(hashes)+"\n", "utf-8")
