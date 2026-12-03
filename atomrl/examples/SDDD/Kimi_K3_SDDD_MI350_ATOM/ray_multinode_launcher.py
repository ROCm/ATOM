#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Launch N-1 TP=8 ATOM teachers and one 8-rank draft training node.

Runs inside the Ray head container once every node has joined the cluster.
``run_multinode_rank.sh`` starts it and supplies the environment it reads.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import ray

_EXAMPLE_DIR = "examples/SDDD/Kimi_K3_SDDD_MI350_ATOM"


def _env_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


class NodeLauncher:
    """Own all GPUs on one Ray node and run that node's torch ranks."""

    def identity(self) -> dict[str, object]:
        return {
            "hostname": socket.gethostname(),
            "ip": ray.util.get_node_ip_address(),
            "gpu_ids": list(ray.get_gpu_ids()),
        }

    def run(
        self,
        *,
        node_rank: int,
        num_nodes: int,
        gpus_per_node: int,
        master_addr: str,
        master_port: int,
        config: str,
        overrides: list[str],
        repo_root: str,
        log_dir: str,
        pro_teacher_model: str | None = None,
    ) -> int:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(log_dir) / f"node-{node_rank:02d}-{socket.gethostname()}.log"
        command = [
            "torchrun",
            f"--nnodes={num_nodes}",
            f"--nproc-per-node={gpus_per_node}",
            f"--node-rank={node_rank}",
            f"--master-addr={master_addr}",
            f"--master-port={master_port}",
            "-m",
            "atomrl.trainer.main",
            "--config",
            config,
            *overrides,
        ]

        env = os.environ.copy()
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "ATOMRL_LOG_LEVEL": env.get("ATOMRL_LOG_LEVEL", "INFO"),
                "NCCL_TIMEOUT": env.get("NCCL_TIMEOUT", "7200"),
                "RAY_DEDUP_LOGS": "0",
            }
        )
        # With expandable segments the ROCm allocator keeps freed memory mapped
        # and the driver counts it as used.
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

        with ExitStack() as stack:
            log = stack.enter_context(log_path.open("a", buffering=1))
            if pro_teacher_model is not None:
                from atomrl.engine.inference.pro_teacher_weights import (
                    export_pro_teacher_weights,
                )

                # This directory and the torchrun process are in the same
                # draft container. The teacher nodes never publish a copy.
                directory = stack.enter_context(
                    TemporaryDirectory(prefix="pro-teacher-", dir="/tmp")
                )
                weights = Path(directory) / "teacher-static-weights.pt"
                export_pro_teacher_weights(pro_teacher_model, weights)
                command.append(f"algorithm.spec_distill.teacher_weights_path={weights}")
            log.write(
                f"\n=== node_rank={node_rank} host={socket.gethostname()} "
                f"command={shlex.join(command)} ===\n"
            )
            process = subprocess.Popen(
                command,
                cwd=repo_root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            return process.wait()


def _eligible_nodes(gpus_per_node: int) -> list[dict]:
    nodes = [
        node
        for node in ray.nodes()
        if node.get("Alive")
        and float(node.get("Resources", {}).get("GPU", 0)) >= gpus_per_node
    ]
    head_ip = ray.util.get_node_ip_address()
    nodes.sort(
        key=lambda node: (
            node.get("NodeManagerAddress") != head_ip,
            node.get("NodeManagerAddress", ""),
        )
    )
    return nodes


def _partition_nodes(
    nodes: list[dict],
    draft_ip: str,
) -> tuple[list[dict], dict]:
    """Select the one draft node by address; every other node hosts a teacher."""
    matches = [node for node in nodes if node.get("NodeManagerAddress") == draft_ip]
    if len(matches) != 1:
        available = [node.get("NodeManagerAddress", "") for node in nodes]
        raise RuntimeError(
            f"expected one Ray node for ATOMRL_DRAFT_NODE_IP={draft_ip!r}, "
            f"found {len(matches)}; available={available}"
        )
    draft_node = matches[0]
    teacher_nodes = [node for node in nodes if node is not draft_node]
    return teacher_nodes, draft_node


def _runtime_overrides(
    overrides: list[str],
    *,
    gpus_per_node: int,
    teacher_replicas: int,
    actor_prefix: str,
    weights_path: str | None,
    master_addr: str,
    metadata_server: str,
    protocol: str,
    devices: str,
    global_segment_size: str,
    local_buffer_size: str,
    lease_ttl_s: float,
) -> list[str]:
    """Config overrides shared by the teacher actors and the draft trainer."""
    runtime_overrides = [
        *overrides,
        "cluster.num_nodes=1",
        f"cluster.gpus_per_node={gpus_per_node}",
        "algorithm.spec_distill.sequential_mode=streaming_disaggregated",
        f"algorithm.spec_distill.teacher_replicas={teacher_replicas}",
        f"algorithm.spec_distill.teacher_actor_prefix={actor_prefix}",
        f"mooncake.master_server_address={master_addr}",
        f"mooncake.metadata_server={metadata_server}",
        f"mooncake.protocol={protocol}",
        f"mooncake.global_segment_size={global_segment_size}",
        f"mooncake.local_buffer_size={local_buffer_size}",
        "mooncake.enable_gpu_direct=false",
        "mooncake.enable_hard_pin=true",
        f"mooncake.kv_lease_ttl_s={lease_ttl_s}",
    ]
    # Only when non-empty: `mooncake.device_name=` with nothing after the equals
    # sign is parsed as None, and the field is typed str, so the actor dies in
    # config validation before it ever touches a GPU. Under TCP the device list
    # is empty, which is the normal case here.
    if devices:
        runtime_overrides.append(f"mooncake.device_name={devices}")
    if weights_path is not None:
        runtime_overrides.append(
            f"algorithm.spec_distill.teacher_weights_path={weights_path}"
        )
    return runtime_overrides


def main() -> int:
    num_nodes = _env_int("ATOMRL_NUM_NODES", 5)
    gpus_per_node = _env_int("ATOMRL_GPUS_PER_NODE", 8)
    master_port = _env_int("ATOMRL_TORCH_MASTER_PORT", 29500)
    repo_root = os.environ.get("ATOMRL_REPO_ROOT", "/opt/atomrl/ATOM/atomrl")
    config = os.environ.get(
        "ATOMRL_CONFIG",
        f"{repo_root}/{_EXAMPLE_DIR}/configs/train_from_scratch.yaml",
    )
    log_dir = os.environ["ATOMRL_LOG_DIR"]
    shared_dir = Path(os.environ["ATOMRL_SHARED_CACHE_DIR"])
    overrides = shlex.split(os.environ.get("ATOMRL_OVERRIDES", ""))
    mooncake_protocol = os.environ.get("MOONCAKE_PROTOCOL", "tcp").strip()
    mooncake_devices = os.environ.get("MOONCAKE_DEVICE_NAME", "").strip()
    if mooncake_protocol == "rdma" and not mooncake_devices:
        raise ValueError("MOONCAKE_DEVICE_NAME is required for the RDMA topology")

    if num_nodes < 2:
        raise ValueError(
            f"K3 disaggregated topology requires at least 2 nodes, got {num_nodes}"
        )
    teacher_replicas = num_nodes - 1

    from atomrl.core.config import load_config
    from atomrl.engine.inference.atom_teacher_ray import (
        TEACHER_RAY_NAMESPACE,
        AtomTeacherRayActor,
        _object_to_dict,
    )
    from atomrl.transfer.mooncake_master import MooncakeMaster

    settings = load_config(config, overrides)
    teacher_cfg = settings.algorithm.teacher
    pro_teacher_model = (
        teacher_cfg.model_name or settings.policy.model_name
        if _object_to_dict(teacher_cfg.atom).get("model_variant") == "kimi_k3_1_pro"
        else None
    )

    ray.init(
        address="auto",
        namespace=TEACHER_RAY_NAMESPACE,
        ignore_reinit_error=True,
    )
    nodes = _eligible_nodes(gpus_per_node)
    if len(nodes) != num_nodes:
        details = [
            (node.get("NodeManagerAddress"), node.get("Resources", {}).get("GPU", 0))
            for node in nodes
        ]
        raise RuntimeError(
            f"expected exactly {num_nodes} Ray nodes with >= {gpus_per_node} GPUs, "
            f"found {len(nodes)}: {details}"
        )
    draft_ip = os.environ.get("ATOMRL_DRAFT_NODE_IP", "").strip()
    if draft_ip:
        teacher_nodes, draft_node = _partition_nodes(nodes, draft_ip)
    else:
        teacher_nodes, draft_node = nodes[:-1], nodes[-1]

    shared_dir.mkdir(parents=True, exist_ok=True)

    mooncake_master = MooncakeMaster()
    mooncake_lease_ttl = float(os.environ.get("MOONCAKE_KV_LEASE_TTL_S", "3600"))
    master_info = mooncake_master.start(kv_lease_ttl_s=mooncake_lease_ttl)
    # MooncakeMaster resolves the local hostname, which can point at a
    # container-only address. Ray's node IP is routable from all nodes.
    master_host = ray.util.get_node_ip_address()
    master_port_value = master_info["master_addr"].rsplit(":", 1)[1]
    actor_prefix = os.environ.get("ATOMRL_TEACHER_ACTOR_PREFIX", "kimi-k3-sddd-teacher")
    weights_path = (
        str(shared_dir / "teacher-static-weights.pt")
        if pro_teacher_model is None
        else None
    )
    runtime_overrides = _runtime_overrides(
        overrides,
        gpus_per_node=gpus_per_node,
        teacher_replicas=teacher_replicas,
        actor_prefix=actor_prefix,
        weights_path=weights_path,
        master_addr=f"{master_host}:{master_port_value}",
        metadata_server=f"http://{master_host}:{master_info['http_port']}/metadata",
        protocol=mooncake_protocol,
        devices=mooncake_devices,
        global_segment_size=os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE", "256GB"),
        local_buffer_size=os.environ.get("MOONCAKE_LOCAL_BUFFER_SIZE", "8GB"),
        lease_ttl_s=mooncake_lease_ttl,
    )

    teacher_cls = ray.remote(AtomTeacherRayActor)
    teacher_actors = []
    draft_actor = None
    try:
        for index, node in enumerate(teacher_nodes):
            ip = node["NodeManagerAddress"]
            actor = teacher_cls.options(
                num_gpus=gpus_per_node,
                num_cpus=1,
                max_concurrency=1,
                resources={f"node:{ip}": 0.001},
                name=f"{actor_prefix}-{index}",
            ).remote(config, runtime_overrides, index)
            teacher_actors.append(actor)

        identities = ray.get([actor.identity.remote() for actor in teacher_actors])
        for identity in identities:
            print(f"Teacher replica: {identity}", flush=True)

        if weights_path is not None:
            exported = ray.get(
                teacher_actors[0].export_static_weights.remote(weights_path)
            )
            print(f"Teacher static weights exported: {exported}", flush=True)

        draft_ip = draft_node["NodeManagerAddress"]
        launcher_cls = ray.remote(NodeLauncher)
        draft_actor = launcher_cls.options(
            num_gpus=gpus_per_node,
            num_cpus=1,
            resources={f"node:{draft_ip}": 0.001},
            name="kimi-k3-sddd-draft",
        ).remote()
        identity = ray.get(draft_actor.identity.remote())
        print(f"Draft node: {identity}", flush=True)

        exit_code = ray.get(
            draft_actor.run.remote(
                node_rank=0,
                num_nodes=1,
                gpus_per_node=gpus_per_node,
                master_addr=str(identity["ip"]),
                master_port=master_port,
                config=config,
                overrides=runtime_overrides,
                repo_root=repo_root,
                log_dir=log_dir,
                pro_teacher_model=pro_teacher_model,
            )
        )
        if exit_code != 0:
            print(f"draft torchrun failed: exit={exit_code}", file=sys.stderr)
            return 1
        print(
            f"K3 SDDD {teacher_replicas}-teacher + 1-draft job completed",
            flush=True,
        )
        return 0
    finally:
        shutdown_refs = [actor.shutdown.remote() for actor in teacher_actors]
        if shutdown_refs:
            try:
                ray.get(shutdown_refs, timeout=60)
            # Any failure to shut down cleanly ends in the same forced kill.
            except Exception as exc:  # noqa: BLE001 -- boundary
                print(f"teacher shutdown warning: {exc}", file=sys.stderr)
                # A failed draft may leave long extraction calls ahead of
                # shutdown in each actor's single-threaded mailbox. Kill the
                # actors before stopping Mooncake so they stop publishing to
                # a master that is going away. run_multinode_rank.sh removes
                # each node's container on exit, which ends any engine worker
                # a killed actor left behind.
                for actor in teacher_actors:
                    try:
                        ray.kill(actor, no_restart=True)
                    # The actor may already be gone.
                    except Exception:  # noqa: BLE001, S110 -- boundary
                        pass
        mooncake_master.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
