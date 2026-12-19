#!/usr/bin/env python3
"""Generate deterministic Tiny Qwen4 weights and PyTorch Golden Parity fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from qwen4_reference import TinyQwen4Config, TinyQwen4Model


def initialize_deterministic_model(config: TinyQwen4Config, seed: int) -> TinyQwen4Model:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = TinyQwen4Model(config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.uniform_(-1.0, 0.5)
            elif name.endswith("dt_bias"):
                param.uniform_(-0.2, 0.2)
            elif "norm" in name and param.ndim == 1:
                if "linear_attn.norm" in name:
                    param.fill_(1.0).add_(torch.randn_like(param) * 0.05)
                else:
                    # Qwen4RMSNorm は (1 + weight) なので 0 近傍に初期化
                    param.normal_(0.0, 0.05)
            else:
                param.normal_(0.0, 0.08)
    model.eval()
    return model


def generate(output_dir: Path, seed: int = 20261219) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = TinyQwen4Config()
    model = initialize_deterministic_model(config, seed=seed)

    # 固定トークン列（BOS=1, 一般トークン, EOS=2 を含め PLE セグメント境界も検証可能にする）
    input_ids = torch.tensor([[1, 17, 42, 7, 128, 2, 19, 88]], dtype=torch.int64)
    trace = model.forward_with_trace(input_ids)

    config_path = output_dir / "config.json"
    config_path.write_text(
        json.dumps(config.to_config_json(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    weights = model.export_official_state_dict()
    model_path = output_dir / "model.safetensors"
    golden_path = output_dir / "golden.safetensors"
    save_file(
        weights,
        str(model_path),
        metadata={"generator": "Tools/reference/generate_tiny_golden.py", "seed": str(seed)},
    )
    save_file(
        trace,
        str(golden_path),
        metadata={"generator": "Tools/reference/generate_tiny_golden.py", "seed": str(seed)},
    )
    model_path.chmod(0o644)
    golden_path.chmod(0o644)
    print(f"Generated Tiny Qwen4 fixtures in {output_dir}")
    print(f"  weights: {len(weights)} tensors")
    print(f"  golden : {len(trace)} tensors, next_token_id={trace['next_token_id'].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tiny Qwen4 Golden Parity fixtures")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Tests/AmatsubameModelTests/Fixtures/tiny-qwen4"),
    )
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    generate(args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
