"""Time the resident GPU stable sort-to-permutation utility."""

import json
from dataclasses import dataclass
from statistics import median

import numpy as np
import warp as wp

from benchmarks.execution import Timing
from benchmarks.ledger import environment, record_path
from benchmarks.results import digest, write_json
from benchmarks.timing import measure
from sengi.warp.sort import sort_permutation_device


@dataclass
class _SortLaunch:
    keys: wp.array
    bits: int
    block_dim = 256  # Warp's default CUDA launch block size.
    outputs = ()

    @property
    def device(self):
        return self.keys.device

    def __call__(self):
        sort_permutation_device(self.keys, end_bit=self.bits)


def _measure(device, config, timing):
    rows = []
    rng = np.random.default_rng(config["seed"])
    for bits in config["bits"]:
        for count in config["key_counts"]:
            keys = wp.array(
                rng.integers(0, 1 << bits, count, dtype=np.uint64),
                dtype=wp.uint64,
                device=device,
            )
            _, samples, metadata = measure(
                _SortLaunch(keys, bits), timing, record_clocks=True
            )
            center = median(samples)
            metadata["timing_scope"] = "resident sort-to-permutation"
            rows.append(
                {
                    "bits": bits,
                    "key_count": count,
                    "median_ms": center,
                    "samples_ms": samples,
                    "mad_ms": median(abs(x - center) for x in samples),
                    "million_keys_per_second": count / (1000 * center),
                    "metadata": metadata,
                }
            )
    return rows


def run(args, hardware):
    timing = Timing(launches=args.launches, repeats=args.repeats, warmups=args.warmups)
    config = {
        "key_counts": (1_000_000, 10_000_000),
        "bits": (48, 63),
        "seed": 42,
        "launches": args.launches,
        "repeats": args.repeats,
        "warmups": timing.warmups,
        "graph_warmup_ms": timing.graph_warmup_ms,
    }
    suite_env = environment(hardware)
    record = record_path(suite_env=suite_env) / "sort" / f"{digest(config)}.json"
    if record.is_file():
        result = json.loads(record.read_text())
        print(f"Reused {record}")
    else:
        device = wp.get_device("cuda:0")
        result = {
            "config": config,
            "hardware": hardware,
            "rows": _measure(device, config, timing),
        }
        write_json(record, result)
        print(f"Recorded {record}")
    write_json(args.output / "sort.json", result)
    for row in result["rows"]:
        print(
            f"{row['bits']} bits, {row['key_count']:,} keys  "
            f"{row['median_ms']:.3f} ms  {row['million_keys_per_second']:.1f} million keys/s"
        )
    return 0
