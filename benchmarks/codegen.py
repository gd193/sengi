"""Fingerprint the cubins emitted by Warp for the suite's launch bindings."""

import re
import shutil
import subprocess
import sys
from pathlib import Path
from struct import Struct

from benchmarks.results import digest, file_hash, write_json

STATS = ("registers", "stack_bytes", "spill_bytes", "local_loads", "local_stores", "instructions")
_FUNCTION = re.compile(r"^\s*Function\s+:?\s*(\w+):?\s*$")
_INSTRUCTION = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+(.+?);")
_ENCODING = re.compile(r"/\*\s*(0x[0-9a-fA-F]{16})\s*\*/")


def cuobjdump():
    path = shutil.which("cuobjdump") or Path(sys.executable).with_name("cuobjdump")
    if not Path(path).is_file():
        raise ValueError("cuobjdump is required to inspect Warp cubins")
    return str(path)


# CUDA cubins emitted by Warp on the supported Linux hosts are ELF64 LE.
_ELF_HEADER = Struct("<16sHHIQQQIHHHHHH")
_ELF_SECTION = Struct("<IIQQQQIIQQ")
_ELF_SYMBOL = Struct("<IBBHQQ")
_ELF_REL = Struct("<QQ")
_ELF_RELA = Struct("<QQq")


def _inspect_elf(path, functions):
    binary = path.read_bytes()
    header = _ELF_HEADER.unpack_from(binary)
    if not header[0].startswith(b"\x7fELF\x02\x01") or header[2] != 190:
        raise ValueError(f"expected a little-endian ELF64 CUDA cubin: {path}")
    section_offset, section_size, count, string_index = header[6], *header[11:14]
    if section_size != _ELF_SECTION.size or not count:
        raise ValueError(f"unsupported cubin section table: {path}")
    sections = [
        _ELF_SECTION.unpack_from(binary, section_offset + i * section_size)
        for i in range(count)
    ]

    def contents(index):
        _, _, _, _, offset, size, *_ = sections[index]
        return binary[offset:offset + size]

    def string(table, offset):
        end = table.index(0, offset)
        return table[offset:end].decode()

    names = [string(contents(string_index), section[0]) for section in sections]

    def section_identity(index):
        name = names[index]
        prefix, separator, suffix = name.rpartition(".")
        if separator and suffix in functions:
            return [prefix, functions[suffix]]
        return [name]

    data = []
    relocations = []
    callees = set()
    for index, name in enumerate(names):
        _, kind, _, _, _, size, link, target, alignment, _ = sections[index]
        if kind == 2:  # SHT_SYMTAB
            strings = contents(link)
            for offset, info, other, section, _, _ in _ELF_SYMBOL.iter_unpack(contents(index)):
                # STT_FUNC, excluding CUDA STO_ENTRY, in an executable section.
                # Local device functions can share a kernel's text section.
                executable = 0 < section < count and sections[section][2] & 4
                if executable and info & 0xF == 2 and not other & 0x10:
                    callees.add(string(strings, offset))
        if name.startswith((".nv.constant", ".nv.global", ".nv.rel.")):
            # Include whole loaded banks conservatively, including indirect reads
            # whose offsets cannot be inferred from individual instructions.
            data.append([section_identity(index), size, alignment,
                         contents(index).hex() if kind != 8 else None])
        if kind not in {4, 9} or not sections[target][2] & 2:
            continue  # Exclude relocations for debug and other non-loaded sections.
        strings = contents(sections[link][6])
        symbols = contents(link)
        records = _ELF_RELA if kind == 4 else _ELF_REL
        for offset, info, *addend in records.iter_unpack(contents(index)):
            symbol_name, _, _, section, value, _ = _ELF_SYMBOL.unpack_from(
                symbols, (info >> 32) * _ELF_SYMBOL.size
            )
            # Resolve internal symbols by section and offset. A changed build can
            # rename a Warp function or renumber the ELF symbol table.
            if 0 < section < count:
                symbol = [section_identity(section), value - sections[section][3]]
            else:
                symbol = [section, string(strings, symbol_name), value]
            relocations.append([section_identity(target), offset, info & 0xFFFFFFFF, addend, symbol])
    return digest([sorted(data), sorted(relocations, key=digest)]), sorted(callees)


_FP64 = ("DADD", "DFMA", "DMUL", "DSET", "DMNMX", "DMMA", "MUFU.RCP64", "MUFU.RSQ64")


def inspect_cubin(path, *, include_operations=False):
    tool = cuobjdump()
    output = subprocess.check_output(
        [tool, "--dump-resource-usage", "--dump-sass", str(path)], text=True
    )
    resources = {}
    code = {}
    name = None
    for line in output.splitlines():
        if match := _FUNCTION.match(line):
            name = match[1].removeprefix(":").strip().rstrip(":")
        if not name:
            continue
        if "REG:" in line:
            resources[name] = {key: int(value) for key, value in re.findall(r"(\w+(?:\[\d+\])?)\s*:\s*(\d+)", line)}
        if match := _INSTRUCTION.match(line):
            instructions, encodings = code.setdefault(name, ([], []))
            instructions.append(match[1].split())
        if (match := _ENCODING.search(line)) and name in code:
            code[name][1].append(match[1])
    if not code or not resources:
        raise ValueError(f"could not read SASS and resource records from {path}")
    # Machine encodings retain scheduling bits and relative branches. Symbol
    # names, printed instruction addresses and build paths never enter the hash.
    runtime_data, callees = _inspect_elf(path, {name: digest(code[name][1]) for name in resources})
    kernels = []
    for name, usage in resources.items():
        instructions, encodings = code[name]
        if len(encodings) != 2 * len(instructions):
            raise ValueError(f"incomplete instruction encodings in {path} for {name}")
        operations = [next(word for word in insn if not word.startswith("@")) for insn in instructions]
        kernels.append({
            "sass": digest(encodings),
            "runtime_data": runtime_data,
            "resources": usage,
            "registers": usage["REG"],
            "stack_bytes": usage["STACK"],
            # Resource records expose the stack and local allocations, which may
            # contain explicit arrays as well as spills. They cannot separate them.
            "spill_bytes": 0 if usage["STACK"] == usage["LOCAL"] == 0 else None,
            "local_loads": sum(op.split(".")[0] == "LDL" for op in operations),
            "local_stores": sum(op.split(".")[0] == "STL" for op in operations),
            "instructions": len(instructions),
            "fp64_instructions": sum(op.startswith(_FP64) or ".F64" in op for op in operations),
        })
        if include_operations:
            kernels[-1]["name"] = name
            kernels[-1]["operations"] = sorted(set(operations))
            # Report all non-entry device functions defined in the cubin.
            kernels[-1]["callees"] = callees
    return sorted(kernels, key=lambda kernel: kernel["sass"])


def load_kernels(calls, device):
    import warp as wp

    loaded = set()
    for call in calls:
        key = call.kernel.module, call.block_dim
        if key not in loaded:
            wp.load_module(call.kernel.module, device=device, block_dim=call.block_dim)
            loaded.add(key)


def kernel_cubin(kernel, device, block_dim):
    import warp as wp

    identifier = kernel.module.get_module_identifier(block_dim=block_dim)
    folder = Path(wp.config.kernel_cache_dir) / identifier
    paths = list(folder.glob(f"{identifier}.sm{device.get_cuda_compile_arch()}*.cubin"))
    if len(paths) != 1:
        raise ValueError(f"expected one Warp cubin for {kernel.key} in {folder}, found {paths}")
    return paths[0]


def fingerprints(jobs, options, *, report_cubin=False):
    import json

    import warp as wp

    from benchmarks.adapters import sengi
    from sengi import bvh

    device = wp.get_device(options.device)
    calls = {}
    mapping = {}
    for cid, (case, primitive, _, support) in jobs.items():
        if support["sengi"]:
            continue
        # The remaining parameters prepare data or select output shapes only.
        params = {
            k: v for k, v in case.parameters.items()
            if k in {"k", "cache_bounds", "packed_nodes", "group_leaves", "count_limit"}
        }
        label = f"{primitive}/{case.query}/{case.metric}"
        if params:
            label += "/" + json.dumps(params, sort_keys=True, separators=(",", ":"))
        mapping[cid] = label
        if label not in calls:
            calls[label] = sengi.launch_query(case, bvh.IndexSpec(sengi.PRIMITIVES[primitive]),
                                              options.block_dim, arithmetic=options.arithmetic)

    load_kernels(calls.values(), device)
    kernels = {}
    inspected = {}
    inspector = [file_hash(Path(__file__)), file_hash(Path(cuobjdump()))]
    for label, call in calls.items():
        module = call.kernel.module
        identifier = module.get_module_identifier(block_dim=call.block_dim)
        if identifier not in inspected:
            cubin = kernel_cubin(call.kernel, device, call.block_dim)
            key = digest([file_hash(cubin), inspector])
            cached = Path(wp.config.kernel_cache_dir).parent / "sass" / f"{key}.json"
            if cached.is_file():
                inspection = json.loads(cached.read_text())
            else:
                inspection = inspect_cubin(cubin)
                write_json(cached, inspection)
            inspected[identifier] = inspection
        kernels[label] = [dict(kernel, block_dim=call.block_dim) for kernel in inspected[identifier]]
    result = {"cases": mapping, "kernels": kernels}
    if report_cubin:
        call, = calls.values()
        result["cubin"] = str(kernel_cubin(call.kernel, device, call.block_dim))
    return result
