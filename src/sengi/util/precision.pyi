from dataclasses import dataclass

from sengi.util.headers import NativeHeaders

@dataclass(frozen=True)
class Arithmetic:
    name: str
    native_type: str
    native: NativeHeaders

FP32: Arithmetic
CFP32: Arithmetic

def normalize_arithmetic(arithmetic: Arithmetic) -> Arithmetic: ...
