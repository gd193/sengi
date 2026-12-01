"""Reviewed exceptions for comparisons against Sengi on the full-suite fixtures."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldMismatch:
    field: str
    reference: tuple
    sengi: tuple


@dataclass(frozen=True)
class ExpectedMismatch:
    reason: str
    rows: tuple[int, ...]
    fields: tuple[FieldMismatch, ...]


# Keys contain the digest of the complete Case and the reference adapter.
# Witness values are ordered by query row. Complete all_hits distances are
# sorted and exclude padding. The original FP64 geometry audit established
# the missed or spurious faces. The OptiX witnesses also agree with the
# recorded Warp omissions, and cuBQL independently confirms the Sengi hits.
EXPECTED_MISMATCHES = {
    # sphere/large first_hit
    ("6554ea3b805b9ffd42f448733a9552a215d8c07b9ce77a979f5eeac13b567f66", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 3988.",
        (6907,),
        (
            FieldMismatch("distance", (3.6353621,), (1.9371102,)),
        ),
    ),
    # sphere/large count_hits
    ("a71d83aa7b44b8d6013ad577a7c8369f0837a272865dff971b732ae50c5d2da6", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 3988.",
        (6907,),
        (
            FieldMismatch("value", (1,), (2,)),
        ),
    ),
    # sphere/large all_hits
    ("cae278188c0965f46e6e3379d352001d35658e4759767fe6a9d38e9230150705", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 3988.",
        (6907,),
        (
            FieldMismatch("count", (1,), (2,)),
            FieldMismatch("distance", ((3.6353621,),), ((1.9371102, 3.6353621),)),
        ),
    ),
    # sphere/82k count_hits
    ("949864195024d1190607d2eb297c5cd72f03500588b07a843bde6f9368f7dc6f", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 9144.",
        (891,),
        (
            FieldMismatch("value", (1,), (2,)),
        ),
    ),
    # sphere/82k all_hits
    ("571e2eb0422a2dc9e4220694f7d3869bd60b7ed9e0a0d2700fe4c611e87d333f", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 9144.",
        (891,),
        (
            FieldMismatch("count", (1,), (2,)),
            FieldMismatch("distance", ((4.311451,),), ((4.3114505, 5.3470526),)),
        ),
    ),
    # sphere/328k count_hits
    ("4ab7499c86f08b8c19b4203a6e809aea529f6d0069bce767a9313d9c788c01e4", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 228288.",
        (1217,),
        (
            FieldMismatch("value", (1,), (2,)),
        ),
    ),
    # sphere/328k all_hits
    ("4a374088973606fa115928c3adde5b14b864a81938cc1d1290ba5c4eada0743e", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 228288.",
        (1217,),
        (
            FieldMismatch("count", (1,), (2,)),
            FieldMismatch("distance", ((4.5443869,),), ((4.5443864, 5.7098637),)),
        ),
    ),
    # sphere/1.3m first_hit
    ("8b01f141e02f2108a5ad4a20204f239425159c7ec6a10b96f0ebf4d83d97c488", "cubql"): ExpectedMismatch(
        "cuBQL misses near-edge crossings on faces 416847 and 65459.",
        (6049, 8128),
        (
            FieldMismatch("distance", (2.9906504, 5.8457041), (1.8077139, 4.5673666)),
        ),
    ),
    # sphere/1.3m count_hits
    ("ed3719c75caa5f647c900d7d412454b29bc50e5fb25b2b99ca08c30aa1e74b42", "cubql"): ExpectedMismatch(
        "cuBQL misses near-edge crossings on faces 416847 and 65459.",
        (6049, 8128),
        (
            FieldMismatch("value", (1, 1), (2, 2)),
        ),
    ),
    # sphere/1.3m all_hits
    ("7073404b395959572ab27eb8dbd1a98635dbda39366c2097f6e7087ce943ef8b", "cubql"): ExpectedMismatch(
        "cuBQL misses near-edge crossings on faces 416847 and 65459.",
        (6049, 8128),
        (
            FieldMismatch("count", (1, 1), (2, 2)),
            FieldMismatch(
                "distance",
                ((2.9906504,), (5.8457041,)),
                ((1.8077139, 2.9906507), (4.5673666, 5.8457041)),
            ),
        ),
    ),
    # torus/82k count_hits
    ("0212ccefcbd322a911a9d8595b97629bb5a76052631c5dcffd0eee259bb268bd", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 7406.",
        (3048,),
        (
            FieldMismatch("value", (3,), (4,)),
        ),
    ),
    # torus/82k all_hits
    ("5b26181619e6d7203f92cacf1061797aa8ecbe52d338cd1d162f776f5469db58", "cubql"): ExpectedMismatch(
        "cuBQL misses the near-edge crossing on face 7406.",
        (3048,),
        (
            FieldMismatch("count", (3,), (4,)),
            FieldMismatch(
                "distance",
                ((3.4559, 3.9881194, 4.7195392),),
                ((3.4559, 3.9881194, 4.7195392, 5.3007417),),
            ),
        ),
    ),
    # bunny/82k count_hits
    ("0672e4ee58705e3108c70733d13fc380b2ed6c20591bed05bd712df27a363fc6", "cubql"): ExpectedMismatch(
        "cuBQL reports a spurious crossing outside face 25904.",
        (7593,),
        (
            FieldMismatch("value", (3,), (2,)),
        ),
    ),
    # bunny/82k all_hits
    ("d8138085702ddb979eac1e1559f7c8a4a7842d0300e7caf8a77e9ffdb2d39a83", "cubql"): ExpectedMismatch(
        "cuBQL reports a spurious crossing outside face 25904.",
        (7593,),
        (
            FieldMismatch("count", (3,), (2,)),
            FieldMismatch(
                "distance",
                ((3.2523501, 3.2523501, 3.96718),),
                ((3.2523501, 3.96718),),
            ),
        ),
    ),
    # bunny/328k count_hits
    ("6e7c1ab329c93286d38d3e91e7bd2761613ff2b1911955739683643cd03b9035", "cubql"): ExpectedMismatch(
        "cuBQL reports spurious crossings outside faces 203192 and 103616.",
        (6936, 7593),
        (
            FieldMismatch("value", (3, 3), (2, 2)),
        ),
    ),
    # bunny/328k all_hits
    ("f6f48ae176c76a5cf0a5be8dff6c9994634b3fe027f2daa615e9c03b2699f67f", "cubql"): ExpectedMismatch(
        "cuBQL reports spurious crossings outside faces 203192 and 103616.",
        (6936, 7593),
        (
            FieldMismatch("count", (3, 3), (2, 2)),
            FieldMismatch(
                "distance",
                ((1.8212821, 2.8565359, 2.8565361), (3.2523501, 3.2523501, 3.96718)),
                ((1.821282, 2.8565361), (3.2523501, 3.9671805)),
            ),
        ),
    ),
    # bunny/1.3m count_hits
    ("1c233fefef0456a08faf2b7ed5786dcdf9b15f71e253175e12883f97ff2ed3b1", "cubql"): ExpectedMismatch(
        "cuBQL reports spurious crossings outside faces 812769 and 414465.",
        (6936, 7593),
        (
            FieldMismatch("value", (3, 3), (2, 2)),
        ),
    ),
    # bunny/1.3m all_hits
    ("4b91ca810420a0c39565ac20f9e967d9bf2777388600f35cc772101a5b293161", "cubql"): ExpectedMismatch(
        "cuBQL reports spurious crossings outside faces 812769 and 414465.",
        (6936, 7593),
        (
            FieldMismatch("count", (3, 3), (2, 2)),
            FieldMismatch(
                "distance",
                ((1.8212821, 2.8565359, 2.8565361), (3.2523501, 3.2523501, 3.96718)),
                ((1.8212821, 2.8565361), (3.2523501, 3.9671805)),
            ),
        ),
    ),
    # armadillo/medium first_hit
    ("067970a942ab965d9e1162147f8c63b0540049f37800040953b0c0a80616b196", "warp"): ExpectedMismatch(
        "Warp misses near-edge crossings on faces 4442 and 563.",
        (2386,),
        (
            FieldMismatch("distance", (2.4722962,), (2.3985724,)),
        ),
    ),
    # armadillo/medium first_hit
    ("067970a942ab965d9e1162147f8c63b0540049f37800040953b0c0a80616b196", "optix"): ExpectedMismatch(
        "OptiX misses near-edge crossings on faces 4442 and 563.",
        (2386,),
        (
            FieldMismatch("distance", (2.4722962,), (2.3985724,)),
        ),
    ),
    # armadillo/medium count_hits
    ("11e9073153f45ae891a89cf36b3c54900a1ee185fbe752d30b29e6742658412d", "warp"): ExpectedMismatch(
        "Warp misses near-edge crossings on faces 4442 and 563.",
        (2386,),
        (
            FieldMismatch("value", (2,), (4,)),
        ),
    ),
    # armadillo/medium count_hits
    ("11e9073153f45ae891a89cf36b3c54900a1ee185fbe752d30b29e6742658412d", "optix"): ExpectedMismatch(
        "OptiX misses near-edge crossings on faces 4442 and 563.",
        (2386,),
        (
            FieldMismatch("value", (2,), (4,)),
        ),
    ),
    # armadillo/medium all_hits
    ("a1e4d6cbc7d6ff922e5ce50659124d756f40417f9cef9cbb80cae4ec00a4009d", "optix"): ExpectedMismatch(
        "OptiX misses near-edge crossings on faces 4442 and 563.",
        (2386,),
        (
            FieldMismatch("count", (2,), (4,)),
            FieldMismatch(
                "distance",
                ((2.4722962, 2.5125885),),
                ((2.3985724, 2.3985729, 2.4722962, 2.5125885),),
            ),
        ),
    ),
}
