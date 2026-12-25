#![forbid(unsafe_code)]
//! Unbounded Verus proofs for `TriadUniversalArena` 24-partition 64-byte alignment,
//! contiguous zero-gap packing, pairwise byte-disjointness, and `< 1.2 MB` SRAM bound.

use vstd::prelude::*;

verus! {

pub const TRIAD_ARENA_PARTITIONS: usize = 24;
pub const TRIAD_ARENA_EXACT_BYTES: usize = 894_912;
pub const TRIAD_ARENA_CEILING_BYTES: usize = 1_258_291;
pub const TRIAD_ARENA_ALIGN: usize = 64;

pub open spec fn spec_partition_offset(i: int) -> nat {
    if i == 0 { 0 }
    else if i == 1 { 65_536 }
    else if i == 2 { 131_072 }
    else if i == 3 { 196_608 }
    else if i == 4 { 262_144 }
    else if i == 5 { 786_432 }
    else if i == 6 { 802_816 }
    else if i == 7 { 819_200 }
    else if i == 8 { 835_584 }
    else if i == 9 { 851_968 }
    else if i == 10 { 868_352 }
    else if i == 11 { 884_736 }
    else if i == 12 { 885_760 }
    else if i == 13 { 886_784 }
    else if i == 14 { 886_848 }
    else if i == 15 { 886_912 }
    else if i == 16 { 886_976 }
    else if i == 17 { 887_168 }
    else if i == 18 { 887_360 }
    else if i == 19 { 887_552 }
    else if i == 20 { 890_624 }
    else if i == 21 { 894_720 }
    else if i == 22 { 894_784 }
    else if i == 23 { 894_848 }
    else { 0 }
}

pub open spec fn spec_partition_size(i: int) -> nat {
    if i == 0 { 65_536 }
    else if i == 1 { 65_536 }
    else if i == 2 { 65_536 }
    else if i == 3 { 65_536 }
    else if i == 4 { 524_288 }
    else if i == 5 { 16_384 }
    else if i == 6 { 16_384 }
    else if i == 7 { 16_384 }
    else if i == 8 { 16_384 }
    else if i == 9 { 16_384 }
    else if i == 10 { 16_384 }
    else if i == 11 { 1_024 }
    else if i == 12 { 1_024 }
    else if i == 13 { 64 }
    else if i == 14 { 64 }
    else if i == 15 { 64 }
    else if i == 16 { 192 }
    else if i == 17 { 192 }
    else if i == 18 { 192 }
    else if i == 19 { 3_072 }
    else if i == 20 { 4_096 }
    else if i == 21 { 64 }
    else if i == 22 { 64 }
    else if i == 23 { 64 }
    else { 0 }
}

/// Proves all 24 partitions of `TriadUniversalArena` are 64B-aligned, strictly non-empty,
/// contiguously packed without gaps, pairwise byte-disjoint, and total `894,912 B <= 1,258,291 B`.
pub proof fn verify_triad_arena_24_partitions()
    ensures
        forall|i: int| 0 <= i < 24 ==>
            spec_partition_offset(i) % 64 == 0 && spec_partition_size(i) > 0,
        forall|i: int| 0 <= i < 23 ==>
            spec_partition_offset(i) + spec_partition_size(i) == spec_partition_offset(i + 1),
        forall|i: int, j: int| 0 <= i < j && j < 24 ==>
            spec_partition_offset(i) + spec_partition_size(i) <= spec_partition_offset(j),
        spec_partition_offset(23) + spec_partition_size(23) == TRIAD_ARENA_EXACT_BYTES,
        TRIAD_ARENA_EXACT_BYTES % TRIAD_ARENA_ALIGN == 0,
        TRIAD_ARENA_EXACT_BYTES <= TRIAD_ARENA_CEILING_BYTES,
{
    assert forall|i: int| 0 <= i < 24 implies
        spec_partition_offset(i) % 64 == 0 && spec_partition_size(i) > 0 by {};
    assert forall|i: int| 0 <= i < 23 implies
        spec_partition_offset(i) + spec_partition_size(i) == spec_partition_offset(i + 1) by {};
    assert forall|i: int, j: int| 0 <= i < j && j < 24 implies
        spec_partition_offset(i) + spec_partition_size(i) <= spec_partition_offset(j) by {};
}

/// Runtime-executable verified partition checker returning exact arena size (`894,912 B`).
pub fn check_triad_arena_layout() -> (total_bytes: usize)
    ensures
        total_bytes == TRIAD_ARENA_EXACT_BYTES,
        total_bytes % 64 == 0,
        total_bytes <= TRIAD_ARENA_CEILING_BYTES,
{
    let offsets: [usize; 24] = [
        0, 65_536, 131_072, 196_608, 262_144, 786_432, 802_816, 819_200,
        835_584, 851_968, 868_352, 884_736, 885_760, 886_784, 886_848, 886_912,
        886_976, 887_168, 887_360, 887_552, 890_624, 894_720, 894_784, 894_848,
    ];
    let sizes: [usize; 24] = [
        65_536, 65_536, 65_536, 65_536, 524_288, 16_384, 16_384, 16_384,
        16_384, 16_384, 16_384, 1_024, 1_024, 64, 64, 64,
        192, 192, 192, 3_072, 4_096, 64, 64, 64,
    ];
    proof {
        verify_triad_arena_24_partitions();
    }
    let mut end: usize = 0;
    let mut i: usize = 0;
    while i < 24
        invariant
            0 <= i <= 24,
            forall|k: int| 0 <= k < 24 ==> offsets[k] as nat == spec_partition_offset(k),
            forall|k: int| 0 <= k < 24 ==> sizes[k] as nat == spec_partition_size(k),
            i < 24 ==> end as nat == spec_partition_offset(i as int),
            i == 24 ==> end == TRIAD_ARENA_EXACT_BYTES,
        decreases 24 - i,
    {
        proof {
            verify_triad_arena_24_partitions();
            if i < 23 {
                assert(spec_partition_offset(i as int) + spec_partition_size(i as int)
                    == spec_partition_offset((i + 1) as int));
                assert(spec_partition_offset((i + 1) as int) <= TRIAD_ARENA_EXACT_BYTES);
            } else {
                assert(spec_partition_offset(23) + spec_partition_size(23) == TRIAD_ARENA_EXACT_BYTES);
            }
        }
        end = offsets[i] + sizes[i];
        i = i + 1;
    }
    end
}

} // verus!
