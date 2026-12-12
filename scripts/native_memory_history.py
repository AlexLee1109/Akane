"""Admission settings for reproducing retired native experiments."""

from app.ai.background.l2_memory import NativeMemoryPolicy

GEMMA_SOLO_ENTRY_BYTES = 12_199_198_720
QWEN_SOLO_ENTRY_BYTES = 12_976_652_288 + 512 * 2**20
RECALIBRATED_MEMORY = NativeMemoryPolicy(
    gemma_allocation_bytes=6 * 2**30,
    qwen_allocation_bytes=6656 * 2**20,
    running_reserve_bytes=1536 * 2**20,
    cold_load_allowance_bytes=512 * 2**20,
    entry_available_percent=20,
    running_available_percent=10,
    swap_limit_mib=0,
    pageout_limit_mib=8,
)
NATIVE_OVERLAP_RESERVE = RECALIBRATED_MEMORY.required_bytes(RECALIBRATED_MEMORY.cold_load_allowance_bytes)
