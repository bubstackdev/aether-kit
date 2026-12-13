// AetherHost: ModelHost, residency and capability (DESIGN.md §10).
// GPU coordination (SharedGPULease, GPUAdmission, PriorityInferenceQueue, GPUJob), ModelHost (per-model lifecycle under
// memory pressure, measured residency with LRU eviction) and host-managed loading for every Registry family
// (HostedLoading.swift). capability() lands with the rest of M6.
@_exported public import AetherRuntime
@_exported public import AetherCore
