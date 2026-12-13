/// Whether a catalog model can run here, and what stands in the way (DESIGN.md §10): ``ModelHost/capability(for:in:store:registry:device:)``.
public enum ModelCapability: Sendable, Hashable, CustomStringConvertible {
    /// Installed for this device, with a driver this build loads.
    case ready
    /// Runs here once `bytes` more are downloaded (what an interrupted download staged is not counted again).
    case needsDownload(bytes: Int64)
    /// Would run here, but the volume the store downloads to has `available` bytes free, fewer than the `needed` left.
    case insufficientStorage(needed: Int64, available: Int64)
    /// The catalog entry has no variant for this device (platform, architecture or memory).
    case unsupportedDevice
    /// The model's driver is not one this registry loads (its module isn't linked, or the id is outside this build's
    /// driver catalog).
    case unsupportedDriver(DriverID)

    /// Whether ``ModelHost/prepare(_:in:store:registry:device:progress:)`` can make it ready: it is, or it only needs a
    /// download that fits.
    public var isAvailable: Bool {
        switch self {
        case .ready, .needsDownload: true
        case .insufficientStorage, .unsupportedDevice, .unsupportedDriver: false
        }
    }

    public var description: String {
        switch self {
        case .ready: "ready"
        case .needsDownload(let bytes): "needs a \(bytes)-byte download"
        case .insufficientStorage(let needed, let available): "needs \(needed) bytes of storage, \(available) free"
        case .unsupportedDevice: "no variant for this device"
        case .unsupportedDriver(let driver): "driver '\(driver)' is not supported here"
        }
    }
}

extension ModelHost {
    /// Where catalog model `id` stands on `device`: ``ModelCapability/ready`` once `store` holds it, else what it still
    /// needs or why it can't run here. Reads no model bytes and downloads nothing, so it is cheap enough for a settings
    /// screen. Throws for an id the catalog doesn't have (``AetherError/unknownModel(id:)``).
    public nonisolated func capability(
        for id: String, in catalog: Catalog = .builtin, store: ModelStore, registry: Registry, device: Device = .current
    ) async throws -> ModelCapability {
        let ref: ModelRef
        do {
            ref = try ModelRef.resolve(id, in: catalog, for: device)
        } catch .unsupportedDevice {
            return .unsupportedDevice
        }
        return try await capability(for: ref, store: store, registry: registry)
    }

    /// Where the resolved `ref` stands: see ``capability(for:in:store:registry:device:)``.
    public nonisolated func capability(for ref: ModelRef, store: ModelStore, registry: Registry) async throws -> ModelCapability {
        guard registry.supports(ref.driver) else { return .unsupportedDriver(ref.driver) }
        let pending = try await store.pendingInstall(ref)
        if pending.missingBytes == 0, await store.installed(ref) != nil { return .ready }
        if pending.exceedsAvailableSpace, let available = pending.availableBytes {
            return .insufficientStorage(needed: pending.missingBytes, available: available)
        }
        return .needsDownload(bytes: pending.missingBytes)
    }

    /// Prefetches catalog model `id` for `device`: resolves it, checks that `registry` has its driver (so an
    /// unsupported model never downloads), and installs it into `store`, reporting `progress`. Returns the bundle;
    /// loading stays lazy, on the first request. Concurrent calls share one download.
    ///
    /// Throws ``AetherError/unsupportedDevice(catalogID:platform:architecture:)``,
    /// ``AetherError/unsupported(driver:)``, ``AetherError/capacity(what:needed:available:)`` when the volume is too
    /// small, or the download's own errors.
    @discardableResult
    public nonisolated func prepare(
        _ id: String, in catalog: Catalog = .builtin, store: ModelStore, registry: Registry, device: Device = .current,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> InstalledBundle {
        let ref = try ModelRef.resolve(id, in: catalog, for: device)
        try registry.require(ref)
        return try await store.install(ref, progress: progress)
    }
}
