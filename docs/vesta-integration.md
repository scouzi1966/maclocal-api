# Integrating AFMKit into Vesta

This example uses the same AFMKit version as maclocal-api. Vesta imports
provider products directly and has no dependency on the AFM server or CLI.

## Package Dependency

Pin the public AFMKit package to the version used in [Package.swift](../Package.swift).

```swift
.package(
    url: "https://github.com/scouzi1966/AFMKit.git",
    exact: "0.1.23"
)
```

Production consumers must commit the matching resolved version and revision
before publication. Do not use a branch or revision requirement for release
builds.

Select the products your app target needs.

```swift
.product(name: "AFMKitCore", package: "AFMKit")
.product(name: "AFMOpenAICompat", package: "AFMKit")
.product(name: "AFMKitMLX", package: "AFMKit")
.product(name: "AFMKitApple", package: "AFMKit")
```

`AFMKitCore` and `AFMOpenAICompat` have no server dependency. `AFMKitMLX` adds
the local MLX runtime. `AFMKitApple` adds the Foundation Models provider bridge.
None of these products pulls Vapor or maclocal-api into the app graph.

## Provider-Neutral Flow

Use `AFMProviderRegistry`, `AnyAFMModel`, `AFMRequest`, and typed
`AFMGenerationEvent` values as the app boundary:

```swift
import AFMKitCore
import AFMKitMLX

let registry = AFMProviderRegistry()
try registry.register(AFMMLXProviderFactory())
let model = try registry.makeModel(
    providerID: AFMMLXProviderFactory.providerID,
    modelID: AFMModelID(rawValue: selectedModelID),
    configuration: AFMProviderConfiguration(values: [
        "enablePrefixCaching": .bool(true)
    ])
)

_ = try await model.load()
let request = AFMRequest(messages: [AFMMessage(role: .user, text: prompt)])
for try await event in model.streamResponse(to: request) {
    // Reduce response text, reasoning, tools, usage, and completion by event type.
}
await model.unload()
```

The same generation loop works with `AFMFoundationProviderFactory` on macOS 27.
Keep app-specific provider selection, UI state, entitlements, provisioning
profiles, and chat persistence in Vesta.

## Compatibility Boundary

- The AFMKit package and MLX provider target macOS 26.
- Apple on-device and Private Cloud Compute provider registration is guarded by
  `@available(macOS 27.0, *)`.
- PCC requires the consuming app's signed
  `com.apple.developer.private-cloud-compute` entitlement. AFMKit cannot add or
  emulate it.
- AFMKit owns and resolves `AFMKit_AFMKitMLX.bundle`; app code should not copy a
  maclocal-api resource or assume the old `MacLocalAPI_AFMKit*.bundle` names.

The canonical runnable example is `Examples/AFMKitQuickstart` in the AFMKit
repository. maclocal-api's HTTP parity gate remains available for a cached MLX
model:

```bash
MACAFM_MLX_MODEL_CACHE=/path/to/model/cache \
  Scripts/test-afmkit-http-parity.sh --model <org/model>
```
