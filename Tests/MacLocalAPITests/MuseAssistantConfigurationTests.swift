import AFMKit
import AFMKitMLX
import XCTest

final class MuseAssistantConfigurationTests: XCTestCase {
    private let modelID = "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
    private let assistantPath = "/Models/Muse 1.5 Assistant"
    private let draftDepth = 7

    func testMuseUsesOrdinaryDecodingByDefault() {
        let runtime = AFMMLXRuntime(modelID: modelID, configuration: .init(forceVLM: true))
        XCTAssertTrue(runtime.service.forceVLM)
        XCTAssertFalse(runtime.service.mtpEnabled)
        XCTAssertNil(runtime.service.mtpModelID)
    }

    func testLocalAssistantPathAndDepthReachTheVisionRuntime() {
        let configuration = AFMMLXRuntimeConfiguration(
            mtpEnabled: true, mtpDepth: draftDepth, mtpModelID: assistantPath, forceVLM: true)
        let runtime = AFMMLXRuntime(modelID: modelID, configuration: configuration)
        XCTAssertTrue(runtime.service.forceVLM)
        XCTAssertTrue(runtime.service.mtpEnabled)
        XCTAssertEqual(runtime.service.mtpModelID, assistantPath)
        XCTAssertEqual(runtime.service.mtpDepth, draftDepth)
    }
}
