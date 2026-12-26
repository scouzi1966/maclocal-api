import struct AFMKit.BackendModelsResponse
import Foundation
import XCTest
@testable import AFMServer

final class WebRuntimeControlTests: XCTestCase {
    func testOnlyManagedRuntimesShowTheProfileEditor() {
        let base = "<html><head></head><body><main></main></body></html>"
        for enabled in [true, false] {
            var html = base
            Server.injectWebUI(into: &html, profilesEnabled: enabled)
            for id in ["afm-profile", "afm-profile-select", "afm-profile-copy"] {
                XCTAssertEqual(html.contains("id=\"\(id)\""), enabled)
            }
            XCTAssertFalse(html.contains("<!--AFM_PROFILE_CONTROLS-->"))
        }
    }

    func testWebUIGatewayPreservesAdvertisedContextAndFallsBackToTrainingWindow() throws {
        let payload = """
        {"data":[
            {"id":"afm","max_context_length":1048576},
            {"id":"configured","max_context_length":32768,"meta":{"n_ctx_train":131072}},
            {"id":"legacy","meta":{"n_ctx_train":8192}},
            {"id":"invalid","max_context_length":0,"meta":{"n_ctx_train":4096}},
            {"id":"unknown","max_context_length":"auto"}
        ]}
        """
        let response = try JSONDecoder().decode(BackendModelsResponse.self, from: Data(payload.utf8))
        let entries = try XCTUnwrap(response.data)
        XCTAssertEqual(entries.map { $0.contextLength }, [1_048_576, 32_768, 8192, 4096, nil])
    }

    func testWebUIPlacesStatsOutsideChatAndDoesNotEnableProcessControls() throws {
        let mount = #"<div id="chat">llama.cpp</div>"#
        var html = "<html><head></head><body>\(mount)</body></html>"
        Server.injectWebUI(into: &html)

        let headEnd = try XCTUnwrap(html.range(of: "</head>"))
        let app = try XCTUnwrap(html.range(of: mount))
        let bodyEnd = try XCTUnwrap(html.range(of: "</body>"))
        XCTAssertTrue(html[..<headEnd.lowerBound].contains(".afm-wordmark"))
        for id in ["afm-console-toggle", "afm-dash-toggle",
                   "afm-dash", "afm-console", "afm-pause", "afm-refresh"] {
            let marker = "id=\"\(id)\""
            XCTAssertEqual(html.components(separatedBy: marker).count, 2, id)
            XCTAssertTrue(html[app.upperBound..<bodyEnd.lowerBound].contains(marker), id)
        }
        XCTAssertFalse(html.contains("/afm/launcher/"))
        XCTAssertFalse(html.contains("function rebrand("))
    }

    func testWebUIAcceptsUppercaseClosingTags() {
        var html = "<HTML><HEAD></HEAD><BODY></BODY></HTML>"
        Server.injectWebUI(into: &html)
        XCTAssertTrue(html.contains(#"id="afm-dash-toggle""#))
        XCTAssertTrue(html.hasSuffix("</BODY></HTML>"))
    }

    func testExplicitModelRoutingSkipsAppleFoundationStartup() {
        XCTAssertTrue(Server.usesAppleFoundationBackend(
            mlxModelID: nil,
            hasMLXModel: false,
            hasProviderModel: false
        ))
        XCTAssertFalse(Server.usesAppleFoundationBackend(
            mlxModelID: "mlx-community/model",
            hasMLXModel: true,
            hasProviderModel: false
        ))
        XCTAssertFalse(Server.usesAppleFoundationBackend(
            mlxModelID: "provider/model",
            hasMLXModel: false,
            hasProviderModel: true
        ))
        XCTAssertTrue(Server.usesAppleFoundationBackend(
            mlxModelID: "missing/model",
            hasMLXModel: false,
            hasProviderModel: false
        ))
    }

    func testWebControlAcceptsOnlyLoopbackAddressesAndOrigins() {
        XCTAssertTrue(Server.isLoopbackWebAddress("127.0.0.1"))
        XCTAssertTrue(Server.isLoopbackWebAddress("::1"))
        XCTAssertTrue(Server.isLoopbackWebAddress("::ffff:127.0.0.1"))
        XCTAssertFalse(Server.isLoopbackWebAddress("192.168.1.20"))
        XCTAssertFalse(Server.isLoopbackWebAddress(nil))

        XCTAssertTrue(Server.isTrustedWebOrigin(nil))
        XCTAssertTrue(Server.isTrustedWebOrigin("http://127.0.0.1:9999"))
        XCTAssertTrue(Server.isTrustedWebOrigin("http://localhost:9999"))
        XCTAssertFalse(Server.isTrustedWebOrigin("null"))
        XCTAssertFalse(Server.isTrustedWebOrigin("https://example.com"))

        XCTAssertTrue(Server.isTrustedWebHost("127.0.0.1:9999"))
        XCTAssertTrue(Server.isTrustedWebHost("localhost:9999"))
        XCTAssertTrue(Server.isTrustedWebHost("[::1]:9999"))
        XCTAssertFalse(Server.isTrustedWebHost("afm.example.com:9999"))
        XCTAssertFalse(Server.isTrustedWebHost(nil))
    }

    func testWebLaunchArgumentsAreAllowlistedAndForceLoopbackWebUI() throws {
        let request = AFMWebLaunchRequest(
            backend: "mlx",
            model: "mlx-community/example",
            values: [
                "--gguf-file": "model-q4.gguf",
                "--mtp-model": "mlx-community/example-mtp"
            ],
            flags: ["--mtp", "--no-think", "--disable-prefix-caching"],
            dryRun: false
        )

        let arguments = try Server.webLaunchArguments(for: request, port: 10_001)
        XCTAssertEqual(Array(arguments.prefix(3)), ["mlx", "--model", "mlx-community/example"])
        XCTAssertTrue(arguments.contains("--gguf-file"))
        XCTAssertTrue(arguments.contains("--mtp-model"))
        XCTAssertTrue(arguments.contains("--mtp"))
        XCTAssertTrue(arguments.contains("--disable-prefix-caching"))
        XCTAssertEqual(Array(arguments.suffix(5)), ["--hostname", "127.0.0.1", "--port", "10001", "--webui"])
    }

    func testWebLaunchArgumentsRejectUnknownOptions() {
        let request = AFMWebLaunchRequest(
            backend: "mlx",
            model: "mlx-community/example",
            values: ["--single-prompt": "unsafe"],
            flags: nil,
            dryRun: false
        )

        XCTAssertThrowsError(try Server.webLaunchArguments(for: request, port: 10_001))
    }

    func testWebRuntimePortSearchHandlesPortRangeBoundary() {
        XCTAssertNil(Server.availableWebRuntimePort(startingAt: 65_536))
    }

    func testSecretsAreExcludedFromProfilesAndDisplayedCommands() throws {
        let request = AFMWebLaunchRequest(
            backend: "foundation",
            model: nil,
            values: [
                "--telegram-bot-token": "secret-token",
                "--instructions": "Be concise"
            ],
            flags: ["--verbose"],
            dryRun: true
        )

        let profile = request.persistableProfile()
        XCTAssertNil(profile.values?["--telegram-bot-token"])
        XCTAssertEqual(profile.values?["--instructions"], "Be concise")
        XCTAssertEqual(profile.dryRun, false)

        let displayed = Server.redactedWebLaunchCommand(
            executable: URL(fileURLWithPath: "/usr/local/bin/afm"),
            arguments: ["--telegram-bot-token", "secret-token", "--verbose"]
        )
        XCTAssertEqual(displayed, ["/usr/local/bin/afm", "--telegram-bot-token", "<redacted>", "--verbose"])
        XCTAssertFalse(displayed.contains("secret-token"))
    }
}
