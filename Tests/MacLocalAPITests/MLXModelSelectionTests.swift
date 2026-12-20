import Foundation
import XCTest

final class MLXModelSelectionTests: XCTestCase {
    func testPromptSelectionExpandsNightlyTemplatesAndRetainsRequestedModels() throws {
        let scripts = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Scripts")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.currentDirectoryURL = scripts
        process.arguments = ["python3", "-B", "-c", """
            import json
            from mlx_model_test_config import select_prompt_runs

            def models(section, requested):
                config = {"all": [], "runs": [{"model": section, "prompts": ["Hello"]}]}
                plan = select_prompt_runs(config, requested, default_model="nightly/model")
                return [run["model"] for run in plan["runs"]]

            print(json.dumps([
                models("", []),
                models("", ["org/a", "org/b"]),
                models("org/a", []),
                models("org/a", ["org/a", "org/b"]),
            ]))
            """]
        let output = Pipe()
        process.standardOutput = output
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)
        let plans = try JSONDecoder().decode([[String]].self, from: data)
        XCTAssertEqual(plans, [["nightly/model"], ["org/a", "org/b"], ["org/a"], ["org/a", "org/b"]])
    }
}
