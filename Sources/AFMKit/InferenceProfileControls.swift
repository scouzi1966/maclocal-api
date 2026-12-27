import Foundation

/// Only validated names, numeric controls and a redacted description cross the
/// UI boundary. Selection takes effect on a new process, never mid-request.
public struct InferenceProfileControls: Sendable {
    public struct Copy: Codable, Sendable {
        public let name: String
        public let prefillStepSize: Int?
        public let prefixCaching: Bool?
        public let concurrent: Int?
        public let kvBits: Int?
        public let mtpDepth: Int?
    }

    public let name: String
    public let summary: String
    public let choices: @Sendable () throws -> [String]
    public let saved: @Sendable () throws -> String?
    public let select: @Sendable (String, Copy?) throws -> Void

    public init(name: String, summary: String, choices: @escaping @Sendable () throws -> [String],
                saved: @escaping @Sendable () throws -> String?,
                select: @escaping @Sendable (String, Copy?) throws -> Void) {
        self.name = name
        self.summary = summary
        self.choices = choices
        self.saved = saved
        self.select = select
    }
}
