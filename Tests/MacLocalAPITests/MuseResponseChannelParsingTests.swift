import Testing

@testable import AFMServer

struct MuseResponseChannelParsingTests {
    typealias Controller = MLXChatCompletionsController
    typealias State = Controller.MuseResponseChannelState

    @Test("Glimmer 1.5 separates private reasoning, visible updates and final text across chunk boundaries")
    func glimmer15ChannelsAndEndOfTurn() {
        let raw = "to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>Checking."
            + "<|eom|><|start|>assistant to=user<|message|>Ottawa.<|eot|>to=user<|message|>ignored"
        let parsed = Controller.extractMuseResponseContent(from: raw)
        #expect(parsed.reasoning == "private")
        #expect(parsed.content == "Checking.\n\nOttawa.")

        var state = State()
        var buffer = ""
        var output = ""
        var reasoning = ""
        for character in raw {
            buffer.append(character)
            let chunk = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
            output += chunk.content ?? ""
            reasoning += chunk.reasoning ?? ""
        }
        #expect(state.stopReached)
        #expect(output == parsed.content)
        #expect(reasoning == parsed.reasoning)
    }

    @Test("Muse streams short answers immediately and only buffers possible end markers")
    func museStreamingEmitsFirstVisibleToken() {
        var state = State()
        var buffer = "to=user<|message|>Yes"
        let first = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
        #expect(first.content == "Yes")
        #expect(buffer.isEmpty)
        buffer += " < 4<|eo"
        let second = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
        #expect(second.content == " < 4")
        #expect(buffer == "<|eo")
        buffer += "t|>to=user<|message|>ignored"
        let last = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
        #expect(last.content == nil)
        #expect(state.stopReached)
        #expect(buffer.isEmpty)
    }

    @Test("Constrained replies separate Muse reasoning and preserve controls inside JSON strings")
    func structuredMuseReplies() {
        let json = #"{"text":"quoted \" <|eot|> to=self<|message|> and <|return|>"}"#
        let framed = "to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>" + json + "<|eot|>"
        for text in [json, framed, "to=self<|message|>hidden"] {
            let result = Controller.finalizeAssistantTurn(
                content: text, toolCalls: nil, toolChoice: nil, extractThinking: false,
                thinkStartTag: "<think>", thinkEndTag: "</think>", stoppedBySequence: false,
                completionTokens: 21, maxTokens: 200, sanitizeContent: { $0 },
                extractLeadingStructuredThinking: true, responseChannelFormat: .muse)
            #expect(result.content == (text.contains(json) ? json : ""))
            #expect(result.reasoningContent == (text == json ? nil : "hidden"))

            var state = State(structuredOutput: true)
            var buffer = ""
            var visible = ""
            for c in text {
                buffer.append(c)
                visible += Controller.extractMuseResponseChannels(buffer: &buffer, state: &state).content ?? ""
            }
            visible += Controller.flushMuseResponseChannelRemainder(buffer: &buffer, state: &state).content ?? ""
            #expect(visible == result.content)
            #expect(state.stopReached == (text == framed))
        }
    }

    @Test("Muse response-template channels route reasoning and visible content")
    func museChannelsRouteReasoningAndContent() {
        let raw = "to=self<|message|>Need a concise answer.<|eom|>to=user<|message|>The sky is blue because of Rayleigh scattering.<|return|>"

        let parsed = Controller.extractMuseResponseContent(from: raw)

        #expect(parsed.reasoning == "Need a concise answer.")
        #expect(parsed.content == "The sky is blue because of Rayleigh scattering.")
        #expect(!parsed.content.contains("to=self"))
        #expect(!parsed.content.contains("<|message|>"))
    }

    @Test("Muse streaming parser handles split channel controls")
    func museStreamingControlsCanSpanChunks() {
        var state = State()
        var buffer = "to=se"

        var first = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
        #expect(first.reasoning == nil)
        #expect(first.content == nil)

        buffer += "lf<|message|>Plan before answer<|eo"
        first = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)
        #expect(first.reasoning?.contains("Plan") == true)
        #expect(first.content == nil)

        buffer += "m|>to=user<|message|>Visible answer<|return|>"
        let second = Controller.extractMuseResponseChannels(buffer: &buffer, state: &state)

        #expect(second.content == "Visible answer")
        #expect(state.stopReached)
    }

    @Test("Serving configuration preserves explicit Muse response channel format")
    func servingConfigurationPreservesMuseFormat() {
        let configuration = AFMChatServingConfiguration(responseChannelFormat: .muse)

        #expect(configuration.responseChannelFormat == .muse)
        #expect(configuration.harmonyChannels == false)
    }

    @Test("Harmony compatibility still maps legacy bool to response channel format")
    func harmonyBoolMapsToResponseChannelFormat() {
        let configuration = AFMChatServingConfiguration(harmonyChannels: true)

        #expect(configuration.responseChannelFormat == .harmony)
    }
}
