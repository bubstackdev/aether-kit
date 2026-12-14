public import AetherCore
import Foundation

/// An error in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}` with an HTTP status.
public struct APIError: Error, Sendable, Equatable, CustomStringConvertible {
    public var status: Int
    public var type: String
    public var message: String
    public var param: String?
    public var code: String?

    public init(status: Int, type: String, message: String, param: String? = nil, code: String? = nil) {
        self.status = status
        self.type = type
        self.message = message
        self.param = param
        self.code = code
    }

    public var description: String { "\(status) \(type): \(message)" }

    public static func invalidRequest(_ message: String, param: String? = nil, code: String? = nil) -> APIError {
        APIError(status: 400, type: "invalid_request_error", message: message, param: param, code: code)
    }

    public static func unsupported(_ message: String, param: String? = nil) -> APIError {
        APIError(status: 400, type: "invalid_request_error", message: message, param: param, code: "unsupported_parameter")
    }

    public static func modelNotFound(_ id: String) -> APIError {
        APIError(status: 404, type: "invalid_request_error", message: "The model '\(id)' does not exist in the catalog.",
                 param: "model", code: "model_not_found")
    }

    public static func notFound(_ path: String) -> APIError {
        APIError(status: 404, type: "invalid_request_error", message: "No route for \(path).", code: "unknown_url")
    }

    public var json: JSONValue {
        .object(["error": .object([
            "message": .string(message), "type": .string(type),
            "param": param.map(JSONValue.string) ?? .null, "code": code.map(JSONValue.string) ?? .null,
        ])])
    }

    public var response: HTTPResponse { .json(json, status: status) }

    /// The API error for anything a request threw: an `APIError` as it is, a kit error by its kind, anything else a
    /// server error.
    public static func from(_ error: any Error) -> APIError {
        if let error = error as? APIError { return error }
        guard let error = error as? AetherError else {
            return APIError(status: 500, type: "server_error", message: "\(error)")
        }
        let message = error.description
        switch error {
        case .unknownModel(let id):
            return .modelNotFound(id)
        case .unsupportedDevice, .unsupported, .unknownDriver, .manifestMismatch:
            return .invalidRequest(message, param: "model", code: "model_not_supported")
        case .invalidInput, .unsupportedOperation:
            return .invalidRequest(message)
        case .generation(let failure):
            switch failure {
            case .invalidParameters, .unsupportedSchema:
                return .invalidRequest(message)
            case .contentRefused:
                return APIError(status: 400, type: "invalid_request_error", message: message, code: "content_filter")
            default:
                return APIError(status: 500, type: "server_error", message: message)
            }
        case .download(_, .http(let status)) where status == 401 || status == 403:
            // A gated or private repository without an accepted token: the operator's setup, not a server fault.
            return APIError(status: 403, type: "invalid_request_error",
                            message: "The model's repository refused the download (HTTP \(status)): it is gated or private. "
                                + "Accept its terms on Hugging Face and start the server with --hf-token or HF_TOKEN.",
                            param: "model", code: "model_gated")
        case .memoryPressure, .admission, .capacity, .inUse:
            return APIError(status: 503, type: "server_error", message: message, code: "unavailable")
        default:
            return APIError(status: 500, type: "server_error", message: message)
        }
    }
}
