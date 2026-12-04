import Foundation
import Testing
@testable import AetherRuntime

struct DecoderTableTests {
    @Test func staticTableBytesLoadInTheHostArenaAndTruncationIsRefused() async throws {
        try await withTemporaryDirectory { directory in
            let url = directory.appending(path: "table.bin")
            let spec = TensorSpec(name: "table", scalarType: .int8, shape: [2, 2])
            let graph = TableGraph(spec)
            let arena = TensorArena()
            let table = Manifest.Table(asset: "main", file: "table.bin", dtype: .int8, shape: [2, 2])
            let input = try DecoderCore.TableInput(table: table, url: url, storage: .auto)

            try Data([1, 2, 254, 255]).write(to: url)
            let buffer = try DecoderCore.loadTable(input, spec: spec, graph: graph, arena: arena)
            #expect(try buffer.readBytes() == [1, 2, 254, 255])
            #expect(arena.byteCount == 4)

            try Data([1]).write(to: url)
            #expect(throws: AetherError.self) {
                try DecoderCore.loadTable(input, spec: spec, graph: graph, arena: arena)
            }
            #expect(arena.byteCount == 4)
        }
    }

    private final class TableGraph: GraphBackend {
        let signature: GraphSignature

        init(_ spec: TensorSpec) {
            signature = GraphSignature(function: "step", inputs: [spec], states: [], outputs: [])
        }

        func run(_ bindings: inout Bindings) async throws(AetherError) {}
    }
}
