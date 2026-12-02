// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import CoreAIDiarization

/// Activity at 10 ms for `seconds`, with each speaker fully active over their spans.
private func activity(seconds: Double, speakers: Int = 2, spans: [(speaker: Int, start: Double, end: Double)])
    -> SpeakerActivity
{
    let numFrames = Int(seconds * 100)
    var probabilities = [Float](repeating: 0, count: numFrames * speakers)
    for span in spans {
        for frame in Int(span.start * 100)..<min(Int(span.end * 100), numFrames) {
            probabilities[frame * speakers + span.speaker] = 1
        }
    }
    return SpeakerActivity(
        probabilities: probabilities, numFrames: numFrames, numSpeakers: speakers, frameSeconds: 0.01)
}

@Suite("Speaker turns")
struct SpeakerSegmentTests {
    @Test("Turns bridge short pauses and drop blips")
    func segments() {
        let act = activity(seconds: 5, spans: [(0, 0, 1), (0, 1.2, 2), (0, 3, 3.1), (1, 2.5, 4)])
        #expect(
            act.segments() == [
                SpeakerSegment(speaker: 0, start: 0, end: 2),
                SpeakerSegment(speaker: 1, start: 2.5, end: 4),
            ])
    }

    @Test("A longer bridge merges a turn the default splits")
    func settings() {
        let act = activity(seconds: 3, spans: [(0, 0, 1), (0, 1.5, 2.5)])
        #expect(act.segments().count == 2)
        var settings = SpeakerActivity.Segmentation()
        settings.bridgeSeconds = 0.6
        #expect(act.segments(settings) == [SpeakerSegment(speaker: 0, start: 0, end: 2.5)])
    }
}

@Suite("Speaker cache")
struct SpeakerCacheTests {
    private let policy = SpeakerCachePolicy(
        speakerCacheLength: 8, speakerCacheSilenceFramesPerSpeaker: 1, predictionScoreThreshold: 0.25,
        latestFramesScoreBoost: 0.05, minPositiveScoresRate: 0.5, strongBoostRate: 0.75, weakBoostRate: 1.5)

    /// One step of `frames` new frames whose embeddings encode their index, all spoken by `speaker`.
    private func push(_ cache: inout SpeakerCache, frames: Int, first: Int, speaker: Int) {
        let hidden = cache.hiddenSize
        let cached = cache.cachedEmbeds
        let chunk = (0..<frames).flatMap { [Float](repeating: Float(first + $0), count: hidden) }
        var logits = [Float]()
        for _ in 0..<((cache.numCachedFrames + frames) * cache.subsampling) {
            logits += (0..<cache.numSpeakers).map { $0 == speaker ? 10 : -10 }
        }
        cache.update(
            inputEmbeds: cached + chunk, logits: logits, silenceEmbeds: [Float](repeating: -1, count: hidden),
            numChunkFrames: frames, mask: [Bool](repeating: true, count: cache.numCachedFrames + frames))
    }

    @Test("Frames stay in the FIFO until it overflows, then the oldest move to the cache")
    func fifo() {
        var cache = SpeakerCache(
            policy: policy, fifoLength: 4, updatePeriod: 3, numSpeakers: 2, hiddenSize: 2, subsampling: 2)
        push(&cache, frames: 4, first: 0, speaker: 0)
        #expect(cache.numCacheFrames == 0 && cache.numFifoFrames == 4)
        push(&cache, frames: 2, first: 4, speaker: 0)
        // 6 frames overflow a 4-frame FIFO: max(update period 3, overflow 2) = 3 move
        #expect(cache.numCacheFrames == 3 && cache.numFifoFrames == 3)
        #expect(cache.cacheEmbeds == [0, 0, 1, 1, 2, 2])
    }

    @Test("A full cache compresses to its capacity, keeping each speaker's silence slot")
    func compress() {
        var cache = SpeakerCache(
            policy: policy, fifoLength: 2, updatePeriod: 2, numSpeakers: 2, hiddenSize: 2, subsampling: 2)
        for step in 0..<8 { push(&cache, frames: 2, first: 2 * step, speaker: step < 4 ? 0 : 1) }
        #expect(cache.numCacheFrames == 8)
        // two silence slots (one per speaker), whose embedding is all -1
        let rows = stride(from: 0, to: cache.cacheEmbeds.count, by: 2).map { cache.cacheEmbeds[$0] }
        #expect(rows.filter { $0 == -1 }.count == 2)
    }
}

/// The exported bundle and NVIDIA's example clip, where the fork keeps its exports (`exports/`, ignored by
/// git). Absent, the suite is skipped.
private enum Exported {
    static let directory = URL(filePath: #filePath).deletingLastPathComponent()
        .appending(path: "../../../exports", directoryHint: .isDirectory).standardizedFileURL
    static let bundle = directory.appending(path: "nemotron-3-diarization_float16", directoryHint: .isDirectory)
    static let example = directory.appending(path: "harness-audio/diarization_example.wav")
    static var isPresent: Bool {
        FileManager.default.fileExists(atPath: bundle.path(percentEncoded: false))
            && FileManager.default.fileExists(atPath: example.path(percentEncoded: false))
    }

    /// The example's samples, already 16 kHz mono.
    static func pcm() throws -> [Float] {
        let file = try AVAudioFile(forReading: example, commonFormat: .pcmFormatFloat32, interleaved: false)
        let buffer = try #require(
            AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let channel = try #require(buffer.floatChannelData?[0])
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }
}

@Suite("Diarizing as it goes", .enabled(if: Exported.isPresent), .serialized)
struct DiarizationUpdateTests {
    @Test("Each step's frames, in order, make up the activity returned", arguments: ["offline", "low_latency"])
    func updatesMakeUpTheActivity(mode: String) async throws {
        let diarizer = try await Diarizer(bundleAt: Exported.bundle, mode: mode)
        let updates = Mutex<[DiarizationUpdate]>([])
        let (activity, timing) = try await diarizer.diarize(pcm: Exported.pcm()) { update in
            updates.withLock { $0.append(update) }
        }
        let reported = updates.withLock { $0 }

        #expect(!reported.isEmpty && reported.count <= timing.steps)
        #expect(reported.map(\.startFrame) == [0] + reported.dropLast().map(\.endFrame))
        #expect(reported.last?.endFrame == activity.numFrames)
        #expect(reported.flatMap(\.activity.probabilities) == activity.probabilities)
        // Offline steps cover 30 s each, so the 97.6 s example takes four; low latency about a second each.
        if mode == "offline" { #expect(reported.count == 4) } else { #expect(reported.count > 80) }
    }
}

@Suite("Diarizing a stream", .enabled(if: Exported.isPresent), .serialized)
struct DiarizationStreamTests {
    @Test(
        "Fed in half seconds, a stream diarizes exactly as the whole recording", arguments: ["low_latency", "offline"])
    func streamMatchesTheWholeRecording(mode: String) async throws {
        let pcm = try Exported.pcm()
        let diarizer = try await Diarizer(bundleAt: Exported.bundle, mode: mode)
        let (whole, wholeTiming) = try await diarizer.diarize(pcm: pcm)

        let updates = Mutex<[DiarizationUpdate]>([])
        await diarizer.startStream { update in updates.withLock { $0.append(update) } }
        var reportedByTen = 0
        for start in stride(from: 0, to: pcm.count, by: 8_000) {
            try await diarizer.stream(pcm: Array(pcm[start..<min(start + 8_000, pcm.count)]))
            if start + 8_000 == 160_000 { reportedByTen = updates.withLock { $0.last?.endFrame ?? 0 } }
        }
        let (streamed, timing) = try await diarizer.finishStream()
        let reported = updates.withLock { $0 }

        #expect(streamed.numFrames == whole.numFrames)
        #expect(streamed.probabilities == whole.probabilities)
        #expect(timing.steps == wholeTiming.steps)
        #expect(reported.flatMap(\.activity.probabilities) == whole.probabilities)
        // At low latency a step waits for its 1.04 s, so ten seconds in, about nine are settled; offline,
        // the first step waits for 30 s and more.
        if mode == "low_latency" { #expect(reportedByTen >= 800) } else { #expect(reportedByTen == 0) }
    }

    @Test("A stream that was not started is refused")
    func notStarted() async throws {
        let diarizer = try await Diarizer(bundleAt: Exported.bundle, mode: "low_latency")
        await #expect(throws: DiarizationError.self) { try await diarizer.stream(pcm: [0]) }
        await #expect(throws: DiarizationError.self) { try await diarizer.finishStream() }
    }
}
