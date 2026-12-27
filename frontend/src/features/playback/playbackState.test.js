import test from 'node:test'
import assert from 'node:assert/strict'
import {
  DEFAULT_TIME_S,
  TIME_MAX_S,
  TIME_MIN_S,
  clampPlaybackTime,
  formatTimeSeconds,
  getPlaybackStatusView,
} from './playbackState.js'

test('clampPlaybackTime enforces 0–10 s bounds and falls back safely', () => {
  assert.equal(clampPlaybackTime(-2), TIME_MIN_S)
  assert.equal(clampPlaybackTime(15), TIME_MAX_S)
  assert.equal(clampPlaybackTime(3), 3)
  assert.equal(clampPlaybackTime('7'), 7)
  assert.equal(clampPlaybackTime(NaN), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(null), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(true), DEFAULT_TIME_S)
  assert.equal(clampPlaybackTime(''), DEFAULT_TIME_S)
})

test('formatTimeSeconds appends s unit or returns None', () => {
  assert.equal(formatTimeSeconds(0), '0 s')
  assert.equal(formatTimeSeconds(5), '5 s')
  assert.equal(formatTimeSeconds(10), '10 s')
  assert.equal(formatTimeSeconds(null), 'None')
  assert.equal(formatTimeSeconds(undefined), 'None')
})

test('getPlaybackStatusView distinguishes selected vs displayed time while loading', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 8,
    displayedTimeS: 5,
    viewerStatus: 'loading',
  })
  assert.equal(view.selectedLabel, '8 s')
  assert.equal(view.displayedLabel, '5 s')
  assert.equal(view.badgeLabel, 'Loading')
  assert.equal(view.badgeTone, 'neutral')
  assert.equal(view.isPending, true)
  assert.equal(view.isSynced, false)
})

test('getPlaybackStatusView reports Synced when ready and timestamps match', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 5,
    displayedTimeS: 5,
    viewerStatus: 'ready',
  })
  assert.equal(view.badgeLabel, 'Synced')
  assert.equal(view.badgeTone, 'success')
  assert.equal(view.isSynced, true)
})

test('getPlaybackStatusView reports Out of sync when ready timestamp differs from selected', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 9,
    displayedTimeS: 5,
    viewerStatus: 'ready',
  })
  assert.equal(view.badgeLabel, 'Out of sync')
  assert.equal(view.badgeTone, 'muted')
  assert.equal(view.isSynced, false)
})

test('getPlaybackStatusView surfaces error state without claiming selected time is displayed', () => {
  const view = getPlaybackStatusView({
    selectedTimeS: 7,
    displayedTimeS: null,
    viewerStatus: 'error',
    viewerError: 'Network error',
  })
  assert.equal(view.selectedLabel, '7 s')
  assert.equal(view.displayedLabel, 'None')
  assert.equal(view.badgeLabel, 'Unavailable')
  assert.equal(view.badgeTone, 'error')
  assert.equal(view.isFailed, true)
  assert.match(view.detail, /Network error/)
})

test('MOCK_PLAYBACK_SAMPLES covers exact integer timestamps 0..10 s and is labeled mock', async () => {
  const { MOCK_PLAYBACK_SAMPLES, MOCK_PLAYBACK_SOURCE_LABEL, getExactMockSample } =
    await import('./mockPlaybackData.js')

  assert.equal(MOCK_PLAYBACK_SAMPLES.length, 11)
  assert.match(MOCK_PLAYBACK_SOURCE_LABEL, /mock/i)

  for (let t = 0; t <= 10; t++) {
    const res = getExactMockSample(MOCK_PLAYBACK_SAMPLES, t)
    assert.equal(res.status, 'ok')
    assert.equal(res.sample.t, t)
    assert.equal(res.sample.source, 'mock')
  }
})

test('getExactMockSample returns missing for non-exact timestamps (no interpolation)', async () => {
  const { MOCK_PLAYBACK_SAMPLES, getExactMockSample } =
    await import('./mockPlaybackData.js')

  const missingHalf = getExactMockSample(MOCK_PLAYBACK_SAMPLES, 2.5)
  assert.equal(missingHalf.status, 'missing')
  assert.equal(missingHalf.sample, null)
  assert.match(missingHalf.reason, /no exact mock sample/i)

  const missingEmpty = getExactMockSample([], 5)
  assert.equal(missingEmpty.status, 'missing')
  assert.equal(missingEmpty.sample, null)
})

test('getExactMockSample flags invalid timestamps and invalid mock temperature values', async () => {
  const { getExactMockSample } = await import('./mockPlaybackData.js')

  assert.equal(getExactMockSample([], -1).status, 'invalid')
  assert.equal(getExactMockSample([], 11).status, 'invalid')
  assert.equal(getExactMockSample([], NaN).status, 'invalid')

  const badSamples = [
    { t: 3, minK: 150, maxK: 900, probeTempK: 500, source: 'mock' },
    { t: 4, minK: 900, maxK: 800, probeTempK: 850, source: 'mock' },
    { t: 5, minK: 500, maxK: 2100, probeTempK: 800, source: 'mock' },
  ]
  assert.equal(getExactMockSample(badSamples, 3).status, 'invalid')
  assert.equal(getExactMockSample(badSamples, 4).status, 'invalid')
  assert.equal(getExactMockSample(badSamples, 5).status, 'invalid')
})

test('getPlaybackStatusView handles mock label, missing sample, and invalid sample states', () => {
  const mockReady = getPlaybackStatusView({
    selectedTimeS: 5,
    displayedTimeS: 5,
    viewerStatus: 'ready',
    dataSource: 'mock',
  })
  assert.equal(mockReady.sourceLabel, 'Mock data — not a PINN prediction')
  assert.equal(mockReady.badgeLabel, 'Synced')
  assert.match(mockReady.detail, /mock sample/i)

  const missing = getPlaybackStatusView({
    selectedTimeS: 2,
    displayedTimeS: null,
    viewerStatus: 'missing',
    viewerError: 'No exact mock sample exists for 2 s.',
    dataSource: 'mock',
  })
  assert.equal(missing.badgeLabel, 'Missing sample')
  assert.equal(missing.badgeTone, 'muted')
  assert.equal(missing.isFailed, true)

  const invalid = getPlaybackStatusView({
    selectedTimeS: 3,
    displayedTimeS: null,
    viewerStatus: 'invalid',
    viewerError: 'Mock sample for 3 s is invalid.',
    dataSource: 'mock',
  })
  assert.equal(invalid.badgeLabel, 'Invalid sample')
  assert.equal(invalid.badgeTone, 'error')
  assert.equal(invalid.isFailed, true)
})

test('buildMockPlaybackChartPoints returns cumulative exact points up to selectedTimeS', async () => {
  const { MOCK_PLAYBACK_SAMPLES, buildMockPlaybackChartPoints } =
    await import('./mockPlaybackData.js')

  const atFour = buildMockPlaybackChartPoints(MOCK_PLAYBACK_SAMPLES, 4)
  assert.equal(atFour.status, 'ok')
  assert.equal(atFour.displayedTimeS, 4)
  assert.equal(atFour.points.length, 5)
  assert.deepEqual(
    atFour.points.map((p) => p.x),
    [0, 1, 2, 3, 4],
  )
  assert.equal(atFour.points[4].y, 965.5)

  const missingHalf = buildMockPlaybackChartPoints(MOCK_PLAYBACK_SAMPLES, 2.5)
  assert.equal(missingHalf.status, 'missing')
  assert.equal(missingHalf.displayedTimeS, null)
  assert.deepEqual(missingHalf.points, [])

  const invalidTime = buildMockPlaybackChartPoints(MOCK_PLAYBACK_SAMPLES, 12)
  assert.equal(invalidTime.status, 'invalid')
  assert.equal(invalidTime.displayedTimeS, null)
  assert.deepEqual(invalidTime.points, [])
})

test('getMockHeatmapAvailability keeps mesh neutral when no per-vertex mock data exists', async () => {
  const {
    MOCK_PLAYBACK_SAMPLES,
    getExactMockSample,
    getMockHeatmapAvailability,
  } = await import('./mockPlaybackData.js')

  const lookup = getExactMockSample(MOCK_PLAYBACK_SAMPLES, 5)
  const avail = getMockHeatmapAvailability(lookup)
  assert.equal(avail.available, false)
  assert.match(avail.reason, /neutral blade mesh/i)

  const withVertices = getMockHeatmapAvailability({
    status: 'ok',
    sample: { t: 5, vertexTemperatures: [800, 850] },
  })
  assert.equal(withVertices.available, true)
  assert.equal(withVertices.reason, null)
})

test('getPlaybackStatusView recovers cleanly from error to Synced when a later request succeeds', () => {
  const failed = getPlaybackStatusView({
    selectedTimeS: 6,
    displayedTimeS: 5,
    viewerStatus: 'error',
    viewerError: 'Request timed out.',
  })
  assert.equal(failed.isFailed, true)
  assert.equal(failed.badgeLabel, 'Unavailable')
  assert.equal(failed.displayedLabel, '5 s')
  assert.equal(failed.selectedLabel, '6 s')

  const recovered = getPlaybackStatusView({
    selectedTimeS: 6,
    displayedTimeS: 6,
    viewerStatus: 'ready',
  })
  assert.equal(recovered.isFailed, false)
  assert.equal(recovered.isSynced, true)
  assert.equal(recovered.badgeLabel, 'Synced')
  assert.equal(recovered.displayedLabel, '6 s')
})

test('snapTimeToPlaybackStep snaps values to nearest discrete 1 s step within 0–10 s', async () => {
  const { snapTimeToPlaybackStep } = await import('./playbackState.js')
  assert.equal(snapTimeToPlaybackStep(5), 5)
  assert.equal(snapTimeToPlaybackStep(5.4), 5)
  assert.equal(snapTimeToPlaybackStep(5.6), 6)
  assert.equal(snapTimeToPlaybackStep(-3), 0)
  assert.equal(snapTimeToPlaybackStep(14), 10)
  assert.equal(snapTimeToPlaybackStep(NaN), 5)
})
