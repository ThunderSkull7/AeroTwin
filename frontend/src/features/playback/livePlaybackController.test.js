import test from 'node:test'
import assert from 'node:assert/strict'
import {
  buildLivePlaybackRequest,
  classifyPlaybackError,
  createRequestSequencer,
  extractLivePlaybackPoint,
} from './livePlaybackController.js'

test('buildLivePlaybackRequest builds POST /api/v1/predict payload and rejects invalid inputs', () => {
  const req = buildLivePlaybackRequest({ x: -0.03, y: 0.01, z: 0.01, t: 5 })
  assert.deepEqual(req, {
    coordinates: [{ x: -0.03, y: 0.01, z: 0.01, t: 5 }],
    allowMock: false,
  })

  assert.throws(
    () => buildLivePlaybackRequest({ x: -0.03, y: 0.01, z: 0.01, t: -1 }),
    /between 0 and 10 s/,
  )
  assert.throws(
    () => buildLivePlaybackRequest({ x: -0.03, y: 0.01, z: 0.01, t: 10.5 }),
    /between 0 and 10 s/,
  )
  assert.throws(
    () => buildLivePlaybackRequest({ x: NaN, y: 0.01, z: 0.01, t: 5 }),
    /Invalid coordinate 'x'/,
  )
})

test('createRequestSequencer rejects stale out-of-order responses', () => {
  const seq = createRequestSequencer()
  const r1 = seq.next()
  const r2 = seq.next()
  assert.equal(seq.isCurrent(r1), false)
  assert.equal(seq.isCurrent(r2), true)
})

test('extractLivePlaybackPoint accepts valid live responses and rejects mock or out-of-limits values', () => {
  const ok = extractLivePlaybackPoint(
    {
      is_mock: false,
      predictions: [{ x: -0.03, y: 0.01, z: 0.01, t: 6, temperature_k: 955.2 }],
      model: { mode: 'real', version: 'physical-benchmark-v2' },
    },
    6,
  )
  assert.equal(ok.ok, true)
  assert.equal(ok.displayedTimeS, 6)
  assert.deepEqual(ok.point, { x: 6, y: 955.2 })
  assert.equal(ok.modelVersion, 'physical-benchmark-v2')

  const mock = extractLivePlaybackPoint(
    {
      is_mock: true,
      predictions: [{ temperature_k: 900 }],
      model: { mode: 'mock' },
    },
    6,
  )
  assert.equal(mock.ok, false)
  assert.match(mock.reason, /mock data/i)

  const low = extractLivePlaybackPoint(
    { is_mock: false, predictions: [{ temperature_k: 150 }] },
    6,
  )
  assert.equal(low.ok, false)
  assert.match(low.reason, /200–2000 K/)

  const high = extractLivePlaybackPoint(
    { is_mock: false, predictions: [{ temperature_k: 2100 }] },
    6,
  )
  assert.equal(high.ok, false)
  assert.match(high.reason, /200–2000 K/)

  const missing = extractLivePlaybackPoint({ is_mock: false, predictions: [] }, 6)
  assert.equal(missing.ok, false)
})

test('classifyPlaybackError distinguishes aborted, timeout, unavailable, validation, and general errors', () => {
  assert.equal(classifyPlaybackError({ name: 'AbortError' }).kind, 'aborted')
  assert.equal(classifyPlaybackError({ name: 'TimeoutError', message: 'timed out' }).kind, 'timeout')
  assert.equal(classifyPlaybackError({ message: 'MODEL_UNAVAILABLE (503)' }).kind, 'unavailable')
  assert.equal(classifyPlaybackError({ message: 'Time must be between 0 and 10 s' }).kind, 'validation')
  assert.equal(classifyPlaybackError({ message: 'Failed to fetch' }).kind, 'error')
})

test('requestPrediction serializes buildLivePlaybackRequest as options.allow_mock: false', async () => {
  const { requestPrediction } = await import('../../services/predictionApi.js')
  let capturedBody = null

  const mockFetch = async (_url, init) => {
    capturedBody = JSON.parse(init.body)
    return {
      ok: true,
      async json() {
        return {
          status: 'success',
          is_mock: false,
          predictions: [{ x: -0.03, y: 0.01, z: 0.01, t: 4, temperature_k: 980.0 }],
          model: { state: 'ready', mode: 'real', version: 'physical-benchmark-v2' },
        }
      },
    }
  }

  const req = buildLivePlaybackRequest({ x: -0.03, y: 0.01, z: 0.01, t: 4 })
  await requestPrediction({
    ...req,
    baseUrl: 'http://localhost:8000',
    fetchImpl: mockFetch,
  })

  assert.deepEqual(capturedBody, {
    coordinates: [{ x: -0.03, y: 0.01, z: 0.01, t: 4 }],
    options: { allow_mock: false },
  })
  assert.equal('allowMock' in capturedBody, false)
})
