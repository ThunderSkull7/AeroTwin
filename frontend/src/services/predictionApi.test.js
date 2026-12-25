import assert from 'node:assert/strict'
import test from 'node:test'
import {
  normalizePredictionResponse,
  predictMeshTemperaturesInBatches,
  requestPrediction,
} from './predictionApi.js'

test('normalizePredictionResponse extracts finite temperature_k values', () => {
  const normalized = normalizePredictionResponse(
    {
      status: 'success',
      is_mock: false,
      model: { state: 'ready', version: '2' },
      predictions: [
        { x: 0, y: 0, z: 0, t: 0, temperature_k: 310.5 },
        { x: 0, y: 0, z: 0.01, t: 5, temperature_k: 720.25 },
      ],
    },
    2,
  )
  assert.deepEqual(normalized.temperatures, [310.5, 720.25])
  assert.equal(normalized.isMock, false)
  assert.equal(normalized.model.state, 'ready')
})

test('normalizePredictionResponse rejects mock mode, malformed payloads, and count mismatches', () => {
  assert.throws(
    () =>
      normalizePredictionResponse(
        { is_mock: true, predictions: [{ temperature_k: 300 }] },
        1,
        { requireRealModel: true },
      ),
    /Real model inference/,
  )
  assert.throws(() => normalizePredictionResponse(null, 1), /Malformed/)
  assert.throws(
    () => normalizePredictionResponse({ is_mock: false, predictions: [] }, 2),
    /does not match/,
  )
  assert.throws(
    () =>
      normalizePredictionResponse(
        { is_mock: false, predictions: [{ temperature_k: Number.NaN }] },
        1,
      ),
    /non-finite/,
  )
})

test('requestPrediction surfaces backend error.message and handles network failure', async () => {
  const failingFetch = async () => ({
    ok: false,
    json: async () => ({
      error: { code: 'MODEL_UNAVAILABLE', message: 'Model is not loaded.' },
    }),
  })

  await assert.rejects(
    () =>
      requestPrediction({
        coordinates: [{ x: 0, y: 0, z: 0, t: 0 }],
        fetchImpl: failingFetch,
      }),
    /Model is not loaded/,
  )
})

test('predictMeshTemperaturesInBatches batches coordinates and reports progress', async () => {
  const coords = [
    { x: 0, y: 0, z: 0, t: 0 },
    { x: 0, y: 0, z: 0.01, t: 2 },
    { x: 0, y: 0, z: 0.02, t: 4 },
  ]
  const progressCalls = []
  const mockFetch = async (_url, init) => {
    const body = JSON.parse(init.body)
    return {
      ok: true,
      json: async () => ({
        status: 'success',
        is_mock: false,
        predictions: body.coordinates.map((c, idx) => ({
          ...c,
          temperature_k: 400 + idx * 10,
        })),
      }),
    }
  }

  const res = await predictMeshTemperaturesInBatches({
    coordinates: coords,
    batchSize: 2,
    fetchImpl: mockFetch,
    onProgress: (pct) => progressCalls.push(pct),
  })

  assert.deepEqual(Array.from(res.temperatures), [400, 410, 400])
  assert.deepEqual(progressCalls, [67, 100])
})


test('buildRunSavePayload builds equal-length coordinates and predictions for single-point run', async () => {
  const { buildRunSavePayload } = await import('./predictionApi.js')
  const coord = { x: -0.0330225, y: 0.0185015, z: 0.01, t: 5 }
  const singlePrediction = {
    predictions: [{ x: -0.0330225, y: 0.0185015, z: 0.01, t: 5, temperature_k: 971.04 }],
    model: { name: 'AeroTwinModel', inference_mode: 'real' },
  }
  const payload = buildRunSavePayload({
    label: '  Test Run  ',
    coordinates: coord,
    prediction: singlePrediction,
    durationMs: 12.5,
  })
  assert.equal(payload.label, 'Test Run')
  assert.equal(payload.coordinates.length, 1)
  assert.equal(payload.predictions.length, 1)
  assert.equal(payload.coordinates[0].t, 5)
  assert.equal(payload.predictions[0].temperature_k, 971.04)
})

test('getModelInfoVersions maps present, null, missing, and offline health states', async () => {
  const { getModelInfoVersions } = await import('./predictionApi.js')

  assert.deepEqual(getModelInfoVersions(null), {
    backendVersion: 'Unknown',
    modelVersion: 'Not available',
  })

  assert.deepEqual(
    getModelInfoVersions({
      status: 'ok',
      version: '0.1.0',
      model: { state: 'ready', mode: 'real', version: 'physical-benchmark-v2' },
    }),
    {
      backendVersion: '0.1.0',
      modelVersion: 'physical-benchmark-v2',
    },
  )

  assert.deepEqual(
    getModelInfoVersions({
      status: 'ok',
      version: '0.1.0',
      model: { state: 'not_loaded', mode: 'mock', version: null },
    }),
    {
      backendVersion: '0.1.0',
      modelVersion: 'Not reported by backend',
    },
  )

  assert.deepEqual(getModelInfoVersions({ status: 'ok', model: {} }), {
    backendVersion: 'Not reported by backend',
    modelVersion: 'Not reported by backend',
  })
})
