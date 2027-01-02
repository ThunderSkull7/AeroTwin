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

test('getBackendReadiness distinguishes all connectivity and model states including recovery', async () => {
  const { getBackendReadiness } = await import('./predictionApi.js')

  const checking = getBackendReadiness(null, { checking: true })
  assert.equal(checking.status, 'checking')
  assert.equal(checking.canPredict, false)

  const disconnected = getBackendReadiness(null, { checking: false })
  assert.equal(disconnected.status, 'disconnected')
  assert.equal(disconnected.connected, false)
  assert.equal(disconnected.canPredict, false)

  const loading = getBackendReadiness({
    status: 'ok',
    model: { state: 'loading', mode: 'unavailable' },
  })
  assert.equal(loading.status, 'loading')
  assert.equal(loading.connected, true)
  assert.equal(loading.canPredict, false)

  const failed = getBackendReadiness({
    status: 'ok',
    model: { state: 'failed', mode: 'unavailable', error_message: 'Bad weights' },
  })
  assert.equal(failed.status, 'failed')
  assert.equal(failed.canPredict, false)
  assert.match(failed.detail, /Bad weights/)

  const mock = getBackendReadiness({
    status: 'ok',
    model: { state: 'not_loaded', mode: 'mock' },
  })
  assert.equal(mock.status, 'mock')
  assert.equal(mock.canPredict, false)

  const notLoaded = getBackendReadiness({
    status: 'ok',
    model: { state: 'not_loaded', mode: 'unavailable' },
  })
  assert.equal(notLoaded.status, 'not_loaded')
  assert.equal(notLoaded.canPredict, false)

  const mockReady = getBackendReadiness({
    status: 'ok',
    model: { state: 'ready', mode: 'mock' },
  })
  assert.equal(mockReady.status, 'mock')
  assert.equal(mockReady.canPredict, false)

  const realReady = getBackendReadiness({
    status: 'ok',
    model: { state: 'ready', mode: 'real', version: 'physical-benchmark-v2' },
  })
  assert.equal(realReady.status, 'ready')
  assert.equal(realReady.connected, true)
  assert.equal(realReady.canPredict, true)
})

test('requestPrediction distinguishes timeout, cancellation, invalid JSON, and mock model responses', async () => {
  const { requestPrediction: reqPred } = await import('./predictionApi.js')

  const slowFetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      init.signal.addEventListener('abort', () => {
        const err = new Error('aborted')
        err.name = 'AbortError'
        reject(err)
      })
    })

  await assert.rejects(
    () =>
      reqPred({
        coordinates: [{ x: 0, y: 0, z: 0, t: 0 }],
        fetchImpl: slowFetch,
        timeoutMs: 20,
      }),
    (err) => err.name === 'TimeoutError' && /timed out/i.test(err.message),
  )

  const callerController = new AbortController()
  const cancelPromise = reqPred({
    coordinates: [{ x: 0, y: 0, z: 0, t: 0 }],
    fetchImpl: slowFetch,
    signal: callerController.signal,
    timeoutMs: 5000,
  })
  callerController.abort()
  await assert.rejects(
    () => cancelPromise,
    (err) => err.name === 'AbortError',
  )

  await assert.rejects(
    () =>
      reqPred({
        coordinates: [{ x: 0, y: 0, z: 0, t: 0 }],
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          json: async () => {
            throw new SyntaxError('Unexpected token')
          },
        }),
      }),
    (err) => err.name === 'InvalidResponseError',
  )

  await assert.rejects(
    () =>
      reqPred({
        coordinates: [{ x: 0, y: 0, z: 0, t: 0 }],
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          json: async () => ({
            is_mock: false,
            model: { mode: 'mock' },
            predictions: [{ temperature_k: 900 }],
          }),
        }),
      }),
    /Real model inference/,
  )
})

test('fetchRuns, fetchRunById, and saveSimulationRun validate payloads and never auto-retry saves', async () => {
  const { fetchRuns, fetchRunById, saveSimulationRun } = await import('./predictionApi.js')

  const runs = await fetchRuns({
    limit: 50,
    fetchImpl: async () => ({
      ok: true,
      status: 200,
      json: async () => ({ status: 'success', count: 1, runs: [{ id: 10 }] }),
    }),
  })
  assert.equal(runs.length, 1)
  assert.equal(runs[0].id, 10)

  await assert.rejects(
    () =>
      fetchRuns({
        fetchImpl: async () => ({
          ok: true,
          status: 200,
          json: async () => ({ status: 'success' }),
        }),
      }),
    /Malformed run history/,
  )

  const run = await fetchRunById(42, {
    fetchImpl: async (url) => {
      assert.match(url, /\/api\/v1\/runs\/42$/)
      return {
        ok: true,
        status: 200,
        json: async () => ({ status: 'success', run: { id: 42, label: 'Saved' } }),
      }
    },
  })
  assert.equal(run.label, 'Saved')

  let saveCalls = 0
  await assert.rejects(
    () =>
      saveSimulationRun(
        { label: 'NoRetry' },
        {
          fetchImpl: async () => {
            saveCalls += 1
            return {
              ok: false,
              status: 500,
              json: async () => ({ error: { message: 'DB write failed' } }),
            }
          },
        },
      ),
    /DB write failed/,
  )
  assert.equal(saveCalls, 1)
})
