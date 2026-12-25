import test from 'node:test'
import assert from 'node:assert/strict'
import {
  computeTemperatureRange,
  getSensorMarkersState,
} from './predictionSummary.js'

test('computeTemperatureRange computes min/max from valid 200–2000 K values only', () => {
  assert.deepEqual(computeTemperatureRange([]), {
    min: null,
    max: null,
    validCount: 0,
    invalidCount: 0,
    available: false,
  })

  assert.deepEqual(computeTemperatureRange([199.9, 300, 950.5, 2000.1, NaN]), {
    min: 300,
    max: 950.5,
    validCount: 2,
    invalidCount: 3,
    available: true,
  })

  assert.deepEqual(computeTemperatureRange([150, 2200]), {
    min: null,
    max: null,
    validCount: 0,
    invalidCount: 2,
    available: false,
  })
})

test('getSensorMarkersState keeps unvalidated or synthetic manifests pending', () => {
  const empty = getSensorMarkersState(null)
  assert.equal(empty.status, 'pending')
  assert.equal(empty.count, 0)

  const synthetic = getSensorMarkersState({
    sensors: [{ sensor_id: 'sensor_001', x_m: -0.04, y_m: 0.02, z_m: 0.001 }],
  })
  assert.equal(synthetic.status, 'pending')
  assert.equal(synthetic.count, 0)
  assert.match(synthetic.detail, /synthetic\/mock/i)

  const validated = getSensorMarkersState({
    validated: true,
    mappingVerified: true,
    sensors: [
      { sensor_id: 'sensor_001', x_m: -0.04, y_m: 0.02, z_m: 0.001 },
      { sensor_id: 'sensor_bad', x_m: NaN, y_m: 0.02, z_m: 0.001 },
    ],
  })
  assert.equal(validated.status, 'ready')
  assert.equal(validated.count, 1)
  assert.equal(validated.markers[0].sensor_id, 'sensor_001')
})
