import assert from 'node:assert/strict'
import test from 'node:test'
import {
  DEFAULT_CHART_CONFIG,
  buildTimeSweepCoordinates,
  getChartViewState,
  getLiveAnalyticsState,
  mapPredictionToChartPoints,
  prepareChartData,
  resolveChartAxes,
} from './chartData.js'
import {
  MOCK_TEMPERATURE_EMPTY,
  MOCK_TEMPERATURE_MALFORMED,
  MOCK_TEMPERATURE_NORMAL,
  MOCK_TEMPERATURE_PARTIAL_INVALID,
} from './mockTemperatureChartData.js'
import { getModelStatusMeta } from './modelStatus.js'

test('prepareChartData handles normal array without mutating input', () => {
  const input = MOCK_TEMPERATURE_NORMAL.map((pt) => ({ ...pt }))
  const snapshot = JSON.stringify(input)
  const result = prepareChartData(input)

  assert.equal(result.isEmpty, false)
  assert.equal(result.invalidCount, 0)
  assert.equal(result.error, null)
  assert.equal(result.points.length, MOCK_TEMPERATURE_NORMAL.length)
  assert.equal(JSON.stringify(input), snapshot)
})

test('prepareChartData handles empty, null, and undefined inputs', () => {
  for (const input of [MOCK_TEMPERATURE_EMPTY, null, undefined]) {
    const result = prepareChartData(input)
    assert.equal(result.isEmpty, true)
    assert.deepEqual(result.points, [])
    assert.equal(result.invalidCount, 0)
    assert.equal(result.error, null)
  }
})

test('prepareChartData filters NaN, Infinity, null, and non-numeric strings', () => {
  const raw = [
    ...MOCK_TEMPERATURE_PARTIAL_INVALID,
    { x: 12, y: Number.POSITIVE_INFINITY },
    { x: '5', y: 400 },
  ]
  const result = prepareChartData(raw)

  assert.equal(result.isEmpty, false)
  assert.equal(result.points.length, 3)
  assert.equal(result.invalidCount, 5)
  assert.deepEqual(result.points, [
    { x: 0, y: 310 },
    { x: 4, y: 615 },
    { x: 10, y: 960 },
  ])
})

test('prepareChartData rejects mismatched x/y array lengths', () => {
  const result = prepareChartData(MOCK_TEMPERATURE_MALFORMED)
  assert.equal(result.isEmpty, true)
  assert.deepEqual(result.points, [])
  assert.match(result.error, /Mismatched/)
})

test('resolveChartAxes omits units and sets pending note when confirmed is false', () => {
  const axes = resolveChartAxes({
    ...DEFAULT_CHART_CONFIG,
    xUnit: 's',
    yUnit: 'K',
    confirmed: false,
  })
  assert.equal(axes.xTitle, 'Time (pending)')
  assert.equal(axes.yTitle, 'Temperature (unit pending)')
  assert.equal(axes.pendingNote, 'Axes/units pending team confirmation')
})

test('resolveChartAxes appends units when confirmed is true', () => {
  const axes = resolveChartAxes({
    xLabel: 'Time',
    yLabel: 'Temperature',
    xUnit: 's',
    yUnit: 'K',
    confirmed: true,
  })
  assert.equal(axes.xTitle, 'Time (s)')
  assert.equal(axes.yTitle, 'Temperature (K)')
  assert.equal(axes.pendingNote, null)
})

test('getModelStatusMeta maps all four states and falls back safely on unknown', () => {
  assert.equal(getModelStatusMeta('waiting').badgeLabel, 'Waiting')
  assert.equal(getModelStatusMeta('loading').badgeLabel, 'Loading')
  assert.equal(getModelStatusMeta('available').badgeLabel, 'Available')
  assert.equal(getModelStatusMeta('error').badgeLabel, 'Error')
  assert.equal(
    getModelStatusMeta('error', 'Timeout').description,
    'Timeout',
  )
  assert.equal(getModelStatusMeta('unexpected-value').label, 'Status unknown')
})

test('getChartViewState gates plotting on available + non-empty data', () => {
  const nonEmpty = prepareChartData(MOCK_TEMPERATURE_NORMAL)
  const empty = prepareChartData(MOCK_TEMPERATURE_EMPTY)
  const allInvalid = prepareChartData([{ x: 'bad', y: Number.NaN }])

  assert.equal(getChartViewState('waiting', nonEmpty), 'waiting')
  assert.equal(getChartViewState('loading', nonEmpty), 'loading')
  assert.equal(getChartViewState('available', nonEmpty), 'plot')
  assert.equal(getChartViewState('error', nonEmpty), 'error')

  assert.equal(getChartViewState('waiting', empty), 'waiting')
  assert.equal(getChartViewState('loading', empty), 'loading')
  assert.equal(getChartViewState('available', empty), 'empty')
  assert.equal(getChartViewState('error', empty), 'error')

  assert.equal(getChartViewState('unknown', nonEmpty), 'empty')
  assert.equal(getChartViewState('available', allInvalid), 'empty')
})

test('mapPredictionToChartPoints maps normalized response and handles empty/missing xField', () => {
  const normalized = {
    isMock: false,
    predictions: [
      { x: -0.03, y: 0.01, z: 0.01, t: 0.0, temperature_k: 310.5 },
      { x: -0.02, y: 0.02, z: 0.01, t: 5.0, temperature_k: 720.25 },
    ],
  }
  assert.deepEqual(mapPredictionToChartPoints(normalized, 't'), [
    { x: 0.0, y: 310.5 },
    { x: 5.0, y: 720.25 },
  ])
  assert.deepEqual(mapPredictionToChartPoints(null, 't'), [])
  assert.deepEqual(mapPredictionToChartPoints({ predictions: [] }, 't'), [])
  assert.deepEqual(mapPredictionToChartPoints(normalized, ''), [])
  assert.deepEqual(mapPredictionToChartPoints(normalized, 'missing_key'), [])
})

test('getLiveAnalyticsState maps request lifecycle to status and dataSource', () => {
  assert.deepEqual(
    getLiveAnalyticsState({ loading: false, error: '', prediction: null }),
    { status: 'waiting', dataSource: undefined, errorMessage: undefined },
  )
  assert.deepEqual(
    getLiveAnalyticsState({ loading: true, error: '', prediction: null }),
    { status: 'loading', dataSource: undefined, errorMessage: undefined },
  )
  assert.deepEqual(
    getLiveAnalyticsState({ loading: false, error: 'Model unavailable', prediction: null }),
    { status: 'error', dataSource: undefined, errorMessage: 'Model unavailable' },
  )
  assert.deepEqual(
    getLiveAnalyticsState({
      loading: false,
      error: '',
      prediction: { isMock: false, predictions: [{ t: 5, temperature_k: 600 }] },
    }),
    { status: 'available', dataSource: 'live', errorMessage: undefined },
  )
})

test('buildTimeSweepCoordinates creates 11 points from t=0 to t=10 at fixed (x,y,z)', () => {
  const sweep = buildTimeSweepCoordinates({ x: -0.03, y: 0.015, z: 0.01 })
  assert.equal(sweep.length, 11)
  assert.equal(sweep[0].t, 0)
  assert.equal(sweep[10].t, 10)
  assert.ok(sweep.every((p) => p.x === -0.03 && p.y === 0.015 && p.z === 0.01))
})
