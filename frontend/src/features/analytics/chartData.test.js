import test from 'node:test'
import assert from 'node:assert/strict'
import { resolveChartAxes } from './chartData.js'

test('resolveChartAxes formats confirmed axes without duplicating units in combined label', () => {
  const axes = resolveChartAxes({
    confirmed: true,
    xLabel: 'Time',
    xUnit: 's',
    yLabel: 'Temperature',
    yUnit: 'K',
  })
  assert.equal(`Axes: ${axes.xTitle} / ${axes.yTitle}`, 'Axes: Time (s) / Temperature (K)')
})

test('prepareChartData omits points outside 200–2000 K validity limits', async () => {
  const { prepareChartData } = await import('./chartData.js')
  const result = prepareChartData([
    { x: 0, y: 199.9 },
    { x: 1, y: 200 },
    { x: 2, y: 250 },
    { x: 3, y: 1500 },
    { x: 4, y: 2000 },
    { x: 5, y: 2000.1 },
  ])
  assert.equal(result.points.length, 4)
  assert.equal(result.invalidCount, 2)
  assert.deepEqual(
    result.points.map((p) => p.y),
    [200, 250, 1500, 2000],
  )
})

test('validateSimulationTime enforces 0–10 s window', async () => {
  const { validateSimulationTime } = await import('./chartData.js')
  assert.equal(validateSimulationTime(0).valid, true)
  assert.equal(validateSimulationTime(5).valid, true)
  assert.equal(validateSimulationTime(10).valid, true)
  assert.equal(validateSimulationTime(-0.1).valid, false)
  assert.equal(validateSimulationTime(10.1).valid, false)
  assert.equal(validateSimulationTime('').valid, false)
  assert.equal(validateSimulationTime(NaN).valid, false)
})

test('findActiveTimestepPoint matches exact timestep within epsilon and never interpolates', async () => {
  const { findActiveTimestepPoint } = await import('./chartData.js')
  const points = [
    { x: 0, y: 1020 },
    { x: 5, y: 967.17 },
    { x: 10, y: 880 },
  ]

  assert.deepEqual(findActiveTimestepPoint(points, 5), { x: 5, y: 967.17 })
  assert.deepEqual(findActiveTimestepPoint(points, 5.0000001), { x: 5, y: 967.17 })
  assert.equal(findActiveTimestepPoint(points, 2.5), null)
  assert.equal(findActiveTimestepPoint(points, NaN), null)
  assert.equal(findActiveTimestepPoint([], 5), null)
})

test('buildChartRenderSignature is stable for identical inputs and changes on data, time, or theme updates', async () => {
  const { buildChartRenderSignature } = await import('./chartData.js')
  const base = {
    points: [
      { x: 0, y: 1020 },
      { x: 5, y: 967.17 },
    ],
    axes: { xTitle: 'Time (s)', yTitle: 'Temperature (K)' },
    activeTimeS: 5,
    activePoint: { x: 5, y: 967.17 },
    colors: { text: '#302D2A', muted: '#635950', border: '#CFC6BC', accent: '#B87550' },
  }

  const sigA = buildChartRenderSignature(base)
  const sigB = buildChartRenderSignature({
    ...base,
    points: base.points.map((pt) => ({ ...pt })),
    axes: { ...base.axes },
    colors: { ...base.colors },
  })
  assert.equal(sigA, sigB)

  assert.notEqual(sigA, buildChartRenderSignature({ ...base, activeTimeS: 6 }))
  assert.notEqual(
    sigA,
    buildChartRenderSignature({
      ...base,
      points: [
        { x: 0, y: 1020 },
        { x: 5, y: 968.0 },
      ],
    }),
  )
  assert.notEqual(
    sigA,
    buildChartRenderSignature({
      ...base,
      colors: { ...base.colors, accent: '#000000' },
    }),
  )
})

test('isFixedPointSeries accepts same-coordinate time sweeps and rejects multi-location runs', async () => {
  const { isFixedPointSeries } = await import('./chartData.js')
  assert.equal(
    isFixedPointSeries([
      { x: -0.04, y: 0.018, z: 0.01, t: 0, temperature_k: 1000 },
      { x: -0.04, y: 0.018, z: 0.01, t: 5, temperature_k: 940 },
      { x: -0.04, y: 0.018, z: 0.01, t: 10, temperature_k: 870 },
    ]),
    true,
  )
  assert.equal(
    isFixedPointSeries([
      { x: -0.04, y: 0.018, z: 0.01, t: 0, temperature_k: 1000 },
      { x: -0.02, y: 0.012, z: 0.005, t: 0, temperature_k: 910 },
    ]),
    false,
  )
  assert.equal(isFixedPointSeries([]), false)
  assert.equal(isFixedPointSeries([{ x: null, y: 0, z: 0, t: 0 }]), false)
})
