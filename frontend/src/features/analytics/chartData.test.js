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
