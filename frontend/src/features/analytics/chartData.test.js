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
