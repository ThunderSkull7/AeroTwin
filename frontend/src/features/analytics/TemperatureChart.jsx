import { useEffect, useMemo, useRef, useState } from 'react'
import ChartContainer from './ChartContainer'
import {
  DEFAULT_CHART_CONFIG,
  getChartViewState,
  prepareChartData,
  resolveChartAxes,
} from './chartData.js'

/**
 * Responsive Plotly temperature line/marker chart.
 *
 * @param {Object} props
 * @param {Array<{x: number, y: number}>|{x: number[], y: number[]}|null|undefined} props.data
 * @param {import('./chartData.js').ChartConfig} [props.config]
 * @param {'waiting'|'loading'|'available'|'error'} [props.status='available']
 * @param {string} [props.errorMessage]
 * @param {string|null} [props.dataSourceLabel]
 */
export default function TemperatureChart({
  data,
  config = DEFAULT_CHART_CONFIG,
  status = 'available',
  subtitle = 'Temperature vs time',
  errorMessage,
  dataSourceLabel = null,
}) {
  const plotRef = useRef(null)
  const plotlyModuleRef = useRef(null)
  const [plotError, setPlotError] = useState(null)

  const prepared = useMemo(() => prepareChartData(data), [data])
  const axes = useMemo(() => resolveChartAxes(config), [config])
  const viewState = getChartViewState(status, prepared)

  const isLoading = viewState === 'loading'
  const isWaiting = viewState === 'waiting'
  const effectiveError =
    plotError ||
    (viewState === 'error'
      ? errorMessage || prepared.error || 'Temperature prediction data could not be loaded.'
      : null)

  useEffect(() => {
    const container = plotRef.current
    if (!container || viewState !== 'plot' || plotError) {
      if (container && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(container)
      }
      return undefined
    }

    let cancelled = false
    let resizeObserver = null

    async function renderPlot() {
      try {
        const mod = await import('plotly.js-dist-min')
        const Plotly = mod.default || mod
        if (cancelled || !plotRef.current) return

        plotlyModuleRef.current = Plotly

        const computed = getComputedStyle(document.documentElement)
        const textColor = computed.getPropertyValue('--color-dark').trim() || '#302D2A'
        const mutedColor = computed.getPropertyValue('--color-muted-text').trim() || '#635950'
        const borderColor = computed.getPropertyValue('--color-border').trim() || '#CFC6BC'
        const accentColor = computed.getPropertyValue('--color-accent').trim() || '#BD8065'

        const xValues = prepared.points.map((pt) => pt.x)
        const yValues = prepared.points.map((pt) => pt.y)

        const trace = {
          x: xValues,
          y: yValues,
          type: 'scatter',
          mode: 'lines+markers',
          name: axes.yTitle,
          line: { color: accentColor, width: 2 },
          marker: { color: accentColor, size: 6 },
          hovertemplate: `${axes.xTitle}: %{x:.3~g}<br>${axes.yTitle}: %{y:.4~g}<extra></extra>`,
        }

        const layout = {
          autosize: true,
          height: 260,
          margin: { l: 56, r: 20, t: 16, b: 48 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { color: textColor, size: 12 },
          xaxis: {
            title: { text: axes.xTitle, font: { color: mutedColor, size: 12 } },
            gridcolor: borderColor,
            zerolinecolor: borderColor,
            tickfont: { color: mutedColor },
          },
          yaxis: {
            title: { text: axes.yTitle, font: { color: mutedColor, size: 12 } },
            gridcolor: borderColor,
            zerolinecolor: borderColor,
            tickfont: { color: mutedColor },
          },
        }

        const plotConfig = {
          responsive: true,
          displayModeBar: false,
        }

        await Plotly.react(container, [trace], layout, plotConfig)
        if (cancelled) return

        resizeObserver = new ResizeObserver(() => {
          if (plotRef.current && plotlyModuleRef.current) {
            plotlyModuleRef.current.Plots.resize(plotRef.current)
          }
        })
        resizeObserver.observe(container)
      } catch (err) {
        if (!cancelled) {
          setPlotError(err?.message || 'Unable to render temperature chart.')
        }
      }
    }

    renderPlot()

    return () => {
      cancelled = true
      if (resizeObserver) resizeObserver.disconnect()
      if (container && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(container)
      }
    }
  }, [prepared, axes, viewState, plotError])

  return (
    <ChartContainer
      id="analytics-chart"
      title="Temperature Profile"
      subtitle={subtitle}
      xLabel={axes.xTitle}
      yLabel={axes.yTitle}
      unitText={axes.unitText}
      isEmpty={viewState === 'empty'}
      waiting={isWaiting}
      loading={isLoading}
      error={effectiveError}
      dataSourceLabel={viewState === 'plot' ? dataSourceLabel : null}
      pendingNote={axes.pendingNote}
      omittedCount={viewState === 'plot' ? prepared.invalidCount : 0}
    >
      <div
        ref={plotRef}
        className="temperature-plotly-host"
        aria-label="Temperature chart"
      />
    </ChartContainer>
  )
}
