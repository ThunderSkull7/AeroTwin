import { useEffect, useMemo, useRef, useState } from 'react'
import ChartContainer from './ChartContainer'
import {
  DEFAULT_CHART_CONFIG,
  buildChartRenderSignature,
  findActiveTimestepPoint,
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
 * @param {number|null} [props.activeTimeS]
 */
export default function TemperatureChart({
  data,
  config = DEFAULT_CHART_CONFIG,
  status = 'available',
  subtitle = 'Temperature vs time',
  errorMessage,
  dataSourceLabel = null,
  activeTimeS = null,
  waitingTitle,
  waitingDescription,
}) {
  const plotRef = useRef(null)
  const plotlyModuleRef = useRef(null)
  const resizeObserverRef = useRef(null)
  const lastPlotContainerRef = useRef(null)
  const lastPlotSignatureRef = useRef(null)
  const [plotError, setPlotError] = useState(null)

  const prepared = useMemo(() => prepareChartData(data), [data])
  const axes = useMemo(() => resolveChartAxes(config), [config])
  const activePoint = useMemo(
    () => findActiveTimestepPoint(prepared.points, activeTimeS),
    [prepared.points, activeTimeS],
  )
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
      if (resizeObserverRef.current) {
        resizeObserverRef.current.disconnect()
        resizeObserverRef.current = null
      }
      if (lastPlotContainerRef.current && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(lastPlotContainerRef.current)
      }
      lastPlotContainerRef.current = null
      lastPlotSignatureRef.current = null
      return undefined
    }

    const computed = getComputedStyle(document.documentElement)
    const themeColors = {
      text: computed.getPropertyValue('--color-dark').trim() || '#302D2A',
      muted: computed.getPropertyValue('--color-muted-text').trim() || '#635950',
      border: computed.getPropertyValue('--color-border').trim() || '#CFC6BC',
      accent: computed.getPropertyValue('--color-accent').trim() || '#B87550',
    }
    const signature = buildChartRenderSignature({
      points: prepared.points,
      axes,
      activeTimeS,
      activePoint,
      colors: themeColors,
    })

    if (
      lastPlotContainerRef.current === container &&
      lastPlotSignatureRef.current === signature
    ) {
      return undefined
    }

    let cancelled = false

    async function renderPlot() {
      try {
        let Plotly = plotlyModuleRef.current
        if (!Plotly) {
          const mod = await import('plotly.js-dist-min')
          Plotly = mod.default || mod
          if (cancelled || !plotRef.current) return
          plotlyModuleRef.current = Plotly
        }
        if (cancelled || !plotRef.current) return

        const xValues = prepared.points.map((pt) => pt.x)
        const yValues = prepared.points.map((pt) => pt.y)

        const traces = [
          {
            x: xValues,
            y: yValues,
            type: 'scatter',
            mode: 'lines+markers',
            name: axes.yTitle,
            line: { color: themeColors.accent, width: 2 },
            marker: { color: themeColors.accent, size: 6 },
            hovertemplate: `${axes.xTitle}: %{x:.3~g}<br>${axes.yTitle}: %{y:.2f}<extra></extra>`,
          },
        ]

        if (activePoint) {
          traces.push({
            x: [activePoint.x],
            y: [activePoint.y],
            type: 'scatter',
            mode: 'markers',
            name: 'Active timestep',
            marker: {
              color: '#FFFDF9',
              size: 10,
              line: { color: '#B87550', width: 2.5 },
            },
            hovertemplate: 't = %{x:.3~g} s · %{y:.2f} K<extra></extra>',
          })
        }

        const hasActiveTime =
          typeof activeTimeS === 'number' && Number.isFinite(activeTimeS)

        const layout = {
          autosize: true,
          showlegend: false,
          margin: { l: 56, r: 20, t: 16, b: 48 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { color: themeColors.text, size: 12 },
          xaxis: {
            title: { text: axes.xTitle, font: { color: themeColors.muted, size: 12 } },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted },
          },
          yaxis: {
            title: { text: axes.yTitle, font: { color: themeColors.muted, size: 12 } },
            gridcolor: themeColors.border,
            zerolinecolor: themeColors.border,
            tickfont: { color: themeColors.muted },
          },
          shapes: hasActiveTime
            ? [
                {
                  type: 'line',
                  xref: 'x',
                  x0: activeTimeS,
                  x1: activeTimeS,
                  yref: 'paper',
                  y0: 0,
                  y1: 1,
                  line: {
                    color: 'rgba(184, 117, 80, 0.55)',
                    width: 1.5,
                    dash: 'dot',
                  },
                },
              ]
            : [],
        }

        const plotConfig = {
          responsive: true,
          displayModeBar: false,
        }

        await Plotly.react(container, traces, layout, plotConfig)
        if (cancelled) return

        lastPlotContainerRef.current = container
        lastPlotSignatureRef.current = signature

        if (!resizeObserverRef.current) {
          resizeObserverRef.current = new ResizeObserver(() => {
            if (plotRef.current && plotlyModuleRef.current) {
              plotlyModuleRef.current.Plots.resize(plotRef.current)
            }
          })
          resizeObserverRef.current.observe(container)
        }
      } catch (err) {
        if (!cancelled) {
          lastPlotSignatureRef.current = null
          setPlotError(err?.message || 'Unable to render temperature chart.')
        }
      }
    }

    renderPlot()

    return () => {
      cancelled = true
    }
  }, [prepared, axes, viewState, plotError, activePoint, activeTimeS])

  useEffect(() => {
    return () => {
      if (resizeObserverRef.current) {
        resizeObserverRef.current.disconnect()
        resizeObserverRef.current = null
      }
      if (lastPlotContainerRef.current && plotlyModuleRef.current) {
        plotlyModuleRef.current.purge(lastPlotContainerRef.current)
      }
      lastPlotContainerRef.current = null
      lastPlotSignatureRef.current = null
    }
  }, [])

  return (
    <ChartContainer
      id="analytics-chart"
      title="Temperature Profile"
      subtitle={subtitle}
      isEmpty={viewState === 'empty'}
      waiting={isWaiting}
      loading={isLoading}
      error={effectiveError}
      dataSourceLabel={viewState === 'plot' ? dataSourceLabel : null}
      pendingNote={axes.pendingNote}
      omittedCount={viewState === 'plot' ? prepared.invalidCount : 0}
      waitingTitle={waitingTitle}
      waitingDescription={waitingDescription}
      headerReadout={
        viewState === 'plot' && activePoint
          ? `t = ${activePoint.x} s · ${activePoint.y.toFixed(2)} K`
          : null
      }
    >
      <div
        ref={plotRef}
        className="temperature-plotly-host"
        aria-label="Temperature chart"
      />
    </ChartContainer>
  )
}
