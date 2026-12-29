import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import TemperatureChart from '../features/analytics/TemperatureChart'
import ComparisonChart from '../features/analytics/ComparisonChart'
import { buildComparisonDatasetsFromAudits } from '../features/analytics/comparisonData.js'
import timeseriesAudit from '../../../docs/audits/timeseries_bounds_check.json'
import week2ReferenceAudit from '../../../docs/audits/week2_reference_comparison.json'
import {
  DEFAULT_CHART_CONFIG,
  buildTimeSweepCoordinates,
  getLiveAnalyticsState,
  mapPredictionToChartPoints,
} from '../features/analytics/chartData.js'
import {
  MOCK_TEMPERATURE_EMPTY,
  MOCK_TEMPERATURE_NORMAL,
  MOCK_TEMPERATURE_PARTIAL_INVALID,
} from '../features/analytics/mockTemperatureChartData.js'
import ThreeViewport from '../features/viewer/ThreeViewport'
import TimePlaybackBar from '../features/playback/TimePlaybackBar'
import { createRequestSequencer } from '../features/playback/livePlaybackController.js'
import { TURBO_GRADIENT } from '../features/viewer/colormap'
import {
  TEMP_COLOR_SCALE_K,
  getLegendDisplayState,
} from '../features/viewer/temperatureMapping.js'
import {
  fetchHealth,
  getModelInfoVersions,
  requestPrediction,
} from '../services/predictionApi.js'
import './App.css'

const AnalyticsDevSwitcher = import.meta.env.DEV
  ? lazy(() => import('../features/analytics/AnalyticsDevSwitcher'))
  : null

const MOCK_DATASETS = {
  normal: MOCK_TEMPERATURE_NORMAL,
  empty: MOCK_TEMPERATURE_EMPTY,
  partial: MOCK_TEMPERATURE_PARTIAL_INVALID,
}

const DEFAULT_PLAYBACK_TIME_S = 5

function roundCoord6(value) {
  return Math.round(value * 1e6) / 1e6 || 0
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [pickedPoint, setPickedPoint] = useState(null)
  const [sweepPrediction, setSweepPrediction] = useState(null)
  const [sweepLoading, setSweepLoading] = useState(false)
  const [sweepError, setSweepError] = useState('')
  const [devStatus, setDevStatus] = useState('waiting')
  const [devDatasetKey, setDevDatasetKey] = useState('empty')
  const [viewerTemperatureRange, setViewerTemperatureRange] = useState(null)
  const [colorScaleMode, setColorScaleMode] = useState('auto')
  const [playbackTime, setPlaybackTime] = useState(DEFAULT_PLAYBACK_TIME_S)
  const [playbackViewer, setPlaybackViewer] = useState({
    status: 'loading',
    loadedTimeS: null,
    vertexCount: null,
    errorMessage: '',
  })
  const [comparisonKey, setComparisonKey] = useState('interior_centroid')
  const sweepSeqRef = useRef(createRequestSequencer())

  const comparisonDatasets = useMemo(
    () =>
      buildComparisonDatasetsFromAudits({
        timeseriesAudit,
        week2Audit: week2ReferenceAudit,
      }),
    [],
  )

  const legendState = getLegendDisplayState(viewerTemperatureRange)
  const modelInfoVersions = getModelInfoVersions(health, sweepPrediction)
  const liveAnalytics = getLiveAnalyticsState({
    loading: sweepLoading,
    error: sweepError,
    prediction: sweepPrediction,
  })
  const useDevMock = import.meta.env.DEV && devDatasetKey !== 'empty'
  const analyticsStatus = useDevMock ? devStatus : liveAnalytics.status
  const analyticsDataSource = useDevMock ? 'mock' : liveAnalytics.dataSource
  const analyticsError = useDevMock ? undefined : liveAnalytics.errorMessage
  const liveSweepChartPoints = useMemo(
    () => mapPredictionToChartPoints(sweepPrediction, DEFAULT_CHART_CONFIG.xField),
    [sweepPrediction],
  )
  const analyticsChartData = useDevMock
    ? MOCK_DATASETS[devDatasetKey]
    : liveSweepChartPoints

  const checkBackend = useCallback(async () => {
    try {
      const nextHealth = await fetchHealth()
      setHealth((prev) =>
        JSON.stringify(prev) === JSON.stringify(nextHealth) ? prev : nextHealth,
      )
    } catch {
      setHealth((prev) => (prev === null ? prev : null))
    }
  }, [])

  useEffect(() => {
    checkBackend()
    const interval = setInterval(checkBackend, 10000)
    return () => clearInterval(interval)
  }, [checkBackend])

  const fetchTimeSweepForPoint = useCallback(async ({ x, y, z }) => {
    const requestId = sweepSeqRef.current.next()
    setSweepLoading(true)
    setSweepError('')
    try {
      const sweepCoordinates = buildTimeSweepCoordinates({ x, y, z })
      const sweepData = await requestPrediction({
        coordinates: sweepCoordinates,
        allowMock: false,
      })
      if (!sweepSeqRef.current.isCurrent(requestId)) return
      setSweepPrediction(sweepData)
    } catch (err) {
      if (!sweepSeqRef.current.isCurrent(requestId)) return
      setSweepPrediction(null)
      setSweepError(err.message || 'Could not load 0–10 s temperature curve.')
    } finally {
      if (sweepSeqRef.current.isCurrent(requestId)) {
        setSweepLoading(false)
      }
    }
  }, [])

  const handleSelectBladePoint = useCallback(
    (point) => {
      if (!point) return
      const next = {
        x: roundCoord6(point.x),
        y: roundCoord6(point.y),
        z: roundCoord6(point.z),
      }
      setPickedPoint(next)
      fetchTimeSweepForPoint(next)
    },
    [fetchTimeSweepForPoint],
  )

  const model = health?.model
  const showTemperatureChart =
    Boolean(pickedPoint) || sweepLoading || Boolean(sweepError) || useDevMock
  const chartSubtitle = pickedPoint
    ? `(${pickedPoint.x}, ${pickedPoint.y}, ${pickedPoint.z}) m · 0–10 s`
    : '0–10 s'

  return (
    <div className="dashboard">
      <header className="header">
        <div>
          <h1>AeroTwin</h1>
          <p>3D Turbine Blade Thermal Digital Twin</p>
        </div>

        <div className={`connection ${health ? 'online' : 'offline'}`}>
          <span className="status-dot" />
          {health ? 'Backend connected' : 'Backend disconnected'}
        </div>
      </header>

      <main className="dashboard-grid">
        <section className="panel viewer-panel">
          <div className="panel-heading">
            <h2>Turbine Blade Temperature Map</h2>
          </div>

          <ThreeViewport
            timeSeconds={playbackTime}
            modelKey={`${model?.checkpoint || ''}:${modelInfoVersions.modelVersion || ''}`}
            colorScaleMode={colorScaleMode}
            probePoint={pickedPoint}
            onSelectBladePoint={handleSelectBladePoint}
            onTemperatureRangeChange={setViewerTemperatureRange}
            onPlaybackStateChange={setPlaybackViewer}
          />

          <TimePlaybackBar
            selectedTimeS={playbackTime}
            viewerStatus={playbackViewer.status}
            viewerError={playbackViewer.errorMessage}
            onChangeTime={setPlaybackTime}
          />
        </section>

        <aside className="side-column">
          <section className="panel">
            <div className="panel-heading">
              <h2>Model Information</h2>
            </div>

            <div className="model-row">
              <span>Checkpoint</span>
              <strong>{model?.checkpoint || 'Not available'}</strong>
            </div>

            <div className="model-row">
              <span>Model version</span>
              <strong>{modelInfoVersions.modelVersion}</strong>
            </div>

            <div className="model-row">
              <span>Backend version</span>
              <strong>{modelInfoVersions.backendVersion}</strong>
            </div>

            <div className="model-row">
              <span>Mesh vertices</span>
              <strong>
                {playbackViewer.vertexCount != null
                  ? playbackViewer.vertexCount.toLocaleString()
                  : '—'}
              </strong>
            </div>

            <div className="model-row">
              <span>Time domain</span>
              <strong>0–10 s</strong>
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading">
              <h2>Temperature Legend</h2>
              {!legendState.available && (
                <span className="tag warning">Unavailable</span>
              )}
            </div>
            <div
              className="scale-toggle"
              role="group"
              aria-label="Thermal color scale mode"
            >
              <button
                type="button"
                className={`scale-toggle__btn${colorScaleMode === 'auto' ? ' scale-toggle__btn--active' : ''}`}
                aria-pressed={colorScaleMode === 'auto'}
                onClick={() => setColorScaleMode('auto')}
              >
                Auto-scale
              </button>
              <button
                type="button"
                className={`scale-toggle__btn${colorScaleMode === 'fixed' ? ' scale-toggle__btn--active' : ''}`}
                aria-pressed={colorScaleMode === 'fixed'}
                onClick={() => setColorScaleMode('fixed')}
              >
                Fixed ({TEMP_COLOR_SCALE_K.min}–{TEMP_COLOR_SCALE_K.max} K)
              </button>
            </div>
            <div
              className="legend-bar"
              style={{ background: TURBO_GRADIENT }}
            />
            {legendState.available ? (
              colorScaleMode === 'auto' ? (
                <div className="legend-ticks">
                  <span>{legendState.minText}</span>
                  <span>{legendState.maxText}</span>
                </div>
              ) : (
                <div className="legend-ticks">
                  <span>{TEMP_COLOR_SCALE_K.min} K</span>
                  <span>{TEMP_COLOR_SCALE_K.max} K</span>
                </div>
              )
            ) : (
              <div className="legend-ticks">
                <span>{legendState.label}</span>
              </div>
            )}
          </section>
        </aside>

        {import.meta.env.DEV && AnalyticsDevSwitcher && (
          <div className="dev-workspace">
            <Suspense fallback={null}>
              <AnalyticsDevSwitcher
                status={devStatus}
                onStatusChange={setDevStatus}
                datasetKey={devDatasetKey}
                onDatasetChange={setDevDatasetKey}
              />
            </Suspense>
          </div>
        )}

        {showTemperatureChart && (
          <div className="full-span-panel">
            <TemperatureChart
              data={analyticsChartData}
              config={DEFAULT_CHART_CONFIG}
              status={analyticsStatus}
              subtitle={chartSubtitle}
              errorMessage={analyticsError}
              activeTimeS={playbackTime}
              dataSourceLabel={
                analyticsDataSource === 'mock'
                  ? 'Mock data — not a PINN prediction'
                  : null
              }
            />
          </div>
        )}

        <ComparisonChart
          datasets={comparisonDatasets}
          selectedKey={comparisonKey}
          onSelectKey={setComparisonKey}
          activeTimeS={playbackTime}
        />
      </main>

      <footer>
        AeroTwin · 0–10 s
      </footer>
    </div>
  )
}
