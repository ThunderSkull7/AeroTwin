import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import TemperatureChart from '../features/analytics/TemperatureChart'
import ComparisonChart from '../features/analytics/ComparisonChart'
import timeseriesAudit from '../../../docs/audits/timeseries_bounds_check.json'
import {
  DEFAULT_CHART_CONFIG,
  SIMULATION_TIME_MAX_S,
  SIMULATION_TIME_MIN_S,
  getLiveAnalyticsState,
  isFixedPointSeries,
  mapPredictionToChartPoints,
} from '../features/analytics/chartData.js'
import {
  MOCK_TEMPERATURE_EMPTY,
  MOCK_TEMPERATURE_NORMAL,
  MOCK_TEMPERATURE_PARTIAL_INVALID,
} from '../features/analytics/mockTemperatureChartData.js'
import ThreeViewport from '../features/viewer/ThreeViewport'
import { createVisibilityPlaybackGuard } from '../features/viewer/renderScheduler.js'
import TimePlaybackBar from '../features/playback/TimePlaybackBar'
import { snapTimeToPlaybackStep } from '../features/playback/playbackState.js'
import { createRequestSequencer } from '../features/playback/livePlaybackController.js'
import { TURBO_GRADIENT } from '../features/viewer/colormap'
import {
  TEMP_COLOR_SCALE_K,
  computeLegendTicks,
  getLegendDisplayState,
} from '../features/viewer/temperatureMapping.js'
import {
  DOMAIN_BOUNDS,
  coordsApproximatelyEqual,
  findClosestPointOnMesh,
  formatCoordSummary,
  formatInputCoordDisplay,
  formatLatencyMs,
  formatSurfaceDistanceMm,
  formatTemperatureK,
  getEffectivePredictionBounds,
  parseStrictNumber,
  resolveLabelForPointChange,
  validateCoordinates,
} from '../features/viewer/viewerHelpers.js'
import {
  buildRunSavePayload,
  fetchHealth,
  fetchRunById,
  fetchRuns,
  fetchTimeSweep,
  getBackendReadiness,
  getModelInfoVersions,
  requestPrediction,
  saveSimulationRun,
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

const HISTORY_LIMIT = 50
const PLAYBACK_INTERVAL_MS = 1200
const DEFAULT_AUTO_LABEL = 'Blade Centroid'

const DEFAULT_CENTROID_COORD = Array.isArray(timeseriesAudit?.probe_xyz_m)
  ? {
      x: Number(timeseriesAudit.probe_xyz_m[0]),
      y: Number(timeseriesAudit.probe_xyz_m[1]),
      z: Number(timeseriesAudit.probe_xyz_m[2]),
    }
  : { x: -0.04426195099949837, y: 0.018594497814774513, z: 0.010678460821509361 }

const INITIAL_INPUT = {
  x: String(DEFAULT_CENTROID_COORD.x),
  y: String(DEFAULT_CENTROID_COORD.y),
  z: String(DEFAULT_CENTROID_COORD.z),
  t: '5',
}

function getConnectionClass(tone) {
  if (tone === 'success') return 'online'
  if (tone === 'error') return 'offline'
  if (tone === 'warning') return 'warning'
  return 'neutral'
}

function renderBreakablePath(pathStr) {
  if (!pathStr || !pathStr.includes('/')) return pathStr
  const parts = pathStr.split('/')
  return parts.map((segment, index) => (
    <span key={`${index}-${segment}`}>
      {segment}
      {index < parts.length - 1 && (
        <>
          /<wbr />
        </>
      )}
    </span>
  ))
}

export default function App() {
  const [input, setInput] = useState(INITIAL_INPUT)
  const [label, setLabel] = useState(DEFAULT_AUTO_LABEL)
  const [health, setHealth] = useState(null)
  const [healthChecking, setHealthChecking] = useState(true)
  const [prediction, setPrediction] = useState(null)
  const [activePointResult, setActivePointResult] = useState(null)
  const [sweepPrediction, setSweepPrediction] = useState(null)
  const [sweepCoords, setSweepCoords] = useState(null)
  const [sweepNote, setSweepNote] = useState('')
  const [history, setHistory] = useState([])
  const [activeRunId, setActiveRunId] = useState(null)
  const [devStatus, setDevStatus] = useState('waiting')
  const [devDatasetKey, setDevDatasetKey] = useState('empty')
  const [viewerTemperatureRange, setViewerTemperatureRange] = useState(null)
  const [colorScaleMode, setColorScaleMode] = useState('auto')
  const [playbackTime, setPlaybackTime] = useState(Number(INITIAL_INPUT.t))
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackViewer, setPlaybackViewer] = useState({
    status: 'loading',
    graphicsStatus: 'ok',
    errorCategory: null,
    loadedTimeS: null,
    vertexCount: null,
    uniqueVertexCount: null,
    errorMessage: '',
  })
  const [focusedField, setFocusedField] = useState(null)
  const [lastPointRequestMs, setLastPointRequestMs] = useState(null)
  const [comparisonKey, setComparisonKey] = useState('interior_centroid')
  const [loading, setLoading] = useState(false)
  const [sweepLoading, setSweepLoading] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [error, setError] = useState('')
  const [sweepError, setSweepError] = useState('')
  const [historyError, setHistoryError] = useState('')
  const [saveMessage, setSaveMessage] = useState('')
  const [meshPositions, setMeshPositions] = useState(null)
  const [snapToSurface, setSnapToSurface] = useState(false)
  const [snapNotice, setSnapNotice] = useState('')
  const [pickedPreviewPoint, setPickedPreviewPoint] = useState(null)

  const healthSeqRef = useRef(createRequestSequencer())
  const healthInFlightRef = useRef(false)
  const healthAbortRef = useRef(null)
  const sweepSeqRef = useRef(createRequestSequencer())
  const sweepAbortRef = useRef(null)
  const historyListSeqRef = useRef(createRequestSequencer())
  const historyListAbortRef = useRef(null)
  const historyDetailSeqRef = useRef(createRequestSequencer())
  const historyDetailAbortRef = useRef(null)
  const predictAbortRef = useRef(null)
  const predictInFlightRef = useRef(false)
  const predictSeqRef = useRef(createRequestSequencer())
  const labelRef = useRef(DEFAULT_AUTO_LABEL)
  const labelMetaRef = useRef({ source: 'auto-centroid', coord: DEFAULT_CENTROID_COORD })
  const displayedMeshTimeRef = useRef(null)
  const autoLoadedChartRef = useRef(false)
  const hasUserInteractedRef = useRef(false)
  const isPlayingRef = useRef(false)
  const canPredictRef = useRef(false)
  const visibilityGuardRef = useRef(createVisibilityPlaybackGuard())

  const readiness = useMemo(
    () => getBackendReadiness(health, { checking: healthChecking }),
    [health, healthChecking],
  )

  useEffect(() => {
    isPlayingRef.current = isPlaying
  }, [isPlaying])

  useEffect(() => {
    canPredictRef.current = readiness.canPredict
  }, [readiness.canPredict])

  useEffect(() => {
    displayedMeshTimeRef.current = playbackViewer.loadedTimeS
  }, [playbackViewer.loadedTimeS])

  const modelInfoVersions = getModelInfoVersions(health, prediction)
  const effectiveBounds = useMemo(
    () => getEffectivePredictionBounds(modelInfoVersions.modelVersion),
    [modelInfoVersions.modelVersion],
  )

  const draftCoordsParsed = useMemo(() => {
    const x = parseStrictNumber(input.x)
    const y = parseStrictNumber(input.y)
    const z = parseStrictNumber(input.z)
    if (x === null || y === null || z === null) return null
    return { x, y, z }
  }, [input.x, input.y, input.z])

  const inputSurfaceCheck = useMemo(() => {
    if (!meshPositions || !draftCoordsParsed) return null
    return findClosestPointOnMesh(draftCoordsParsed, meshPositions)
  }, [meshPositions, draftCoordsParsed])

  const resultSurfaceCheck = useMemo(() => {
    if (!meshPositions || !activePointResult?.coordinates) return null
    return findClosestPointOnMesh(activePointResult.coordinates, meshPositions)
  }, [meshPositions, activePointResult])

  const resultMatchesDraft = useMemo(() => {
    if (!activePointResult?.coordinates) return true
    const draftT = parseStrictNumber(input.t)
    if (!draftCoordsParsed || draftT === null) return false
    return coordsApproximatelyEqual(
      { ...draftCoordsParsed, t: draftT },
      activePointResult.coordinates,
      { includeTime: true, epsilon: 1e-9 },
    )
  }, [activePointResult, draftCoordsParsed, input.t])

  const graphicsStatus = playbackViewer.graphicsStatus || 'ok'
  const legendState = getLegendDisplayState(viewerTemperatureRange, {
    graphicsStatus,
    loadedTimeS: playbackViewer.loadedTimeS,
  })
  const legendTicks = useMemo(() => {
    if (!legendState.available) return []
    const min =
      colorScaleMode === 'auto' ? viewerTemperatureRange.min : TEMP_COLOR_SCALE_K.min
    const max =
      colorScaleMode === 'auto' ? viewerTemperatureRange.max : TEMP_COLOR_SCALE_K.max
    return computeLegendTicks(min, max, 5)
  }, [legendState.available, colorScaleMode, viewerTemperatureRange])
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
    if (healthInFlightRef.current) return
    healthInFlightRef.current = true
    const requestId = healthSeqRef.current.next()
    const controller = new AbortController()
    healthAbortRef.current = controller

    try {
      const nextHealth = await fetchHealth({ signal: controller.signal })
      if (!healthSeqRef.current.isCurrent(requestId)) return
      setHealth((prev) =>
        JSON.stringify(prev) === JSON.stringify(nextHealth) ? prev : nextHealth,
      )
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (!healthSeqRef.current.isCurrent(requestId)) return
      setHealth((prev) => (prev === null ? prev : null))
    } finally {
      if (healthSeqRef.current.isCurrent(requestId)) {
        healthInFlightRef.current = false
        healthAbortRef.current = null
        setHealthChecking(false)
      }
    }
  }, [])

  const loadHistory = useCallback(async () => {
    const requestId = historyListSeqRef.current.next()
    if (historyListAbortRef.current) {
      historyListAbortRef.current.abort()
    }
    const controller = new AbortController()
    historyListAbortRef.current = controller

    setHistoryLoading(true)
    setHistoryError('')
    try {
      const runs = await fetchRuns({
        limit: HISTORY_LIMIT,
        signal: controller.signal,
      })
      if (!historyListSeqRef.current.isCurrent(requestId)) return
      setHistory(runs)
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (!historyListSeqRef.current.isCurrent(requestId)) return
      setHistoryError(err.message || 'Could not load run history.')
    } finally {
      if (historyListSeqRef.current.isCurrent(requestId)) {
        historyListAbortRef.current = null
        setHistoryLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    checkBackend()
    loadHistory()
    const interval = setInterval(checkBackend, 10000)
    return () => {
      clearInterval(interval)
      healthSeqRef.current.next()
      historyListSeqRef.current.next()
      historyDetailSeqRef.current.next()
      predictSeqRef.current.next()
      sweepSeqRef.current.next()
      healthAbortRef.current?.abort()
      historyListAbortRef.current?.abort()
      historyDetailAbortRef.current?.abort()
      sweepAbortRef.current?.abort()
      predictAbortRef.current?.abort()
    }
  }, [checkBackend, loadHistory])

  useEffect(() => {
    if (!saveMessage || !saveMessage.startsWith('Simulation saved')) return undefined
    const timer = setTimeout(() => setSaveMessage(''), 5000)
    return () => clearTimeout(timer)
  }, [saveMessage])

  // Auto-pause playback on viewer error or loss of real model readiness
  useEffect(() => {
    if (isPlaying && (playbackViewer.status === 'error' || !readiness.canPredict)) {
      setIsPlaying(false)
    }
  }, [isPlaying, playbackViewer.status, readiness.canPredict])

  // Pause continuous playback when tab is hidden; resume only if visibility caused the pause
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        const res = visibilityGuardRef.current.onHidden(isPlayingRef.current)
        if (res.action === 'pause') setIsPlaying(false)
      } else {
        const res = visibilityGuardRef.current.onVisible(canPredictRef.current)
        if (res.action === 'resume') setIsPlaying(true)
      }
    }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      document.removeEventListener('visibilitychange', onVisibility)
      visibilityGuardRef.current.reset()
    }
  }, [])

  // Step 0 -> 10 s smoothly while playing without piling up concurrent requests
  useEffect(() => {
    if (!isPlaying || playbackViewer.status === 'loading' || !readiness.canPredict || document.hidden) {
      return undefined
    }
    const timer = setTimeout(() => {
      setPlaybackTime((prev) =>
        prev >= SIMULATION_TIME_MAX_S ? SIMULATION_TIME_MIN_S : prev + 1,
      )
    }, PLAYBACK_INTERVAL_MS)
    return () => clearTimeout(timer)
  }, [isPlaying, playbackViewer.status, playbackTime, readiness.canPredict])

  const cancelActiveSweep = useCallback(() => {
    sweepSeqRef.current.next()
    if (sweepAbortRef.current) {
      sweepAbortRef.current.abort()
      sweepAbortRef.current = null
    }
    setSweepLoading(false)
  }, [])

  const fetchTimeSweepForPoint = useCallback(
    async ({ x, y, z }, { note = '' } = {}) => {
      const boundCheck = validateCoordinates({ x, y, z, t: 0 }, effectiveBounds)
      if (!boundCheck.valid) {
        cancelActiveSweep()
        setSweepPrediction(null)
        setSweepCoords({ x, y, z })
        setSweepNote('')
        setSweepError(boundCheck.error)
        return
      }

      if (!readiness.canPredict) {
        cancelActiveSweep()
        setSweepPrediction(null)
        setSweepCoords({ x, y, z })
        setSweepNote('')
        setSweepError(readiness.detail || 'Real PINN model is not ready.')
        return
      }

      const requestId = sweepSeqRef.current.next()
      if (sweepAbortRef.current) {
        sweepAbortRef.current.abort()
      }
      const controller = new AbortController()
      sweepAbortRef.current = controller

      setSweepLoading(true)
      setSweepError('')
      setSweepNote(note)
      setSweepCoords({ x, y, z })

      try {
        const sweepData = await fetchTimeSweep({
          x,
          y,
          z,
          allowMock: false,
          signal: controller.signal,
        })
        if (!sweepSeqRef.current.isCurrent(requestId)) return
        setSweepPrediction(sweepData)
      } catch (sweepErr) {
        if (sweepErr?.name === 'AbortError') return
        if (!sweepSeqRef.current.isCurrent(requestId)) return
        setSweepPrediction(null)
        setSweepError(sweepErr.message || 'Could not load 0–10 s temperature curve.')
      } finally {
        if (sweepSeqRef.current.isCurrent(requestId)) {
          sweepAbortRef.current = null
          setSweepLoading(false)
        }
      }
    },
    [cancelActiveSweep, effectiveBounds, readiness.canPredict, readiness.detail],
  )

  // Always initialize Temperature Profile with the default Blade Centroid (never history[0])
  useEffect(() => {
    if (
      autoLoadedChartRef.current ||
      hasUserInteractedRef.current ||
      !readiness.canPredict
    ) {
      return
    }
    autoLoadedChartRef.current = true
    fetchTimeSweepForPoint(DEFAULT_CENTROID_COORD)
  }, [readiness.canPredict, fetchTimeSweepForPoint])

  const handleTogglePlay = useCallback(() => {
    visibilityGuardRef.current.reset()
    if (!readiness.canPredict && !isPlaying) return
    setIsPlaying((prev) => !prev)
  }, [readiness.canPredict, isPlaying])

  const handleManualTimeChange = useCallback((nextTime) => {
    visibilityGuardRef.current.reset()
    setIsPlaying(false)
    setPlaybackTime(nextTime)
  }, [])

  const handleSelectBladePoint = useCallback(
    (point) => {
      if (!point) return
      hasUserInteractedRef.current = true
      historyDetailSeqRef.current.next()
      historyDetailAbortRef.current?.abort()
      predictSeqRef.current.next()
      setIsPlaying(false)
      setError('')
      setSaveMessage('')
      setActiveRunId(null)
      setActivePointResult(null)
      setPrediction(null)

      const next = { x: point.x, y: point.y, z: point.z }
      const pickedTimeS =
        typeof displayedMeshTimeRef.current === 'number' &&
        Number.isFinite(displayedMeshTimeRef.current)
          ? displayedMeshTimeRef.current
          : playbackTime
      setInput({
        x: String(next.x),
        y: String(next.y),
        z: String(next.z),
        t: String(pickedTimeS),
      })
      const resolvedLabel = resolveLabelForPointChange(
        labelRef.current,
        labelMetaRef.current,
        next,
      )
      labelRef.current = resolvedLabel.label
      labelMetaRef.current = resolvedLabel.meta
      setLabel(resolvedLabel.label)
      setPickedPreviewPoint(next)
      setSnapNotice(`Selected (${formatCoordSummary(next, 6)}) m`)

      const boundCheck = validateCoordinates(
        { x: next.x, y: next.y, z: next.z, t: pickedTimeS },
        effectiveBounds,
      )
      if (!boundCheck.valid) {
        cancelActiveSweep()
        setSweepPrediction(null)
        setSweepCoords(next)
        setSweepNote('')
        setError(boundCheck.error)
        setSweepError(boundCheck.error)
        return
      }

      if (readiness.canPredict) {
        fetchTimeSweepForPoint(next)
      } else {
        cancelActiveSweep()
        setSweepPrediction(null)
        setSweepCoords(next)
        setSweepNote('')
        setSweepError(readiness.detail)
      }
    },
    [
      cancelActiveSweep,
      effectiveBounds,
      fetchTimeSweepForPoint,
      playbackTime,
      readiness.canPredict,
      readiness.detail,
    ],
  )

  function handleLabelChange(event) {
    labelRef.current = event.target.value
    labelMetaRef.current = { source: 'user', coord: null }
    setLabel(event.target.value)
  }

  function updateInput(event) {
    const fieldName = event.target.name
    const nextValue = event.target.value
    const nextInput = { ...input, [fieldName]: nextValue }
    setSnapNotice('')
    setError('')
    if (fieldName === 'x' || fieldName === 'y' || fieldName === 'z') {
      hasUserInteractedRef.current = true
      setPickedPreviewPoint(null)
      const nx = parseStrictNumber(nextInput.x)
      const ny = parseStrictNumber(nextInput.y)
      const nz = parseStrictNumber(nextInput.z)
      const nextCoord = nx !== null && ny !== null && nz !== null ? { x: nx, y: ny, z: nz } : null
      const resolvedLabel = resolveLabelForPointChange(
        labelRef.current,
        labelMetaRef.current,
        nextCoord,
      )
      labelRef.current = resolvedLabel.label
      labelMetaRef.current = resolvedLabel.meta
      setLabel(resolvedLabel.label)
    }
    setInput(nextInput)
  }

  function handleSnapInputToSurface() {
    if (!meshPositions) {
      setError('Blade mesh geometry is unavailable for surface snapping.')
      return
    }
    if (!inputSurfaceCheck || inputSurfaceCheck.isOnSurface) return
    hasUserInteractedRef.current = true
    const snapped = {
      x: inputSurfaceCheck.point.x,
      y: inputSurfaceCheck.point.y,
      z: inputSurfaceCheck.point.z,
    }
    setInput((previous) => ({
      ...previous,
      x: String(snapped.x),
      y: String(snapped.y),
      z: String(snapped.z),
    }))
    const resolvedLabel = resolveLabelForPointChange(
      labelRef.current,
      labelMetaRef.current,
      snapped,
    )
    labelRef.current = resolvedLabel.label
    labelMetaRef.current = resolvedLabel.meta
    setLabel(resolvedLabel.label)
    setPickedPreviewPoint(snapped)
    setSnapNotice(
      `Snapped ${formatSurfaceDistanceMm(inputSurfaceCheck.distanceMm)} to blade surface`,
    )
  }

  async function executePrediction(targetCoordinates, targetLabel, snappedNote = '') {
    if (predictInFlightRef.current) return
    if (!readiness.canPredict) {
      setError(readiness.detail || 'Real PINN model is not ready for predictions.')
      return
    }

    hasUserInteractedRef.current = true
    predictInFlightRef.current = true
    const predictRequestId = predictSeqRef.current.next()
    historyDetailSeqRef.current.next()
    historyDetailAbortRef.current?.abort()
    cancelActiveSweep()

    if (predictAbortRef.current) {
      predictAbortRef.current.abort()
    }
    const controller = new AbortController()
    predictAbortRef.current = controller

    setIsPlaying(false)
    setLoading(true)
    setError('')
    setSweepError('')
    setSweepNote('')
    setSaveMessage('')
    setSnapNotice(snappedNote)
    setPrediction(null)
    setSweepPrediction(null)
    setActivePointResult(null)
    setActiveRunId(null)
    setPickedPreviewPoint(null)

    const effectiveLabel = (targetLabel || '').trim() || 'AeroTwin Simulation'
    const startedAt = performance.now()
    try {
      const singleData = await requestPrediction({
        coordinates: [targetCoordinates],
        allowMock: false,
        signal: controller.signal,
      })

      if (!singleData.predictions.length) {
        throw new Error('The backend returned no predictions.')
      }

      if (!predictSeqRef.current.isCurrent(predictRequestId)) return

      const duration = performance.now() - startedAt
      setLastPointRequestMs(duration)
      setPrediction(singleData)
      setActivePointResult({
        runId: null,
        label: effectiveLabel,
        coordinates: targetCoordinates,
        temperatureK: singleData.predictions[0].temperature_k,
        durationMs: duration,
        modelVersion: singleData.model?.version ?? modelInfoVersions.modelVersion,
        isHistorical: false,
        pointCount: 1,
      })

      const syncedTime = snapTimeToPlaybackStep(targetCoordinates.t)
      if (syncedTime !== playbackTime) {
        setPlaybackTime(syncedTime)
      }

      fetchTimeSweepForPoint({
        x: targetCoordinates.x,
        y: targetCoordinates.y,
        z: targetCoordinates.z,
      })

      const runPayload = buildRunSavePayload({
        label: effectiveLabel,
        coordinates: targetCoordinates,
        prediction: singleData,
        health,
        durationMs: duration,
      })

      try {
        const savedRun = await saveSimulationRun(runPayload)
        if (!predictSeqRef.current.isCurrent(predictRequestId)) {
          await loadHistory()
          return
        }
        const savedId = savedRun.id ?? null
        setActiveRunId(savedId)
        setActivePointResult((prev) =>
          prev
            ? {
                ...prev,
                runId: savedId,
                durationMs:
                  parseStrictNumber(savedRun.duration_ms) ?? prev.durationMs,
              }
            : prev,
        )
        setSaveMessage(`Simulation saved · Run #${savedId ?? 'Saved'}`)
        await loadHistory()
      } catch (saveError) {
        if (!predictSeqRef.current.isCurrent(predictRequestId)) return
        setSaveMessage(`Prediction succeeded, but saving failed: ${saveError.message}`)
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (!predictSeqRef.current.isCurrent(predictRequestId)) return
      setError(err.message || 'Could not complete prediction.')
    } finally {
      predictInFlightRef.current = false
      predictAbortRef.current = null
      setLoading(false)
      checkBackend()
    }
  }

  async function runPrediction(event) {
    event.preventDefault()
    if (predictInFlightRef.current || loading) return

    const validated = validateCoordinates(input, effectiveBounds)
    if (!validated.valid) {
      setError(validated.error)
      return
    }

    if (snapToSurface && !meshPositions) {
      setError('Blade mesh geometry is unavailable for surface snapping.')
      return
    }

    let targetCoordinates = validated.coordinates
    let snappedNote = ''
    let nextLabel = labelRef.current

    if (snapToSurface && meshPositions) {
      const check = findClosestPointOnMesh(validated.coordinates, meshPositions)
      if (check && !check.isOnSurface) {
        const snappedCandidate = {
          x: check.point.x,
          y: check.point.y,
          z: check.point.z,
          t: validated.coordinates.t,
        }
        setInput({
          x: String(snappedCandidate.x),
          y: String(snappedCandidate.y),
          z: String(snappedCandidate.z),
          t: String(snappedCandidate.t),
        })
        const resolvedLabel = resolveLabelForPointChange(
          labelRef.current,
          labelMetaRef.current,
          snappedCandidate,
        )
        labelRef.current = resolvedLabel.label
        labelMetaRef.current = resolvedLabel.meta
        nextLabel = resolvedLabel.label
        setLabel(resolvedLabel.label)

        const postSnapValidation = validateCoordinates(snappedCandidate, effectiveBounds)
        if (!postSnapValidation.valid) {
          setError(postSnapValidation.error)
          return
        }
        targetCoordinates = postSnapValidation.coordinates
        snappedNote = `Snapped ${formatSurfaceDistanceMm(check.distanceMm)} to blade surface`
      }
    }

    await executePrediction(targetCoordinates, nextLabel, snappedNote)
  }

  async function handleSnapAndRerunResult() {
    if (!meshPositions) {
      setError('Blade mesh geometry is unavailable for surface snapping.')
      return
    }
    if (!resultSurfaceCheck || resultSurfaceCheck.isOnSurface || !activePointResult?.coordinates) {
      return
    }
    if (!readiness.canPredict) {
      setError(readiness.detail || 'Real PINN model is not ready for predictions.')
      return
    }
    const nextCoords = {
      x: resultSurfaceCheck.point.x,
      y: resultSurfaceCheck.point.y,
      z: resultSurfaceCheck.point.z,
      t: Number(activePointResult.coordinates.t),
    }
    setInput({
      x: String(nextCoords.x),
      y: String(nextCoords.y),
      z: String(nextCoords.z),
      t: String(nextCoords.t),
    })
    const resolvedLabel = resolveLabelForPointChange(
      labelRef.current,
      labelMetaRef.current,
      nextCoords,
    )
    labelRef.current = resolvedLabel.label
    labelMetaRef.current = resolvedLabel.meta
    setLabel(resolvedLabel.label)

    const validated = validateCoordinates(nextCoords, effectiveBounds)
    if (!validated.valid) {
      setError(validated.error)
      return
    }
    const note = `Snapped ${formatSurfaceDistanceMm(resultSurfaceCheck.distanceMm)} to blade surface`
    await executePrediction(validated.coordinates, resolvedLabel.label, note)
  }

  async function openRun(runId) {
    hasUserInteractedRef.current = true
    predictSeqRef.current.next()
    const requestId = historyDetailSeqRef.current.next()
    if (historyDetailAbortRef.current) {
      historyDetailAbortRef.current.abort()
    }
    const controller = new AbortController()
    historyDetailAbortRef.current = controller

    cancelActiveSweep()
    setError('')
    setSweepError('')
    setSweepNote('')
    setHistoryError('')
    setSaveMessage('')
    setSnapNotice('')
    setPickedPreviewPoint(null)
    setIsPlaying(false)

    try {
      const run = await fetchRunById(runId, { signal: controller.signal })
      if (!historyDetailSeqRef.current.isCurrent(requestId)) return

      const coordsList = Array.isArray(run.coordinates) ? run.coordinates : []
      const predsList = Array.isArray(run.predictions) ? run.predictions : []
      const firstCoord = coordsList[0] ?? null
      const firstPred = predsList[0] ?? null
      const savedModelVersion =
        typeof run.model?.version === 'string' && run.model.version.trim()
          ? run.model.version.trim()
          : null

      setPrediction(null)
      setActiveRunId(run.id)
      const restoredLabel = run.label || `Run ${run.id}`
      const restoredSpatial =
        firstCoord &&
        parseStrictNumber(firstCoord.x) !== null &&
        parseStrictNumber(firstCoord.y) !== null &&
        parseStrictNumber(firstCoord.z) !== null
          ? {
              x: parseStrictNumber(firstCoord.x),
              y: parseStrictNumber(firstCoord.y),
              z: parseStrictNumber(firstCoord.z),
            }
          : null
      labelRef.current = restoredLabel
      labelMetaRef.current = { source: 'restored', coord: restoredSpatial }
      setLabel(restoredLabel)

      setActivePointResult({
        runId: run.id,
        label: restoredLabel,
        coordinates: firstCoord,
        temperatureK: parseStrictNumber(firstPred?.temperature_k),
        durationMs: parseStrictNumber(run.duration_ms),
        modelVersion: savedModelVersion,
        isHistorical: true,
        pointCount: Math.max(coordsList.length, predsList.length),
      })

      if (firstCoord) {
        const validated = validateCoordinates(firstCoord, DOMAIN_BOUNDS)
        setInput({
          x: firstCoord.x != null ? String(firstCoord.x) : '',
          y: firstCoord.y != null ? String(firstCoord.y) : '',
          z: firstCoord.z != null ? String(firstCoord.z) : '',
          t: firstCoord.t != null ? String(firstCoord.t) : '',
        })
        if (validated.valid) {
          const syncedTime = snapTimeToPlaybackStep(validated.coordinates.t)
          if (syncedTime !== playbackTime) {
            setPlaybackTime(syncedTime)
          }
        }
      }

      if (predsList.length > 1) {
        if (isFixedPointSeries(predsList)) {
          setSweepCoords(firstCoord)
          setSweepNote(
            savedModelVersion
              ? `Saved multi-time run (${predsList.length} pts · model ${savedModelVersion})`
              : `Saved multi-time run (${predsList.length} pts)`,
          )
          setSweepPrediction({
            predictions: predsList,
            isMock: false,
            model: run.model ?? null,
          })
        } else {
          setSweepCoords(null)
          setSweepPrediction(null)
          setSweepNote(
            `Saved run contains ${predsList.length} points across multiple locations — fixed-point profile unavailable.`,
          )
        }
      } else if (firstCoord) {
        const domainCheck = validateCoordinates(firstCoord, DOMAIN_BOUNDS)
        const activeCheck = validateCoordinates(firstCoord, effectiveBounds)
        if (activeCheck.valid && readiness.canPredict) {
          const liveVer = modelInfoVersions.modelVersion
          const versionNote =
            savedModelVersion && liveVer && savedModelVersion !== liveVer
              ? `Live profile (${liveVer}) differs from saved run model (${savedModelVersion}).`
              : savedModelVersion
                ? `Live profile (${liveVer || savedModelVersion}).`
                : 'Live profile (saved run did not record model version).'
          await fetchTimeSweepForPoint(
            {
              x: activeCheck.coordinates.x,
              y: activeCheck.coordinates.y,
              z: activeCheck.coordinates.z,
            },
            { note: versionNote },
          )
        } else {
          setSweepCoords(firstCoord)
          setSweepPrediction(null)
          setSweepNote(
            !activeCheck.valid && domainCheck.valid
              ? 'Saved coordinates lie outside the active model bounds; live profile skipped.'
              : activeCheck.valid
                ? 'Connect ready real model to load a live profile for this saved point.'
                : activeCheck.error,
          )
        }
      } else {
        setSweepCoords(null)
        setSweepPrediction(null)
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (!historyDetailSeqRef.current.isCurrent(requestId)) return
      setHistoryError(err.message || 'Could not retrieve saved run.')
    } finally {
      if (historyDetailSeqRef.current.isCurrent(requestId)) {
        historyDetailAbortRef.current = null
      }
    }
  }

  const model = health?.model
  const inferenceModeLabel = (() => {
    if (healthChecking && !health) return 'Checking…'
    if (!health) return 'Backend offline'
    if (model?.mode === 'mock') return 'Mock (rejected)'
    if (model?.state === 'failed') return 'Failed to load'
    if (model?.state === 'loading') return 'Loading'
    if (model?.mode === 'real' && model?.state === 'ready') return 'Real PINN'
    if (model?.mode === 'real') return `Real PINN (${model.state || 'standby'})`
    return 'Not loaded'
  })()

  const draftTimeParsed = parseStrictNumber(input.t)
  const timeDiffersFromPlayback =
    draftTimeParsed !== null && Math.abs(draftTimeParsed - playbackTime) > 1e-9
  const displayedMeshTimeLabel =
    typeof playbackViewer.loadedTimeS === 'number' &&
    Number.isFinite(playbackViewer.loadedTimeS)
      ? `${playbackViewer.loadedTimeS} s`
      : 'unavailable'

  const canSnapDraft = Boolean(inputSurfaceCheck && !inputSurfaceCheck.isOnSurface)
  const showFormSurfaceDistance = Boolean(
    canSnapDraft && (!activePointResult || !resultMatchesDraft),
  )
  const resultDistanceLabel = resultMatchesDraft
    ? 'Distance from blade surface'
    : 'Result distance from blade surface'

  const chartCoords = sweepCoords || activePointResult?.coordinates
  const chartSubtitleParts = []
  if (chartCoords) {
    chartSubtitleParts.push(`(${formatCoordSummary(chartCoords, 6)}) m · 0–10 s`)
  } else {
    chartSubtitleParts.push('0–10 s')
  }
  if (sweepNote) {
    chartSubtitleParts.push(sweepNote)
  }
  const chartSubtitle = chartSubtitleParts.join(' · ')

  const resultMetaParts = []
  if (activePointResult) {
    if (activePointResult.isHistorical) {
      resultMetaParts.push(`Saved Run #${activePointResult.runId ?? '—'}`)
      if (activePointResult.pointCount > 1) {
        resultMetaParts.push(`Point 1 of ${activePointResult.pointCount}`)
      }
    } else if (activePointResult.runId != null) {
      resultMetaParts.push(`Run #${activePointResult.runId}`)
    }
    if (activePointResult.modelVersion) {
      resultMetaParts.push(activePointResult.modelVersion)
    }
    if (activePointResult.durationMs != null) {
      resultMetaParts.push(
        `${activePointResult.isHistorical ? 'Saved latency ' : ''}${formatLatencyMs(activePointResult.durationMs)}`,
      )
    }
    if (activePointResult.coordinates) {
      const c = activePointResult.coordinates
      resultMetaParts.push(`X/Y/Z: ${formatCoordSummary(c, 6)} m`)
      resultMetaParts.push(`t = ${c.t} s`)
      const snappedStep = snapTimeToPlaybackStep(c.t)
      if (Math.abs(Number(c.t) - snappedStep) > 1e-9) {
        resultMetaParts.push(`Mesh shows nearest 1 s step (${snappedStep} s)`)
      }
    }
  }

  const chartWaitingTitle = readiness.canPredict
    ? 'No point profile loaded'
    : readiness.label
  const chartWaitingDescription = readiness.canPredict
    ? 'Run a point prediction, click the blade, or select a saved run to load a 0–10 s profile.'
    : readiness.detail

  const activeProbeCoord = pickedPreviewPoint || activePointResult?.coordinates || null
  const viewerAccessibleSummary = (() => {
    const modeLabel =
      colorScaleMode === 'auto'
        ? 'auto-scaled'
        : `fixed ${TEMP_COLOR_SCALE_K.min} to ${TEMP_COLOR_SCALE_K.max} K`
    const rangeText = legendState.available
      ? legendState.retained
        ? `last valid blade range ${viewerTemperatureRange.min.toFixed(1)} to ${viewerTemperatureRange.max.toFixed(1)} K while graphics recover`
        : `active blade range ${viewerTemperatureRange.min.toFixed(1)} to ${viewerTemperatureRange.max.toFixed(1)} K (${modeLabel})`
      : 'temperature range unavailable'
    const probeText = activeProbeCoord
      ? `, selected point (${formatCoordSummary(activeProbeCoord, 6)}) m`
      : ''
    return `3D turbine blade heatmap at ${playbackTime} s, ${rangeText}${probeText}. Use the Run Prediction form coordinates as a keyboard alternative to clicking the blade.`
  })()

  return (
    <div className="dashboard">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <header className="header">
        <div>
          <h1>AeroTwin</h1>
          <p>3D Turbine Blade Thermal Digital Twin</p>
        </div>

        <div
          className={`connection ${getConnectionClass(readiness.tone)}`}
          title={readiness.detail}
          role="status"
          aria-live="polite"
        >
          <span className="status-dot" aria-hidden="true" />
          {readiness.label}
        </div>
      </header>

      <main id="main-content" className="dashboard-grid" tabIndex={-1}>
        <section
          className="panel viewer-panel"
          aria-labelledby="viewer-panel-heading"
        >
          <div className="panel-heading">
            <h2 id="viewer-panel-heading">Turbine Blade Temperature Map</h2>
          </div>

          <p className="sr-only">{viewerAccessibleSummary}</p>

          <ThreeViewport
            timeSeconds={playbackTime}
            modelKey={`${model?.state || ''}:${model?.mode || ''}:${model?.checkpoint || ''}:${modelInfoVersions.modelVersion || ''}`}
            colorScaleMode={colorScaleMode}
            probePoint={activeProbeCoord}
            canPredict={readiness.canPredict}
            readinessStatus={readiness.status}
            readinessDetail={readiness.detail}
            onMeshLoaded={setMeshPositions}
            onSelectBladePoint={handleSelectBladePoint}
            onTemperatureRangeChange={setViewerTemperatureRange}
            onPlaybackStateChange={setPlaybackViewer}
          />

          <TimePlaybackBar
            selectedTimeS={playbackTime}
            loadedTimeS={playbackViewer.loadedTimeS}
            isPlaying={isPlaying}
            viewerStatus={playbackViewer.status}
            viewerError={playbackViewer.errorMessage}
            canPredict={readiness.canPredict}
            onTogglePlay={handleTogglePlay}
            onChangeTime={handleManualTimeChange}
          />
        </section>

        <section className="panel legend-panel" aria-labelledby="legend-heading">
          <div className="panel-heading">
            <h2 id="legend-heading">Temperature Legend</h2>
            {legendState.badgeLabel && (
              <span className="tag warning">{legendState.badgeLabel}</span>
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
              disabled={!legendState.available || graphicsStatus !== 'ok'}
              onClick={() => setColorScaleMode('auto')}
            >
              Auto-scale
            </button>
            <button
              type="button"
              className={`scale-toggle__btn${colorScaleMode === 'fixed' ? ' scale-toggle__btn--active' : ''}`}
              aria-pressed={colorScaleMode === 'fixed'}
              disabled={!legendState.available || graphicsStatus !== 'ok'}
              onClick={() => setColorScaleMode('fixed')}
            >
              Fixed ({TEMP_COLOR_SCALE_K.min}–{TEMP_COLOR_SCALE_K.max} K)
            </button>
          </div>
          <div
            className={`legend-bar${
              legendState.mode === 'retained'
                ? ' legend-bar--retained'
                : legendState.mode === 'unavailable'
                  ? ' legend-bar--unavailable'
                  : ''
            }`}
            style={{ background: TURBO_GRADIENT }}
            role="img"
            aria-label={
              legendState.available
                ? legendState.retained
                  ? `Last valid Turbo thermal color scale from ${legendTicks[0]?.label} to ${legendTicks[legendTicks.length - 1]?.label} while graphics recover`
                  : `Turbo thermal color scale from ${legendTicks[0]?.label} to ${legendTicks[legendTicks.length - 1]?.label}`
                : `Turbo thermal color scale — ${legendState.label}`
            }
          />
          {legendState.available && legendTicks.length > 0 ? (
            <div className="legend-scale">
              <div
                className={`legend-ticks${legendTicks.length === 1 ? ' legend-ticks--uniform' : ''}`}
              >
                {legendTicks.map((tick, index) => (
                  <span
                    key={`${tick.role}-${index}`}
                    className={`legend-tick legend-tick--${tick.role}`}
                  >
                    {tick.label}
                  </span>
                ))}
              </div>
              {legendState.retained && (
                <div className="legend-range-summary">
                  <span>
                    Last valid mesh range: {viewerTemperatureRange.min.toFixed(1)}–{viewerTemperatureRange.max.toFixed(1)} K
                    {playbackViewer.loadedTimeS != null ? ` · ${playbackViewer.loadedTimeS} s` : ''}
                  </span>
                </div>
              )}
              {!legendState.retained && colorScaleMode === 'fixed' && (
                <div className="legend-range-summary">
                  <span>
                    Active mesh: {viewerTemperatureRange.min.toFixed(1)}–{viewerTemperatureRange.max.toFixed(1)} K
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="legend-ticks legend-ticks--unavailable">
              <span>{legendState.label}</span>
            </div>
          )}
        </section>

        <section className="panel model-info-panel" aria-labelledby="model-info-heading">
          <div className="panel-heading">
            <h2 id="model-info-heading">Model Information</h2>
          </div>

          <dl className="model-list">
            <div className="model-row">
              <dt>Inference mode</dt>
              <dd>{inferenceModeLabel}</dd>
            </div>

            <div className="model-row">
              <dt>Checkpoint</dt>
              <dd className="model-value--path">
                {model?.checkpoint ? renderBreakablePath(model.checkpoint) : 'Unavailable'}
              </dd>
            </div>

            <div className="model-row">
              <dt>Model version</dt>
              <dd>{modelInfoVersions.modelVersion}</dd>
            </div>

            <div className="model-row">
              <dt>Backend version</dt>
              <dd>{modelInfoVersions.backendVersion}</dd>
            </div>

            <div className="model-row">
              <dt>Mesh vertices</dt>
              <dd>
                {playbackViewer.vertexCount != null ? (
                  <>
                    {playbackViewer.vertexCount.toLocaleString()}
                    {playbackViewer.uniqueVertexCount != null && (
                      <>
                        {' '}
                        <span className="model-value-sub">
                          ({playbackViewer.uniqueVertexCount.toLocaleString()} unique)
                        </span>
                      </>
                    )}
                  </>
                ) : (
                  '—'
                )}
              </dd>
            </div>

            <div className="model-row">
              <dt>Last point request</dt>
              <dd>{formatLatencyMs(lastPointRequestMs)}</dd>
            </div>

            <div className="model-row">
              <dt>Time domain</dt>
              <dd>0–10 s</dd>
            </div>
          </dl>
        </section>

        <section className="inference-workspace" aria-label="Point Inference Workspace">
          {import.meta.env.DEV && AnalyticsDevSwitcher && (
            <Suspense fallback={null}>
              <AnalyticsDevSwitcher
                status={devStatus}
                onStatusChange={setDevStatus}
                datasetKey={devDatasetKey}
                onDatasetChange={setDevDatasetKey}
              />
            </Suspense>
          )}
          <div className="inference-grid">
            <section
              className="panel inference-card"
              aria-labelledby="run-prediction-heading"
            >
              <div className="panel-heading">
                <h2 id="run-prediction-heading">Run Prediction</h2>
              </div>

              <form className="inference-form" onSubmit={runPrediction} noValidate>
                <div className="field">
                  <label className="field-label" htmlFor="pred-label">
                    Label
                  </label>
                  <input
                    id="pred-label"
                    value={label}
                    onChange={handleLabelChange}
                    placeholder="e.g., Mid-span surface probe"
                    maxLength={100}
                  />
                </div>

                <div className="input-grid">
                  {Object.entries(input).map(([key, value]) => {
                    const bounds = effectiveBounds[key]
                    const displayAxis =
                      key === 't' ? 'Time' : key.toUpperCase()
                    const isCoordAxis = key === 'x' || key === 'y' || key === 'z'
                    const displayValue =
                      isCoordAxis && focusedField !== key
                        ? formatInputCoordDisplay(value, bounds, 7)
                        : value
                    const describedBy =
                      key === 't' && timeDiffersFromPlayback
                        ? `hint-${key} context-${key}`
                        : `hint-${key}`
                    return (
                      <div className="field field--mono" key={key}>
                        <label className="field-label" htmlFor={`pred-${key}`}>
                          {displayAxis} ({bounds?.unit || ''})
                        </label>
                        <input
                          id={`pred-${key}`}
                          type="number"
                          step="any"
                          min={bounds?.min}
                          max={bounds?.max}
                          name={key}
                          value={displayValue}
                          title={isCoordAxis ? String(value) : undefined}
                          onFocus={() => setFocusedField(key)}
                          onBlur={() =>
                            setFocusedField((curr) => (curr === key ? null : curr))
                          }
                          onChange={updateInput}
                          aria-describedby={describedBy}
                          required
                        />
                        {bounds?.hint && (
                          <span id={`hint-${key}`} className="field-hint">
                            {bounds.hint}
                          </span>
                        )}
                        {key === 't' && timeDiffersFromPlayback && (
                          <span id={`context-${key}`} className="field-context-note">
                            Mesh at {displayedMeshTimeLabel} · chart marker at {playbackTime} s
                          </span>
                        )}
                      </div>
                    )
                  })}
                </div>

                <div className="surface-controls">
                  <div className="surface-toggle-row">
                    <label className="surface-toggle">
                      <input
                        type="checkbox"
                        checked={snapToSurface}
                        onChange={(event) => setSnapToSurface(event.target.checked)}
                      />
                      <span>Snap to blade surface</span>
                    </label>

                    {canSnapDraft && !showFormSurfaceDistance && (
                      <button
                        type="button"
                        className="surface-link-btn"
                        onClick={handleSnapInputToSurface}
                        disabled={!meshPositions}
                      >
                        Snap to surface
                      </button>
                    )}
                  </div>

                  {showFormSurfaceDistance && (
                    <div className="surface-info" role="status">
                      <span>
                        Distance from blade surface:{' '}
                        {formatSurfaceDistanceMm(inputSurfaceCheck.distanceMm)}
                      </span>
                      <button
                        type="button"
                        className="surface-link-btn"
                        onClick={handleSnapInputToSurface}
                        disabled={!meshPositions}
                      >
                        Snap to surface
                      </button>
                    </div>
                  )}
                </div>

                <button
                  type="submit"
                  className="btn-primary"
                  disabled={loading || !readiness.canPredict}
                >
                  {loading ? 'Running...' : 'Run Prediction'}
                </button>
              </form>

              {snapNotice && (
                <p role="status" className="surface-notice">
                  {snapNotice}
                </p>
              )}

              {error && (
                <p role="alert" className="feedback-error">
                  {error}
                </p>
              )}

              {saveMessage && (
                <p
                  role={
                    saveMessage.startsWith('Prediction succeeded, but saving failed')
                      ? 'alert'
                      : 'status'
                  }
                  className={
                    saveMessage.startsWith('Prediction succeeded, but saving failed')
                      ? 'feedback-warning'
                      : 'feedback-success'
                  }
                >
                  {saveMessage}
                </p>
              )}
            </section>

            {activePointResult && (
              <section
                className="panel result result-card"
                aria-label="Active point prediction result"
              >
                <div className="result-top">
                  <div className="result-title-group">
                    <h3>
                      {activePointResult.isHistorical
                        ? `Saved Prediction: ${activePointResult.label}`
                        : 'Temperature Prediction'}
                    </h3>
                    {!resultMatchesDraft && (
                      <span className="tag warning">Draft modified</span>
                    )}
                  </div>
                  {resultSurfaceCheck && !resultSurfaceCheck.isOnSurface && (
                    <div className="result-surface-flag">
                      <span className="surface-distance-badge">
                        {resultDistanceLabel}:{' '}
                        {formatSurfaceDistanceMm(resultSurfaceCheck.distanceMm)}
                      </span>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={handleSnapAndRerunResult}
                        disabled={loading || !readiness.canPredict || !meshPositions}
                      >
                        Snap &amp; Re-run
                      </button>
                    </div>
                  )}
                </div>

                <div className="result-body">
                  <div className="temperature">
                    {activePointResult.temperatureK != null
                      ? activePointResult.temperatureK.toFixed(2)
                      : '—'}
                    <span>K</span>
                  </div>

                  {resultMetaParts.length > 0 && (
                    <div className="result-meta">
                      {resultMetaParts.map((part, idx) => (
                        <span key={idx} className="result-meta-item">
                          {part}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {!resultMatchesDraft && (
                  <p className="surface-notice" role="status">
                    Draft coordinates modified — run prediction to update this result.
                  </p>
                )}
              </section>
            )}

            <div className="inference-chart-card">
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
                waitingTitle={chartWaitingTitle}
                waitingDescription={chartWaitingDescription}
              />
            </div>
          </div>
        </section>

        <ComparisonChart
          selectedKey={comparisonKey}
          onSelectKey={setComparisonKey}
          activeTimeS={playbackTime}
        />

        <section
          className="panel history-card"
          aria-labelledby="run-history-heading"
        >
          <div className="panel-heading">
            <div className="history-heading-group">
              <h2 id="run-history-heading">Run History</h2>
              <span className="history-limit-note">
                {history.length >= HISTORY_LIMIT
                  ? `Showing latest ${HISTORY_LIMIT} runs`
                  : `${history.length} saved`}
              </span>
            </div>
            <button
              type="button"
              className="btn-secondary"
              onClick={loadHistory}
              disabled={historyLoading}
            >
              {historyLoading ? 'Refreshing...' : 'Refresh'}
            </button>
          </div>

          {historyError && (
            <p role="alert" className="feedback-error">
              {historyError}
            </p>
          )}

          {history.length === 0 ? (
            <div className="history-empty" role="status">
              {historyLoading ? 'Loading saved runs…' : 'No saved runs yet.'}
            </div>
          ) : (
            <div className="history-table-wrap">
              <table className="history-table">
                <caption className="sr-only">
                  Saved simulation runs (showing latest {HISTORY_LIMIT})
                </caption>
                <thead>
                  <tr>
                    <th scope="col">ID</th>
                    <th scope="col">Label</th>
                    <th scope="col" className="history-cell--num">
                      Temp
                    </th>
                    <th scope="col">Coordinates (m)</th>
                    <th scope="col" className="history-cell--num">
                      Time
                    </th>
                    <th scope="col" className="history-cell--num">
                      Latency
                    </th>
                    <th scope="col" className="history-cell--action">
                      Action
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((run) => {
                    const firstPred = run.predictions?.[0]
                    const firstCoord = run.coordinates?.[0]
                    const isActive = activeRunId === run.id
                    const runLabel = run.label || `Run ${run.id}`
                    const pointCount = Math.max(
                      Array.isArray(run.coordinates) ? run.coordinates.length : 0,
                      Array.isArray(run.predictions) ? run.predictions.length : 0,
                    )
                    return (
                      <tr
                        key={run.id}
                        className={isActive ? 'history-row--active' : undefined}
                        aria-current={isActive ? 'true' : undefined}
                      >
                        <td className="history-cell--mono">#{run.id}</td>
                        <td className="history-cell--label" title={runLabel}>
                          {runLabel}
                          {pointCount > 1 ? ` (${pointCount} pts)` : ''}
                        </td>
                        <td className="history-cell--mono history-cell--num">
                          {firstPred?.temperature_k != null
                            ? formatTemperatureK(firstPred.temperature_k, 2)
                            : '—'}
                        </td>
                        <td className="history-cell--coords">
                          {formatCoordSummary(firstCoord, 6)}
                        </td>
                        <td className="history-cell--mono history-cell--num">
                          {firstCoord?.t != null ? `${firstCoord.t} s` : '—'}
                        </td>
                        <td className="history-cell--mono history-cell--num">
                          {run.duration_ms != null
                            ? formatLatencyMs(run.duration_ms)
                            : '—'}
                        </td>
                        <td className="history-cell--action">
                          <button
                            type="button"
                            className={`btn-secondary${isActive ? ' btn-secondary--active' : ''}`}
                            aria-label={
                              isActive
                                ? `Active run #${run.id}: ${runLabel}`
                                : `View run #${run.id}: ${runLabel}`
                            }
                            aria-pressed={isActive}
                            onClick={() => openRun(run.id)}
                          >
                            {isActive ? 'Active' : 'View'}
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>

      <footer>
        AeroTwin · 0–10 s
      </footer>
    </div>
  )
}
