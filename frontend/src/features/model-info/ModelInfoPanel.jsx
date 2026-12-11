import EmptyState from '../../components/EmptyState'
import MetricItem from '../../components/MetricItem'
import SectionPanel from '../../components/SectionPanel'
import './ModelInfoPanel.css'

const CONNECTION_BADGES = {
  unavailable: { label: 'Not connected', tone: 'muted' },
  loading: { label: 'Loading', tone: 'neutral' },
  ready: { label: 'Connected', tone: 'success' },
  error: { label: 'Unavailable', tone: 'error' },
}

const DEFAULT_FIELD_VALUES = {
  unavailable: 'Not connected',
  loading: 'Loading...',
  ready: 'Unavailable',
  error: 'Unavailable',
}

/**
 * Displays PINN model/run metadata and temperature prediction status.
 *
 * @param {Object} props
 * @param {string} [props.simulationWindow='0–10 s']
 * @param {'unavailable'|'loading'|'ready'|'error'} [props.connectionState='unavailable']
 * @param {string} [props.runStatus]
 * @param {string} [props.modelCheckpoint]
 * @param {string} [props.predictionOutput]
 * @param {string|null} [props.temperatureSummary=null]
 */
export default function ModelInfoPanel({
  simulationWindow = '0–10 s',
  connectionState = 'unavailable',
  runStatus,
  modelCheckpoint,
  predictionOutput,
  temperatureSummary = null,
}) {
  const badge = CONNECTION_BADGES[connectionState] || CONNECTION_BADGES.unavailable
  const fallbackValue = DEFAULT_FIELD_VALUES[connectionState] || 'Not connected'

  const renderTemperatureState = () => {
    if (connectionState === 'loading') {
      return (
        <EmptyState
          title="Loading Prediction Data"
          description="Waiting for model prediction status..."
        />
      )
    }

    if (connectionState === 'error') {
      return (
        <EmptyState
          title="Temperature: Error"
          description="Unable to retrieve temperature prediction."
        />
      )
    }

    if (temperatureSummary) {
      return (
        <dl className="metric-list">
          <MetricItem label="Temperature Output" value={temperatureSummary} />
        </dl>
      )
    }

    if (connectionState === 'ready') {
      return (
        <EmptyState
          title="Temperature: Unavailable"
          description="Backend is connected, but no temperature prediction is available yet."
        />
      )
    }

    return (
      <EmptyState
        title="Temperature: Not connected"
        description="Prediction data will appear here once backend integration is active."
      />
    )
  }

  return (
    <SectionPanel
      id="model-info"
      title="Model & Prediction Info"
      subtitle="PINN run metadata & solver status"
      status={badge.label}
      statusTone={badge.tone}
    >
      <dl className="metric-list">
        <MetricItem label="Simulation Window" value={simulationWindow} />
        <MetricItem label="Run Status" value={runStatus ?? fallbackValue} />
        <MetricItem label="Model Checkpoint" value={modelCheckpoint ?? fallbackValue} />
        <MetricItem label="Prediction Output" value={predictionOutput ?? fallbackValue} />
      </dl>

      <div className="temperature-status-block" aria-live="polite">
        {renderTemperatureState()}
      </div>
    </SectionPanel>
  )
}
