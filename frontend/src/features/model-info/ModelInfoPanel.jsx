import EmptyState from '../../components/EmptyState'
import MetricItem from '../../components/MetricItem'
import SectionPanel from '../../components/SectionPanel'
import './ModelInfoPanel.css'

const CONNECTION_BADGES = {
  unavailable: 'Not connected',
  loading: 'Loading',
  ready: 'Connected',
  error: 'Unavailable',
}

/**
 * Displays PINN model/run metadata and temperature prediction status.
 *
 * @param {Object} props
 * @param {string} [props.simulationWindow='0–10 s']
 * @param {'unavailable'|'loading'|'ready'|'error'} [props.connectionState='unavailable']
 * @param {string} [props.runStatus='Not connected']
 * @param {string} [props.modelCheckpoint='Not connected']
 * @param {string} [props.predictionOutput='Not connected']
 * @param {string|null} [props.temperatureSummary=null]
 */
export default function ModelInfoPanel({
  simulationWindow = '0–10 s',
  connectionState = 'unavailable',
  runStatus = 'Not connected',
  modelCheckpoint = 'Not connected',
  predictionOutput = 'Not connected',
  temperatureSummary = null,
}) {
  const statusLabel = CONNECTION_BADGES[connectionState] || 'Not connected'

  return (
    <SectionPanel
      id="model-info"
      title="Model & Prediction Info"
      subtitle="PINN run metadata & solver status"
      status={statusLabel}
    >
      <dl className="metric-list">
        <MetricItem label="Simulation Window" value={simulationWindow} />
        <MetricItem label="Run Status" value={runStatus} />
        <MetricItem label="Model Checkpoint" value={modelCheckpoint} />
        <MetricItem label="Prediction Output" value={predictionOutput} />
      </dl>

      <div className="temperature-status-block" aria-live="polite">
        {connectionState === 'loading' ? (
          <EmptyState
            title="Loading Prediction Data"
            description="Waiting for model prediction status..."
          />
        ) : temperatureSummary ? (
          <dl className="metric-list">
            <MetricItem label="Temperature Output" value={temperatureSummary} />
          </dl>
        ) : (
          <EmptyState
            title="Temperature: Not connected"
            description="Prediction data will appear here once backend integration is active."
          />
        )}
      </div>
    </SectionPanel>
  )
}
