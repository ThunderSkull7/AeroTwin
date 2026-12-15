import MetricItem from '../../components/MetricItem'
import SectionPanel from '../../components/SectionPanel'
import StatusBadge from '../../components/StatusBadge'
import { getModelStatusMeta } from './modelStatus.js'
import './Analytics.css'

/**
 * Displays model prediction availability with accessible non-color indicators.
 *
 * @param {Object} props
 * @param {'waiting'|'loading'|'available'|'error'|string} props.status
 * @param {string} [props.errorMessage]
 * @param {string} [props.modelName]
 * @param {string} [props.lastUpdated]
 * @param {'mock'|'live'} [props.dataSource]
 */
export default function ModelStatusPanel({
  status = 'waiting',
  errorMessage,
  modelName,
  lastUpdated,
  dataSource,
}) {
  const meta = getModelStatusMeta(status, errorMessage)

  return (
    <SectionPanel
      id="model-status"
      title="Model Status"
      subtitle="Prediction pipeline readiness"
      status={meta.badgeLabel}
      statusTone={meta.badgeTone}
      className="model-status-panel"
    >
      <div className="model-status-banner" aria-live="polite">
        <span className="model-status-icon" aria-hidden="true">
          {meta.icon}
        </span>
        <div className="model-status-copy">
          <p className="model-status-label">{meta.label}</p>
          <p className="model-status-desc">{meta.description}</p>
        </div>
      </div>

      {status === 'available' && dataSource === 'mock' && (
        <div className="model-status-source">
          <StatusBadge label="Mock data — not a PINN prediction" tone="muted" />
        </div>
      )}

      {(modelName || lastUpdated) && (
        <dl className="metric-list">
          {modelName && <MetricItem label="Model" value={modelName} />}
          {lastUpdated && <MetricItem label="Last Updated" value={lastUpdated} />}
        </dl>
      )}
    </SectionPanel>
  )
}
