import './Analytics.css'

const STATUS_OPTIONS = ['waiting', 'loading', 'available', 'error']
const DATA_OPTIONS = [
  { id: 'normal', label: 'Mock Normal' },
  { id: 'empty', label: 'Empty' },
  { id: 'partial', label: 'Partial Invalid' },
]

export default function AnalyticsDevSwitcher({
  status,
  onStatusChange,
  datasetKey,
  onDatasetChange,
}) {
  return (
    <div className="dev-switcher" role="region" aria-label="Dev only analytics controls">
      <span className="dev-switcher-tag">Dev only</span>

      <div className="dev-switcher-group">
        <span className="dev-switcher-label">Status:</span>
        {STATUS_OPTIONS.map((opt) => (
          <button
            key={opt}
            type="button"
            className={`btn-secondary dev-btn ${status === opt ? 'is-selected' : ''}`}
            aria-pressed={status === opt}
            onClick={() => onStatusChange(opt)}
          >
            {opt}
          </button>
        ))}
      </div>

      <div className="dev-switcher-group">
        <span className="dev-switcher-label">Chart data:</span>
        {DATA_OPTIONS.map((opt) => (
          <button
            key={opt.id}
            type="button"
            className={`btn-secondary dev-btn ${datasetKey === opt.id ? 'is-selected' : ''}`}
            aria-pressed={datasetKey === opt.id}
            onClick={() => onDatasetChange(opt.id)}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  )
}
