import './components.css'

export default function MetricItem({ label, value = 'Not connected' }) {
  return (
    <div className="metric-item">
      <dt className="metric-label">{label}</dt>
      <dd className="metric-value">{value}</dd>
    </div>
  )
}
