import StatusBadge from './StatusBadge'
import './components.css'

export default function SectionPanel({
  id,
  eyebrow = null,
  title,
  subtitle,
  status = 'Unavailable',
  statusTone = 'neutral',
  headerRight = null,
  className = '',
  children,
}) {
  const headingId = id ? `${id}-heading` : undefined

  return (
    <section
      id={id}
      className={`panel ${className}`.trim()}
      aria-labelledby={headingId}
    >
      <div className="panel-header">
        <div>
          {eyebrow && <span className="eyebrow">{eyebrow}</span>}
          <h2 id={headingId} className="panel-title">
            {title}
          </h2>
          {subtitle && <p className="panel-subtitle">{subtitle}</p>}
        </div>
        {headerRight || (status && <StatusBadge label={status} tone={statusTone} />)}
      </div>
      <div className="panel-body">{children}</div>
    </section>
  )
}
