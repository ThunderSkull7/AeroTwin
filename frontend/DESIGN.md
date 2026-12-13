---
version: alpha
name: AeroTwin Nordic Technical
description: High-contrast Carbon Charcoal and Pale Mint engineering design system for the AeroTwin 3D Turbine Blade Thermal Digital Twin dashboard.
---

## Overview

AeroTwin uses a Nordic Technical aesthetic: calm, disciplined, data-first, and precision-engineered. Carbon Charcoal (`#181B1E`) provides a glare-free dark chassis so the 3D thermal heatmap and Plotly charts remain visually accurate, while Pale Mint (`#C8E6D3`) serves as a crisp, low-fatigue partner accent for primary actions, section kickers, top KPI card accents, secondary action text, mode pills, and key telemetry highlights.

## Colors

Neutral dark surfaces isolate thermal colourmaps from ambient glare, while Pale Mint anchors primary actions and semantic pills communicate live, error, and placeholder states unambiguously.

```yaml
colors:
  primary: "#C8E6D3"
  on-primary: "#111417"
  primary-hover: "#D9F0E1"
  secondary: "#8B969E"
  neutral:
    page: "#111417"
    chassis: "#181B1E"
    elevated: "#202429"
    viewport: "#13161A"
    border-subtle: "#282D33"
    border-strong: "#3A414A"
    divider: "#22262C"
    text-primary: "#F4F7F5"
    text-secondary: "#9BA5AD"
    text-muted: "#6E7780"
  semantic:
    live-bg: "rgba(74, 222, 128, 0.12)"
    live-text: "#4ADE80"
    error-bg: "rgba(248, 113, 113, 0.12)"
    error-text: "#F87171"
    warning-bg: "rgba(250, 204, 21, 0.10)"
    warning-text: "#FACC15"
  plot:
    bg: "transparent"
    grid: "#252A30"
    axis: "#9BA5AD"
```

## Typography

UI text uses `Inter, system-ui, -apple-system, sans-serif`, while all numerical readouts, coordinates, temperatures, and `0–10 s` timestamps use `JetBrains Mono, ui-monospace, SFMono-Regular, monospace` with tabular numerals. Both text KPIs (such as `Offline`) and numeric KPIs (such as `0`) share the same `kpi-value` scale (`24px`, `700`).

```yaml
typography:
  headline-display:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 1.3
  kpi-value:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 24px
    fontWeight: 700
    lineHeight: 1.2
  body-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.5
  body-sm:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.45
  label-kicker:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 11px
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: 0.08em
  label-md:
    fontFamily: "Inter, system-ui, -apple-system, sans-serif"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 1.3
  mono-data:
    fontFamily: "JetBrains Mono, ui-monospace, SFMono-Regular, monospace"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 1.4
    fontFeature: '"tnum" 1'
```

## Layout & Spacing

A centered fluid desktop container (`max-width: 1440px`) follows an `8px` base rhythm and collapses cleanly to a single column at `<= 900px` without horizontal overflow.

```yaml
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  card-padding: 20px
  grid-gap: 16px
  section-gap: 20px
  kpi-padding-y: 16px
  kpi-padding-x: 20px
```

## Elevation & Depth

Depth is communicated strictly via tonal surface stepping (`#111417` page → `#181B1E` card → `#202429` nested control) and crisp `1px` borders (`#282D33`), avoiding heavy drop shadows.

## Shapes

Straightforward rectangles and modest corner radii separate nested controls, viewport frames, cards, and status pills.

```yaml
rounded:
  sm: 6px
  md: 10px
  lg: 12px
  full: 9999px
```

## Motion & Micro-interaction

Transitions are restrained and immediate, respecting `prefers-reduced-motion` with zero decorative looping.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

Copy uses a precise, calm, scientific tone. Use sentence case for headings and buttons, and reserve uppercase tracked kickers for section micro-labels. Always label data honestly—distinguishing `Live PINN`, `Default Range / Placeholder`, and `Numerical Reference`—and separate numbers from units with a space (`300 K`, `0.00 s`).

## Components

```yaml
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.sm}"
    padding: 10px
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
  button-secondary:
    backgroundColor: "{colors.neutral.elevated}"
    textColor: "{colors.primary}"
    typography: "{typography.label-md}"
    rounded: "{rounded.sm}"
    padding: 8px
  card-default:
    backgroundColor: "{colors.neutral.chassis}"
    rounded: "{rounded.lg}"
    padding: "{spacing.card-padding}"
  badge-error:
    backgroundColor: "{colors.semantic.error-bg}"
    textColor: "{colors.semantic.error-text}"
    rounded: "{rounded.full}"
  badge-warning:
    backgroundColor: "{colors.semantic.warning-bg}"
    textColor: "{colors.semantic.warning-text}"
    rounded: "{rounded.full}"
  badge-live:
    backgroundColor: "{colors.semantic.live-bg}"
    textColor: "{colors.semantic.live-text}"
    rounded: "{rounded.full}"
```

## Do's and Don'ts

- **Do** reserve Pale Mint (`#C8E6D3`) for primary actions, active states, and key highlights; never tint the 3D viewport background with mint.
- **Don't** render error states in green or success styling.
- **Don't** use monospace fonts for plain English labels or titles—reserve monospace for numerical readouts, coordinates, and timestamps.
