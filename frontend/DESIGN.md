---
version: alpha
name: AeroTwin Sandstone & Copper
description: Warm Sandstone (#E9E3DC) page canvas with crisp ivory cards (#F7F4EF), dark charcoal typography and 3D viewport (#302D2A), restrained copper accents (#BD8065 / #8A4E36), and WCAG 2.2 AA verified interactive and semantic colors for the AeroTwin 3D Turbine Blade Thermal Digital Twin dashboard.
---

## Overview

AeroTwin uses a Sandstone & Copper engineering aesthetic synced directly to `frontend/src/index.css`. A light warm Sandstone page background (`#E9E3DC`) frames elevated ivory cards (`#F7F4EF`) with hairline decorative borders (`#CFC6BC`), stronger interactive boundaries (`#8B7D70`), and dark charcoal typography (`#302D2A`). The Three.js 3D viewport remains dark (`#302D2A`) so Turbo thermal heatmaps render accurately without glare.

## Colors

Tokens below mirror `frontend/src/index.css` verbatim. Semantic error text is `#A61B1B` (minimally darkened from `#B91C1C` so 10%-tinted pills exceed 4.5:1 AA contrast on `#E9E3DC`). Semantic green (`#116235`) is reserved for live readiness and save confirmations, amber (`#914304`) for warnings and analytical-reference provenance badges, and crimson (`#A61B1B`) for errors.

```yaml
colors:
  primary: "#7B4E34"
  on-primary: "#FFFDF9"
  primary-hover: "#6E432B"
  neutral:
    page: "#E9E3DC"
    surface: "#F7F4EF"
    surface-2: "#DDD5CC"
    input-bg: "#FFFDF9"
    border: "#CFC6BC"
    border-strong: "#8B7D70"
    viewport: "#302D2A"
    text-primary: "#302D2A"
    text-secondary: "#635950"
    viewport-muted: "#C7BEB4"
  accent:
    copper: "#BD8065"
    copper-text: "#8A4E36"
    viewport-accent: "#D49A79"
    tint: "rgba(189, 128, 101, 0.14)"
  semantic:
    success: "#116235"
    success-tint: "rgba(17, 98, 53, 0.10)"
    warning: "#914304"
    warning-tint: "rgba(145, 67, 4, 0.10)"
    error: "#A61B1B"
    error-tint: "rgba(166, 27, 27, 0.10)"
  plot:
    bg: "transparent"
    grid: "#CFC6BC"
    axis: "#635950"
    pinn-line: "#96543A"
    reference-line: "#3D5A80"
```

## Typography

UI text uses `Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif` (zero network font loading). Numerical readouts, coordinates, temperatures, latencies, and `0–10 s` timestamps use `JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` with tabular numerals (`tnum`).

```yaml
typography:
  headline-display:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 17px
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: -0.01em
  body-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.45
  body-sm:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.4
  label-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 1.3
  mono-data:
    fontFamily: "JetBrains Mono, ui-monospace, SFMono-Regular, monospace"
    fontSize: 13px
    fontWeight: 600
    lineHeight: 1.35
    fontFeature: '"tnum" 1'
```

## Layout & Spacing

Centered single-page container (`max-width: 1440px`) with a `2fr / 1fr` 3D viewer + side panel row (stacking at `<= 1024px`, side panels pairing 2-up until `<= 768px`), `42fr / 58fr` `align-items: start` Point Inference + Temperature Profile row (collapsing at `<= 1024px`), full-width Analytical Reference comparison chart with a `4 -> 2 -> 1` metric strip, and semantic HTML Run History table (`max-height: 296px` on desktop; single-axis horizontal scroll on `<= 768px`).

```yaml
spacing:
  space-1: 4px
  space-2: 8px
  space-3: 12px
  space-4: 16px
  space-5: 20px
  space-6: 24px
  card-padding: 20px
  grid-gap: 16px
  section-gap: 16px
```

## Shapes

```yaml
rounded:
  sm: 6px
  md: 10px
  lg: 14px
  full: 9999px
```

## Motion

Restrained `120ms ease-out` border/color transitions respecting `prefers-reduced-motion: reduce`.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
```

## Components

```yaml
components:
  button-primary:
    backgroundColor: "#7B4E34"
    textColor: "#FFFDF9"
    rounded: "{rounded.sm}"
  button-secondary:
    backgroundColor: "#FFFDF9"
    textColor: "{colors.neutral.text-primary}"
    rounded: "{rounded.sm}"
  card-default:
    backgroundColor: "{colors.neutral.surface}"
    rounded: "{rounded.lg}"
    padding: "{spacing.card-padding}"
```

## Do's and Don'ts

- **Do** keep the 3D Three.js viewport dark (`#302D2A`) and frame the turbine blade cleanly at ~66% projected desktop height without scaling or distorting STL geometry.
- **Do** distinguish `PINN Prediction` (copper `#96543A`, solid line, circle markers) from `Analytical Reference` (slate-cobalt `#3D5A80`, dashed line, diamond markers) and label analytical heat benchmarks honestly (never as CFD).
- **Do** keep decorative borders subtle (`#CFC6BC`) and interactive control boundaries crisp (`#8B7D70`).
- **Don't** add glassmorphism, neon glows, decorative gradients, or ALL-CAPS eyebrow clutter.
- **Don't** invent placeholder values for metrics or backend fields not returned by the API.
