---
version: alpha
name: AeroTwin Sandstone & Copper
description: Warm Sandstone (#E9E3DC) page canvas with crisp ivory cards (#F7F4EF), dark charcoal typography and 3D viewport (#302D2A), and restrained copper accents (#BD8065 / #8A4E36) for the AeroTwin 3D Turbine Blade Thermal Digital Twin dashboard.
---

## Overview

AeroTwin uses a Sandstone & Copper engineering aesthetic synced directly to `frontend/src/index.css`. A light warm Sandstone page background (`#E9E3DC`) frames elevated ivory cards (`#F7F4EF`) with hairline neutral borders (`#CFC6BC`) and crisp dark charcoal typography (`#302D2A`). The Three.js 3D viewport remains dark (`#302D2A`) so Turbo thermal heatmaps render accurately without glare.

## Colors

Tokens below mirror `frontend/src/index.css` verbatim. Semantic green (`#15803D`) is reserved for live backend connection and success feedback, amber (`#B45309`) for warnings and analytical-reference provenance badges, and crimson (`#B91C1C`) for errors.

```yaml
colors:
  primary: "#96543A"
  on-primary: "#FFFFFF"
  primary-hover: "#6E432B"
  secondary: "#82776D"
  neutral:
    page: "#E9E3DC"
    surface: "#F7F4EF"
    surface-2: "#DDD5CC"
    border: "#CFC6BC"
    viewport: "#302D2A"
    text-primary: "#302D2A"
    text-secondary: "#635950"
    viewport-muted: "#C7BEB4"
  accent:
    copper: "#BD8065"
    copper-text: "#8A4E36"
    tint: "rgba(189, 128, 101, 0.14)"
  semantic:
    success: "#15803D"
    success-tint: "rgba(21, 128, 61, 0.10)"
    warning: "#B45309"
    warning-tint: "rgba(180, 83, 9, 0.10)"
    error: "#B91C1C"
    error-tint: "rgba(185, 28, 28, 0.10)"
  plot:
    bg: "transparent"
    grid: "#CFC6BC"
    axis: "#635950"
    reference-line: "#3D5A80"
```

## Typography

UI text uses `Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`. Numerical readouts, coordinates, temperatures, latencies, and `0–10 s` timestamps use `JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` with tabular numerals (`tnum`).

```yaml
typography:
  headline-display:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 30px
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: -0.02em
  headline-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 1.3
  body-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.45
  body-sm:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.45
  label-md:
    fontFamily: "Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 12px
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

Centered fluid container (`max-width: 1440px`) with a `2fr / 1fr` 3D viewer + side panel row, `42fr / 58fr` Point Inference + Temperature Profile row (collapsing at `<= 960px`), full-width Analytical Reference comparison chart, and compact scrollable Run History table (`max-height: 280px`).

```yaml
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  card-padding: 20px
  grid-gap: 16px
  section-gap: 20px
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

Restrained `120ms ease-out` border/color transitions respecting `prefers-reduced-motion`.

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

- **Do** keep the 3D Three.js viewport dark (`#302D2A`) so Turbo vertex colors stay sharp and glare-free.
- **Do** distinguish `PINN Prediction` (copper `#B87550`) from `Analytical Reference` (slate-cobalt `#3D5A80`) and label analytical heat benchmarks honestly (never as CFD).
- **Don't** add neon glows, decorative gradients, or ALL-CAPS eyebrow clutter.
- **Don't** invent placeholder values for metrics or backend fields not returned by the API.
