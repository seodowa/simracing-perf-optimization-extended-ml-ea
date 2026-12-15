---
name: Sim racing coach
description: Thesis prototype that trains a microsector-chained surrogate model and coaches one driver's laps.
colors:
  ink: "#18181B"
  ink-hover: "#3F3F46"
  graphite: "#52525B"
  slate: "#71717A"
  canvas: "#F7F7F8"
  card: "#FFFFFF"
  fill: "#F2F2F4"
  hairline: "#E4E4E7"
  hairline-strong: "#D4D4D8"
  your-lap: "#E8590C"
  optimized-lap: "#1C6FD8"
  gain-1: "#A291E8"
  gain-2: "#8470DF"
  gain-3: "#6A4CE2"
  gain-4: "#4B2FB8"
  gain-5: "#33208A"
typography:
  headline:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 700
  title:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
  panel-title:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "13px"
    fontWeight: 600
  body:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    fontFeature: "tnum"
  dense:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "tnum"
  label:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "11px"
    fontWeight: 400
  metric-value:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 600
    fontFeature: "tnum"
  mono:
    fontFamily: "ui-monospace, SF Mono, Menlo, Consolas, monospace"
    fontSize: "12px"
rounded:
  sm: "6px"
  md: "8px"
  card: "10px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.card}"
    rounded: "{rounded.md}"
  button-primary-hover:
    backgroundColor: "{colors.ink-hover}"
  button-secondary:
    backgroundColor: "{colors.card}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
  card:
    backgroundColor: "{colors.card}"
    rounded: "{rounded.card}"
    padding: "12px"
  metric-card:
    backgroundColor: "{colors.card}"
    textColor: "{colors.ink}"
    typography: "{typography.metric-value}"
    rounded: "{rounded.card}"
  chip:
    backgroundColor: "{colors.card}"
    textColor: "{colors.graphite}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
  table-header:
    backgroundColor: "{colors.fill}"
    textColor: "{colors.graphite}"
    typography: "{typography.label}"
---

# Design System: Sim racing coach

## Overview

**Creative North Star: "The Race Engineer's Workspace"**

A race engineer's data workspace: dense, quiet panels where only the data has colour. The app reads like MoTeC on a pit wall. The UI is ink and zinc greys on a pale canvas, so the eye goes to the lap times, the traces and the gain bars. Colour is a key to the data and never decoration.

The voice is plain and factual, like an engineer's notes. Labels are short, every number has its unit (`s`, `%`, `m`), and there are no marketing words. A caveat (estimate, model error ε, out of range) is one short line under the item it is about.

Pages start with the work, not with an introduction. The top navigation names the pages. Setup sits beside its output, so a run and its result are visible together.

**Key Characteristics:**
- Ink and zinc greys for all UI; colour only for data series and status.
- One elevation level: white cards with a hairline border on the canvas.
- Workspace density: wide layout, 12px gaps, 12px dense text, tabular numbers.
- System fonts only, so the app works offline at the thesis defense.
- Streamlit's own widgets in bordered containers; `streamlit-shadcn-ui` for text-only parts on the Train page (trial, keep or drop later).

## Colors

A neutral zinc system (Tailwind zinc, which is also shadcn's default) with three data hues.

### Primary
- **Pit-Wall Ink** (ink): text, primary buttons, focus rings, the selected-row marker and the slider fill. Hover goes to Graphite Ink Hover (ink-hover).

### Neutral
- **Graphite** (graphite): secondary text, table headers, panel labels.
- **Slate** (slate): captions, hints, units in `<small>`, and the independent (baseline) series in charts.
- **Pale Canvas** (canvas): the page background.
- **Card White** (card): every card and panel.
- **Fill Grey** (fill): input backgrounds, segmented-control track, table header, hover rows.
- **Hairline** (hairline): card borders and table rules. **Hairline Strong** (hairline-strong): icon button borders.

### Data
- **Your-Lap Orange** (your-lap): the driver's own lap, wherever it appears.
- **Optimized Blue** (optimized-lap): the optimized lap and the coupled fitness variant.
- **Gain Violet ramp** (gain-1 to gain-5): predicted time gain, light = small gain, dark = large gain.

### Named Rules
**The Data-Only Colour Rule.** Hue is reserved for data series. A button, heading, card or icon is never orange, blue or violet.

**The Status-Is-An-Event Rule.** Events (run finished, run stopped, model copied, a failed `main.py`) are `st.toast`. The app uses no banners: no `st.success`, `st.warning`, `st.error` or `st.info` boxes. A state that must stay on screen (no trained model yet, the failed run's log, an out-of-range or below-ε caveat) is a short Slate caption inside its card.

**The Same-Series-Same-Colour Rule.** A series keeps its colour on every page and chart: coupled is always Optimized Blue, independent always Slate.

## Typography

**Body Font:** system-ui (with -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial)
**Mono Font:** ui-monospace (with SF Mono, Menlo, Consolas)

**Character:** The platform's own UI font, set small and tight with tabular figures, like instrument readouts. Mono is only for logs and commands.

### Hierarchy
- **Headline** (700, 1.6rem): the page title, once per page.
- **Title** (600, 1rem): section headings in Streamlit (`st.subheader`).
- **Panel Title** (600, 13px): the heading at the top of a card or workspace panel.
- **Body** (400, 14px): widget labels and running text.
- **Dense** (400, 12px, 1.4): tables, readouts and logs inside panels.
- **Label** (400, 11px): chips, units, captions, table headers.
- **Metric Value** (600, 1.6rem, tabular): the number in a metric card.

### Named Rules
**The Unit-Always Rule.** Every number shows its unit or is a named ratio (p, rank-biserial). Times use 3 decimals in seconds.

## Layout

Wide layout (`layout="wide"`). A page is a grid of cards with 12px gaps. Work pages split into a setup column (about 1/3) and an output column (about 2/3), so the controls and their result are visible together. Metrics sit in rows of 4. Figures sit in a 2-column grid. Below about 900px, Streamlit stacks the columns, and that is accepted.

The Train page flows: Setup → Run → the Live run card fills in → the finished run becomes the selected run in Run history → the Results panels show it.

## Elevation & Depth

One level only. Cards are white on the Pale Canvas with a hairline border and an almost flat shadow. Depth never stacks. This is the default rule for now and may change later.

### Shadow Vocabulary
- **Card rest** (`box-shadow: 0 1px 2px rgba(0,0,0,.04)`): every card and panel.
- **Segment selected** (`box-shadow: 0 0 0 1px #E4E4E7, 0 1px 2px rgba(0,0,0,.06)`): the active option in a segmented control.

### Named Rules
**The One-Level Rule.** No card in a card. Expanders, tabs and tables inside a card are flat.

## Shapes

Gently rounded and consistent: cards 10px, buttons and inputs 8px, segmented options and rows 6px, chips fully round. Borders are 1px hairlines. Icons are 16px stroke icons (2px stroke, round caps).

## Components

Quiet and precise: controls look like instrument switches, not marketing buttons.

### Buttons
- **Shape:** gently rounded (8px).
- **Primary:** Pit-Wall Ink with white text. One per card (Run, Coach).
- **Secondary:** white with a hairline border (Stop, Use this run's model).
- **Hover / Focus:** primary goes to ink-hover; focus is a 2px ink outline with a 2px offset; a pressed button scales to 0.97 for 120ms. Motion is removed under `prefers-reduced-motion`.

### Chips
- **Style:** white, 1px hairline, fully round, 11px Graphite text, with a 14×3px swatch of the series colour. Used as chart legends.

### Cards / Containers
- **Streamlit:** `st.container(border=True)` with a Panel Title at the top. Widget groups (uploads, options, Run) always use this, because shadcn cards only hold text.
- **Corner Style:** 10px. **Background:** Card White. **Border:** Hairline. **Internal Padding:** 12px.

### Metric cards
- `st.metric(border=True)` on Streamlit pages, `ui.metric_card` from `streamlit-shadcn-ui` on the Train page. Label in Graphite, value in Metric Value, one caveat line below in Slate.

### Inputs / Fields
- **Style:** Fill Grey background, 8px radius, 1px Slate border at rest so the field edge meets 3:1 (WCAG 1.4.11). Set in the `app.py` style block.
- **Advanced options:** one expander inside the setup card.

### Tables
- `st.dataframe` with readable column names (never raw CSV headers or file names). Several tables go in one card behind tabs. Header in Fill Grey, Label type, Graphite text; rows in Dense type with hairline rules; numbers right-aligned.

### Charts
- Altair on Streamlit pages; canvas inside the workspace. No chart title (the card heading is the title). Series colours from the Data palette, axes and grid in Slate and Hairline.

### Navigation
- Streamlit top navigation (`position="top"`). The active page has a Fill Grey pill.

### Coach workspace (signature component)
- One client-side iframe (`workspace/`) with the track map, stacked traces with a shared cursor, gain bars and the input-change table. It mirrors these tokens in its `:root` variables.

## Do's and Don'ts

### Do:
- **Do** keep all UI chrome in Pit-Wall Ink and zinc greys.
- **Do** put each group of widgets in `st.container(border=True)` with a Panel Title.
- **Do** report events with `st.toast` and keep lasting states as a Slate caption in their card.
- **Do** show units on every number and 3 decimals for times in seconds.
- **Do** mirror any token change in both `.streamlit/config.toml` and `workspace/workspace.html`.

### Don't:
- **Don't** use `st.success`, `st.warning`, `st.error` or `st.info` banners.
- **Don't** colour a button, heading or icon with a data hue.
- **Don't** put a card inside a card.
- **Don't** load web fonts or CDN assets; the defense room may be offline.
- **Don't** add an intro paragraph above the work; the navigation already names the page.
