/**
 * Section 3: Interactive Anatomical Breakdown & Signpost Widget
 * GNM Head Project Page
 *
 * Self-contained, 100% offline-compatible WebGL + SVG interactive breakdown.
 * Expects global `window.THREE` (r134 UMD) and `window.GNM_DATA` loaded via <script>.
 *
 * Usage:
 *   const widget = window.GNMSec3Widget.mount(document.getElementById('sec3-root'), {
 *     data: window.GNM_DATA,
 *     onNavigate: (hash) => { ... },
 *   });
 */
(function (global) {
  'use strict';

  var STYLE_ID = 'gnm-sec3-widget-styles';

  var PARTS_SPEC = [
    {
      id: 'skin',
      name: 'Skin',
      shortLabel: 'Skin',
      vertices: '12,466',
      share: '69.9%',
      accent: '#329ced',
      summary: 'Outer facial skin, cranium, ears, neck, and inner mouth cavity.',
      bases: [
        {
          label: 'Identity Basis',
          count: '170',
          detail: 'Global head shape (coupled coarse oral & ocular alignment)',
        },
        {
          label: 'Expression Basis',
          count: '350',
          detail: '100 left eye region · 100 right eye region · 150 lower face',
        },
      ],
      links: [
        { label: 'Skin Identity Basis', meta: '170 comp.', href: '#sec4-skin-id' },
        { label: 'Skin Expression Basis', meta: '350 comp.', href: '#sec4-skin-expr' },
      ],
      iconSvg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M12 3.2c-4.2 0-7.2 3.1-7.2 7.5 0 2.6.9 5.3 2.5 7.2 1.2 1.4 2.9 2.9 4.7 2.9s3.5-1.5 4.7-2.9c1.6-1.9 2.5-4.6 2.5-7.2 0-4.4-3-7.5-7.2-7.5Z"/>' +
        '<path d="M12 3.2v17.6" stroke-dasharray="2.4 2.1"/>' +
        '</svg>',
    },
    {
      id: 'eyeballs',
      name: 'Eyeballs',
      shortLabel: 'Eyeballs',
      vertices: '1,542',
      share: '8.7%',
      accent: '#2889d6',
      summary: 'Bilateral sclera, cornea, iris, and articulated gaze joints.',
      bases: [
        {
          label: 'Identity Basis',
          count: '3',
          detail: 'Sclera, cornea, iris, and articulated gaze joints',
        },
        {
          label: 'Expression Basis',
          count: '1',
          detail: 'Pupil dilation',
        },
      ],
      links: [
        { label: 'View Eyeball Basis Gallery', meta: '', href: '#sec4-eyeballs' },
      ],
      iconSvg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z"/>' +
        '<circle cx="12" cy="12" r="3.4"/>' +
        '<circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/>' +
        '</svg>',
    },
    {
      id: 'teeth',
      name: 'Teeth & Gums',
      shortLabel: 'Teeth & Gums',
      vertices: '2,880',
      share: '16.2%',
      accent: '#4aa8f0',
      summary: 'Upper and lower dental arches.',
      bases: [
        {
          label: 'Identity Basis',
          count: '80',
          detail: 'Teeth and gums shape subspace.',
        },
      ],
      links: [
        { label: 'Teeth Identity Basis', meta: '80 comp.', href: '#sec4-teeth-id' },
      ],
      iconSvg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M4.5 9.5c0-3 3.2-5 7.5-5s7.5 2 7.5 5v 2.1c0 1.4-.9 2.3-2.1 2.3H6.7c-1.3 0-2.1-.9-2.1-2.3V9.5Z"/>' +
        '<path d="M8.5 9v5M12 8.5V14M15.5 9v5"/>' +
        '<path d="M6.2 16.5c1.5 1.8 3.6 2.8 5.8 2.8s4.3-1 5.8-2.8"/>' +
        '</svg>',
    },
    {
      id: 'tongue',
      name: 'Tongue',
      shortLabel: 'Tongue',
      vertices: '933',
      share: '5.2%',
      accent: '#1d75bd',
      summary: 'Dedicated tongue mesh supporting complex poses.',
      bases: [
        {
          label: 'Expression Basis',
          count: '32',
          detail: 'Dedicated tongue articulation & protrusion blendshapes (mean offset + 31 PCA)',
        },
      ],
      links: [
        { label: 'Tongue Expression Basis', meta: '32 comp.', href: '#sec4-tongue-expr' },
      ],
      iconSvg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
        '<path d="M5.5 7.5c2-1.8 4.2-2.5 6.5-2.5s4.5.7 6.5 2.5"/>' +
        '<path d="M7 7.2v6.6c0 3.2 2.1 5.7 5 5.7s5-2.5 5-5.7V7.2"/>' +
        '<path d="M12 7.4v7.8"/>' +
        '</svg>',
    },
  ];

  var PARTS_BY_ID = {};
  for (var i = 0; i < PARTS_SPEC.length; i++) {
    PARTS_BY_ID[PARTS_SPEC[i].id] = PARTS_SPEC[i];
  }

  function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    var style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = [
      '.gnm-sec3-panel {',
      '  --s3-bg-inner: #f8fafd;',
      '  --s3-bg-outer: #ebf0f7;',
      '  --s3-border: rgba(15, 23, 42, 0.10);',
      '  --s3-shadow: 0 20px 50px -24px rgba(15, 23, 42, 0.16), 0 2px 8px rgba(15, 23, 42, 0.04);',
      '  --s3-text: #0f172a;',
      '  --s3-text-muted: #475569;',
      '  --s3-text-subtle: #64748b;',
      '  --s3-accent: #1d86d8;',
      '  --s3-accent-bright: #329ced;',
      '  --s3-accent-soft: rgba(50, 156, 237, 0.12);',
      '  --s3-accent-ring: rgba(50, 156, 237, 0.36);',
      '  --s3-line: rgba(51, 65, 85, 0.56);',
      '  --s3-line-halo: rgba(248, 250, 253, 0.88);',
      '  --s3-node-bg: rgba(255, 255, 255, 0.95);',
      '  --s3-node-border: rgba(15, 23, 42, 0.15);',
      '  --s3-node-shadow: 0 6px 18px -6px rgba(15, 23, 42, 0.18);',
      '  --s3-card-bg: rgba(255, 255, 255, 0.93);',
      '  --s3-card-border: rgba(15, 23, 42, 0.10);',
      '  --s3-pill-bg: rgba(15, 23, 42, 0.045);',
      '  --s3-pill-hover: rgba(50, 156, 237, 0.15);',
      '  --s3-badge-bg: rgba(255, 255, 255, 0.84);',
      '  --s3-grid-dot: rgba(15, 23, 42, 0.055);',
      '  position: relative;',
      '  width: 100%;',
      '  min-height: 540px;',
      '  height: clamp(520px, 60vh, 620px);',
      '  border-radius: 20px;',
      '  border: 1px solid var(--s3-border);',
      '  background: radial-gradient(ellipse 68% 76% at 32% 52%, var(--s3-bg-inner) 0%, var(--s3-bg-outer) 100%);',
      '  box-shadow: var(--s3-shadow);',
      '  overflow: hidden;',
      '  user-select: none;',
      '  -webkit-user-select: none;',
      '  color: var(--s3-text);',
      '  font-family: inherit;',
      '  transition: border-color 0.25s ease, box-shadow 0.25s ease;',
      '}',
      '.gnm-sec3-panel::before {',
      '  content: "";',
      '  position: absolute;',
      '  inset: 0;',
      '  pointer-events: none;',
      '  background-image: radial-gradient(var(--s3-grid-dot) 1px, transparent 1px);',
      '  background-size: 24px 24px;',
      '  mask-image: radial-gradient(ellipse 75% 80% at 34% 50%, rgba(0,0,0,0.85) 0%, transparent 100%);',
      '  -webkit-mask-image: radial-gradient(ellipse 75% 80% at 34% 50%, rgba(0,0,0,0.85) 0%, transparent 100%);',
      '  z-index: 0;',
      '}',
      '.gnm-sec3-canvas-wrap {',
      '  position: absolute;',
      '  inset: 0;',
      '  z-index: 1;',
      '}',
      '.gnm-sec3-canvas-wrap canvas {',
      '  display: block;',
      '  width: 100%;',
      '  height: 100%;',
      '}',
      '.gnm-sec3-svg {',
      '  position: absolute;',
      '  inset: 0;',
      '  width: 100%;',
      '  height: 100%;',
      '  pointer-events: none;',
      '  z-index: 2;',
      '  overflow: visible;',
      '}',
      '.gnm-sec3-leader-halo {',
      '  fill: none;',
      '  stroke: var(--s3-line-halo);',
      '  stroke-width: 4.5;',
      '  stroke-linecap: round;',
      '  stroke-linejoin: round;',
      '  transition: opacity 0.22s ease;',
      '}',
      '.gnm-sec3-leader-line {',
      '  fill: none;',
      '  stroke: var(--s3-line);',
      '  stroke-width: 1.8;',
      '  stroke-linecap: round;',
      '  stroke-linejoin: round;',
      '  transition: stroke 0.22s ease, stroke-width 0.22s ease, opacity 0.22s ease;',
      '}',
      '.gnm-sec3-leader-group.is-active .gnm-sec3-leader-line {',
      '  stroke: var(--s3-accent-bright);',
      '  stroke-width: 2.5;',
      '}',
      '.gnm-sec3-leader-group.is-dimmed .gnm-sec3-leader-line,',
      '.gnm-sec3-leader-group.is-dimmed .gnm-sec3-leader-halo {',
      '  opacity: 0.24;',
      '}',
      '.gnm-sec3-anchor-ring {',
      '  fill: none;',
      '  stroke: var(--s3-accent-bright);',
      '  stroke-width: 1.5;',
      '  opacity: 0.55;',
      '  transition: opacity 0.22s ease;',
      '}',
      '.gnm-sec3-anchor-dot {',
      '  fill: var(--s3-accent-bright);',
      '  stroke: var(--s3-line-halo);',
      '  stroke-width: 1.7;',
      '  transition: opacity 0.22s ease;',
      '}',
      '.gnm-sec3-leader-group.is-active .gnm-sec3-anchor-ring {',
      '  opacity: 0.95;',
      '}',
      '.gnm-sec3-leader-group.is-dimmed .gnm-sec3-anchor-dot,',
      '.gnm-sec3-leader-group.is-dimmed .gnm-sec3-anchor-ring {',
      '  opacity: 0.22;',
      '}',
      '/* Top bar */',
      '.gnm-sec3-topbar {',
      '  position: absolute;',
      '  top: 16px;',
      '  left: 18px;',
      '  right: 18px;',
      '  display: flex;',
      '  align-items: center;',
      '  justify-content: space-between;',
      '  gap: 12px;',
      '  z-index: 5;',
      '  pointer-events: none;',
      '}',
      '.gnm-sec3-hint {',
      '  pointer-events: auto;',
      '  display: inline-flex;',
      '  align-items: center;',
      '  gap: 8px;',
      '  padding: 6px 12px;',
      '  border-radius: 999px;',
      '  background: var(--s3-badge-bg);',
      '  border: 1px solid var(--s3-border);',
      '  backdrop-filter: blur(10px);',
      '  -webkit-backdrop-filter: blur(10px);',
      '  font-size: 12px;',
      '  font-weight: 500;',
      '  letter-spacing: 0.01em;',
      '  color: var(--s3-text-muted);',
      '}',
      '.gnm-sec3-hint-dot {',
      '  width: 7px;',
      '  height: 7px;',
      '  border-radius: 50%;',
      '  background: var(--s3-accent-bright);',
      '  box-shadow: 0 0 0 3px var(--s3-accent-soft);',
      '}',
      '.gnm-sec3-pin-btn {',
      '  pointer-events: auto;',
      '  display: inline-flex;',
      '  align-items: center;',
      '  gap: 6px;',
      '  padding: 6px 12px;',
      '  border-radius: 999px;',
      '  border: 1px solid var(--s3-border);',
      '  background: var(--s3-badge-bg);',
      '  backdrop-filter: blur(10px);',
      '  -webkit-backdrop-filter: blur(10px);',
      '  color: var(--s3-text-muted);',
      '  font-family: inherit;',
      '  font-size: 12px;',
      '  font-weight: 550;',
      '  cursor: pointer;',
      '  transition: background 0.2s ease, border-color 0.2s ease, color 0.2s ease;',
      '}',
      '.gnm-sec3-pin-btn:hover {',
      '  border-color: var(--s3-accent-ring);',
      '  color: var(--s3-text);',
      '}',
      '.gnm-sec3-pin-btn[aria-pressed="true"] {',
      '  background: var(--s3-accent-soft);',
      '  border-color: var(--s3-accent-bright);',
      '  color: var(--s3-accent);',
      '}',
      '.gnm-sec3-pin-btn svg {',
      '  width: 13px;',
      '  height: 13px;',
      '  flex-shrink: 0;',
      '}',
      '/* Closed-state ambient overview on right */',
      '.gnm-sec3-closed-cue {',
      '  position: absolute;',
      '  right: 4.5%;',
      '  top: 50%;',
      '  transform: translateY(-50%);',
      '  width: min(330px, 35%);',
      '  z-index: 3;',
      '  pointer-events: none;',
      '  opacity: 1;',
      '  transition: opacity 0.30s ease, transform 0.34s cubic-bezier(0.22, 1, 0.36, 1);',
      '}',
      '.gnm-sec3-panel.is-open .gnm-sec3-closed-cue {',
      '  opacity: 0;',
      '  transform: translate(12px, -50%);',
      '}',
      '.gnm-sec3-closed-eyebrow {',
      '  font-size: 11px;',
      '  font-weight: 650;',
      '  letter-spacing: 0.09em;',
      '  text-transform: uppercase;',
      '  color: var(--s3-accent);',
      '  margin-bottom: 8px;',
      '}',
      '.gnm-sec3-closed-title {',
      '  font-size: clamp(18px, 2vw, 22px);',
      '  font-weight: 650;',
      '  line-height: 1.25;',
      '  letter-spacing: -0.02em;',
      '  color: var(--s3-text);',
      '  margin: 0 0 10px 0;',
      '}',
      '.gnm-sec3-closed-desc {',
      '  font-size: 13.5px;',
      '  line-height: 1.55;',
      '  color: var(--s3-text-muted);',
      '  margin: 0 0 16px 0;',
      '}',
      '.gnm-sec3-closed-stats {',
      '  display: grid;',
      '  grid-template-columns: repeat(2, minmax(0, 1fr));',
      '  gap: 8px;',
      '}',
      '.gnm-sec3-stat-chip {',
      '  padding: 9px 11px;',
      '  border-radius: 11px;',
      '  background: var(--s3-badge-bg);',
      '  border: 1px solid var(--s3-border);',
      '  backdrop-filter: blur(8px);',
      '  -webkit-backdrop-filter: blur(8px);',
      '}',
      '.gnm-sec3-stat-val {',
      '  font-size: 15px;',
      '  font-weight: 700;',
      '  font-variant-numeric: tabular-nums;',
      '  color: var(--s3-text);',
      '  line-height: 1.2;',
      '}',
      '.gnm-sec3-stat-lbl {',
      '  font-size: 11px;',
      '  color: var(--s3-text-subtle);',
      '  margin-top: 2px;',
      '}',
      '/* Interactive Callout Nodes */',
      '.gnm-sec3-nodes {',
      '  position: absolute;',
      '  left: 48%;',
      '  top: 52%;',
      '  transform: translateY(-50%);',
      '  display: flex;',
      '  flex-direction: column;',
      '  gap: 24px;',
      '  z-index: 4;',
      '  pointer-events: none;',
      '}',
      '.gnm-sec3-node {',
      '  pointer-events: none;',
      '  display: inline-flex;',
      '  align-items: center;',
      '  gap: 11px;',
      '  padding: 5px 14px 5px 5px;',
      '  border: 1px solid transparent;',
      '  border-radius: 999px;',
      '  background: transparent;',
      '  color: var(--s3-text);',
      '  font-family: inherit;',
      '  cursor: pointer;',
      '  text-align: left;',
      '  opacity: 0;',
      '  transform: translateX(-14px) scale(0.94);',
      '  transition: opacity 0.34s ease, transform 0.36s cubic-bezier(0.22, 1, 0.36, 1), background 0.2s ease, border-color 0.2s ease;',
      '}',
      '.gnm-sec3-panel.is-open .gnm-sec3-node {',
      '  pointer-events: auto;',
      '  opacity: 1;',
      '  transform: translateX(0) scale(1);',
      '}',
      '.gnm-sec3-panel.is-open .gnm-sec3-node:nth-child(1) { transition-delay: 0.04s; }',
      '.gnm-sec3-panel.is-open .gnm-sec3-node:nth-child(2) { transition-delay: 0.09s; }',
      '.gnm-sec3-panel.is-open .gnm-sec3-node:nth-child(3) { transition-delay: 0.14s; }',
      '.gnm-sec3-panel.is-open .gnm-sec3-node:nth-child(4) { transition-delay: 0.19s; }',
      '.gnm-sec3-node-circle {',
      '  width: 44px;',
      '  height: 44px;',
      '  border-radius: 50%;',
      '  display: flex;',
      '  align-items: center;',
      '  justify-content: center;',
      '  background: var(--s3-node-bg);',
      '  border: 2px solid var(--s3-node-border);',
      '  box-shadow: var(--s3-node-shadow);',
      '  color: var(--s3-accent);',
      '  flex-shrink: 0;',
      '  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease, background 0.2s ease, color 0.2s ease, box-shadow 0.22s ease;',
      '}',
      '.gnm-sec3-node-circle svg {',
      '  width: 20px;',
      '  height: 20px;',
      '}',
      '.gnm-sec3-node-name {',
      '  font-size: 14px;',
      '  font-weight: 650;',
      '  letter-spacing: -0.01em;',
      '  color: var(--s3-text);',
      '  white-space: nowrap;',
      '}',
      '.gnm-sec3-node:hover,',
      '.gnm-sec3-node.is-active {',
      '  background: var(--s3-badge-bg);',
      '  border-color: var(--s3-accent-ring);',
      '  backdrop-filter: blur(8px);',
      '  -webkit-backdrop-filter: blur(8px);',
      '}',
      '.gnm-sec3-node:hover .gnm-sec3-node-circle,',
      '.gnm-sec3-node.is-active .gnm-sec3-node-circle {',
      '  background: var(--s3-accent-bright);',
      '  border-color: var(--s3-accent-bright);',
      '  color: #ffffff;',
      '  transform: scale(1.08);',
      '  box-shadow: 0 0 0 5px var(--s3-accent-soft), var(--s3-node-shadow);',
      '}',
      '.gnm-sec3-node.is-dimmed {',
      '  opacity: 0.54 !important;',
      '}',
      '/* Right-Side In-Panel Summary Card */',
      '.gnm-sec3-card-slot {',
      '  position: absolute;',
      '  right: 22px;',
      '  top: 52%;',
      '  transform: translate(18px, -50%);',
      '  width: min(318px, 31%);',
      '  z-index: 4;',
      '  opacity: 0;',
      '  pointer-events: none;',
      '  transition: opacity 0.26s ease, transform 0.32s cubic-bezier(0.22, 1, 0.36, 1);',
      '}',
      '.gnm-sec3-panel.is-open .gnm-sec3-card-slot.is-visible {',
      '  opacity: 1;',
      '  pointer-events: auto;',
      '  transform: translate(0, -50%);',
      '}',
      '.gnm-sec3-card {',
      '  background: var(--s3-card-bg);',
      '  border: 1px solid var(--s3-card-border);',
      '  border-radius: 16px;',
      '  padding: 18px 18px 16px 18px;',
      '  backdrop-filter: blur(14px);',
      '  -webkit-backdrop-filter: blur(14px);',
      '  box-shadow: var(--s3-node-shadow);',
      '}',
      '.gnm-sec3-card-header {',
      '  display: flex;',
      '  align-items: flex-start;',
      '  justify-content: space-between;',
      '  gap: 10px;',
      '  margin-bottom: 10px;',
      '}',
      '.gnm-sec3-card-title {',
      '  margin: 0;',
      '  font-size: 17px;',
      '  font-weight: 700;',
      '  letter-spacing: -0.02em;',
      '  color: var(--s3-text);',
      '  line-height: 1.2;',
      '}',
      '.gnm-sec3-card-vbadge {',
      '  flex-shrink: 0;',
      '  display: inline-flex;',
      '  align-items: baseline;',
      '  gap: 4px;',
      '  padding: 4px 9px;',
      '  border-radius: 8px;',
      '  background: var(--s3-accent-soft);',
      '  color: var(--s3-accent);',
      '  font-size: 12px;',
      '  font-weight: 700;',
      '  font-variant-numeric: tabular-nums;',
      '}',
      '.gnm-sec3-card-vbadge span {',
      '  font-size: 10.5px;',
      '  font-weight: 550;',
      '  opacity: 0.85;',
      '}',
      '.gnm-sec3-card-summary {',
      '  margin: 0 0 13px 0;',
      '  font-size: 12.5px;',
      '  line-height: 1.48;',
      '  color: var(--s3-text-muted);',
      '}',
      '.gnm-sec3-basis-list {',
      '  display: flex;',
      '  flex-direction: column;',
      '  gap: 8px;',
      '  margin-bottom: 14px;',
      '}',
      '.gnm-sec3-basis-row {',
      '  padding: 9px 11px;',
      '  border-radius: 10px;',
      '  background: var(--s3-pill-bg);',
      '  border: 1px solid var(--s3-border);',
      '}',
      '.gnm-sec3-basis-top {',
      '  display: flex;',
      '  align-items: baseline;',
      '  justify-content: space-between;',
      '  gap: 8px;',
      '}',
      '.gnm-sec3-basis-lbl {',
      '  font-size: 11.5px;',
      '  font-weight: 600;',
      '  color: var(--s3-text);',
      '}',
      '.gnm-sec3-basis-cnt {',
      '  font-size: 14px;',
      '  font-weight: 750;',
      '  font-variant-numeric: tabular-nums;',
      '  color: var(--s3-accent);',
      '}',
      '.gnm-sec3-basis-det {',
      '  margin-top: 2px;',
      '  font-size: 11px;',
      '  line-height: 1.35;',
      '  color: var(--s3-text-subtle);',
      '}',
      '.gnm-sec3-links {',
      '  display: flex;',
      '  flex-direction: column;',
      '  gap: 7px;',
      '}',
      '.gnm-sec3-link-btn {',
      '  display: flex;',
      '  align-items: center;',
      '  justify-content: space-between;',
      '  gap: 8px;',
      '  padding: 9px 12px;',
      '  border-radius: 10px;',
      '  background: var(--s3-accent-soft);',
      '  border: 1px solid var(--s3-accent-ring);',
      '  color: var(--s3-accent);',
      '  text-decoration: none;',
      '  font-size: 12.5px;',
      '  font-weight: 620;',
      '  transition: background 0.18s ease, transform 0.16s ease, border-color 0.18s ease;',
      '}',
      '.gnm-sec3-link-btn:hover {',
      '  background: var(--s3-pill-hover);',
      '  border-color: var(--s3-accent-bright);',
      '  transform: translateX(2px);',
      '}',
      '.gnm-sec3-link-right {',
      '  display: inline-flex;',
      '  align-items: center;',
      '  gap: 5px;',
      '  font-size: 11px;',
      '  font-weight: 550;',
      '  opacity: 0.88;',
      '}',
      '.gnm-sec3-status {',
      '  position: absolute;',
      '  inset: 0;',
      '  display: flex;',
      '  align-items: center;',
      '  justify-content: center;',
      '  z-index: 6;',
      '  font-size: 13px;',
      '  color: var(--s3-text-muted);',
      '  pointer-events: none;',
      '}',
      '@media (max-width: 960px) {',
      '  .gnm-sec3-panel { height: 580px; }',
      '  .gnm-sec3-nodes { left: 45%; gap: 18px; }',
      '  .gnm-sec3-card-slot { width: min(272px, 33%); right: 14px; }',
      '  .gnm-sec3-node-circle { width: 38px; height: 38px; }',
      '  .gnm-sec3-node-name { font-size: 12.5px; }',
      '}',
      '@media (max-width: 740px) {',
      '  .gnm-sec3-panel { height: auto; min-height: 680px; padding-bottom: 220px; }',
      '  .gnm-sec3-closed-cue { display: none; }',
      '  .gnm-sec3-nodes { left: auto; right: 14px; top: 40%; gap: 14px; }',
      '  .gnm-sec3-card-slot {',
      '    left: 14px;',
      '    right: 14px;',
      '    top: auto;',
      '    bottom: 14px;',
      '    width: auto;',
      '    transform: translateY(14px);',
      '  }',
      '  .gnm-sec3-panel.is-open .gnm-sec3-card-slot.is-visible {',
      '    transform: translateY(0);',
      '  }',
      '}',
    ].join('\n');
    document.head.appendChild(style);
  }

  /* --------------------------------------------------------------------------
   * Binary Base64 Decoding & GNM Evaluation (Matches window.GNM_DATA)
   * -------------------------------------------------------------------------- */
  function b64ToBytes(b64) {
    var bin = atob(b64);
    var len = bin.length;
    var out = new Uint8Array(len);
    for (var i = 0; i < len; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function decodeFloat32(b64) {
    var bytes = b64ToBytes(b64);
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
  }

  function decodeInt16(b64) {
    var bytes = b64ToBytes(b64);
    return new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
  }

  function decodeUint16(b64) {
    var bytes = b64ToBytes(b64);
    return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
  }

  function decodeUint8(b64) {
    return b64ToBytes(b64);
  }

  function srgbByteToLinear(byteVal) {
    var c = byteVal / 255.0;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function evaluateSec3Vertices(data) {
    var verts = new Float32Array(decodeFloat32(data.templateVertices));
    var exprCoeffs = data.sec3Preset && data.sec3Preset.expression;
    if (exprCoeffs && data.expressionBasis) {
      var qData = decodeInt16(data.expressionBasis.data);
      var scales = data.expressionBasis.scales;
      var stride = data.numVertices * 3;
      var numComps = Math.min(exprCoeffs.length, scales.length);
      for (var c = 0; c < numComps; c++) {
        var w = exprCoeffs[c];
        if (!w) continue;
        var s = w * scales[c];
        var offset = c * stride;
        for (var k = 0; k < stride; k++) {
          verts[k] += qData[offset + k] * s;
        }
      }
    }
    return verts;
  }

  function computeSmoothVertexNormals(positions, triangles, triIndices) {
    var normals = new Float32Array(positions.length);
    for (var i = 0; i < triIndices.length; i++) {
      var t = triIndices[i] * 3;
      var i0 = triangles[t] * 3;
      var i1 = triangles[t + 1] * 3;
      var i2 = triangles[t + 2] * 3;

      var ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
      var bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
      var cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];

      var abx = bx - ax, aby = by - ay, abz = bz - az;
      var acx = cx - ax, acy = cy - ay, acz = cz - az;

      var nx = aby * acz - abz * acy;
      var ny = abz * acx - abx * acz;
      var nz = abx * acy - aby * acx;

      normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz;
      normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz;
      normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz;
    }

    for (var v = 0; v < normals.length; v += 3) {
      var lx = normals[v], ly = normals[v + 1], lz = normals[v + 2];
      var len = Math.sqrt(lx * lx + ly * ly + lz * lz);
      if (len > 1e-8) {
        normals[v] = lx / len;
        normals[v + 1] = ly / len;
        normals[v + 2] = lz / len;
      } else {
        normals[v] = 0;
        normals[v + 1] = 0;
        normals[v + 2] = 1;
      }
    }
    return normals;
  }

  function buildUvIndexedGeometry(THREE, uvPos, uvNorm, uvCol, uvCoords, uvTriangles, triIndices) {
    var geo = new THREE.BufferGeometry();
    var idx = new Uint32Array(triIndices.length * 3);
    for (var i = 0; i < triIndices.length; i++) {
      var t = triIndices[i] * 3;
      idx[i * 3] = uvTriangles[t];
      idx[i * 3 + 1] = uvTriangles[t + 1];
      idx[i * 3 + 2] = uvTriangles[t + 2];
    }
    geo.setAttribute('position', new THREE.BufferAttribute(uvPos, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(uvNorm, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(uvCol, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvCoords, 2));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeBoundingSphere();
    return geo;
  }

  function buildBaseIndexedGeometry(THREE, positions, normals, colors, triangles, triIndices) {
    var geo = new THREE.BufferGeometry();
    var idx = new Uint32Array(triIndices.length * 3);
    for (var i = 0; i < triIndices.length; i++) {
      var t = triIndices[i] * 3;
      idx[i * 3] = triangles[t];
      idx[i * 3 + 1] = triangles[t + 1];
      idx[i * 3 + 2] = triangles[t + 2];
    }
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeBoundingSphere();
    return geo;
  }

  function computeBoundsForTriangles(positions, triangles, triIndices) {
    var minX = Infinity, minY = Infinity, minZ = Infinity;
    var maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (var i = 0; i < triIndices.length; i++) {
      var t = triIndices[i] * 3;
      for (var c = 0; c < 3; c++) {
        var v = triangles[t + c] * 3;
        var x = positions[v], y = positions[v + 1], z = positions[v + 2];
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (z < minZ) minZ = z;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (z > maxZ) maxZ = z;
      }
    }
    return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
  }

  /**
   * Softens high-contrast black/white edgeflow texture slightly so edgeflow grid
   * lines look subtle and sculptural over GNM blue rather than heavy dark stripes.
   */
  function createSubtleEdgeflowTexture(THREE, dataUrl, maxAnisotropy) {
    var tex = new THREE.Texture();
    if ('encoding' in tex && THREE.sRGBEncoding) {
      tex.encoding = THREE.sRGBEncoding;
    } else if ('colorSpace' in tex && THREE.SRGBColorSpace) {
      tex.colorSpace = THREE.SRGBColorSpace;
    }
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = Math.min(8, maxAnisotropy || 1);

    var img = new Image();
    img.onload = function () {
      try {
        var c = document.createElement('canvas');
        c.width = img.naturalWidth || 1024;
        c.height = img.naturalHeight || 1024;
        var ctx = c.getContext('2d');
        ctx.drawImage(img, 0, 0, c.width, c.height);
        // Lift dark lines gently with translucent white overlay for crisp subtle edgeflow
        ctx.fillStyle = 'rgba(255, 255, 255, 0.44)';
        ctx.fillRect(0, 0, c.width, c.height);
        tex.image = c;
      } catch (_err) {
        tex.image = img;
      }
      tex.needsUpdate = true;
    };
    img.src = dataUrl;
    return tex;
  }

  /* --------------------------------------------------------------------------
   * Main Widget Mount
   * -------------------------------------------------------------------------- */
  function mount(container, options) {
    options = options || {};
    injectStyles();

    var THREE = options.THREE || global.THREE;
    var rawData = options.data || global.GNM_DATA;

    container.innerHTML = '';

    var panel = document.createElement('div');
    panel.className = 'gnm-sec3-panel';
    panel.setAttribute('role', 'region');
    panel.setAttribute('aria-label', 'Interactive GNM Anatomical Breakdown');

    var canvasWrap = document.createElement('div');
    canvasWrap.className = 'gnm-sec3-canvas-wrap';
    panel.appendChild(canvasWrap);

    // SVG Overlay
    var svgNS = 'http://www.w3.org/2000/svg';
    var svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('class', 'gnm-sec3-svg');
    panel.appendChild(svg);

    var leaderEls = {};
    for (var p = 0; p < PARTS_SPEC.length; p++) {
      var partId = PARTS_SPEC[p].id;
      var g = document.createElementNS(svgNS, 'g');
      g.setAttribute('class', 'gnm-sec3-leader-group');
      g.setAttribute('data-part', partId);

      var halo = document.createElementNS(svgNS, 'polyline');
      halo.setAttribute('class', 'gnm-sec3-leader-halo');

      var line = document.createElementNS(svgNS, 'polyline');
      line.setAttribute('class', 'gnm-sec3-leader-line');

      var ring = document.createElementNS(svgNS, 'circle');
      ring.setAttribute('class', 'gnm-sec3-anchor-ring');
      ring.setAttribute('r', '7.5');

      var dot = document.createElementNS(svgNS, 'circle');
      dot.setAttribute('class', 'gnm-sec3-anchor-dot');
      dot.setAttribute('r', '3.6');

      g.appendChild(halo);
      g.appendChild(line);
      g.appendChild(ring);
      g.appendChild(dot);
      svg.appendChild(g);

      leaderEls[partId] = { group: g, halo: halo, line: line, ring: ring, dot: dot };
    }

    // Top bar
    var topbar = document.createElement('div');
    topbar.className = 'gnm-sec3-topbar';

    var hintEl = document.createElement('div');
    hintEl.className = 'gnm-sec3-hint';
    hintEl.innerHTML =
      '<span class="gnm-sec3-hint-dot"></span>' +
      '<span class="gnm-sec3-hint-text">Hover inside the viewport to explore the anatomical components</span>';

    var pinBtn = document.createElement('button');
    pinBtn.type = 'button';
    pinBtn.className = 'gnm-sec3-pin-btn';
    pinBtn.setAttribute('aria-pressed', 'false');
    pinBtn.title = 'Keep sagittal cutaway open';
    pinBtn.innerHTML =
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16h14v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>' +
      '</svg><span>Pin Open</span>';

    topbar.appendChild(hintEl);
    topbar.appendChild(pinBtn);
    panel.appendChild(topbar);

    // Closed-state ambient summary
    var closedCue = document.createElement('div');
    closedCue.className = 'gnm-sec3-closed-cue';
    closedCue.innerHTML =
      '<div class="gnm-sec3-closed-eyebrow">Unified Head Topology</div>' +
      '<h3 class="gnm-sec3-closed-title">Single Mesh, Four Anatomical Subsystems</h3>' +
      '<p class="gnm-sec3-closed-desc">Hover inside the viewport to explore the anatomical components.</p>' +
      '<div class="gnm-sec3-closed-stats">' +
      '  <div class="gnm-sec3-stat-chip"><div class="gnm-sec3-stat-val">17,821</div><div class="gnm-sec3-stat-lbl">Total Vertices</div></div>' +
      '  <div class="gnm-sec3-stat-chip"><div class="gnm-sec3-stat-val">4</div><div class="gnm-sec3-stat-lbl">Articulated Joints</div></div>' +
      '  <div class="gnm-sec3-stat-chip"><div class="gnm-sec3-stat-val">253</div><div class="gnm-sec3-stat-lbl">Identity Components</div></div>' +
      '  <div class="gnm-sec3-stat-chip"><div class="gnm-sec3-stat-val">383</div><div class="gnm-sec3-stat-lbl">Expression Components</div></div>' +
      '</div>';
    panel.appendChild(closedCue);

    // 4 Interactive Callout Nodes
    var nodesWrap = document.createElement('div');
    nodesWrap.className = 'gnm-sec3-nodes';
    var nodeEls = {};

    for (var n = 0; n < PARTS_SPEC.length; n++) {
      var spec = PARTS_SPEC[n];
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-sec3-node';
      btn.setAttribute('data-part', spec.id);
      btn.innerHTML =
        '<span class="gnm-sec3-node-circle">' + spec.iconSvg + '</span>' +
        '<span class="gnm-sec3-node-name">' + spec.shortLabel + '</span>';
      nodesWrap.appendChild(btn);
      nodeEls[spec.id] = btn;
    }
    panel.appendChild(nodesWrap);

    // Right-Side Summary Card
    var cardSlot = document.createElement('div');
    cardSlot.className = 'gnm-sec3-card-slot';
    var cardInner = document.createElement('div');
    cardInner.className = 'gnm-sec3-card';
    cardSlot.appendChild(cardInner);
    panel.appendChild(cardSlot);

    container.appendChild(panel);

    if (!THREE || !rawData) {
      var statusEl = document.createElement('div');
      statusEl.className = 'gnm-sec3-status';
      statusEl.textContent = !THREE
        ? 'Missing local Three.js vendor bundle (assets/vendor/three.min.js).'
        : 'Missing GNM web data bundle (assets/model/gnm_data.js).';
      panel.appendChild(statusEl);
      return {
        destroy: function () { container.innerHTML = ''; },
        setPinned: function () {},
        setOpen: function () {},
        setActivePart: function () {},
      };
    }

    // ------------------------------------------------------------------------
    // Interaction State
    // ------------------------------------------------------------------------
    var state = {
      isHovered: false,
      isPinned: false,
      activePart: null,
      openProgress: 0,
      partWeights: { skin: 0, eyeballs: 0, teeth: 0, tongue: 0 },
      pulseTime: 1.45,
      pulseEnvelope: 1,
      pulseForced: null,
      destroyed: false,
    };

    function isOpen() {
      return state.isHovered || state.isPinned;
    }

    function renderCard(partId) {
      if (!partId) {
        cardSlot.classList.remove('is-visible');
        return;
      }
      var spec = PARTS_BY_ID[partId];
      if (!spec) return;

      var basisHtml = '';
      for (var b = 0; b < spec.bases.length; b++) {
        var row = spec.bases[b];
        basisHtml +=
          '<div class="gnm-sec3-basis-row">' +
          '  <div class="gnm-sec3-basis-top">' +
          '    <span class="gnm-sec3-basis-lbl">' + row.label + '</span>' +
          '    <span class="gnm-sec3-basis-cnt">' + row.count + '</span>' +
          '  </div>' +
          '  <div class="gnm-sec3-basis-det">' + row.detail + '</div>' +
          '</div>';
      }

      var linksHtml = '';
      for (var l = 0; l < spec.links.length; l++) {
        var lk = spec.links[l];
        var metaSpan = lk.meta ? '<span>' + lk.meta + '</span>' : '';
        linksHtml +=
          '<a class="gnm-sec3-link-btn" href="' + lk.href + '" data-sec4-target="' + lk.href + '">' +
          '  <span>' + lk.label + '</span>' +
          '  <span class="gnm-sec3-link-right">' + metaSpan + '<span aria-hidden="true">→</span></span>' +
          '</a>';
      }

      cardInner.innerHTML =
        '<div class="gnm-sec3-card-header">' +
        '  <h4 class="gnm-sec3-card-title">' + spec.name + '</h4>' +
        '  <div class="gnm-sec3-card-vbadge">' + spec.vertices + ' <span>verts</span></div>' +
        '</div>' +
        '<p class="gnm-sec3-card-summary">' + spec.summary + '</p>' +
        '<div class="gnm-sec3-basis-list">' + basisHtml + '</div>' +
        '<div class="gnm-sec3-links">' + linksHtml + '</div>';

      cardSlot.classList.add('is-visible');
    }

    function updateDomClasses() {
      var open = isOpen();
      panel.classList.toggle('is-open', open);
      pinBtn.setAttribute('aria-pressed', state.isPinned ? 'true' : 'false');
      pinBtn.querySelector('span').textContent = state.isPinned ? 'Pinned Open' : 'Pin Open';

      var hintText = hintEl.querySelector('.gnm-sec3-hint-text');
      if (!open) {
        hintText.textContent = 'Hover inside the viewport to explore the anatomical components';
      } else if (state.activePart) {
        hintText.textContent = 'Inspecting ' + PARTS_BY_ID[state.activePart].name + ' — click link to jump to basis';
      } else {
        hintText.textContent = 'Hover a component node to isolate & jump to basis';
      }

      for (var i = 0; i < PARTS_SPEC.length; i++) {
        var pid = PARTS_SPEC[i].id;
        var isAct = state.activePart === pid;
        var isDim = state.activePart !== null && !isAct;
        nodeEls[pid].classList.toggle('is-active', isAct);
        nodeEls[pid].classList.toggle('is-dimmed', isDim);
        leaderEls[pid].group.classList.toggle('is-active', isAct);
        leaderEls[pid].group.classList.toggle('is-dimmed', isDim);
      }

      renderCard(open ? state.activePart : null);
    }

    function setActivePart(partId) {
      if (state.activePart === partId) return;
      state.activePart = partId;
      updateDomClasses();
    }

    function setPinned(pinned) {
      state.isPinned = !!pinned;
      if (!state.isPinned && !state.isHovered) {
        state.activePart = null;
      }
      updateDomClasses();
    }

    panel.addEventListener('pointerenter', function (e) {
      if (e.pointerType === 'touch') return;
      state.isHovered = true;
      updateDomClasses();
    });

    panel.addEventListener('pointerleave', function (e) {
      if (e.pointerType === 'touch') return;
      state.isHovered = false;
      if (!state.isPinned) {
        state.activePart = null;
      }
      updateDomClasses();
    });

    pinBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      setPinned(!state.isPinned);
    });

    canvasWrap.addEventListener('pointerdown', function (e) {
      if (e.pointerType === 'touch') {
        setPinned(!state.isPinned);
      }
    });

    for (var ni = 0; ni < PARTS_SPEC.length; ni++) {
      (function (pid) {
        var btn = nodeEls[pid];
        btn.addEventListener('pointerenter', function () {
          state.isHovered = true;
          setActivePart(pid);
        });
        btn.addEventListener('focus', function () {
          state.isPinned = true;
          setActivePart(pid);
        });
        btn.addEventListener('click', function (e) {
          e.stopPropagation();
          state.isPinned = true;
          setActivePart(state.activePart === pid ? null : pid);
        });
      })(PARTS_SPEC[ni].id);
    }

    cardInner.addEventListener('click', function (e) {
      var anchor = e.target.closest('a[data-sec4-target]');
      if (!anchor) return;
      var hash = anchor.getAttribute('href');
      if (typeof options.onNavigate === 'function') {
        e.preventDefault();
        options.onNavigate(hash);
        return;
      }
      var targetEl = document.querySelector(hash);
      if (targetEl) {
        e.preventDefault();
        targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        if (history && history.replaceState) {
          history.replaceState(null, '', hash);
        }
      }
    });

    // ------------------------------------------------------------------------
    // Three.js Scene & Lighting Setup
    // ------------------------------------------------------------------------
    var renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    if ('outputEncoding' in renderer && THREE.sRGBEncoding) {
      renderer.outputEncoding = THREE.sRGBEncoding;
    } else if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) {
      renderer.outputColorSpace = THREE.SRGBColorSpace;
    }
    if ('toneMapping' in renderer && THREE.ACESFilmicToneMapping) {
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 0.96;
    }
    canvasWrap.appendChild(renderer.domElement);

    var scene = new THREE.Scene();
    var camera = new THREE.PerspectiveCamera(27, 16 / 9, 0.01, 50);

    // Clean 3-point studio lighting + subtle cutaway interior fill
    var hemiLight = new THREE.HemisphereLight(0xf2f7ff, 0x1d2d40, 0.52);
    scene.add(hemiLight);

    var keyLight = new THREE.DirectionalLight(0xfffdf9, 1.08);
    keyLight.position.set(1.5, 1.85, 2.3);
    scene.add(keyLight);

    var fillLight = new THREE.DirectionalLight(0xd4eaff, 0.46);
    fillLight.position.set(-2.1, 0.45, 1.5);
    scene.add(fillLight);

    var rimLight = new THREE.DirectionalLight(0xe5f4ff, 0.68);
    rimLight.position.set(-0.9, 1.55, -2.1);
    scene.add(rimLight);

    var cavityLight = new THREE.PointLight(0xe6f4ff, 0.0, 2.0, 2);
    scene.add(cavityLight);

    // ------------------------------------------------------------------------
    // Decode GNM Buffers & Build Part Geometries
    // ------------------------------------------------------------------------
    var posedVerts = evaluateSec3Vertices(rawData);
    var triangles = decodeUint16(rawData.triangles);
    var uvTriangles = decodeUint16(rawData.uvTriangles);
    var uvVertexRemap = decodeUint16(rawData.uvVertexRemap);
    var uvCoords = decodeFloat32(rawData.uvCoords);
    var vertexColorsU8 = decodeUint8(rawData.vertexColors);

    var partTris = rawData.partTriangles;
    var skinLeftTris = decodeUint16(partTris.skin_left);   // x <= 0 (viewer's left — stays intact)
    var skinRightTris = decodeUint16(partTris.skin_right); // x >= 0 (viewer's right — slides/fades away)
    var teethTris = decodeUint16(partTris.teeth);
    var eyeballsTris = decodeUint16(partTris.eyeballs);
    var tongueTris = decodeUint16(partTris.tongue);

    // Convert sRGB vertex colors (Uint8) to linear Float32 for physically accurate Three.js shading
    var numVerts = rawData.numVertices;
    var baseLinearColors = new Float32Array(numVerts * 3);
    for (var ci = 0; ci < numVerts * 3; ci++) {
      baseLinearColors[ci] = srgbByteToLinear(vertexColorsU8[ci]);
    }

    // Center posed head around bounding-box center
    var leftB = computeBoundsForTriangles(posedVerts, triangles, skinLeftTris);
    var rightB = computeBoundsForTriangles(posedVerts, triangles, skinRightTris);
    var fullMin = [
      Math.min(leftB.min[0], rightB.min[0]),
      Math.min(leftB.min[1], rightB.min[1]),
      Math.min(leftB.min[2], rightB.min[2]),
    ];
    var fullMax = [
      Math.max(leftB.max[0], rightB.max[0]),
      Math.max(leftB.max[1], rightB.max[1]),
      Math.max(leftB.max[2], rightB.max[2]),
    ];
    var centerX = 0.5 * (fullMin[0] + fullMax[0]);
    var centerY = 0.5 * (fullMin[1] + fullMax[1]);
    var centerZ = 0.5 * (fullMin[2] + fullMax[2]);
    var headHeight = fullMax[1] - fullMin[1];
    var headRadius = Math.max(headHeight * 0.5, 0.05);

    var centeredVerts = new Float32Array(posedVerts.length);
    for (var vi = 0; vi < posedVerts.length; vi += 3) {
      centeredVerts[vi] = posedVerts[vi] - centerX;
      centeredVerts[vi + 1] = posedVerts[vi + 1] - centerY;
      centeredVerts[vi + 2] = posedVerts[vi + 2] - centerZ;
    }

    // Compute seamless welded normals across ALL skin triangles (skin_left + skin_right)
    // so closed sagittal seam is 100% invisible!
    var allSkinTris = new Uint16Array(skinLeftTris.length + skinRightTris.length);
    allSkinTris.set(skinLeftTris, 0);
    allSkinTris.set(skinRightTris, skinLeftTris.length);
    var skinWeldedNormals = computeSmoothVertexNormals(centeredVerts, triangles, allSkinTris);

    // Independent smooth normals for internal organs
    var eyeballsNormals = computeSmoothVertexNormals(centeredVerts, triangles, eyeballsTris);
    var teethNormals = computeSmoothVertexNormals(centeredVerts, triangles, teethTris);
    var tongueNormals = computeSmoothVertexNormals(centeredVerts, triangles, tongueTris);

    // Expand welded buffers to UV-seam-clean buffers (18437 vertices) via uvVertexRemap
    var numUvVerts = rawData.numUvVertices;
    var uvPos = new Float32Array(numUvVerts * 3);
    var uvNorm = new Float32Array(numUvVerts * 3);
    var uvCol = new Float32Array(numUvVerts * 3);
    for (var ui = 0; ui < numUvVerts; ui++) {
      var src = uvVertexRemap[ui] * 3;
      var dst = ui * 3;
      uvPos[dst] = centeredVerts[src];
      uvPos[dst + 1] = centeredVerts[src + 1];
      uvPos[dst + 2] = centeredVerts[src + 2];
      uvNorm[dst] = skinWeldedNormals[src];
      uvNorm[dst + 1] = skinWeldedNormals[src + 1];
      uvNorm[dst + 2] = skinWeldedNormals[src + 2];
      uvCol[dst] = baseLinearColors[src];
      uvCol[dst + 1] = baseLinearColors[src + 1];
      uvCol[dst + 2] = baseLinearColors[src + 2];
    }

    // Subtle edgeflow texture for skin only (map: null on internal parts)
    var edgeflowTex = rawData.edgeflowTextureDataUrl
      ? createSubtleEdgeflowTexture(THREE, rawData.edgeflowTextureDataUrl, renderer.capabilities.getMaxAnisotropy())
      : null;

    // Materials
    var skinIntactMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTex,
      roughness: 0.56,
      metalness: 0.03,
      side: THREE.FrontSide,
    });

    var skinInteriorMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x19476f).convertSRGBToLinear(),
      roughness: 0.92,
      metalness: 0.02,
      side: THREE.BackSide,
    });

    var skinCutMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTex,
      roughness: 0.56,
      metalness: 0.03,
      side: THREE.FrontSide,
      transparent: false,
      opacity: 1.0,
    });

    var eyeballsMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.24,
      metalness: 0.05,
      side: THREE.FrontSide,
    });

    var teethMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.34,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });

    var tongueMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.48,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });

    // Geometries & Scene Graph
    var rootGroup = new THREE.Group();
    scene.add(rootGroup);

    var skinLeftGeo = buildUvIndexedGeometry(THREE, uvPos, uvNorm, uvCol, uvCoords, uvTriangles, skinLeftTris);
    var skinRightGeo = buildUvIndexedGeometry(THREE, uvPos, uvNorm, uvCol, uvCoords, uvTriangles, skinRightTris);
    var eyeballsGeo = buildBaseIndexedGeometry(THREE, centeredVerts, eyeballsNormals, baseLinearColors, triangles, eyeballsTris);
    var teethGeo = buildBaseIndexedGeometry(THREE, centeredVerts, teethNormals, baseLinearColors, triangles, teethTris);
    var tongueGeo = buildBaseIndexedGeometry(THREE, centeredVerts, tongueNormals, baseLinearColors, triangles, tongueTris);

    var skinIntactGroup = new THREE.Group();
    var skinIntactOuterMesh = new THREE.Mesh(skinLeftGeo, skinIntactMat);
    var skinIntactInnerMesh = new THREE.Mesh(skinLeftGeo, skinInteriorMat);
    skinIntactOuterMesh.userData.partId = 'skin';
    skinIntactInnerMesh.userData.partId = 'skin';
    skinIntactGroup.add(skinIntactOuterMesh);
    skinIntactGroup.add(skinIntactInnerMesh);

    var skinCutGroup = new THREE.Group();
    var skinCutMesh = new THREE.Mesh(skinRightGeo, skinCutMat);
    skinCutMesh.renderOrder = 4;
    skinCutGroup.add(skinCutMesh);

    var eyeballsGroup = new THREE.Group();
    var eyeballsMesh = new THREE.Mesh(eyeballsGeo, eyeballsMat);
    eyeballsMesh.userData.partId = 'eyeballs';
    eyeballsGroup.add(eyeballsMesh);

    var teethGroup = new THREE.Group();
    var teethMesh = new THREE.Mesh(teethGeo, teethMat);
    teethMesh.userData.partId = 'teeth';
    teethGroup.add(teethMesh);

    var tongueGroup = new THREE.Group();
    var tongueMesh = new THREE.Mesh(tongueGeo, tongueMat);
    tongueMesh.userData.partId = 'tongue';
    tongueGroup.add(tongueMesh);

    rootGroup.add(skinIntactGroup);
    rootGroup.add(skinCutGroup);
    rootGroup.add(eyeballsGroup);
    rootGroup.add(teethGroup);
    rootGroup.add(tongueGroup);

    var partGroups = {
      skin: skinIntactGroup,
      eyeballs: eyeballsGroup,
      teeth: teethGroup,
      tongue: tongueGroup,
    };

    var partMaterials = {
      skin: [skinIntactMat, skinInteriorMat],
      eyeballs: [eyeballsMat],
      teeth: [teethMat],
      tongue: [tongueMat],
    };

    var baseMaterialColors = {
      skin: [skinIntactMat.color.clone(), skinInteriorMat.color.clone()],
      eyeballs: [eyeballsMat.color.clone()],
      teeth: [teethMat.color.clone()],
      tongue: [tongueMat.color.clone()],
    };

    // ------------------------------------------------------------------------
    // 3D Anchor Points (using verified sec3Preset.anchors shifted to head center)
    // ------------------------------------------------------------------------
    function makeAnchor(rawAnchor, fallbackVec) {
      if (rawAnchor && rawAnchor.length === 3) {
        return new THREE.Vector3(
          rawAnchor[0] - centerX,
          rawAnchor[1] - centerY,
          rawAnchor[2] - centerZ
        );
      }
      return fallbackVec;
    }

    var presetAnchors = (rawData.sec3Preset && rawData.sec3Preset.anchors) || {};
    var eyeB = computeBoundsForTriangles(centeredVerts, triangles, eyeballsTris);
    var teethB = computeBoundsForTriangles(centeredVerts, triangles, teethTris);
    var tongueB = computeBoundsForTriangles(centeredVerts, triangles, tongueTris);

    // Anchor each callout cleanly on the visible exposed surface of its part
    var partAnchors = {
      skin: makeAnchor(
        presetAnchors.skin,
        new THREE.Vector3(-0.008, headRadius * 0.62, headRadius * 0.42)
      ),
      eyeballs: makeAnchor(
        presetAnchors.eyeballs,
        new THREE.Vector3(eyeB.max[0] - 0.008, 0.5 * (eyeB.min[1] + eyeB.max[1]), eyeB.max[2] - 0.006)
      ),
      // Place Teeth & Gums anchor cleanly on the exposed right (+X) dental arch
      teeth: new THREE.Vector3(
        teethB.max[0] - (teethB.max[0] - teethB.min[0]) * 0.14,
        teethB.min[1] + (teethB.max[1] - teethB.min[1]) * 0.68,
        teethB.min[2] + (teethB.max[2] - teethB.min[2]) * 0.66
      ),
      tongue: makeAnchor(
        presetAnchors.tongue,
        new THREE.Vector3(tongueB.max[0] - 0.005, 0.5 * (tongueB.min[1] + tongueB.max[1]), tongueB.max[2] - 0.004)
      ),
    };
    // Slight nudge on skin anchor onto the crisp outer blue forehead edgeflow
    partAnchors.skin.x -= headRadius * 0.04;

    // Outward showcase slide vectors per part (in head-scaled units)
    var partSlideOffsets = {
      skin: new THREE.Vector3(-0.22 * headRadius, 0.0, -0.02 * headRadius),
      eyeballs: new THREE.Vector3(0.52 * headRadius, 0.02 * headRadius, 0.18 * headRadius),
      teeth: new THREE.Vector3(0.48 * headRadius, -0.01 * headRadius, 0.16 * headRadius),
      tongue: new THREE.Vector3(0.46 * headRadius, -0.04 * headRadius, 0.22 * headRadius),
    };

    cavityLight.position.set(headRadius * 1.15, headRadius * 0.12, headRadius * 0.85);
    cavityLight.distance = headRadius * 6.0;

    // ------------------------------------------------------------------------
    // Camera Framing & Resize
    // ------------------------------------------------------------------------
    var panelW = 1000;
    var panelH = 560;
    var baseCamDist = headRadius * 5.0;
    var lookTarget = new THREE.Vector3(0, 0, 0);

    function updateCamera(openT) {
      var aspect = panelW / Math.max(panelH, 1);
      camera.aspect = aspect;

      // Slight right-side angle (~28° closed -> ~33° open) looking directly into sagittal plane
      var yawDeg = 28.0 + 5.5 * openT;
      var pitchDeg = 5.0;
      var yaw = (yawDeg * Math.PI) / 180;
      var pitch = (pitchDeg * Math.PI) / 180;

      // Position head slightly left of center (~30-34% from left on desktop)
      var isNarrow = panelW < 740;
      var horizShift = isNarrow ? headRadius * 0.26 : headRadius * 0.64;
      var vertShift = isNarrow ? -headRadius * 0.20 : 0.0;

      var dist = isNarrow ? baseCamDist * 1.15 : baseCamDist * (aspect < 1.55 ? 1.07 : 1.0);
      var camX = Math.sin(yaw) * Math.cos(pitch) * dist;
      var camY = Math.sin(pitch) * dist;
      var camZ = Math.cos(yaw) * Math.cos(pitch) * dist;

      var rightX = Math.cos(yaw);
      var rightZ = -Math.sin(yaw);

      lookTarget.set(rightX * horizShift, vertShift, rightZ * horizShift);
      camera.position.set(camX + lookTarget.x, camY + lookTarget.y, camZ + lookTarget.z);
      camera.lookAt(lookTarget);
      camera.updateProjectionMatrix();
    }

    function handleResize() {
      var rect = panel.getBoundingClientRect();
      panelW = Math.max(rect.width, 320);
      panelH = Math.max(rect.height, 320);
      renderer.setSize(panelW, panelH, false);
      svg.setAttribute('viewBox', '0 0 ' + panelW + ' ' + panelH);
      updateCamera(state.openProgress);
    }

    var resizeObserver = null;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(handleResize);
      resizeObserver.observe(panel);
    } else {
      window.addEventListener('resize', handleResize);
    }
    handleResize();

    // ------------------------------------------------------------------------
    // Optional 3D Mesh Raycast Hover when Open
    // ------------------------------------------------------------------------
    var raycaster = new THREE.Raycaster();
    var pointerNDC = new THREE.Vector2();
    var pickableMeshes = [eyeballsMesh, teethMesh, tongueMesh, skinIntactOuterMesh, skinIntactInnerMesh];

    canvasWrap.addEventListener('pointermove', function (e) {
      if (e.pointerType === 'touch' || !isOpen() || state.openProgress < 0.45) return;
      var rect = canvasWrap.getBoundingClientRect();
      pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNDC, camera);
      var hits = raycaster.intersectObjects(pickableMeshes, false);
      if (hits.length > 0 && hits[0].object.userData.partId) {
        setActivePart(hits[0].object.userData.partId);
      }
    });

    // ------------------------------------------------------------------------
    // SVG Leader Line Projection & Staggered Draw Animation
    // ------------------------------------------------------------------------
    var tmpProj = new THREE.Vector3();
    var emissiveHighlight = new THREE.Color(0x329ced).convertSRGBToLinear();
    var dimColor = new THREE.Color(0x2d3a4b).convertSRGBToLinear();

    function smoothstep(edge0, edge1, x) {
      var t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
      return t * t * (3 - 2 * t);
    }

    function updateLeaders(openT) {
      var panelRect = panel.getBoundingClientRect();

      for (var i = 0; i < PARTS_SPEC.length; i++) {
        var pid = PARTS_SPEC[i].id;
        var els = leaderEls[pid];
        var staggerStart = 0.08 + i * 0.06;
        var lineT = smoothstep(staggerStart, Math.min(0.95, staggerStart + 0.52), openT);

        if (lineT <= 0.005) {
          els.group.style.opacity = '0';
          continue;
        }
        els.group.style.opacity = String(Math.min(1, lineT * 1.4));

        // Project live 3D anchor point (including component showcase translation!)
        tmpProj.copy(partAnchors[pid]).add(partGroups[pid].position);
        tmpProj.project(camera);

        var ax = (tmpProj.x * 0.5 + 0.5) * panelW;
        var ay = (-tmpProj.y * 0.5 + 0.5) * panelH;

        var circleEl = nodeEls[pid].querySelector('.gnm-sec3-node-circle');
        var cRect = circleEl.getBoundingClientRect();
        var nx = cRect.left - panelRect.left - 3;
        var ny = cRect.top - panelRect.top + cRect.height * 0.5;

        // Clean 45-degree elbow geometry: (ax, ay) -> (kx, ny) -> (nx, ny)
        var dy = Math.abs(ny - ay);
        var desiredKnee = ax + Math.max(22, Math.min(dy * 0.72, (nx - ax) * 0.52));
        var kx = Math.max(ax + 12, Math.min(nx - 18, desiredKnee));
        if (nx <= ax + 24) {
          kx = 0.5 * (ax + nx);
        }

        var pts = ax.toFixed(1) + ',' + ay.toFixed(1) + ' ' +
                  kx.toFixed(1) + ',' + ny.toFixed(1) + ' ' +
                  nx.toFixed(1) + ',' + ny.toFixed(1);

        els.halo.setAttribute('points', pts);
        els.line.setAttribute('points', pts);

        var seg1 = Math.hypot(kx - ax, ny - ay);
        var seg2 = Math.hypot(nx - kx, 0);
        var totalLen = Math.max(1, seg1 + seg2);
        var dashOffset = totalLen * (1 - lineT);

        els.line.style.strokeDasharray = totalLen.toFixed(1);
        els.line.style.strokeDashoffset = dashOffset.toFixed(1);
        els.halo.style.strokeDasharray = totalLen.toFixed(1);
        els.halo.style.strokeDashoffset = dashOffset.toFixed(1);

        els.dot.setAttribute('cx', ax.toFixed(1));
        els.dot.setAttribute('cy', ay.toFixed(1));
        els.ring.setAttribute('cx', ax.toFixed(1));
        els.ring.setAttribute('cy', ay.toFixed(1));
        var isAct = state.activePart === pid;
        els.dot.setAttribute('r', isAct ? '4.5' : '3.4');
        els.ring.setAttribute('r', isAct ? '9.5' : '6.8');
      }
    }

    function evalIdleDoubleJiggle(tSec) {
      var PERIOD = 2.0;
      var ACTIVE = 0.90;
      var tMod = ((tSec % PERIOD) + PERIOD) % PERIOD;
      if (tMod >= ACTIVE) return 0.0;
      var u = tMod / ACTIVE;
      // Gentle slow opening creep (u^1.62) accelerating into two crisp micro open-close pulses
      var w = Math.pow(u, 1.62);
      var s = Math.sin(2.0 * Math.PI * w);
      var ampDecay = 1.0 - 0.30 * w;
      return Math.min(1.0, (s * s * ampDecay) / 0.9293);
    }

    // ------------------------------------------------------------------------
    // Animation Loop (60 FPS smooth exponential damping)
    // ------------------------------------------------------------------------
    var lastTime = performance.now();
    var rafId = 0;

    function renderFrame(dt) {
      var openTarget = isOpen() ? 1 : 0;
      var kOpen = 1 - Math.exp(-8.5 * dt);
      state.openProgress += (openTarget - state.openProgress) * kOpen;
      if (Math.abs(openTarget - state.openProgress) < 0.0008) {
        state.openProgress = openTarget;
      }

      var t = state.openProgress;
      var easedT = t * t * (3 - 2 * t);

      // Idle double-jiggle sagittal pulse (2.0s period: 0.90s subtle double-jiggle + 1.10s flush rest)
      var pulseTarget = isOpen() ? 0 : 1;
      state.pulseEnvelope += (pulseTarget - state.pulseEnvelope) * (1 - Math.exp(-10.0 * dt));
      if (!isOpen()) {
        state.pulseTime += dt;
      }
      var rawPulse = evalIdleDoubleJiggle(state.pulseTime);
      var pulseVal = state.pulseForced !== null
        ? state.pulseForced
        : rawPulse * state.pulseEnvelope * (1 - easedT);

      // 1. Sagittal right skin half smooth slide + fade (plus subtle ~4-5mm idle double-jiggle)
      var slideDist = headRadius * (0.62 * easedT + 0.040 * pulseVal);
      skinCutGroup.position.set(slideDist, 0, headRadius * (0.08 * easedT + 0.004 * pulseVal));
      skinCutGroup.rotation.y = 0.14 * easedT + 0.009 * pulseVal;

      var cutAlpha = 1 - smoothstep(0.04, 0.72, t);
      if (cutAlpha >= 0.995) {
        skinCutMesh.visible = true;
        if (skinCutMat.transparent) {
          skinCutMat.transparent = false;
          skinCutMat.depthWrite = true;
          skinCutMat.needsUpdate = true;
        }
        skinCutMat.opacity = 1.0;
      } else if (cutAlpha <= 0.01) {
        skinCutMesh.visible = false;
      } else {
        skinCutMesh.visible = true;
        if (!skinCutMat.transparent) {
          skinCutMat.transparent = true;
          skinCutMat.depthWrite = false;
          skinCutMat.needsUpdate = true;
        }
        skinCutMat.opacity = cutAlpha;
      }

      cavityLight.intensity = 0.42 * easedT + 0.08 * pulseVal;

      // 2. Per-part hover showcase slide-out & highlight/dimming
      var kPart = 1 - Math.exp(-10.5 * dt);
      var anyActive = 0;
      for (var i = 0; i < PARTS_SPEC.length; i++) {
        var pid = PARTS_SPEC[i].id;
        var targetW = (isOpen() && state.activePart === pid) ? 1 : 0;
        state.partWeights[pid] += (targetW - state.partWeights[pid]) * kPart;
        if (Math.abs(targetW - state.partWeights[pid]) < 0.0008) {
          state.partWeights[pid] = targetW;
        }
        if (state.partWeights[pid] > anyActive) anyActive = state.partWeights[pid];
      }

      for (var j = 0; j < PARTS_SPEC.length; j++) {
        var id = PARTS_SPEC[j].id;
        var w = state.partWeights[id];
        var slideScale = w * easedT;
        var off = partSlideOffsets[id];
        partGroups[id].position.set(off.x * slideScale, off.y * slideScale, off.z * slideScale);

        var dimAmount = Math.max(0, anyActive - w);
        var mats = partMaterials[id];
        var bases = baseMaterialColors[id];
        for (var m = 0; m < mats.length; m++) {
          var mat = mats[m];
          var baseCol = bases[m];
          mat.color.copy(baseCol).lerp(dimColor, dimAmount * 0.58);
          if (m === 0) {
            mat.emissive.copy(emissiveHighlight);
            mat.emissiveIntensity = 0.22 * w;
          } else {
            mat.emissiveIntensity = 0.08 * w;
          }
        }
      }

      // 3. Camera & render
      updateCamera(easedT);
      renderer.render(scene, camera);

      // 4. Live SVG callout projection
      updateLeaders(t);
    }

    function animate(now) {
      if (state.destroyed) return;
      rafId = requestAnimationFrame(animate);
      var dt = Math.min(0.05, Math.max(0.001, (now - lastTime) * 0.001));
      lastTime = now;
      renderFrame(dt);
    }

    updateDomClasses();
    rafId = requestAnimationFrame(animate);

    return {
      destroy: function () {
        state.destroyed = true;
        cancelAnimationFrame(rafId);
        if (resizeObserver) resizeObserver.disconnect();
        else window.removeEventListener('resize', handleResize);
        renderer.dispose();
        container.innerHTML = '';
      },
      setPinned: setPinned,
      setOpen: function (open) {
        state.isHovered = !!open;
        if (!open) {
          state.isPinned = false;
          state.activePart = null;
        }
        updateDomClasses();
      },
      setActivePart: function (pid) {
        if (pid) state.isPinned = true;
        setActivePart(pid || null);
      },
      _snapForTest: function (opts) {
        opts = opts || {};
        if (typeof opts.open === 'boolean') {
          state.isPinned = opts.open;
          state.isHovered = opts.open;
          state.openProgress = opts.open ? 1 : 0;
        }
        if ('activePart' in opts) {
          state.activePart = opts.activePart;
          for (var k in state.partWeights) {
            state.partWeights[k] = k === opts.activePart ? 1 : 0;
          }
        }
        if ('pulsePeak' in opts) {
          state.pulseForced = typeof opts.pulsePeak === 'number'
            ? opts.pulsePeak
            : (opts.pulsePeak ? 1.0 : 0.0);
        }
        updateDomClasses();
        renderFrame(0.016);
      },
    };
  }

  global.GNMSec3Widget = {
    mount: mount,
    PARTS_SPEC: PARTS_SPEC,
  };
})(typeof window !== 'undefined' ? window : this);
