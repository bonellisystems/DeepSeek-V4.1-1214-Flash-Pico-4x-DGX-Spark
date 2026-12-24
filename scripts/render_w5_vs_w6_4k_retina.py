#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Comparison Card (1280x720 logical @ 3x = 3840x2160):
DeepSeek-V4.1-Flash-1214 Wave 5 (5b4b673) vs Wave 6 (6f46f96 Native + Opt-in Turbo) on 4x NVIDIA DGX Spark."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-w5-vs-w6-4x-spark-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-w5-vs-w6-4x-spark-4k-retina.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1280, initial-scale=1.0" />
<title>Bonelli Systems — DeepSeek-V4.1-1214 Wave 5 vs Wave 6 (4× DGX Spark) 4K Retina Card</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #020812;
    --card: #07101E;
    --card-2: #0B1628;
    --gold: #E7CA70;
    --gold-bright: #F4DD94;
    --gold-dim: rgba(231, 202, 112, 0.32);
    --gold-soft: rgba(231, 202, 112, 0.10);
    --ice: #6EC1E2;
    --ice-bright: #99D9F2;
    --ice-dim: rgba(110, 193, 226, 0.32);
    --ice-soft: rgba(110, 193, 226, 0.10);
    --ink: #F4F6F9;
    --ink-2: #C2CEDE;
    --ink-3: #8394AB;
    --rule: rgba(255, 255, 255, 0.12);
    --rule-gold: rgba(231, 202, 112, 0.42);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background:
      radial-gradient(680px 340px at 14% 0%, rgba(110, 193, 226, 0.12), transparent 62%),
      radial-gradient(660px 340px at 86% 100%, rgba(231, 202, 112, 0.11), transparent 62%),
      var(--bg);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }

  .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }

  .wrap {
    width: 1280px;
    height: 720px;
    padding: 15px 20px 11px 20px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  /* HEADER */
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 8px;
    border-bottom: 1.5px solid var(--rule-gold);
  }

  .hdr-l {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }

  .brand-lockup {
    display: flex;
    align-items: center;
    gap: 9px;
    padding-right: 12px;
    border-right: 1px solid var(--rule);
    flex-shrink: 0;
  }

  .brand-txt {
    display: flex;
    flex-direction: column;
    line-height: 1;
  }
  .brand-name {
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: var(--ink);
  }
  .brand-sub {
    font-size: 7.5px;
    font-weight: 700;
    letter-spacing: 0.34em;
    color: var(--gold);
    margin-top: 3px;
  }

  .title-block {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }

  .title-row {
    display: flex;
    align-items: center;
    gap: 9px;
  }

  .hdr-title {
    font-size: 18.8px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
    white-space: nowrap;
  }
  .hdr-title .i { color: var(--ice-bright); }
  .hdr-title .g { color: var(--gold); }
  .hdr-title .m { color: var(--ink-3); font-weight: 600; font-size: 14px; margin: 0 2px; }

  .eng-pill {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.06em;
    padding: 3px 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--gold), var(--gold-bright));
    color: #020812;
    white-space: nowrap;
  }

  .hdr-sub {
    font-size: 9.6px;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .hdr-pills {
    display: flex;
    gap: 7px;
    flex-shrink: 0;
  }

  .hpill {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 7px;
    padding: 4.5px 9px;
    text-align: right;
  }
  .hpill.gold { border-color: var(--gold-dim); background: rgba(231, 202, 112, 0.08); }
  .hpill.ice  { border-color: var(--ice-dim); background: rgba(110, 193, 226, 0.08); }

  .hpill-v {
    font-size: 11px;
    font-weight: 800;
    color: var(--ink);
    line-height: 1.15;
    white-space: nowrap;
  }
  .hpill.gold .hpill-v { color: var(--gold); }
  .hpill.ice  .hpill-v { color: var(--ice-bright); }
  .hpill-l {
    font-size: 7.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: var(--ink-3);
    margin-top: 2px;
    white-space: nowrap;
  }

  /* TOP 4 KPI STRIP */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }

  .kpi {
    background: linear-gradient(180deg, rgba(11, 22, 40, 0.96), rgba(7, 16, 30, 0.96));
    border: 1px solid var(--rule);
    border-top: 2.5px solid var(--gold);
    border-radius: 9px;
    padding: 8px 11px 7px 11px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }
  .kpi.ice { border-top-color: var(--ice); }

  .kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }

  .kpi-title {
    font-size: 8.9px;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .badge {
    font-size: 8.2px;
    font-weight: 800;
    letter-spacing: 0.03em;
    padding: 1.8px 5.5px;
    border-radius: 5px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .kpi.ice .badge {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }

  .kpi-val {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.08;
    white-space: nowrap;
  }
  .v-ice  { color: var(--ice-bright); }
  .v-gold { color: var(--gold); }
  .v-vs   { font-size: 12.5px; font-weight: 600; color: var(--ink-3); margin: 0 3px; }
  .kpi-unit {
    font-size: 10.5px;
    font-weight: 700;
    color: var(--ink-2);
    letter-spacing: 0;
    margin-left: 4px;
  }

  .kpi-sub {
    font-size: 9.0px;
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* 3-COLUMN BODY */
  .body-grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1.06fr 1.15fr 0.96fr;
    gap: 11px;
    min-height: 0;
  }

  .panel {
    background: linear-gradient(180deg, rgba(8, 17, 32, 0.96), rgba(4, 11, 22, 0.98));
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 10px 12px 9px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 0;
    min-width: 0;
  }

  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 5.5px;
    border-bottom: 1px solid var(--rule-gold);
    margin-bottom: 6px;
    gap: 6px;
  }

  .panel-title {
    font-size: 10.8px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }

  .dot-gold {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--gold); display: inline-block; flex-shrink: 0;
  }
  .dot-ice {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--ice); display: inline-block; flex-shrink: 0;
  }

  .panel-sub {
    font-size: 9.0px;
    font-weight: 600;
    color: var(--ink-3);
    white-space: nowrap;
  }

  /* COMPARISON TABLES (LEFT) */
  table.cmp {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 5px;
  }
  table.cmp th {
    font-size: 8.2px;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: var(--ink-3);
    text-transform: uppercase;
    text-align: right;
    padding: 0 3.5px 3.5px 3.5px;
    border-bottom: 1px solid var(--rule);
    white-space: nowrap;
  }
  table.cmp th:first-child { text-align: left; padding-left: 2px; }
  table.cmp th.ci { color: var(--ice-bright); }
  table.cmp th.cg { color: var(--gold); }
  table.cmp td {
    font-size: 9.8px;
    font-weight: 600;
    text-align: right;
    padding: 4.1px 3.5px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.055);
    color: var(--ink-2);
    white-space: nowrap;
  }
  table.cmp td:first-child { text-align: left; padding-left: 2px; color: var(--ink); font-weight: 700; }
  table.cmp td.ci { color: var(--ice-bright); font-weight: 800; }
  table.cmp td.cg { color: var(--gold); font-weight: 800; }
  table.cmp td.rat { font-size: 9.2px; font-weight: 800; color: var(--ink); }
  table.cmp tr.row-hi-gold {
    background: rgba(231, 202, 112, 0.11);
  }
  table.cmp tr.row-hi-gold td { color: var(--ink); }
  table.cmp tr.row-hi-gold td.rat { color: var(--gold); }

  /* SUBSECTION LABELS */
  .sub-lbl {
    font-size: 8.6px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 4px 0 4px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    white-space: nowrap;
  }
  .sub-lbl.ice { color: var(--ice-bright); }
  .sub-lbl span.mini { color: var(--ink-3); font-weight: 600; letter-spacing: 0.03em; text-transform: none; }

  /* SOLO C=1 DUAL 5-WORKLOADS */
  .solo-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
  }
  .solo-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 3px;
    text-align: center;
  }
  .solo-k { font-size: 8.2px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); }
  .solo-i { font-size: 11.8px; font-weight: 700; color: var(--ice-bright); line-height: 1.15; margin-top: 2px; }
  .solo-g { font-size: 13px; font-weight: 800; color: var(--gold); line-height: 1.15; margin-top: 1px; }
  .solo-r { font-size: 7.4px; font-weight: 700; color: var(--ink-3); margin-top: 2px; white-space: nowrap; }

  /* ROOFLINE STRIP (LEFT BOTTOM) */
  .roof-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 5.5px;
    margin-top: 5px;
  }
  .roof-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 6px;
  }
  .roof-box.ice  { border-color: var(--ice-dim); }
  .roof-box.gold { border-color: var(--gold-dim); }
  .roof-k { font-size: 7.5px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); white-space: nowrap; }
  .roof-v { font-size: 11.0px; font-weight: 800; color: var(--ink); margin-top: 1.5px; white-space: nowrap; }
  .roof-v .i { color: var(--ice-bright); }
  .roof-v .g { color: var(--gold); }
  .roof-s { font-size: 7.7px; color: var(--ink-2); margin-top: 1px; white-space: nowrap; }

  /* CENTER: PAIRED INTELLIGENCE BARS */
  .legend-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 5px;
    padding: 3.5px 8px;
    margin-bottom: 5px;
    font-size: 8.3px;
    font-weight: 700;
    color: var(--ink-2);
  }
  .leg-item { display: flex; align-items: center; gap: 5px; white-space: nowrap; }
  .swatch-g { width: 11px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #C7A243, #F7E5A8); display: inline-block; }
  .swatch-i { width: 11px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #3B8FB5, #B4E6F9); display: inline-block; }

  .bars-wrap {
    display: flex;
    flex-direction: column;
    gap: 0;
    flex: 1;
    justify-content: space-between;
    padding: 4px 0 6px 0;
  }

  .dpbar {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .dpbar-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }
  .dpbar-l {
    display: flex;
    align-items: center;
    gap: 5.5px;
    min-width: 0;
  }
  .dpbar-name {
    font-size: 10.8px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }
  .dtag {
    font-size: 7.8px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
  }
  .dtag.tie {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }
  .dnote {
    font-size: 8.3px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .dpbar-r {
    display: flex;
    align-items: baseline;
    gap: 4.5px;
    flex-shrink: 0;
    white-space: nowrap;
  }
  .sc-g { font-size: 11.2px; font-weight: 800; color: var(--gold); }
  .sc-sep { font-size: 8.8px; color: var(--ink-3); }
  .sc-i { font-size: 10.8px; font-weight: 800; color: var(--ice-bright); }

  .dual-tracks {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .pbar-track {
    height: 5.5px;
    width: 100%;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
  }
  .pbar-fill-gold {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C7A243, #E7CA70, #F7E5A8);
  }
  .pbar-fill-ice {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3B8FB5, #6EC1E2, #B4E6F9);
  }

  /* FRONTIER v2 CALLOUT STRIP */
  .v2-strip {
    background: linear-gradient(90deg, rgba(231,202,112,0.12), rgba(110,193,226,0.09));
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5.5px 8px;
    font-size: 8.3px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.44;
    margin: 5px 0 6px 0;
    white-space: nowrap;
  }
  .v2-strip .vk { color: var(--gold); font-weight: 800; }
  .v2-strip .vi { color: var(--ice-bright); font-weight: 800; }

  /* MODE 4-TILE STRIP */
  .mode-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .mode-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 4px;
    text-align: center;
  }
  .mode-box.gold { border-color: var(--gold-dim); }
  .mode-box.ice  { border-color: var(--ice-dim); }
  .mode-k { font-size: 7.8px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); white-space: nowrap; }
  .mode-v { font-size: 13.5px; font-weight: 800; color: var(--gold); margin: 1.5px 0; white-space: nowrap; }
  .mode-box.ice .mode-v { color: var(--ice-bright); }
  .mode-s { font-size: 7.6px; color: var(--ink-2); white-space: nowrap; }

  /* RIGHT: 2x2 VERDICT TILES */
  .win-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6.5px;
    margin-bottom: 5.5px;
  }
  .win-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--gold);
    border-radius: 7px;
    padding: 6px 7px;
  }
  .win-box.ice { border-left-color: var(--ice); }
  .win-t { font-size: 7.9px; font-weight: 800; letter-spacing: 0.04em; color: var(--ink-2); white-space: nowrap; }
  .win-m { font-size: 12.2px; font-weight: 800; color: var(--gold); margin: 2px 0; white-space: nowrap; }
  .win-box.ice .win-m { color: var(--ice-bright); }
  .win-d { font-size: 8.1px; color: var(--ink-2); line-height: 1.28; }

  /* VERIFICATION & ARCHITECTURE TABLE (RIGHT) */
  .gate-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-bottom: 6px;
  }
  .gate-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 5px;
    padding: 4.8px 7px;
    gap: 5px;
  }
  .gate-k { font-size: 8.8px; font-weight: 600; color: var(--ink-2); white-space: nowrap; }
  .gate-v { font-size: 8.4px; font-weight: 800; white-space: nowrap; }
  .gate-v .i { color: var(--ice-bright); }
  .gate-v .g { color: var(--gold); }
  .gate-v .s { color: var(--ink-3); font-weight: 600; margin: 0 2.5px; }

  .plat-note {
    font-size: 8.7px;
    color: var(--ink-2);
    line-height: 1.38;
    padding: 5.5px 8px;
    border-left: 2.5px solid var(--gold);
    background: rgba(231, 202, 112, 0.06);
    border-radius: 0 5px 5px 0;
    margin-bottom: 5.5px;
  }
  .plat-note .i { color: var(--ice-bright); font-weight: 800; }
  .plat-note .g { color: var(--gold); font-weight: 800; }

  /* BOTTOM 4 BADGES */
  .bot-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .bbadge {
    background: var(--card-2);
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5px 3px;
    text-align: center;
  }
  .bbadge.ice { border-color: var(--ice-dim); }
  .bb-v { font-size: 11.4px; font-weight: 800; color: var(--gold); white-space: nowrap; }
  .bbadge.ice .bb-v { color: var(--ice-bright); }
  .bb-l { font-size: 7.2px; font-weight: 700; color: var(--ink-2); margin-top: 1.5px; white-space: nowrap; }

  /* FOOTER */
  .ftr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 4px;
    border-top: 1px solid var(--rule);
    font-size: 9.0px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .ftr strong { color: var(--ink-2); font-weight: 700; }
  .ftr .g { color: var(--gold); font-weight: 700; }
</style>
</head>
<body>
<div class="wrap">

  <!-- HEADER -->
  <header class="hdr">
    <div class="hdr-l">
      <div class="brand-lockup">
        <svg width="34" height="34" viewBox="0 0 64 64" fill="none">
          <polygon points="32,4 56,18 56,46 32,60 8,46 8,18" stroke="#E7CA70" stroke-width="3.6" fill="none"/>
          <polygon points="32,14 48,23 48,41 32,50 16,41 16,23" stroke="#E7CA70" stroke-width="2.6" fill="none"/>
          <polyline points="20,25 32,32 44,25" stroke="#E7CA70" stroke-width="2.8" fill="none"/>
          <line x1="32" y1="32" x2="32" y2="50" stroke="#E7CA70" stroke-width="2.8"/>
        </svg>
        <div class="brand-txt">
          <span class="brand-name">BONELLI</span>
          <span class="brand-sub">SYSTEMS</span>
        </div>
      </div>
      <div class="title-block">
        <div class="title-row">
          <div class="hdr-title"><span class="g">DEEPSEEK-V4.1-1214</span> <span class="m">·</span> <span class="i">WAVE 5</span> <span class="m">vs</span> <span class="g">WAVE 6</span></div>
          <span class="eng-pill mono">4× NVIDIA DGX SPARK</span>
        </div>
        <div class="hdr-sub">4× GB10 Ring (512 GB · 400G CX-7 · Vision ON) · Stock 1214 Weights · Native (0 FP4, OEA=off) + Same-Bin Turbo</div>
      </div>
    </div>
    <div class="hdr-pills mono">
      <div class="hpill ice">
        <div class="hpill-v">WAVE 5 · 5B4B673</div>
        <div class="hpill-l">FP8 12.6K · SPD 19.6K · CU 13.0</div>
      </div>
      <div class="hpill gold">
        <div class="hpill-v">WAVE 6 · 6F46F96</div>
        <div class="hpill-l">NAT 18.6K · TRB 20.6K · CU 13.5</div>
      </div>
      <div class="hpill">
        <div class="hpill-v">100% FRESH T2</div>
        <div class="hpill-l">BOTH 1,638 IQ · 60/60 AIME</div>
      </div>
    </div>
  </header>

  <!-- TOP 4 HEAD-TO-HEAD KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">NATIVE 128K COLD PREFILL</span>
        <span class="badge mono">+47.3% · SMB 19.4K ★</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">12.6K</span><span class="v-vs">vs</span><span class="v-gold">18.6K</span><span class="kpi-unit">t/s</span></div>
      <div class="kpi-sub">Native 1M: 89.7s→59.7s (-30s!) · Turbo: 19.6K→20.6K (56.8s)</div>
    </div>
    <div class="kpi ice">
      <div class="kpi-top">
        <span class="kpi-title">KL FIDELITY &amp; GREEDY MATCH</span>
        <span class="badge mono">-62% vs W5 SPD · -19% FP8</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">.0109</span><span class="v-vs">vs</span><span class="v-gold">.0041</span><span class="kpi-unit">KL</span></div>
      <div class="kpi-sub">Match: 48.5%→65.1% (4/8 exact) · Turbo KL .0102 (51.1%)</div>
    </div>
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO (OFF · T=1)</span>
        <span class="badge mono">+8 NAT · +8 TRB OFF ★</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">176</span><span class="v-vs">vs</span><span class="v-gold">184</span><span class="kpi-unit">TRB</span></div>
      <div class="kpi-sub">Native OFF 144→152 (2,306) · Turbo OFF 2,771 · low 1,707 ★</div>
    </div>
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">FRESH FAST GATE &amp; TIER-2 IQ</span>
        <span class="badge mono">+1.12pp FAST · 99.4% HE</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">88.81</span><span class="v-vs">vs</span><span class="v-gold">89.93</span><span class="kpi-unit">FAST</span></div>
      <div class="kpi-sub">T2: 89.04→88.33 v2 · 92.60→92.09 v1 · 60/60 AIME · 0 leaks</div>
    </div>
  </section>

  <!-- 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- LEFT COLUMN: NATIVE & TURBO PREFILL / SLO DELTA -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-ice"></span> NATIVE &amp; TURBO SPEED DELTA</div>
          <span class="col-sub mono panel-sub">W5 5b4b673 vs W6 6f46f96</span>
        </div>

        <table class="cmp mono">
          <thead>
            <tr>
              <th>Native Pure-FP8 Metric</th>
              <th class="ci">W5 FP8</th>
              <th class="cg">W6 Native</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-hi-gold"><td>128K Cold PF (×32K) ★</td><td class="ci">12,599</td><td class="cg">18,557</td><td class="rat">+47.3%</td></tr>
            <tr class="row-hi-gold"><td>1M Cold PF (1.048M) ★</td><td class="ci">11,676 (89.7s)</td><td class="cg">17,119 (61.2s)</td><td class="rat">+46.6%</td></tr>
            <tr><td>SMB 64K / 128K PF</td><td class="ci">13.3 / 13.3K</td><td class="cg">19.4 / 19.4K</td><td class="rat">+45.7%</td></tr>
            <tr><td>OFF MAX SLO (128t)</td><td class="ci">c=144 (2,303)</td><td class="cg">c=152 (2,306)</td><td class="rat">+8 usr</td></tr>
            <tr><td>KL (exact · match)</td><td class="ci">.0051 (3/8·51%)</td><td class="cg">.0041 (4/8·65%)</td><td class="rat">-19.0%</td></tr>
            <tr><td>Wide &lt;think&gt; Diffs</td><td class="ci">496/497 (Spd)</td><td class="cg">62/497 (Nat)</td><td class="rat">8.0× ↓</td></tr>
          </tbody>
        </table>

        <div class="sub-lbl ice">OPT-IN SPEED / TURBO DELTA <span class="mini mono">W5 Spd vs W6 --turbo</span></div>
        <table class="cmp mono">
          <thead>
            <tr>
              <th>Speed / Turbo Metric</th>
              <th class="ci">W5 Speed</th>
              <th class="cg">W6 --turbo</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-hi-gold"><td>OFF MAX SLO ★</td><td class="ci">c=176 (2,679)</td><td class="cg">c=184 (2,771)</td><td class="rat">+92/+8u</td></tr>
            <tr class="row-hi-gold"><td>low T=1 MAX SLO ★</td><td class="ci">c=104 (1,608)</td><td class="cg">c=104 (1,707)</td><td class="rat">+6.1%</td></tr>
            <tr class="row-hi-gold"><td>64K / 128K Cold PF ★</td><td class="ci">19.6 / 19.4K</td><td class="cg">20.6 / 20.5K</td><td class="rat">+5.8%</td></tr>
            <tr class="row-hi-gold"><td>1M Cold PF (1.048M) ★</td><td class="ci">17,336 (60.5s)</td><td class="cg">18,444 (56.8s)</td><td class="rat">-3.6s ★</td></tr>
            <tr><td>KL (exact · match)</td><td class="ci">.0109 (2/8·49%)</td><td class="cg">.0102 (3/8·51%)</td><td class="rat">-6.4%</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">SOLO C=1 (UNIFORM THINK OFF) <span class="mini mono">W6 Nat · W6 Trb</span></div>
        <div class="solo-grid mono">
          <div class="solo-box"><div class="solo-k">PROSE</div><div class="solo-i">80.9</div><div class="solo-g">98.0</div><div class="solo-r">+2.1</div></div>
          <div class="solo-box"><div class="solo-k">CHAT</div><div class="solo-i">93.4</div><div class="solo-g">118.0</div><div class="solo-r">+6.7</div></div>
          <div class="solo-box"><div class="solo-k">CODE</div><div class="solo-i">139.6</div><div class="solo-g">165.4</div><div class="solo-r">+9.8</div></div>
          <div class="solo-box"><div class="solo-k">JSON</div><div class="solo-i">149.5</div><div class="solo-g">177.9</div><div class="solo-r">+17.5</div></div>
          <div class="solo-box"><div class="solo-k">AGENTIC</div><div class="solo-i">150.6</div><div class="solo-g">197.4</div><div class="solo-r">+38.2</div></div>
        </div>

        <div class="roof-grid mono">
          <div class="roof-box gold"><div class="roof-k">1M COLD (NAT/TRB)</div><div class="roof-v"><span class="i">59.7s</span> / <span class="g">56.8s</span></div><div class="roof-s">vs W5 FP8 89.7s (-30s!)</div></div>
          <div class="roof-box gold"><div class="roof-k">VOXEL 8W QUALITY</div><div class="roof-v"><span class="i">6/8</span> / <span class="g">8/8 cln</span></div><div class="roof-s">Rich GL 5→6 · 0 JS err!</div></div>
          <div class="roof-box ice"><div class="roof-k">CLUSTER POWER</div><div class="roof-v"><span class="i">187W</span> / <span class="g">196W</span></div><div class="roof-s">FE 71° / HP 64°C · 0 swap</div></div>
        </div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRESH TIER-2 IQ SHOWDOWN (1,638) -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> FRESH TIER-2 IQ SHOWDOWN (1,638)</div>
          <span class="panel-sub mono">Pure d=1 · 0 Leaks</span>
        </div>

        <div class="legend-row mono">
          <span class="leg-item"><span class="swatch-g"></span> W6 Native · 92.09 v1 / 88.33 v2</span>
          <span class="leg-item"><span class="swatch-i"></span> W5 Speed · 92.60 v1 / 89.04 v2</span>
        </div>
      </div>

      <div class="bars-wrap">
        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">AIME 25+26</span><span class="dtag mono">TIE 100%</span><span class="dnote mono">60/60 PERFECT BOTH!</span></div>
            <div class="dpbar-r mono"><span class="sc-g">100.00%</span><span class="sc-sep">vs</span><span class="sc-i">100.00%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:100.00%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:100.00%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">HumanEval-164</span><span class="dtag mono">+0.6 pp</span><span class="dnote mono">163 vs 162 / 164</span></div>
            <div class="dpbar-r mono"><span class="sc-g">99.39%</span><span class="sc-sep">vs</span><span class="sc-i">98.78%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:99.39%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:98.78%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">LiveBench (150)</span><span class="dtag mono">+0.02 pp</span><span class="dnote mono">NEW RECORD ★</span></div>
            <div class="dpbar-r mono"><span class="sc-g">91.54%</span><span class="sc-sep">vs</span><span class="sc-i">91.52%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:91.54%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:91.52%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">MMLU-Pro</span><span class="dtag mono">TIE</span><span class="dnote mono">179/200 BOTH</span></div>
            <div class="dpbar-r mono"><span class="sc-g">89.50%</span><span class="sc-sep">vs</span><span class="sc-i">89.50%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:89.50%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:89.50%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">APPS-Competition</span><span class="dtag mono">TIE</span><span class="dnote mono">26/30 BOTH</span></div>
            <div class="dpbar-r mono"><span class="sc-g">86.67%</span><span class="sc-sep">vs</span><span class="sc-i">86.67%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:86.67%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:86.67%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">IFEval Strict</span><span class="dtag tie mono">-2.1 pp</span><span class="dnote mono">94.0p / 96.1i</span></div>
            <div class="dpbar-r mono"><span class="sc-g">95.89%</span><span class="sc-sep">vs</span><span class="sc-i">97.95%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:95.89%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:97.95%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">GPQA / BFCL v3</span><span class="dtag tie mono">-0.5/-1.6</span><span class="dnote mono">GPQA 90.4 · BFCL 82.8</span></div>
            <div class="dpbar-r mono"><span class="sc-g">90.40%</span><span class="sc-sep">vs</span><span class="sc-i">90.91%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:90.40%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:90.91%;"></div></div>
          </div>
        </div>
      </div>

      <div>
        <div class="v2-strip mono">
          <div><span class="vk">FRONTIER v2 EXTRA (W6 vs W5):</span> BBEH <strong>79.1</strong> vs 80.0 · MuSR <strong>68.0</strong> vs 70.7 · 0 empty/cut</div>
          <div><span class="vi">443-ITEM FAST GATE:</span> W6 Native <strong>89.93</strong> vs W5 88.81 (<strong>+1.12 pp REC!</strong> · BBEH 83.5%)</div>
        </div>
        <div class="mode-grid mono">
          <div class="mode-box gold"><div class="mode-k">W6 FAST (443)</div><div class="mode-v">89.93</div><div class="mode-s">+1.12pp REC ★</div></div>
          <div class="mode-box gold"><div class="mode-k">W6 NAT v1/v2</div><div class="mode-v">92.09</div><div class="mode-s">88.33 v2 · 0 emp</div></div>
          <div class="mode-box ice"><div class="mode-k">W5 SPD v1/v2</div><div class="mode-v">92.60</div><div class="mode-s">89.04 v2 · 1,638</div></div>
          <div class="mode-box gold"><div class="mode-k">W6 NAT KL</div><div class="mode-v">.0041</div><div class="mode-s">65.1% (4/8 ex) ★</div></div>
        </div>
      </div>
    </section>

    <!-- RIGHT COLUMN: WHAT CHANGED: W5 -> W6 -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> WHAT CHANGED: W5 → W6</div>
          <span class="panel-sub mono">4× Blackwell GB10</span>
        </div>

        <div class="win-grid">
          <div class="win-box">
            <div class="win-t">W73 + MULTI-PART W2</div>
            <div class="win-m mono">+47% NATIVE PF</div>
            <div class="win-d">Unified 32K W13 + 4-part FP32 W2<br/>(B=4 16M L2) + WS128 S3 MXFP8</div>
          </div>
          <div class="win-box">
            <div class="win-t">0-DROP HYBRID ROCE</div>
            <div class="win-m mono">0 DROPS / RETX</div>
            <div class="win-d">RING_DIRECT_MAX=1M + 8M/4-sl AG<br/>+ PF_IDX_MODE=2 → 59.7s 1M</div>
          </div>
          <div class="win-box ice">
            <div class="win-t">CUDA 13.5 + 117 TESTS</div>
            <div class="win-m mono">KL -62% · 0-ULP</div>
            <div class="win-d">Driver 595.112 + CUDA 13.5.79<br/>0-diff 26K/78K/157K · Vision ON</div>
          </div>
          <div class="win-box">
            <div class="win-t">ONE BINARY · 2 MODES</div>
            <div class="win-m mono">18.6K | 20.6K</div>
            <div class="win-d">start-1214-w6.sh --native default<br/>or --turbo (184 OFF · 56.8s 1M)</div>
          </div>
        </div>

        <div class="sub-lbl">HEAD-TO-HEAD ARCHITECTURE &amp; PROOF</div>
        <div class="gate-list mono">
          <div class="gate-row"><span class="gate-k">Native 128K / 1M PF</span><span class="gate-v"><span class="i">12.6 / 11.7K</span><span class="s">→</span><span class="g">18.6 / 17.1K (+47%)</span></span></div>
          <div class="gate-row"><span class="gate-k">Turbo 128K / 1M PF</span><span class="gate-v"><span class="i">19.4 / 17.3K</span><span class="s">→</span><span class="g">20.5 / 18.4K</span></span></div>
          <div class="gate-row"><span class="gate-k">KL (W5 Spd/FP8 → W6)</span><span class="gate-v"><span class="i">.0109 / .0051</span><span class="s">→</span><span class="g">.0041 Nat / .0102 Trb</span></span></div>
          <div class="gate-row"><span class="gate-k">SMB Quality · 128K PF</span><span class="gate-v"><span class="i">10/12 · 20.5K</span><span class="s">→</span><span class="g">11/12 · 19.4K Native</span></span></div>
          <div class="gate-row"><span class="gate-k">SASS (Kernels · TMA)</span><span class="gate-v"><span class="i">791 · 27 TMA</span><span class="s">→</span><span class="g">855 · 44 TMA (0 LOC)</span></span></div>
          <div class="gate-row"><span class="gate-k">Voxel 8W (Clean · GL)</span><span class="gate-v"><span class="i">6/8 · 5 GL</span><span class="s">→</span><span class="g">8/8 cln · 6 GL</span></span></div>
        </div>
      </div>

      <div>
        <div class="plat-note">
          <span class="g">Wave 6 Native (6f46f96)</span> closes the native-vs-lossy prefill gap by <strong>+47%</strong> (<strong>18.6K</strong> aligned / <strong>19.4K</strong> SMB / <strong>59.7s 1M</strong>) with <strong>0 FP4 target acts, OEA=off, Vision ON, KL 0.0041</strong>, &amp; <strong>89.93</strong> Fast IQ record — while same-binary <strong>--turbo</strong> sets all-time records (<strong>20.6K PF · 56.8s 1M · 184 OFF</strong>).
        </div>
        <div class="bot-grid mono">
          <div class="bbadge"><div class="bb-v">+47% FP8</div><div class="bb-l">18.6K · 59.7s 1M</div></div>
          <div class="bbadge ice"><div class="bb-v">KL .0041</div><div class="bb-l">65.1% · 0 FP4</div></div>
          <div class="bbadge"><div class="bb-v">89.93 ★</div><div class="bb-l">FAST IQ · 60/60</div></div>
          <div class="bbadge"><div class="bb-v">20.6K ★</div><div class="bb-l">184 OFF (--turbo)</div></div>
        </div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="ftr">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <span class="g">bonellisystems/openllms-bench</span></div>
    <div class="mono">DeepSeek-V4.1-Flash-1214 Wave 5 (5b4b673) vs Wave 6 (6f46f96 Native + Turbo · CUDA 13.5.79) · 4K Retina (3840×2160)</div>
  </footer>

</div>
</body>
</html>
"""

def main() -> None:
    HTML_PATH.write_text(HTML, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--disable-gpu", "--font-render-hinting=none"])
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=3)
        page.goto(HTML_PATH.as_uri(), wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        page.wait_for_timeout(500)
        page.screenshot(path=str(PNG_PATH), full_page=False)
        browser.close()
    im = Image.open(PNG_PATH)
    assert im.size == (3840, 2160), f"Expected 3840x2160, got {im.size}"
    if ART_PATH:
        shutil.copy2(PNG_PATH, ART_PATH)
    print(f"OK: {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
